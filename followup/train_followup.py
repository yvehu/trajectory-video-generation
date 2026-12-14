"""Checkpointed trajectory experiments for the single-GPU follow-up."""
import argparse
import csv
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn

from score_occlusion import score as score_occlusion
from score_reference import score
from train_reference import FRAMES, SIZE, Scenes, VideoNet, add_occluder, condition, make_scene


def hardware(requested="auto"):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable.")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device, cfg):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" and cfg["precision"] == "bf16" else nullcontext()


def schedule(device):
    return torch.cos(torch.linspace(0.008, 0.999, 1000, device=device) * torch.pi / 2).square().clamp_min(1e-4)


def warm_step(state, epsilon, alpha, next_alpha, consistent_clip=False):
    clean = ((state - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()).clamp(-1, 1)
    if next_alpha is None:
        return clean
    if consistent_clip:
        epsilon = (state - alpha.sqrt() * clean) / (1 - alpha).sqrt()
    return next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * epsilon


def sample_data(scene, route, count, place, occluded=False, training=None):
    target, x, y, cx, cy, height, radius = make_scene(scene, route, training=training)
    row = dict(scene=scene, route=route, seed=0, count=count, placement=place, cx=cx, cy=cy,
               half_height=height, radius=radius, x=x, y=y)
    if occluded:
        target, hidden, clear = add_occluder(target, x, radius)
        row.update(fully_hidden_frames=hidden, first_clear_frame=clear)
    features, points = condition(target, x, y, count, place)
    row["points"] = [(index, int(x[index]), int(y[index])) for index in points]
    return target, features, row


def checks():
    alpha = schedule(torch.device("cpu"))
    assert 0.999 < alpha[0] < 1 and 0 < alpha[-1] <= 0.00011
    assert torch.all(alpha[:-1] >= alpha[1:])
    for training, centers, levels in (
        (True, set(range(28, 37)), {218, 238, 250}),
        (False, {26, 39}, {228, 245}),
    ):
        for scene in (10000, 17500, 1_000_000):
            video, _, _, center, *_ = make_scene(scene, -1, training=training)
            assert center in centers and video.max() in levels
    rng = torch.Generator().manual_seed(55)
    max_x0, max_step, max_velocity = 0.0, 0.0, 0.0
    checked_clips = 0
    for scene in (0, 2, 67, 479, 10000, 10001, 13000, 13400, 13423):
        for occluded in (False, True):
            a, a_cond, a_row = sample_data(scene, -1, 3, "fork", occluded)
            b, b_cond, b_row = sample_data(scene, 1, 3, "fork", occluded)
            np.testing.assert_array_equal(a_cond[:2], b_cond[:2])
            assert set(np.flatnonzero(a_cond[2].max(axis=(1, 2)))) == {p[0] for p in a_row["points"]}
            assert float(a_cond.min()) >= -1 and float(a_cond.max()) <= 1
            assert not np.array_equal(a_cond[2], b_cond[2])
            if not occluded:
                _, shared_a, _ = sample_data(scene, -1, 3, "shared")
                _, shared_b, _ = sample_data(scene, 1, 3, "shared")
                np.testing.assert_array_equal(shared_a, shared_b)
                duplicate = score(np.maximum(a, b), a_row)
                assert not duplicate["success"] and duplicate["duplicate_frame_fraction"] > 0
            for video, row in ((a, a_row), (b, b_row)):
                checked_clips += 1
                if occluded:
                    measures = score_occlusion(video, row)
                    assert measures["correct_reappearance"] and not measures["false_presence_while_hidden"]
                else:
                    assert score(video, row)["success"]
                    assert not score(np.zeros_like(video), row)["success"]
            clean = torch.tensor(a, dtype=torch.float32) / 127.5 - 1
            epsilon = torch.randn(clean.shape, generator=rng)
            for source, destination in ((999, 800), (900, 400), (400, 10), (10, 0)):
                noisy = alpha[source].sqrt() * clean + (1 - alpha[source]).sqrt() * epsilon
                expected = alpha[destination].sqrt() * clean + (1 - alpha[destination]).sqrt() * epsilon
                a = alpha[source]
                velocity = a.sqrt() * epsilon - (1-a).sqrt() * clean
                recovered_from_velocity = a.sqrt() * noisy - (1-a).sqrt() * velocity
                max_velocity = max(max_velocity, (clean - recovered_from_velocity).abs().max().item())
                for consistent in (False, True):
                    recovered = warm_step(noisy, epsilon, alpha[source], None, consistent)
                    changed = warm_step(noisy, epsilon, alpha[source], alpha[destination], consistent)
                    max_x0 = max(max_x0, (clean - recovered).abs().max().item())
                    max_step = max(max_step, (expected - changed).abs().max().item())
    assert max_x0 < 3e-5 and max_step < 3e-5 and max_velocity < 1e-6
    return dict(alpha_first=float(alpha[0]), alpha_last=float(alpha[-1]),
                exact_noise_x0_max_abs=max_x0, exact_noise_ddim_max_abs=max_step,
                exact_velocity_x0_max_abs=max_velocity,
                scorer_truth_clips=checked_clips)


class FilmBlock(nn.Module):
    def __init__(self, incoming, outgoing, width):
        super().__init__()
        self.first = nn.Conv3d(incoming, outgoing, 3, padding=1)
        self.norm = nn.GroupNorm(8 if outgoing >= 32 else 4, outgoing)
        self.film = nn.Linear(width, 2 * outgoing)
        self.last = nn.Sequential(nn.SiLU(), nn.Conv3d(outgoing, outgoing, 3, padding=1))
        self.skip = nn.Conv3d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, state, embedding):
        scale, bias = self.film(embedding).chunk(2, 1)
        hidden = self.norm(self.first(state))
        hidden = hidden * (1 + scale[:, :, None, None, None]) + bias[:, :, None, None, None]
        return self.skip(state) + self.last(hidden)


class FilmVideoNet(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), width // 2)))
        self.embedding = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.encoders = nn.ModuleList(FilmBlock(4 if index == 0 else channels[index-1], size, width)
                                      for index, size in enumerate(channels))
        strides = [(2, 2, 2)] + [(1, 2, 2)] * (len(channels) - 2)
        self.down = nn.ModuleList(nn.Conv3d(size, size, 3, stride=stride, padding=1)
                                 for size, stride in zip(channels, strides))
        self.up = nn.ModuleList(nn.ConvTranspose3d(channels[index+1], channels[index],
                                                    kernel_size=strides[index], stride=strides[index])
                               for index in range(len(strides)))
        self.decoders = nn.ModuleList(FilmBlock(size * 2, size, width) for size in channels[:-1])
        self.output = nn.Conv3d(channels[0], 1, 3, padding=1)

    def forward(self, state, features, t):
        angles = t[:, None] * self.frequencies[None]
        embedding = self.embedding(torch.cat((angles.sin(), angles.cos()), dim=1))
        state = torch.cat((state, features), dim=1)
        skips = []
        for encoder, down in zip(self.encoders, self.down):
            state = encoder(state, embedding)
            skips.append(state)
            state = down(state)
        state = self.encoders[-1](state, embedding)
        for up, decoder, skip in zip(reversed(self.up), reversed(self.decoders), reversed(skips)):
            state = decoder(torch.cat((up(state), skip), dim=1), embedding)
        return self.output(state)


def construct(name):
    if name == "original":
        return VideoNet()
    return FilmVideoNet((12, 24) if name == "film-small" else (32, 64, 128))


def tensor_batch(samples, device):
    raw, features, _ = zip(*samples)
    clean = torch.from_numpy(np.stack(raw)[:, None]).to(device, dtype=torch.float32) / 127.5 - 1
    features = torch.from_numpy(np.stack(features)).to(device)
    return clean, features


def build_batch(rng, cfg, device):
    samples = []
    for _ in range(cfg["batch"]):
        index = int(rng.integers(cfg["scenes"]))
        # Preserve the legacy training IDs while assigning extra scenes to a
        # separate ID bank outside all validation and test ranges.
        scene = index if index < 10_000 else 1_000_000 + index - 10_000
        route = int(rng.choice((-1, 1)))
        count = 3 if cfg["overfit"] else int(rng.integers(4))
        place = "fork" if cfg["overfit"] or rng.integers(2) else "shared"
        if cfg["drop_waypoints"] and rng.random() < cfg["drop_waypoints"]:
            count = 0
        samples.append(sample_data(scene, route, count, place, cfg["occluded"], training=True))
    return tensor_batch(samples, device)


def shuffled_batches(cfg, device):
    # MATCH the original regression runs' epoch shuffling and waypoint RNG.
    dataset = Scenes(cfg["scenes"], guided=True, occluded=cfg["occluded"])
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg["batch"], shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(22),
    )
    while True:
        for clean, waypoints in loader:
            yield clean.to(device), waypoints.to(device)


def loss_for(model, clean, features, cfg, alpha, device, generator):
    batch = len(clean)
    if cfg["kind"] == "diffusion":
        ids = torch.randint(len(alpha), (batch,), generator=generator).to(device)
        noise = torch.randn(clean.shape, generator=generator).to(device)
        a = alpha[ids, None, None, None, None]
        state = a.sqrt() * clean + (1 - a).sqrt() * noise
        if cfg["target"] == "epsilon":
            target = noise
        elif cfg["target"] == "velocity":
            target = a.sqrt() * noise - (1 - a).sqrt() * clean
        else:
            target = clean
        timestep = ids.float() / (len(alpha) - 1)
    else:
        state, target = torch.zeros_like(clean), clean
        timestep = torch.zeros(batch, device=device)
    with autocast(device, cfg):
        predicted = model(state, features, timestep)
    error = (predicted.float() - target).square()
    if cfg["kind"] == "regression" or cfg["balance_foreground"]:
        foreground = clean > 0.4
        return 0.5 * error[foreground].mean() + 0.5 * error[~foreground].mean()
    return error.mean()


@torch.inference_mode()
def draw(model, features, noise, cfg, alpha, device, ddim_steps, guidance):
    batch = len(features)
    if cfg["kind"] == "regression":
        with autocast(device, cfg):
            return model(torch.zeros_like(noise), features, torch.zeros(batch, device=device)).float().clamp(-1, 1)
    state = noise
    indices = np.linspace(len(alpha)-1, 0, ddim_steps).round().astype(int)
    if guidance != 1:
        without = features.clone()
        without[:, 2].zero_()
    for index, step in enumerate(indices):
        t = torch.full((batch,), float(step)/(len(alpha)-1), device=device)
        with autocast(device, cfg):
            pred = model(state, features, t).float()
            if guidance != 1:
                uncond = model(state, without, t).float()
                pred = uncond + guidance * (pred - uncond)
        a = alpha[step]
        following = None if index == len(indices)-1 else alpha[indices[index+1]]
        if cfg["target"] == "epsilon":
            state = warm_step(state, pred, a, following, cfg["consistent_clip"])
            continue
        elif cfg["target"] == "velocity":
            epsilon = a.sqrt() * pred + (1-a).sqrt() * state
            clean = (a.sqrt() * state - (1-a).sqrt() * pred).clamp(-1, 1)
        else:
            clean = pred.clamp(-1, 1)
        if following is None:
            return clean
        if cfg["target"] == "clean" or cfg["consistent_clip"]:
            epsilon = (state - a.sqrt() * clean) / (1-a).sqrt()
        state = following.sqrt() * clean + (1-following).sqrt() * epsilon
    return state


def write_rows(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_batch(clip, label):
    result = score(clip, label)
    # Strict one-disk criterion also checks the frames outside the gate.
    result["strict_success"] = int(result["success"] and not result["missing_frame_fraction"]
                                   and not result["duplicate_frame_fraction"])
    return result


@torch.inference_mode()
def evaluate(model, cfg, alpha, device, step, output, draws=None, zero_only=False):
    checks()
    counts = [(3, "fork")] if cfg["overfit"] else [(0, "fork")] + [(k, p) for k in (1, 2, 3) for p in ("fork", "shared")]
    if zero_only:
        counts = [(0, "fork")]
    draws = draws or cfg["draws"]
    tasks = [(scene, route, count, place, seed)
             for scene in range(cfg["eval_start"], cfg["eval_start"] + cfg["eval_scenes"])
             for count, place in counts for route in ((-1,) if zero_only else (-1, 1)) for seed in range(draws)]
    rows, images = [], []
    for i in range(0, len(tasks), cfg["eval_batch"]):
        pending = tasks[i:i + cfg["eval_batch"]]
        samples = [sample_data(scene, route, count, place) for scene, route, count, place, seed in pending]
        for truth, _, label in samples:
            assert score(truth, label)["success"], label
        _, features = tensor_batch(samples, device)
        noise = torch.stack([torch.randn((1, FRAMES, SIZE, SIZE), generator=torch.Generator().manual_seed(
            scene * 100 + seed)) for scene, _, _, _, seed in pending]).to(device)
        predictions = draw(model, features, noise, cfg, alpha, device, cfg["ddim_steps"], cfg["guidance"])
        clips = ((predictions[:, 0].cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
        for clip, (target, _, label), (_, _, _, _, seed) in zip(clips, samples, pending):
            ident = {k: label[k] for k in ("scene", "route", "count", "placement")}
            rows.append(dict(**ident, draw=seed, **score_batch(clip, label)))
            if label["scene"] == cfg["eval_start"] and seed == 0:
                images.append((clip, target))
    write_rows(output / f"predictions-{step:06d}.csv", rows)
    if images:
        np.savez_compressed(output / f"examples-{step:06d}.npz", pairs=np.asarray(images))
    summaries = [dict(step=step, count=count, placement=place, draws=len(group),
                      success=np.mean([r["success"] for r in group]),
                      strict=np.mean([r["strict_success"] for r in group]),
                      upper=sum(r["predicted_route"] < 0 for r in group),
                      lower=sum(r["predicted_route"] > 0 for r in group),
                      invalid=sum(r["predicted_route"] == 0 for r in group))
                 for count, place in counts
                 if (group := [r for r in rows if (r["count"], r["placement"]) == (count, place)])]
    for summary in summaries:
        if summary["count"] in (0, 3) and summary["placement"] == "fork":
            print(summary, flush=True)
    return summaries


def validation(model, cfg, device, alpha):
    rng = torch.Generator().manual_seed(1708)
    start = 0 if cfg["overfit"] else cfg["val_start"]
    scenes = min(cfg["scenes"], 8) if cfg["overfit"] else 8
    points = [3] if cfg["overfit"] else [0, 3]
    samples = [sample_data(scene, side, count, "fork", cfg["occluded"])
               for scene in range(start, start + scenes) for side in (-1, 1) for count in points]
    with torch.inference_mode():
        errors = [float(loss_for(model, *tensor_batch(samples[i:i + 4], device), cfg, alpha, device, rng))
                  for i in range(0, len(samples), 4)]
    return float(np.mean(errors))


def plot(filepath, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with filepath.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    fig, ax = plt.subplots(figsize=(6.3, 3.5), layout="constrained")
    for name, color in (("train_loss", "#246c79"), ("validation_loss", "#ad5738")):
        values = [(int(row["step"]), float(row[name])) for row in rows if row[name]]
        if values:
            x, y = zip(*values)
            if name == "train_loss" and len(y) > 7:
                y = np.convolve(np.array(y), np.ones(7)/7, mode="valid")
                x = x[6:]
            ax.plot(x, y, label=name.replace("_", " "), color=color)
    ax.set(yscale="log", xlabel="Optimizer update", ylabel="Loss")
    ax.legend(frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(cfg, out):
    if cfg["legacy_loader"] and (cfg["scenes"] > 10_000 or cfg["scenes"] * 2 < cfg["batch"]):
        raise ValueError("The legacy loader requires at least one full batch and at most 10,000 scenes.")
    if not cfg["overfit"]:
        eval_ids = set(range(cfg["eval_start"], cfg["eval_start"] + cfg["eval_scenes"]))
        validation_ids = set(range(cfg["val_start"], cfg["val_start"] + 8))
        train_ids = set(range(min(cfg["scenes"], 10_000)))
        train_ids.update(range(1_000_000, 1_000_000 + max(0, cfg["scenes"] - 10_000)))
        if eval_ids & (train_ids | validation_ids) or validation_ids & train_ids:
            raise ValueError("Training, validation-loss, and route-evaluation scenes must be disjoint.")
    if cfg["join_existing"] and out.is_dir():
        config_path = out / "config.json"
        deadline = time.monotonic() + 3 * 3600
        while time.monotonic() < deadline:
            if config_path.exists():
                try:
                    recorded = json.loads(config_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    recorded = {}
                if recorded and any(recorded.get(key) != value for key, value in cfg.items()):
                    raise ValueError(f"Cannot join {out}: the saved settings differ.")
            progress = out / "eval-vs-step.csv"
            if progress.exists():
                with progress.open(newline="") as file:
                    finished = any(row.get("step") == str(cfg["updates"]) and row.get("invalid") is not None
                                   for row in csv.DictReader(file))
                if finished:
                    return
            time.sleep(20)
        raise TimeoutError(f"Timed out waiting for the existing run {out}.")
    out.mkdir(parents=True, exist_ok=False)
    out.joinpath("checks.json").write_text(json.dumps(checks(), indent=2))
    device = hardware(cfg["requested_device"])
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = cfg["precision"] != "fp32"
        torch.backends.cuda.matmul.allow_tf32 = cfg["precision"] != "fp32"
        torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model = construct(cfg["arch"]).to(device)
    cfg.update(device=str(device), torch_version=torch.__version__,
               hardware=torch.cuda.get_device_name() if device.type == "cuda" else device.type,
               parameters=sum(parameter.numel() for parameter in model.parameters()))
    out.joinpath("config.json").write_text(json.dumps(cfg, indent=2))
    alpha = schedule(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    rng = np.random.default_rng(cfg["seed"])
    noise = torch.Generator().manual_seed(cfg["seed"] + 31)
    legacy_batches = shuffled_batches(cfg, device) if cfg["legacy_loader"] else None
    ema = None
    if cfg["ema"]:
        ema = construct(cfg["arch"]).to(device).eval()
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)
    started = time.perf_counter()
    progress = []
    fieldnames = ("step", "train_loss", "validation_loss", "lr", "seconds", "peak_mib")
    with (out / "loss.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames)
        writer.writeheader()
        for step in range(1, cfg["updates"] + 1):
            model.train()
            lr = cfg["lr"]
            if cfg["warmup"]:
                fraction = max(0, (step-cfg["warmup"]) / max(1, cfg["updates"]-cfg["warmup"]))
                lr *= min(1., step/cfg["warmup"]) * (0.05 + 0.95 * (1+math.cos(math.pi*fraction))/2)
            opt.param_groups[0]["lr"] = lr
            clean, features = next(legacy_batches) if legacy_batches is not None else build_batch(rng, cfg, device)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(model, clean, features, cfg, alpha, device, noise)
            loss.backward()
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for avg, current in zip(ema.parameters(), model.parameters()):
                        avg.lerp_(current, 1 - cfg["ema"])
            checkpoint = step % cfg["eval_every"] == 0 or step == cfg["updates"]
            if step == 1 or step % 25 == 0 or checkpoint:
                val = validation(model.eval(), cfg, device, alpha) if step == 1 or step % 250 == 0 or checkpoint else ""
                writer.writerow(dict(step=step, train_loss=float(loss.detach()), validation_loss=val, lr=lr,
                                     seconds=round(time.perf_counter()-started, 3),
                                     peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1) if device.type == "cuda" else ""))
                file.flush()
                if step == 1 or step % 250 == 0:
                    print(f"step={step} train={float(loss.detach()):.5f} val={val} wall={time.perf_counter()-started:.1f}s", flush=True)
            if checkpoint:
                model.eval()
                torch.save(dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None,
                                optimizer=opt.state_dict(), step=step, rng=rng.bit_generator.state, noise=noise.get_state()),
                           out / f"checkpoint-{step:06d}.pt")
                plot(out / "loss.csv", out / "loss.png")
                progress.extend(evaluate(ema if ema is not None else model, cfg, alpha, device, step, out))
                write_rows(out / "eval-vs-step.csv", progress)


DEFAULT = dict(kind="diffusion", arch="original", seed=67, batch=8, lr=0.001, warmup=0, ema=0.,
               overfit=False, occluded=False, eval_start=14000, eval_scenes=8, eval_batch=8,
               val_start=19000, draws=1, eval_every=5000, target="epsilon", ddim_steps=20,
               consistent_clip=False, drop_waypoints=0., guidance=1., balance_foreground=False,
               legacy_loader=False, requested_device="auto", precision="bf16", join_existing=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--zero-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(checks(), indent=2))
    else:
        if not args.config or not args.out:
            parser.error("--config and --out required")
        cfg = DEFAULT | json.loads(args.config.read_text(encoding="utf-8-sig"))
        if args.device != "auto":
            cfg["requested_device"] = args.device
        if args.checkpoint:
            device = hardware(cfg["requested_device"])
            if device.type == "cuda":
                torch.backends.cudnn.allow_tf32 = cfg["precision"] != "fp32"
                torch.backends.cuda.matmul.allow_tf32 = cfg["precision"] != "fp32"
            model = construct(cfg["arch"]).to(device).eval()
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["ema"] if checkpoint["ema"] is not None else checkpoint["model"])
            args.out.mkdir(parents=True, exist_ok=False)
            args.out.joinpath("config.json").write_text(json.dumps(cfg, indent=2))
            rows = evaluate(model, cfg, schedule(device), device, checkpoint["step"], args.out, zero_only=args.zero_only)
            write_rows(args.out / "summary.csv", rows)
        else:
            run(cfg, args.out)


if __name__ == "__main__":
    main()

