"""Evaluate the previously frozen warm-start and occlusion pairs on the locked 150 scenes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from followup.train_followup import checks, sample_data, tensor_batch, write_rows
from probe_warm_start import load, refine
from score_occlusion import score as score_occlusion
from score_reference import score as score_route


def byte_clips(video):
    return ((video[:, 0].cpu().numpy().clip(-1, 1) + 1) * 127.5).round().astype(np.uint8)


@torch.inference_mode()
def evaluate(args):
    checks()
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    clean_model = load(args.old_occlusion / "regression_clean.pt")
    occlusion_model = load(args.old_occlusion / "regression_occluded.pt")
    regressor = load(args.old_pilot / "regression.pt")
    guided = load(args.old_pilot / "diffusion_guided.pt")
    alpha = torch.cos(torch.linspace(0.008, 0.999, 1000) * torch.pi / 2).square().clamp_min(1e-4)
    requests = [(scene, side) for scene in range(args.start, args.start + args.scenes) for side in (-1, 1)]
    warm_scores, occ_scores = [], []
    for i in range(0, len(requests), args.batch):
        pending = requests[i:i+args.batch]
        clean = [sample_data(scene, side, 3, "fork") for scene, side in pending]
        occ = [sample_data(scene, side, 3, "fork", True) for scene, side in pending]
        assert all(score_route(truth, label)["success"] for truth, _, label in clean)
        assert all(score_occlusion(truth, label)["correct_reappearance"] for truth, _, label in occ)
        assert not any(score_occlusion(truth, label)["false_presence_while_hidden"] for truth, _, label in occ)
        _, features = tensor_batch(clean, device)
        _, occ_features = tensor_batch(occ, device)
        noise = torch.stack([torch.randn((1, 16, 64, 64), generator=torch.Generator().manual_seed(scene))
                             for scene, _ in pending])
        time = torch.zeros(len(pending))
        base = regressor(torch.zeros_like(noise), features, time).clamp(-1, 1)
        warm = refine(guided, features, base, noise, alpha, 300)
        for name, predictions in (("direct", base), ("warm300", warm)):
            for clip, (target, _, meta) in zip(byte_clips(predictions), clean):
                disk = target >= 155
                warm_scores.append(dict(scene=meta["scene"], route=meta["route"], model=name,
                                        foreground_mae=float(np.abs(clip.astype(float)-target)[disk].mean()),
                                        **score_route(clip, meta)))
        for name, model in (("clean", clean_model), ("occluded", occlusion_model)):
            predictions = model(torch.zeros_like(noise), occ_features, time)
            for clip, (_, _, meta) in zip(byte_clips(predictions), occ):
                occ_scores.append(dict(model=name, **score_occlusion(clip, meta)))
        print(f"{i + len(pending)}/{len(requests)} paired route requests", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "warm-per-request.csv", warm_scores)
    write_rows(args.out / "occlusion-per-request.csv", occ_scores)
    draws = np.random.default_rng(617).integers(args.scenes, size=(10000, args.scenes))
    summary = []
    for family, rows, first, second, metric in [
        ("warm", warm_scores, "direct", "warm300", "success"),
        ("warm", warm_scores, "direct", "warm300", "foreground_mae"),
        ("occlusion", occ_scores, "clean", "occluded", "correct_reappearance"),
        ("occlusion", occ_scores, "clean", "occluded", "false_presence_while_hidden"),
    ]:
        vectors = [np.array([row[metric] for row in rows if row["model"] == model]).reshape(args.scenes, 2).mean(1)
                   for model in (first, second)]
        delta = vectors[1]-vectors[0]
        lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
        summary.append(dict(family=family, metric=metric, original=first, variant=second, scenes=args.scenes,
                            original_mean=vectors[0].mean(), variant_mean=vectors[1].mean(),
                            paired_difference=delta.mean(), lower=lo, upper=hi))
    write_rows(args.out / "paired-summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-pilot", type=Path, required=True)
    parser.add_argument("--old-occlusion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=17500)
    parser.add_argument("--scenes", type=int, default=150)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    evaluate(parser.parse_args())

