"""Independent lab reference prototype, not an authored course submission."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


FRAMES, SIZE = 16, 64
Y, X = np.mgrid[:SIZE, :SIZE]


def make_scene(scene_id, route, *, training=None):
    rng = np.random.default_rng(scene_id)
    if training is None:
        training = scene_id < 10000
    middle = rng.integers(29, 36)
    start, end = rng.integers(6, 12), rng.integers(52, 58)
    height = rng.integers(5, 8)
    center = rng.integers(28, 37) if training else rng.choice([26, 39])
    radius = rng.integers(3, 5)
    color = rng.choice([218, 238, 250]) if training else rng.choice([228, 245])
    x = np.linspace(start, end, FRAMES).round().astype(int)
    # Maintain clearance over the whole horizontal footprint of the obstacle.
    ramp = np.clip((5 + radius + 1 + 5 - abs(x - center)) / 5, 0, 1)
    offset = ((height + radius + 3) * np.sin(np.pi * ramp / 2)).round().astype(int)
    offset[[0, 1, -2, -1]] = 0
    y = middle + route * offset
    obstacle = (abs(X - center) <= 5) & (abs(Y - middle) <= height)
    video = np.full((FRAMES, SIZE, SIZE), 16, dtype=np.uint8)
    video[:, obstacle] = 76
    for frame in range(FRAMES):
        disk = (X - x[frame]) ** 2 + (Y - y[frame]) ** 2 <= radius**2
        if np.any(disk & obstacle):
            raise ValueError(f'Invalid geometry in scene {scene_id}, frame {frame}')
        video[frame, disk] = color
    return video, x, y, int(center), int(middle), int(height), int(radius)


def condition(video, x, y, count, placement):
    fork = int(np.argmax(abs(y - y[0])))
    points = {'fork': [fork, fork+1, fork+2], 'shared': [1, 14, 0]}[placement][:count]
    guides = np.zeros_like(video, dtype=np.float32)
    for frame in points:
        guides[frame] = np.exp(-((X - x[frame])**2 + (Y - y[frame])**2) / 18)
    ends = np.broadcast_to((video[[0, -1]].astype(np.float32) / 127.5 - 1)[:, None], (2, FRAMES, SIZE, SIZE))
    return np.concatenate([ends, guides[None]], axis=0), points


def add_occluder(video, x, radius):
    left, right = int(x[11]) - 5, int(x[11]) + 5
    hidden = (x - radius >= left) & (x + radius <= right)
    first_clear = int(np.flatnonzero(x - radius > right)[0])
    augmented = video.copy()
    augmented[:, :, left:right + 1] = 108
    return augmented, np.flatnonzero(hidden).tolist(), first_clear


class Scenes(Dataset):
    def __init__(self, count, guided, occluded=False):
        self.count = count
        self.guided = guided
        self.occluded = occluded

    def __len__(self):
        return self.count * 2

    def __getitem__(self, index):
        route = (-1, 1)[index % 2]
        video, x, y, *_, radius = make_scene(index // 2, route)
        if self.occluded:
            video, _, _ = add_occluder(video, x, radius)
        count = torch.randint(0, 4, ()).item() if self.guided else 0
        placement = ('fork', 'shared')[torch.randint(0, 2, ()).item()] if count else 'fork'
        features, _ = condition(video, x, y, count, placement)
        return torch.from_numpy(video[None].astype(np.float32) / 127.5 - 1), torch.from_numpy(features)


def block(inputs, outputs, dilation=1):
    return nn.Sequential(nn.Conv3d(inputs, outputs, 3, padding=dilation, dilation=dilation), nn.GroupNorm(4, outputs), nn.SiLU())


class VideoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = block(5, 12)
        self.down = nn.Sequential(nn.Conv3d(12, 24, 4, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU())
        self.middle = nn.Sequential(block(24, 24, dilation=2), block(24, 24, dilation=3))
        self.up = nn.ConvTranspose3d(24, 12, 4, stride=2, padding=1)
        self.output = nn.Sequential(block(24, 12), nn.Conv3d(12, 1, 3, padding=1))

    def forward(self, clip, features, t):
        # Broadcast a scalar diffusion timestep. The regression path uses zero.
        time_channel = t.reshape(-1, 1, 1, 1, 1).expand_as(clip)
        first = self.input(torch.cat((clip, features, time_channel), dim=1))
        deep = self.middle(self.down(first))
        return self.output(torch.cat((first, self.up(deep)), dim=1))


def train(name, steps, args, alpha):
    torch.manual_seed(args.model_seed)
    model = VideoNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    data = DataLoader(Scenes(args.scenes, name != 'diffusion_unguided', occluded=name == 'regression_occluded'), batch_size=args.batch,
                      shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(22))
    stream = iter(data)
    diffusion = name.startswith('diffusion')
    balance_foreground = name == 'diffusion_balanced'
    print(f'{name} start: {steps} steps', flush=True)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (args.out / f'{name}-train.csv').open('w', newline='') as file:
        log = csv.writer(file)
        log.writerow(['step', 'loss', 'elapsed_s', 'peak_allocated_mib'])
        for step in range(1, steps + 1):
            try:
                video, features = next(stream)
            except StopIteration:
                stream = iter(data)
                video, features = next(stream)
            video, features = video.cuda(), features.cuda()
            optimizer.zero_grad(set_to_none=True)
            if diffusion:
                time_ids = torch.randint(0, len(alpha), (len(video),), device='cuda')
                noise = torch.randn_like(video)
                a = alpha[time_ids].view(-1, 1, 1, 1, 1)
                inputs, target, t = a.sqrt() * video + (1-a).sqrt() * noise, noise, time_ids / (len(alpha)-1)
            else:
                inputs, target, t = torch.zeros_like(video), video, torch.zeros(len(video), device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = model(inputs, features, t)
                if diffusion and not balance_foreground:
                    loss = nn.functional.mse_loss(prediction, target)
                else:
                    # Give object and background equal total weight so background cannot dominate the pilot.
                    squared = (prediction.float() - target.float()).square()
                    foreground = video > 0.4
                    loss = 0.5 * squared[foreground].mean() + 0.5 * squared[~foreground].mean()
            loss.backward()
            optimizer.step()
            if step == 1 or step % 25 == 0 or step == steps:
                record = [step, round(loss.item(), 6), round(time.perf_counter()-start, 3),
                          round(torch.cuda.max_memory_allocated() / 2**20, 1)]
                log.writerow(record)
                file.flush()
                if step == 1 or step % 100 == 0 or step == steps:
                    print(f'{name} step={step} loss={record[1]:.4f} elapsed={record[2]:.1f}s peak={record[3]}MiB', flush=True)
    torch.save(model.state_dict(), args.out / f'{name}.pt')
    return model.eval()


@torch.inference_mode()
def predict(model, name, features, noise, alpha, ddim_steps):
    device = features.device
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if name.startswith('regression'):
            return model(torch.zeros_like(noise), features, torch.zeros(len(noise), device=device)).float().clamp(-1, 1)
        state = noise
        schedule = np.linspace(len(alpha)-1, 0, ddim_steps).round().astype(int).tolist()
        for idx, step in enumerate(schedule):
            predicted_noise = model(state, features, torch.full((len(noise),), step/(len(alpha)-1), device=device)).float()
            image = ((state - (1-alpha[step]).sqrt() * predicted_noise) / alpha[step].sqrt()).clamp(-1, 1)
            if idx < len(schedule)-1:
                a_next = alpha[schedule[idx+1]]
                state = a_next.sqrt() * image + (1-a_next).sqrt() * predicted_noise
        return image


def export_predictions(model, name, args, alpha):
    labels, conditions, noise_seeds, targets = [], [], [], []
    for scene in range(args.test_start, args.test_start + args.test_scenes):
        for seed in range(args.test_seeds):
            for route in (-1, 1):
                target, x, y, cx, cy, half_height, radius = make_scene(scene, route)
                options = [(0, 'fork')] if name == 'diffusion_unguided' else [(0, 'fork')] + [(k, place) for k in (1, 2, 3) for place in ('fork', 'shared')]
                if args.key_conditions:
                    options = [option for option in options if option[0] in (0, 3)]
                occlusion = {}
                if args.experiment == 'occlusion':
                    target, hidden, first_clear = add_occluder(target, x, radius)
                    occlusion = {'fully_hidden_frames': hidden, 'first_clear_frame': first_clear}
                    options = [(3, 'fork')]
                for count, placement in options:
                    features, points = condition(target, x, y, count, placement)
                    conditions.append(features)
                    noise_seeds.append(scene * 100 + seed)
                    targets.append(target)
                    labels.append({'scene': scene, 'seed': seed, 'route': route, 'count': count, 'placement': placement,
                                   'cx': cx, 'cy': cy, 'half_height': half_height, 'radius': radius,
                                   'points': [[idx, int(x[idx]), int(y[idx])] for idx in points],
                                   'x': x.tolist(), 'y': y.tolist(), **occlusion})
    images = []
    for i in range(0, len(conditions), args.eval_batch):
        features = torch.from_numpy(np.stack(conditions[i:i+args.eval_batch])).cuda()
        noise = torch.stack([torch.randn((1, FRAMES, SIZE, SIZE), generator=torch.Generator().manual_seed(seed))
                             for seed in noise_seeds[i:i+args.eval_batch]]).cuda()
        pred = predict(model, name, features, noise, alpha, args.ddim_steps)
        images.append(((pred[:, 0].cpu().numpy() + 1) * 127.5).round().astype(np.uint8))
    np.savez_compressed(args.out / f'{name}-predictions.npz', predictions=np.concatenate(images), targets=np.stack(targets))
    (args.out / f'{name}-metadata.json').write_text(json.dumps(labels, separators=(',', ':')), encoding='utf-8')
    print(f'{name} exported {len(labels)} predictions', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scenes', type=int, default=192)
    parser.add_argument('--test-scenes', type=int, default=8)
    parser.add_argument('--test-seeds', type=int, default=2)
    parser.add_argument('--test-start', type=int, default=10000)
    parser.add_argument('--model-seed', type=int, default=67)
    parser.add_argument('--experiment', choices=('pilot', 'foreground', 'regression', 'occlusion'), default='pilot')
    parser.add_argument('--regression-steps', type=int, default=450)
    parser.add_argument('--diffusion-steps', type=int, default=750)
    parser.add_argument('--ddim-steps', type=int, default=16)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--eval-batch', type=int, default=8)
    parser.add_argument('--key-conditions', action='store_true', help='Evaluate zero points and the two three-point placements')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.allow_tf32 = True
    # Cosine-style alpha-bar schedule, clipped away from zero for finite predictions.
    alpha = torch.cos(torch.linspace(0.008, 0.999, 1000, device='cuda') * torch.pi / 2).square().clamp_min(1e-4)
    config = {key: value for key, value in vars(args).items() if key != 'out'}
    config.update({'pytorch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'frames': FRAMES, 'image_size': SIZE,
                   'regression_loss': 'equal-mass foreground/background MSE', 'shuffle_seed': 22,
                   'diffusion_balanced_loss': 'equal-mass foreground/background epsilon MSE'})
    (args.out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    jobs = {
        'pilot': [('regression', args.regression_steps), ('diffusion_unguided', args.diffusion_steps),
                  ('diffusion_guided', args.diffusion_steps)],
        'foreground': [('diffusion_guided', args.diffusion_steps), ('diffusion_balanced', args.diffusion_steps)],
        'regression': [('regression', args.regression_steps)],
        'occlusion': [('regression_clean', args.regression_steps), ('regression_occluded', args.regression_steps)],
    }
    for name, steps in jobs[args.experiment]:
        export_predictions(train(name, steps, args, alpha), name, args, alpha)


if __name__ == '__main__':
    main()
