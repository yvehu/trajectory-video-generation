"""Compare frozen regression and diffusion on fresh validation scenes, entirely on CPU."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from score_reference import score
from audit_reference import audit_clip
from train_reference import VideoNet, condition, make_scene


def load(path):
    model = VideoNet().eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model


def refine(model, features, base, noise, alpha, start):
    noisy = noise if start == 999 else alpha[start].sqrt() * base + (1-alpha[start]).sqrt() * noise
    # Preserve the original sampler's roughly 53-timestep spacing, plus timestep zero.
    steps = list(range(start, 0, -53)) + [0]
    for position, step in enumerate(steps):
        t = torch.full((len(noisy),), step/999)
        eps = model(noisy, features, t)
        estimated = ((noisy - (1-alpha[step]).sqrt() * eps) / alpha[step].sqrt()).clamp(-1, 1)
        if position + 1 < len(steps):
            a = alpha[steps[position+1]]
            noisy = a.sqrt() * estimated + (1-a).sqrt() * eps
    return estimated


@torch.inference_mode()
def run_probe(run, output, first_scene, scene_count, starts):
    torch.set_num_threads(4)
    regression = load(run / 'regression.pt')
    guided = load(run / 'diffusion_guided.pt')
    alpha = torch.cos(torch.linspace(0.008, 0.999, 1000) * torch.pi / 2).square().clamp_min(1e-4)
    with output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['scene', 'route', 'method', 'success', 'predicted_route',
                                                 'missing_frame_fraction', 'duplicate_frame_fraction',
                                                 'waypoint_observed', 'waypoint_requested', 'waypoint_error_px', 'foreground_mae', 'strict_success'])
        writer.writeheader()
        for scene in range(first_scene, first_scene + scene_count):
            features, targets, metadata = [], [], []
            for route in (-1, 1):
                target, x, y, cx, cy, height, _ = make_scene(scene, route)
                features_row, steps = condition(target, x, y, 3, 'fork')
                features.append(features_row)
                targets.append(target)
                metadata.append(dict(route=route, cx=cx, cy=cy, half_height=height, x=x, y=y,
                                     points=[[step, x[step], y[step]] for step in steps]))
            guides = torch.from_numpy(np.stack(features))
            noise = torch.randn((1, 1, *targets[0].shape), generator=torch.Generator().manual_seed(scene)).expand(2, -1, -1, -1, -1)
            base = regression(torch.zeros_like(noise), guides, torch.zeros(2)).clamp(-1, 1)
            for start in starts:
                pred = base if start == 0 else refine(guided, guides, base, noise, alpha, start)
                clips = ((pred[:, 0].numpy() + 1) * 127.5).round().astype(np.uint8)
                method = 'regression' if start == 0 else 'diffusion_cold' if start == 999 else f'warm_{start}'
                for clip, target, label in zip(clips, targets, metadata):
                    fg = target >= 155
                    fg_mae = np.abs(clip.astype(float) - target)[fg].mean()
                    route_score = score(clip, label)
                    assert audit_clip(clip, label, 155)[0] == route_score['predicted_route']
                    strict = audit_clip(clip, label, 155)[2]
                    writer.writerow(dict(scene=scene, route=label['route'], method=method, foreground_mae=fg_mae,
                                         strict_success=strict, **route_score))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--first-scene', type=int, default=11000)
    parser.add_argument('--scene-count', type=int, default=8)
    parser.add_argument('--starts', type=int, nargs='+', choices=(0, 100, 300, 600, 999), default=[0, 100, 300, 600, 999])
    args = parser.parse_args()
    run_probe(args.run, args.output, args.first_scene, args.scene_count, args.starts)
