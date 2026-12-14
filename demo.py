"""Generate a clip from a held-out endpoint pair using the frozen EMA weights."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from followup.train_followup import DEFAULT, construct, draw, hardware, sample_data, schedule, score_batch, tensor_batch
from train_reference import FRAMES, SIZE


ROOT = Path(__file__).resolve().parent


def save_gif(clip, path):
    frames = [Image.fromarray(frame).resize((256, 256), Image.Resampling.NEAREST) for frame in clip]
    path.parent.mkdir(parents=True, exist_ok=True)
    # GIF durations use centiseconds. Alternate 120/130 ms for exactly 8 fps on average.
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=[120, 130] * (len(frames) // 2), optimize=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=int, default=17510, choices=range(17500, 17650), metavar='17500–17649')
    parser.add_argument('--waypoints', choices=('zero', 'shared3', 'fork3'), default='fork3')
    parser.add_argument('--route', choices=('above', 'below'), default='above')
    parser.add_argument('--draw', type=int, choices=(0, 1), default=0)
    parser.add_argument('--device', choices=('auto', 'cuda', 'mps', 'cpu'), default='auto')
    parser.add_argument('--out', type=Path, default=Path('demo.gif'))
    args = parser.parse_args()
    device = hardware(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if device.type == 'cuda':
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = ROOT / 'followup/results/p1-clean-ema/checkpoint-050000.pt'
    model = construct('original').to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['ema'])
    route = -1 if args.route == 'above' else 1
    sample = sample_data(args.scene, route, 0 if args.waypoints == 'zero' else 3,
                         'shared' if args.waypoints == 'shared3' else 'fork')
    _, features = tensor_batch([sample], device)
    generator = torch.Generator().manual_seed(args.scene * 100 + args.draw)
    noise = torch.randn((1, 1, FRAMES, SIZE, SIZE), generator=generator).to(device)
    cfg = DEFAULT | {'target': 'clean', 'precision': 'fp32'}
    prediction = draw(model, features, noise, cfg, schedule(device), device, 50, 1)
    clip = ((prediction[0, 0].cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
    save_gif(clip, args.out)
    scores = score_batch(clip, sample[2])
    print(f'{args.out} ({device}) · gate={scores["success"]}, strict={scores["strict_success"]}')


if __name__ == '__main__':
    main()
