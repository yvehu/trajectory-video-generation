"""Trace foreground and background denoising error on fixed noisy training-scene states."""
import argparse
from pathlib import Path

import numpy as np
import torch

from followup.train_followup import construct, sample_data, schedule, tensor_batch, write_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = construct("original").eval()
    model.load_state_dict(ckpt["model"])
    alpha = schedule(torch.device("cpu"))
    rows = []
    rng = torch.Generator().manual_seed(112)
    with torch.inference_mode():
        clean, features = tensor_batch([sample_data(0, route, 3, "fork") for route in (-1, 1)], torch.device("cpu"))
        fg = clean > 0.4
        for t in (50, 300, 600, 900, 960, 990, 999):
            noise = torch.randn((4,) + tuple(clean.shape[1:]), generator=rng).repeat_interleave(2, dim=0)
            actual = clean.repeat(4, 1, 1, 1, 1)
            mask = fg.repeat(4, 1, 1, 1, 1)
            state = alpha[t].sqrt() * actual + (1 - alpha[t]).sqrt() * noise
            for name, endpoint_condition in (("matching", features), ("opposite", features.flip(0))):
                pred = model(state, endpoint_condition.repeat(4, 1, 1, 1, 1), torch.full((len(noise),), t/999))
                eps_sq = (pred - noise).square()
                estimate_raw = (state - (1-alpha[t]).sqrt() * pred) / alpha[t].sqrt()
                x0_sq = (estimate_raw.clamp(-1, 1) - actual).square()
                gain = np.sqrt((1-alpha[t].item()) / alpha[t].item())
                rows.append(dict(step=ckpt["step"], t=t, waypoint=name, x0_noise_error_gain=gain,
                                 foreground_epsilon_mse=float(eps_sq[mask].mean()),
                                 background_epsilon_mse=float(eps_sq[~mask].mean()),
                                 foreground_x0_mse=float(x0_sq[mask].mean()),
                                 background_x0_mse=float(x0_sq[~mask].mean()),
                                 clipped_voxel_fraction=float((estimate_raw.abs()>1).float().mean())))
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()

