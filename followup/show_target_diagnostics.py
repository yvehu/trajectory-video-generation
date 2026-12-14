"""Plot one fixed above/below paired draw from each prediction target."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def grid(runs, output):
    rows = []
    for directory in runs:
        snapshots = sorted(directory.glob("examples-*.npz"))
        if not snapshots:
            continue
        with np.load(snapshots[-1]) as data:
            above, below = data["pairs"][:2]
        if not rows:
            rows.extend([("Target: above", above[1]), ("Target: below", below[1])])
        label = directory.name.replace("p0-", "").replace("-30k", "").replace("clean", "x0")
        step = int(snapshots[-1].stem.rsplit("-", 1)[-1])
        rows.extend([(f"{label} / {step:,}: above", above[0]), (f"{label} / {step:,}: below", below[0])])
    if not rows:
        raise SystemExit("Wait until at least one checkpoint has exported its sample array.")
    frames = [0, 3, 6, 9, 12, 15]
    fig, axes = plt.subplots(len(rows), len(frames), figsize=(9, len(rows)*1.2), layout="constrained")
    for i, (label, clip) in enumerate(rows):
        for j, frame in enumerate(frames):
            ax = axes[i,j]
            ax.imshow(clip[frame], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(f"Frame {frame}", fontsize=9)
            if j == 0:
                ax.set_ylabel(label, ha="right", va="center", rotation=0, fontsize=8)
    fig.savefig(output, dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    grid(args.runs, args.output)

