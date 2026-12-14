"""Aggregate saved scores and plot per-seed convergence without loading models."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write(path, rows):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, rng, n=10000):
    resampled = rng.choice(values, size=(n, len(values)), replace=True).mean(1)
    return np.quantile(resampled, [.025, .975])


def newest(path):
    predictions = sorted(path.glob("predictions-*.csv"))
    return predictions[-1] if predictions else None


def plot_examples(root, dst):
    candidates = [
        ("p0-diffusion-1", "Original / 20 steps"),
        ("diagnostic-original-ddim-100", "Original / 100 steps"),
        ("diagnostic-film-1", "FiLM / 20 steps"),
    ]
    clips = []
    for run, label in candidates:
        final = root / run / "examples-005000.npz"
        if final.exists():
            with np.load(final) as arrays:
                clips.append((label, arrays["pairs"][0].copy()))
    if not clips:
        return
    rows = [("Target / above", clips[0][1][1])]
    rows.extend((label, pair[0]) for label, pair in clips)
    times = (0, 4, 7, 11, 15)
    fig, axes = plt.subplots(len(rows), len(times), figsize=(8, 1.3*len(rows)), layout="constrained")
    for index, (label, clip) in enumerate(rows):
        for col, frame in enumerate(times):
            ax = axes[index, col]
            ax.imshow(clip[frame], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if index == 0:
                ax.set_title(f"Frame {frame}", fontsize=10)
            if col == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
                ax.yaxis.set_label_coords(-.08, .5)
    fig.savefig(dst / "one-scene-diffusion-grid.png", dpi=180)
    plt.close(fig)


def assemble(root, dst):
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(54381)
    strict_rng = np.random.default_rng(54382)
    grouped = defaultdict(list)
    summaries = []
    convergence = []
    compute = []
    regression_curves = []
    diffusion_curves = []
    for folder in sorted(root.iterdir()):
        predictions = newest(folder)
        if not predictions:
            continue
        config = json.loads((folder / "config.json").read_text())
        loss = read(folder / "loss.csv") if (folder / "loss.csv").exists() else []
        if loss:
            last = loss[-1]
            compute.append(dict(run=folder.name, gpu=config["hardware"], batch=config["batch"],
                                parameters=config["parameters"], logged_updates=last["step"],
                                elapsed_at_final_logged_update=last["seconds"], peak_allocated_mib=last["peak_mib"]))
        if config["kind"] == "regression" and loss:
            regression_curves.append((folder.name, loss))
            final_step = int(loss[-1]["step"])
            if final_step == config["updates"]:
                window = max(250, final_step // 10)
                previous = [float(row["validation_loss"]) for row in loss
                            if row["validation_loss"] and final_step - 2*window < int(row["step"]) <= final_step-window]
                latest = [float(row["validation_loss"]) for row in loss
                          if row["validation_loss"] and final_step - window < int(row["step"])]
                if previous and latest:
                    baseline = float(np.median(previous))
                    end = float(np.median(latest))
                    convergence.append(dict(run=folder.name, window_updates=window, prior_median=baseline,
                                            final_median=end, relative_change=(end-baseline)/baseline,
                                            within_two_percent=abs(end-baseline) <= .02*baseline))
        if config["kind"] == "diffusion" and (folder / "eval-vs-step.csv").exists():
            diffusion_curves.append((folder.name, read(folder / "eval-vs-step.csv")))
        for row in read(predictions):
            grouped[folder.name, int(row["count"]), row["placement"]].append(row)
    for (run, count, placement), rows in sorted(grouped.items()):
        by_scene = defaultdict(list)
        strict_by_scene = defaultdict(list)
        for row in rows:
            by_scene[int(row["scene"])].append(int(row["success"]))
            strict_by_scene[int(row["scene"])].append(int(row["strict_success"]))
        means = np.asarray([np.mean(xs) for _, xs in sorted(by_scene.items())])
        lo, hi = bootstrap(means, rng)
        strict_means = np.asarray([np.mean(xs) for _, xs in sorted(strict_by_scene.items())])
        st_lo, st_hi = bootstrap(strict_means, strict_rng)
        summaries.append(dict(run=run, waypoints=count, placement=placement, scenes=len(means), draws=len(rows),
                              hits=sum(int(r["success"]) for r in rows), strict=sum(int(r["strict_success"]) for r in rows),
                              upper=sum(int(r["predicted_route"]) == -1 for r in rows),
                              lower=sum(int(r["predicted_route"]) == 1 for r in rows),
                              invalid=sum(int(r["predicted_route"]) == 0 for r in rows),
                              scene_boot_lo=round(lo, 6) if len(means) > 1 else "", 
                              scene_boot_hi=round(hi, 6) if len(means) > 1 else "",
                              strict_scene_boot_lo=round(st_lo, 6) if len(means) > 1 else "",
                              strict_scene_boot_hi=round(st_hi, 6) if len(means) > 1 else ""))
    if summaries:
        write(dst / "per-run.csv", summaries)
    diffusion_holdout = [row for row in summaries if row["run"].startswith("p2-") and row["run"].endswith("-holdout")]
    if diffusion_holdout:
        write(dst / "diffusion-holdout.csv", diffusion_holdout)
        fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.2), layout="constrained", sharey=True)
        for ax, (key, title) in zip(axes, (("hits", "Route gate"), ("strict", "Strict single object"))):
            for placement, color in (("fork", "#236879"), ("shared", "#af5d38")):
                data = sorted((row for row in diffusion_holdout if row["placement"] == placement or row["waypoints"] == 0),
                              key=lambda row: row["waypoints"])
                accuracy = np.asarray([row[key] / row["draws"] for row in data])
                prefix = "scene_boot" if key == "hits" else "strict_scene_boot"
                bounds = np.array([[row[f"{prefix}_lo"] for row in data], [row[f"{prefix}_hi"] for row in data]])
                errors = np.maximum(0., np.stack((accuracy - bounds[0], bounds[1] - accuracy)))
                ax.errorbar([row["waypoints"] for row in data], accuracy, errors,
                            color=color, marker="o", capsize=3, label=placement)
            ax.set(title=title, xlabel="Waypoint count", ylabel="Success rate", xticks=range(4), ylim=(-.03, 1.02))
        axes[0].legend(frameon=False)
        fig.savefig(dst / "diffusion-holdout-dose.png", dpi=180)
        plt.close(fig)
    plot_examples(root, dst)
    if convergence:
        write(dst / "regression-convergence.csv", convergence)
    if compute:
        write(dst / "compute.csv", compute)
    if regression_curves:
        fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
        for label, rows in regression_curves:
            selected = [r for r in rows if r["validation_loss"]]
            ax.plot([int(r["step"]) for r in selected], [float(r["validation_loss"]) for r in selected],
                    marker=".", label=label.rsplit("-", 1)[-1])
        ax.set(xlabel="Optimizer update", ylabel="Validation loss", yscale="log")
        ax.legend(title="Training seed", frameon=False)
        fig.savefig(dst / "regression-convergence.png", dpi=200)
        plt.close(fig)
    if diffusion_curves:
        fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
        for idx, (label, rows) in enumerate(diffusion_curves):
            selected = [r for r in rows if r["count"] == "3" and r["placement"] == "fork"]
            positions = np.asarray([int(r["step"]) for r in selected]) + 45 * idx
            line, = ax.plot(positions, [float(r["success"]) for r in selected],
                            marker="o", label=label, alpha=.85)
            ax.plot(positions, [float(r["strict"]) for r in selected],
                    marker="x", linestyle="--", color=line.get_color(), alpha=.85)
        ax.axhline(.9, color=".5", linestyle=":", label="90% sanity gate")
        if max(int(row["step"]) for _, rows in diffusion_curves for row in rows) <= 5000:
            ax.set_xticks([2500, 5000])
        ax.set(xlabel="Optimizer update (markers offset for visibility)", ylabel="Requested route rate", ylim=(-.02, 1.02))
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(dst / "diffusion-route-vs-step.png", dpi=200)
        plt.close(fig)
    regression = [r for r in summaries if r["run"].startswith("holdout-regression")]
    if not regression:
        regression = [r for r in summaries if r["run"].startswith("p0-regression")]
    if regression:
        fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
        dose = []
        scene_rates = {}
        for place, color in (("fork", "#246c79"), ("shared", "#ad5738")):
            rates = [np.asarray([r["hits"]/r["draws"] for r in regression
                                 if r["waypoints"] == k and (k == 0 or r["placement"] == place)]) for k in range(4)]
            errors = [np.std(a, ddof=1) if len(a)>1 else 0. for a in rates]
            for count, (observed, std) in enumerate(zip(rates, errors)):
                run_stats = [r for r in regression
                             if r["waypoints"] == count and (count == 0 or r["placement"] == place)]
                by_scene = defaultdict(list)
                for run in run_stats:
                    source = newest(root / run["run"])
                    for row in read(source):
                        if int(row["count"]) == count and (count == 0 or row["placement"] == place):
                            by_scene[int(row["scene"])].append(int(row["success"]))
                scene_rates[place, count] = {scene: np.mean(scores) for scene, scores in by_scene.items()}
                lo, hi = bootstrap(np.asarray(list(scene_rates[place, count].values())), rng)
                dose.append(dict(placement=place, waypoints=count, seeds=len(observed), mean=np.mean(observed),
                                 seed_std=std, scene_boot_lo=lo, scene_boot_hi=hi))
            ax.errorbar(range(4), [np.mean(a) for a in rates], yerr=errors, marker="o", label=place, color=color)
        ax.set(xlabel="Waypoint count", ylabel="Route accuracy", xticks=list(range(4)), ylim=(-.03, 1.05))
        ax.legend(title="Placement", frameon=False)
        fig.savefig(dst / "regression-dose-response.png", dpi=200)
        plt.close(fig)
        write(dst / "regression-dose-response.csv", dose)
        paired = []
        for count in range(1, 4):
            fork = scene_rates["fork", count]
            shared = scene_rates["shared", count]
            assert fork.keys() == shared.keys()
            gap = np.asarray([fork[scene] - shared[scene] for scene in sorted(fork)])
            lo, hi = bootstrap(gap, rng)
            paired.append(dict(waypoints=count, scenes=len(gap), difference=np.mean(gap), lower=lo, upper=hi))
        write(dst / "regression-placement-paired-ci.csv", paired)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assemble(args.runs, args.out)


if __name__ == "__main__":
    main()

