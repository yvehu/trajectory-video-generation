from pathlib import Path
import argparse
import subprocess
import sys


def execute(root, name, config=None, checkpoint=None):
    out = root / name
    if (out / "eval-vs-step.csv").exists() or (out / "summary.csv").exists():
        raise RuntimeError(f"Run already exists: {out}")
    cmd = [sys.executable, "-u", "-m", "followup.train_followup", "--config",
           str(Path("followup/configs") / ((config or name) + ".json")), "--out", str(out)]
    if checkpoint:
        cmd.extend(("--checkpoint", str(checkpoint)))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("overfit-eight", "samplers", "film", "regression"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    if args.phase == "overfit-eight":
        execute(root, "p0-diffusion-8")
    elif args.phase == "samplers":
        ckpt = root / "p0-diffusion-1/checkpoint-005000.pt"
        for experiment in ("diagnostic-original-ddim-50", "diagnostic-original-ddim-100",
                           "diagnostic-original-clip-adjust"):
            execute(root, experiment, checkpoint=ckpt)
    elif args.phase == "film":
        execute(root, "diagnostic-film-1")
    else:
        for seed in (17, 67, 1071):
            execute(root, f"p0-regression-{seed}")
        for seed in (17, 67, 1071):
            execute(root, f"holdout-regression-{seed}", config="p2-holdout-regression",
                    checkpoint=root / f"p0-regression-{seed}/checkpoint-010000.pt")


if __name__ == "__main__":
    main()

