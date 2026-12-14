"""Run diffusion experiments in order, with explicit strict-score gates."""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


def snapshot(run, step):
    path = run / "eval-vs-step.csv"
    if not path.exists():
        return None
    with path.open(newline="") as file:
        try:
            rows = list(csv.DictReader(file))
            return next((row for row in rows if
                         int(row["step"]) == step and row["count"] == "3" and row["placement"] == "fork"
                         and row.get("invalid") is not None), None)
        except (KeyError, TypeError, ValueError):
            return None


def wait_for(run, step, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        row = snapshot(run, step)
        if row is not None:
            return row
        time.sleep(20)
    raise TimeoutError(f"{run.name} did not record step {step} before the wait deadline.")


def execute(config, run, checkpoint=None):
    argv = [sys.executable, "-u", "-m", "followup.train_followup", "--config", str(config), "--out", str(run)]
    if checkpoint is not None:
        argv.extend(["--checkpoint", str(checkpoint)])
    subprocess.run(argv, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--configs", type=Path, default=Path("followup/configs"))
    args = parser.parse_args()
    root, configs = args.results, args.configs
    path = root / "target-gates.json"
    report = {}

    def status(phase, result):
        report[phase] = result
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(path)
        print(f"{phase}: {result}", flush=True)

    target = "clean"
    clean = root / "p0-clean-30k"
    status("clean", "waiting for the ongoing 30,000-update run")
    check = wait_for(clean, 30000, timeout_seconds=3*3600)
    status("clean", check)
    if float(check["strict"]) < .9:
        target = "velocity"
        run = root / "p0-velocity-30k"
        status(target, "running")
        execute(configs / "p0-velocity-30k.json", run)
        check = snapshot(run, 30000)
        status(target, check)
        if float(check["strict"]) < .9:
            status("decision", "Both one-scene targets missed 90% strict. No wider run started.")
            return

    eight = root / f"p0-{target}-8"
    status("eight_scenes", "running")
    execute(configs / f"p0-{target}-8.json", eight)
    check = snapshot(eight, 10000)
    status("eight_scenes", check)
    if float(check["strict"]) < .9:
        status("decision", "Eight-scene run missed 90% strict. No full-set run started.")
        return

    full_run = root / f"p1-{target}-ema"
    full_config = json.loads((configs / "p1-clean-ema.json").read_text(encoding="utf-8"))
    full_config["target"] = target
    resolved = root / "resolved-full-target.json"
    resolved.write_text(json.dumps(full_config, indent=2), encoding="utf-8")
    status("full_set", "running")
    execute(resolved, full_run)
    status("full_set", snapshot(full_run, 50000))

    holdout_config = json.loads((configs / "p2-clean-holdout.json").read_text(encoding="utf-8"))
    holdout_config["target"] = target
    holdout_resolved = root / "resolved-holdout-target.json"
    holdout_resolved.write_text(json.dumps(holdout_config, indent=2), encoding="utf-8")
    holdout = root / f"p2-{target}-holdout"
    execute(holdout_resolved, holdout, full_run / "checkpoint-050000.pt")
    status("holdout", "finished")


if __name__ == "__main__":
    main()

