"""Create the paper revision from completed diagnostic runs."""
import argparse
import csv
from pathlib import Path


def read(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def manuscript(previous, results, output):
    old = previous.read_text(encoding="utf-8")
    old = old.replace(
        r"\icmltitle{Sparse Trajectory Control in Endpoint-Conditioned Video\\ A Paired Synthetic Benchmark}",
        r"\icmltitle{Where Should Sparse Waypoints Go?\\ A Paired Benchmark for Endpoint-Conditioned Video}",
        1,
    )
    abstract = (
        "First and last frames can specify an object's endpoints while leaving its motion ambiguous. "
        "This benchmark gives a synthetic disk two routes around an obstacle with identical endpoint images. "
        "In the pilot, points on the diverging segment improved regression route accuracy with increasing count, "
        "whereas the same number of points on a shared segment never resolved the route. "
        "The original diffusion model failed a single-scene generation sanity check. Increasing DDIM steps recovered "
        "some gate-level routes, with no clip satisfying the full-clip single-object criterion in that sampler comparison. "
        "In a matched occlusion study, training with occluded clips reduced false disk detections during full occlusion."
    )
    a = old.index(r"\begin{abstract}") + len(r"\begin{abstract}")
    b = old.index(r"\end{abstract}", a)
    old = old[:a] + "\n" + abstract + "\n" + old[b:]
    recipe = [
        ("p0-diffusion-1", "Original, one scene", 20, "eval-vs-step.csv"),
        ("p0-diffusion-8", "Original, eight scenes", 20, "eval-vs-step.csv"),
        ("diagnostic-original-ddim-50", "One scene, same weights", 50, "summary.csv"),
        ("diagnostic-original-ddim-100", "One scene, same weights", 100, "summary.csv"),
        ("diagnostic-original-clip-adjust", "One scene, adjusted clip", 20, "summary.csv"),
        ("diagnostic-film-1", "FiLM, one scene", 20, "eval-vs-step.csv"),
        ("diagnostic-film-8", "FiLM, eight scenes", 20, "eval-vs-step.csv"),
    ]
    lines = []
    completed = {}
    for name, description, ddim, filename in recipe:
        path = results / name / filename
        if not path.exists():
            continue
        row = read(path)[-1]
        if row["step"] != "5000":
            continue
        n = int(row["draws"])
        loose = round(float(row["success"]) * n)
        strict = round(float(row["strict"]) * n)
        completed[name] = loose, strict, n
        lines.append(f"{description} & {ddim} & {loose}/{n} & {strict}/{n}\\\\")
    updated = r"""
\subsection{Repeated diffusion sanity checks}
\label{sec:diffusion-sanity}
Cold-start failure persists on the original architecture's training scenes, ruling out the held-out parameter shift as its sole explanation. We trained with three fork points and both routes per scene, using independent initial-noise draws and 5,000 updates per run. The stricter sanity criterion requires the route test and exactly one detected component on every frame. We pre-specified a 90\% pass threshold for this criterion. Checkpoint-level loss and sampling scores are recorded separately.

The cumulative noise schedule is monotone, from 0.999842 to 0.0001. When supplied with the true epsilon, inversion reconstructed the clean clip within \(2.0\times10^{-5}\) in maximum absolute normalized pixel error. The analytical one-step DDIM transition matched the directly constructed noisy state within \(6.0\times10^{-6}\). This checks the scheduler and update algebra on known inputs. It does not imply that a fitted denoiser produces a useful estimate near the Gaussian start.

\begin{table}[t]
\caption{Diffusion sanity-check results on the training scenes at 5,000 updates. Strict success additionally requires exactly one object each frame. The sampler-only rows share the original one-scene checkpoint and noise draws.}
\label{tab:overfit}
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
Setup & Steps & Gate hit & Strict hit\\
\midrule
RESULTS_TABLE
\bottomrule
\end{tabular}
\end{table}

The original one-scene checkpoint with 20 DDIM steps gave no valid route in 64 draws. At 100 steps, 20/64 passed the gate test, but none passed the all-frame criterion (Table~\ref{tab:overfit}). An alternative DDIM update recomputed epsilon from the clipped clean prediction before taking the transition. At the same checkpoint and 20 steps it did not recover any routes. In a frozen oracle-state probe at step 999, the input supplied with correct waypoints had about 90\% of raw clean estimates outside \([-1,1]\) before clipping. The conversion from epsilon error to clean-estimate error multiplies by \(\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}\), approximately 100 at this timestep. This quantifies why a small global noise-prediction loss can coexist with poor sampled clips.
""".replace("RESULTS_TABLE", "\n".join(lines))
    if "p0-diffusion-8" in completed:
        loose, strict, draws = completed["p0-diffusion-8"]
        updated += f"\nOn eight training scenes the original model gave {loose}/{draws} gate hits and {strict}/{draws} strict hits. "
    if "diagnostic-film-1" in completed:
        loose, strict, draws = completed["diagnostic-film-1"]
        updated += f"The compact residual backbone with sinusoidal FiLM time conditioning gave {loose}/{draws} gate hits and {strict}/{draws} strict hits on one scene. Its block structure changed along with the time encoding, so the result tests the combined design. "
    if completed and not any(strict / draws >= .9 for _, strict, draws in completed.values()):
        updated += "These runs did not pass the sanity gate for starting the proposed wider, long-training diffusion experiments.\n"
    compare = []
    for seed in (17, 67, 1071):
        path = results / f"p0-regression-{seed}" / "eval-vs-step.csv"
        if not path.exists():
            continue
        found = [row for row in read(path) if row["step"] == "10000" and row["count"] == "3" and row["placement"] == "fork"]
        if found:
            row = found[-1]
            n = int(row["draws"])
            compare.append((seed, round(float(row["success"])*n), n))
    if len(compare) == 3:
        formatted = ", ".join(f"{hit}/{n} for seed {seed}" for seed, hit, n in compare)
        updated += (
            "\n\\subsection{Longer regression training}\n"
            "We tracked validation loss with fixed validation examples while increasing the training budget to 10,000 updates "
            "and using 500 updates of learning-rate warmup followed by cosine decay. The three-point fork "
            f"route scores on the original 48 development requests were {formatted}. "
            "Because training duration and learning-rate schedule changed together, this comparison treats them as a combined recipe. "
            "The same scene and route requests appear in the earlier 1,000-update result. A larger disjoint holdout is evaluated separately.\n"
        )
        held_out = []
        strict_holdout = []
        for seed in (17, 67, 1071):
            path = results / f"holdout-regression-{seed}" / "summary.csv"
            if path.exists():
                q = next(r for r in read(path) if r["count"] == "3" and r["placement"] == "fork")
                n = int(q["draws"])
                held_out.append(f"{round(float(q['success'])*n)}/{n}")
                strict_holdout.append(f"{round(float(q['strict'])*n)}/{n}")
        if len(held_out) == 3:
            updated += (
                "On a separate holdout of 150 scenes and 300 route requests per fitted model, the scores in the "
                f"same seed order were {', '.join(held_out)}. The holdout retains the original shifts in obstacle "
                "position and disk intensity and uses new scene identifiers.\n"
            )
            updated += (
                f"The corresponding strict rates were {', '.join(strict_holdout)}. "
                "The detector found more usable routes than full clips with a single component in every frame.\n"
            )
            intervals = results.parent / "tables/regression-placement-paired-ci.csv"
            if intervals.exists():
                gap = next(row for row in read(intervals) if row["waypoints"] == "3")
                if gap["scenes"] == "150":
                    estimate, low, high = (100 * float(gap[key]) for key in ("difference", "lower", "upper"))
                    updated += (
                        f"At three points, the seed-averaged fork-minus-shared gap was {estimate:.1f} percentage "
                        f"points (scene bootstrap 95\\% interval {low:.1f} to {high:.1f}). "
                        "The resampling unit is the scene, with both routes and all fitted seeds retained together.\n"
                    )
        convergence = results.parent / "tables/regression-convergence.csv"
        if convergence.exists():
            checks = read(convergence)
            if len(checks) == 3:
                changes = ", ".join(f"{100 * float(row['relative_change']):+.1f}\\%" for row in
                                    sorted(checks, key=lambda row: int(row["run"].rsplit("-", 1)[-1])))
                updated += (
                    "The median validation losses in the last two 1,000-update windows changed by "
                    f"{changes} in seed order. This check treats an absolute change of at most two percent "
                    "as evidence that loss is approximately flat across those windows.\n"
                )
    measured = []
    for name, label in (("p0-diffusion-1", "Diffusion / 1 scene"), ("p0-diffusion-8", "Diffusion / 8 scenes"),
                        ("diagnostic-film-1", "FiLM / 1 scene"), ("p0-regression-17", "Regression / seed 17"),
                        ("p0-regression-67", "Regression / seed 67"), ("p0-regression-1071", "Regression / seed 1071")):
        path = results / name / "loss.csv"
        if not path.exists():
            continue
        last = read(path)[-1]
        expected_steps = 10_000 if "Regression" in label else 5_000
        if int(last["step"]) != expected_steps:
            continue
        measured.append(f"{label} & {int(last['step']):,} & {float(last['seconds']):.0f} & {float(last['peak_mib']):.0f}\\\\")
    if measured:
        compute = r"""
\begin{table}[t]
\caption{Follow-up compute on one RTX 4090, batch eight. Wall time is recorded at the final update and includes earlier checkpoint evaluations. Memory is peak PyTorch allocation.}
\label{tab:followup-compute}
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
Run & Updates & Wall (s) & MiB\\
\midrule
COMPUTE_ROWS
\bottomrule
\end{tabular}
\end{table}
"""
        updated += compute.replace("COMPUTE_ROWS", "\n".join(measured))
    old = old.replace(
        "Five follow-up score summaries were reproduced on CPU from saved predictions.",
        "Five earlier score summaries were reproduced on CPU from saved predictions. The additional sanity checks "
        "and longer regression runs use a checkpointed runner with recorded configurations and route scores for every seed. "
        "Device selection supports CUDA, MPS, and CPU. The training and scoring path was also smoke-tested on CPU.",
        1,
    )
    old = old.replace(r"\subsection{Warm-start sampling trades fidelity for route hits}", updated + "\n" +
                      r"\subsection{Warm-start sampling trades fidelity for route hits}", 1)
    if "p0-diffusion-1" not in completed or "diagnostic-original-ddim-100" not in completed:
        raise SystemExit("Run the one-scene and DDIM diagnostic before creating the paper revision.")
    output.write_text(old, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manuscript(args.previous, args.results, args.output)


if __name__ == "__main__":
    main()

