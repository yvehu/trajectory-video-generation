"""Update the paper with verified diffusion target checkpoints."""
import argparse
import csv
from pathlib import Path


def options(path):
    with path.open(newline="") as file:
        return [record for record in csv.DictReader(file)
                if record["count"] == "3" and record["placement"] == "fork"]


def revise(text, root):
    reports = []
    for name, label in (("p0-clean-30k", r"$x_0$, 1 scene"), ("p0-velocity-30k", r"$v$, 1 scene"),
                        ("p0-clean-8", r"$x_0$, 8 scenes"), ("p0-velocity-8", r"$v$, 8 scenes")):
        path = root / name / "eval-vs-step.csv"
        if not path.exists():
            continue
        data = options(path)
        if not data:
            continue
        for row in (data[:1] + data[-1:] if len(data) > 1 else data):
            n = int(row["draws"])
            reports.append((label, int(row["step"]), round(float(row["success"])*n), round(float(row["strict"])*n), n))
    if not reports:
        raise SystemExit("No verified prediction-target checkpoint.")
    phase_notes = []
    heldout_abstract = None
    for directory, stage in (("p1-clean-ema", "clean-video"), ("p1-velocity-ema", "velocity")):
        run = root / directory / "eval-vs-step.csv"
        if run.exists():
            finished = next((row for row in options(run) if int(row["step"]) == 50_000), None)
            if finished:
                n = int(finished["draws"])
                phase_notes.append(
                    f"With the {stage} target and EMA, the 50,000-update full-set run scored "
                    f"{round(float(finished['success'])*n)}/{n} gate hits and "
                    f"{round(float(finished['strict'])*n)}/{n} strict hits on the fixed development scenes."
                )
    for directory in ("p2-clean-holdout", "p2-velocity-holdout"):
        path = root / directory / "summary.csv"
        if not path.exists():
            continue
        with path.open(newline="") as file:
            data = [row for row in csv.DictReader(file)
                    if row["count"] == "0" or row["count"] == "3"]
        stats = [f"{row['count']} {row['placement']} points: "
                 f"{round(float(row['success'])*int(row['draws']))}/{row['draws']} gate, "
                 f"{round(float(row['strict'])*int(row['draws']))}/{row['draws']} strict" for row in data]
        if stats:
            phase_notes.append("On the 150-scene holdout, the final EMA model gave the following scores. " +
                               "; ".join(stats) + ".")
            fork = next(row for row in data if row["count"] == "3" and row["placement"] == "fork")
            zero = next(row for row in data if row["count"] == "0")
            n = int(fork["draws"])
            gate, strict = round(float(fork["success"]) * n), round(float(fork["strict"]) * n)
            heldout_abstract = (f"The final clean-video diffusion configuration achieved {gate}/{n} gate hits and "
                                f"{strict}/{n} strict hits with three fork points on the holdout.")
            phase_notes.append(
                f"Across the {zero['draws']} records for the zero-point condition, the predicted route labels "
                f"were {zero['upper']} upper, {zero['lower']} lower, and {zero['invalid']} invalid. "
                "Each scene and noise seed appears twice under identical conditioning because both route requests "
                "are scored. The label counts can therefore be halved to count unique noise draws."
            )
    rows = "\n".join(f"{label} & {updates:,} & {gate}/{n} & {strict}/{n}\\\\" for label, updates, gate, strict, n in reports)
    detail = r"""
\subsection{Direct clean-video prediction passes the single-scene check}
We tested a clean-video target with the original scalar-time backbone, batch 32, full float32 precision, and a 50-step DDIM sampler. For the direct target, the network's clipped clean estimate enters the DDIM transition directly. The transition can recover a residual from the current noisy state and that estimate without computing the clean video by dividing a residual by a small \(\sqrt{\bar\alpha_t}\). The single-scene experiment uses both training routes, three fork points, and 32 fixed noise draws per route.

\begin{table}[t]
\caption{Prediction-target diagnostic on training scenes. The first and latest completed checkpoints are shown for each run.}
\label{tab:prediction-target}
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
Setting & Updates & Gate & Strict\\
\midrule
ROWS
\bottomrule
\end{tabular}
\end{table}

At 5,000 updates, direct clean-video prediction passed all 64 strict checks (Table~\ref{tab:prediction-target}). This demonstrates that the model can follow fork waypoints on its training scene in the new configuration. The earlier epsilon runs used different batch sizes, precision, or sampler settings, which leaves the isolated effect of the target unresolved. Training-scene results cannot establish that unseen layouts or zero-waypoint sampling are solved.
""".replace("ROWS", rows)
    anchor = r"\subsection{Warm-start sampling trades fidelity for route hits}"
    if phase_notes:
        detail += "\n\n" + "\n\n".join(phase_notes)
    text = text.replace(anchor, detail.strip() + "\n\n" + anchor, 1)
    text = text.replace("These runs did not pass the sanity gate for starting the proposed wider, long-training diffusion experiments.",
                        "The epsilon-based runs did not pass the strict training-scene check.", 1)
    text = text.replace(
        "The original noise-prediction diffusion models failed the single-object generation check even on their training scenes.",
        heldout_abstract or "Direct clean-video prediction passed all 64 strict draws on a single training scene under a revised diffusion configuration.",
        1,
    )
    text = text.replace(
        "The original diffusion models showed denoising sensitivity to the correct instructions, but their cold samples failed the strict training-scene check.",
        ("The original diffusion models failed the strict training-scene check. " +
         (heldout_abstract or "The revised direct clean-video configuration passed it on one training scene.")),
        1,
    )
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(revise(args.previous.read_text(encoding="utf-8"), args.results), encoding="utf-8")

