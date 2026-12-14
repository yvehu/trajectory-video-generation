"""Bring the paper narrative and Figure 1 in line with the locked regression holdout."""
import argparse
import csv
from pathlib import Path


def figure(csv_path):
    with csv_path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    out = [r"\begin{figure}[t]", r"\centering", r"\setlength{\unitlength}{1pt}",
           r"\begin{picture}(226,116)", r"\put(35,25){\line(1,0){177}}",
           r"\put(35,25){\line(0,1){77}}"]
    for value, level in [(0, 25), (50, 62.5), (100, 100)]:
        out.append(fr"\put(31,{level}){{\makebox(0,0)[r]{{\scriptsize {value}\%}}}}")
        if value:
            out.append(fr"\put(35,{level}){{\color{{black!20}}\line(1,0){{177}}}}")
    xs = [47, 97, 147, 197]
    for x, index in zip(xs, range(4)):
        out.append(fr"\put({x},13){{\makebox(0,0){{\scriptsize {index}}}}}")
    out.append(r"\put(125,2){\makebox(0,0){\scriptsize Waypoint count}}")
    for group, color in [("shared", "orange!85!black"), ("fork", "blue!65!black")]:
        series = sorted((row for row in rows if row["placement"] == group), key=lambda row: int(row["waypoints"]))
        points = [(x, 25 + 75*float(r["mean"]), 75*float(r["seed_std"])) for x, r in zip(xs, series)]
        out.append(fr"{{\color{{{color}}}")
        for (x1, y1, _), (x2, y2, _) in zip(points, points[1:]):
            out.append(fr"\qbezier({x1},{y1:.2f})({(x1+x2)/2:.2f},{(y1+y2)/2:.2f})({x2},{y2:.2f})")
        for x, y, error in points:
            if error:
                out.append(fr"\put({x},{y-error:.2f}){{\line(0,1){{{2*error:.2f}}}}}")
                for cap in (y-error,y+error):
                    out.append(fr"\put({x-3},{cap:.2f}){{\line(1,0){{6}}}}")
            out.append(fr"\put({x-2},{y-2:.2f}){{\rule{{4pt}}{{4pt}}}}")
        out.append("}")
    out.extend([r"\put(110,57){\color{blue!65!black}\scriptsize Fork}",
                r"\put(156,37){\color{orange!85!black}\scriptsize Shared}",
                r"\put(39,111){\makebox(0,0)[l]{\scriptsize Requested-route accuracy}}",
                r"\end{picture}",
                r"\caption{Regression on the 150-scene holdout after 10,000 updates. Each seed predicts the same 300 route requests per point count and placement. Markers show the mean of three seeds and bars show one sample standard deviation across seeds. Both placements coincide at zero points.}",
                r"\label{fig:count}", r"\end{figure}"])
    return "\n".join(out)


def replace_between(src, marker1, marker2, replacement):
    start = src.index(marker1)
    return src[:start] + replacement + "\n\n" + src[src.index(marker2, start + len(marker1)):]


def revise(src, dose, secondary=False):
    abstract = r"""
\begin{abstract}
First and last frames can specify an object's endpoints while leaving its motion ambiguous. We benchmark this ambiguity using two routes with identical endpoints. On 150 held-out scenes, three fork waypoints gave the regressor 92.0\% route accuracy averaged over three seeds, versus 0\% for three points on the shared path (paired difference 92.0 percentage points, 95\% scene bootstrap interval 88.7--95.0). The original noise-prediction diffusion models failed the single-object generation check even on their training scenes. In a smaller matched study, occlusion training reduced false object visibility from 31/48 to 12/48 fully hidden frames.
"""
    src = replace_between(src, r"\begin{abstract}", r"\end{abstract}", abstract.strip())
    primary = r"""
\subsection{Waypoint placement controls the requested route}
Fork waypoints substantially increased route accuracy on the 150-scene holdout. Figure~\ref{fig:count} shows the mean across the three 10,000-update regression checkpoints. One fork point gave 78.8\% route accuracy, two gave 90.8\%, and three gave 92.0\%. The zero-point condition and all shared-point conditions gave 0\%. At three points, the fork-minus-shared gap was 92.0 percentage points (95\% interval 88.7--95.0). The paired bootstrap resamples scenes while retaining both route requests and all three checkpoints together. The figure instead shows variation across training seeds.
"""
    src = replace_between(src, r"\subsection{Placement and count change pilot control}",
                          "The scorer also shows", primary.strip() + "\n\n" + figure(dose))
    src = src.replace("The scorer also shows how local guidance and global routing can diverge.",
                      "The earlier 12-scene pilot shows how local guidance and global routing can diverge.", 1)
    src = src.replace(
        r"Regression seeds & 480 & 1,000 & 13400--13423\\",
        r"Short regression & 480 & 1,000 & 13400--13423\\" + "\n" +
        r"Long regression & 480 & 10,000 & 13400--13423\\" + "\n" +
        r"Regression holdout & -- & -- & 17500--17649\\",
        1,
    )
    src = src.replace("Two route-distinguishing points already worked on most pilot requests, but the repeat studies below do not establish a stable minimum across trainings.",
                      "In the larger holdout, the gain from adding a second fork point was larger than the gain from adding a third.", 1)
    src = src.replace(
        "This quantifies why a small global noise-prediction loss can coexist with poor sampled clips.",
        "This exposes a mechanism by which low noise-prediction loss can coexist with poor sampled clips. "
        "A change of prediction target is needed to test its contribution to the failure.",
        1,
    )
    combined = r"""
\subsection{Longer training reduced the observed seed spread}
On the same 48 development requests, the spread across seeds contracted from 45 correct requests at 1,000 updates to four at 10,000. The 10,000-update recipe used 500 steps of warmup and cosine decay, so duration and schedule changed together (Table~\ref{tab:seeds}). Validation-loss medians changed by $-4.1\%$, $+1.4\%$, and $+1.3\%$ between the final two 1,000-update windows. This supports reporting a more consistent recipe, with two of three runs meeting the two-percent flatness check.

\begin{table}[t]
\caption{Three fork waypoints. The 1,000-update runs use the short training budget. The 10,000-update runs also change the learning-rate schedule. Holdout columns evaluate the frozen 10,000-update checkpoints.}
\label{tab:seeds}
\centering\small
\begin{tabular}{@{}rrrrr@{}}
\toprule
Seed & 1k dev. & 10k dev. & Gate & Strict\\
\midrule
17 & 29/48 & 48/48 & 300/300 & 191/300\\
67 & 45/48 & 45/48 & 266/300 & 216/300\\
1071 & 0/48 & 44/48 & 262/300 & 211/300\\
\bottomrule
\end{tabular}
\end{table}

The gate score requires the detected disk to pass the obstacle on the requested side. Strict success additionally requires exactly one retained component in all 16 frames. For seed 17, 300 paths passed the gate and 191 passed the strict check. Across seeds, 210 of the 828 gate hits failed the strict check because at least one frame had a missing or duplicate detection. This separates a correct route from a clip that consistently renders one object.
"""
    src = replace_between(src, r"\subsection{Regression varies across training seeds}",
                          r"\subsection{Cold diffusion fails the route criterion}", combined.strip())
    src = replace_between(src, r"\subsection{Longer regression training}", r"\begin{table}[t]",
                          "")
    src = src.replace("The pilot test includes twelve scenes. The follow-ups use 24 test scenes per comparison with correlated requests within each scene. The three regression seeds are evidence of instability rather than an estimate of the complete seed distribution. Only one compact diffusion architecture, one run per loss in the controlled follow-up, and one cold sampling schedule were studied. No claim about diffusion at scale follows from the zero counts.",
                      "The pilot includes 12 scenes and the regression holdout includes 150. The loss ablation, warm-start holdout, and occlusion comparison each use 24 scenes, with two correlated route requests per scene. Three trained regression checkpoints support the placement comparison under this recipe. Generalization across training seeds remains less precisely estimated than the paired scene effect. The compact diffusion diagnostics cover training-scene and held-out comparisons with several sampler settings. Their scope is the tested models and budgets.")
    if secondary:
        src = src.replace(
            "In a smaller matched study, occlusion training reduced false object visibility from 31/48 to 12/48 fully hidden frames.",
            "On the same 150-scene holdout, occlusion training reduced false visibility from 215/300 to 91/300 fully hidden frames.",
            1,
        )
        src = src.replace(
            r"\subsection{Occlusion training reduces false visibility}",
            r"""On the 150-scene holdout, the same frozen pilot models and fixed step 300 gave 264/300 hits for direct regression and 295/300 for warm DDIM. The paired gain was 10.3 percentage points (95\% scene bootstrap interval 6.0--15.0). Foreground MAE rose from 14.80 to 33.86, a paired increase of 19.06 (95\% interval 18.69--19.42). The larger set resolves the direction of the route effect in this benchmark while preserving the foreground-fidelity cost.

\subsection{Occlusion training reduces false visibility}""",
            1,
        )
        src = src.replace(
            r"\section{Discussion}",
            r"""On the same 150 underlying holdout scenes, the two frozen occlusion checkpoints recovered 300/300 objects on the first fully visible frame. False visibility fell from 215/300 to 91/300 fully hidden frames, a paired decrease of 41.3 percentage points (95\% scene bootstrap interval 33.7--49.3). The larger test retains the static occlusion geometry and the ceiling in first-clear recovery.

\section{Discussion}""",
            1,
        )
        src = src.replace(
            "The loss ablation, warm-start holdout, and occlusion comparison each use 24 scenes, with two correlated route requests per scene.",
            "The earlier loss ablation, warm-start evaluation, and occlusion comparison used 24 scenes each. The frozen warm-start and occlusion comparisons were repeated on the 150-scene holdout. Each scene contributes two correlated route requests.",
            1,
        )
    conclusion = r"""
\section{Conclusion}
When endpoint pairs leave motion ambiguous, where a waypoint is placed matters. Three fork points gave 92.0\% route accuracy averaged over three regression seeds on 150 held-out scenes, while three shared-path points gave 0\%. The longer regression training recipe reduced the seed spread seen at 1,000 updates. About one quarter of gate hits still failed the strict all-frame single-object criterion. The original diffusion models showed denoising sensitivity to the correct instructions, but their cold samples failed the strict training-scene check. Occlusion training reduced false visibility in the smaller matched evaluation. Route compliance, object validity, and visibility capture distinct outcomes in this benchmark.
"""
    return replace_between(src, r"\section{Conclusion}", r"\section*{Contributions and Provenance}", conclusion.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("dose", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--secondary", action="store_true")
    args = parser.parse_args()
    args.output.write_text(revise(args.previous.read_text(encoding="utf-8"), args.dose, args.secondary), encoding="utf-8")

