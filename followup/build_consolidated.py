"""Consolidate the manuscript around frozen holdout scores and saved example clips."""
from pathlib import Path
import csv
import numpy as np
from followup.revise_holdout_paper import figure, replace_between

PAPER = Path("icml-final/icml2027")
EVIDENCE = Path("followup/consolidated")
TABLES = Path("followup/tables")

def dose_diff():
    with (TABLES / "diffusion-holdout.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    out = [r"\begin{figure}[t]",r"\centering",r"\setlength{\unitlength}{1pt}",
           r"\begin{picture}(226,116)",r"\put(35,25){\line(1,0){177}}",r"\put(35,25){\line(0,1){76}}"]
    for value, level in ((0,25),(50,62.5),(100,100)):
        out.append(fr"\put(31,{level}){{\makebox(0,0)[r]{{\scriptsize {value}\%}}}}")
        if value:
            out.append(fr"\put(35,{level}){{\color{{black!20}}\line(1,0){{177}}}}")
    xs = (47,97,147,197)
    for x, i in zip(xs, range(4)):
        out.append(fr"\put({x},13){{\makebox(0,0){{\scriptsize {i}}}}}")
    for place, color in (("shared","orange!85!black"),("fork","blue!65!black")):
        series = [r for r in rows if r["placement"] == place or r["waypoints"] == "0"]
        for metric in ("hits","strict"):
            prefix = "scene_boot" if metric == "hits" else "strict_scene_boot"
            pts = [(x,25+75*int(r[metric])/int(r["draws"]),25+75*float(r[prefix+"_lo"]),25+75*float(r[prefix+"_hi"]))
                   for x,r in zip(xs,series)]
            out.append(fr"{{\color{{{color}}}")
            for (x,y,_,_),(x1,y1,_,_) in zip(pts,pts[1:]):
                if metric == "hits":
                    out.append(fr"\qbezier({x},{y:.2f})({(x+x1)/2:.2f},{(y+y1)/2:.2f})({x1},{y1:.2f})")
                else:
                    for f in (.10,.28,.46,.64,.82):
                        out.append(fr"\put({x+(x1-x)*f:.2f},{y+(y1-y)*f:.2f}){{\rule{{2pt}}{{0.6pt}}}}")
            for x,y,lo,hi in pts:
                out.append(fr"\put({x},{lo:.2f}){{\line(0,1){{{hi-lo:.2f}}}}}")
                for cap in (lo,hi):
                    out.append(fr"\put({x-2},{cap:.2f}){{\line(1,0){{4}}}}")
                out.append(fr"\put({x-2},{y-1:.2f}){{\rule{{4pt}}{{{2 if metric=='hits' else 0.7}pt}}}}")
            out.append("}")
    out.extend([r"\put(125,2){\makebox(0,0){\scriptsize Waypoint count}}",
                r"\put(39,111){\makebox(0,0)[l]{\scriptsize Diffusion success rate}}",
                r"\put(134,52){\color{blue!65!black}\scriptsize Fork}",r"\put(155,31){\color{orange!85!black}\scriptsize Shared}",
                r"\end{picture}",
                r"\caption{Frozen diffusion on the 150-scene holdout. Solid curves show gate accuracy and dotted curves show strict accuracy. Bars show 95\% scene bootstrap intervals. Zero points are a shared reference for both placements.}",
                r"\label{fig:diff-dose}",r"\end{figure}"])
    return "\n".join(out)

def thumbnail(frame):
    # Group adjacent pixels of the same grayscale level into horizontal runs.
    values = np.digitize(frame.reshape(32,2,32,2).mean((1,3)), [45,103,155,210])
    items = []
    for y,row in enumerate(values):
        start = 0
        while start < len(row):
            end = start+1
            while end < len(row) and row[end] == row[start]:
                end += 1
            if row[start]:
                items.append(fr"\pix{{{start}}}{{{31-y}}}{{{end-start}}}{{{row[start]}}}")
            start = end
    return "\\thumb{%\n" + "%\n".join("".join(items[i:i+6]) for i in range(0,len(items),6)) + "}\n"

def qualitative():
    with np.load(EVIDENCE/"paired_example.npz") as data:
        clips, scene, draws = data["clips"], int(data["scene"]), data["noise_ids"]
    lines = [r"\begin{figure*}[t]", r"\centering", r"\begingroup",r"\setlength{\unitlength}{.85pt}",
             r"\newcommand{\pix}[4]{\put(#1,#2){\color{level#4}\rule{#3\unitlength}{1.04\unitlength}}}",
             r"\newcommand{\thumb}[1]{\begin{picture}(32,32)\put(0,0){\color{level0}\rule{32\unitlength}{32\unitlength}}#1\end{picture}}",
             r"\definecolor{level0}{gray}{0.06}\definecolor{level1}{gray}{0.30}\definecolor{level2}{gray}{0.51}",
             r"\definecolor{level3}{gray}{0.72}\definecolor{level4}{gray}{0.94}",r"\small",
             r"\begin{tabular}{@{}lccccc@{}}",r"\toprule",r" & Frame 0 & Frame 6 & Frame 8 & Frame 10 & Frame 15\\",r"\midrule"]
    names = ["Target above","Target below","Regression, zero","Diffusion, zero / above","Diffusion, zero / below",
             "Diffusion, fork above","Diffusion, fork below"]
    for name, clip in zip(names, clips):
        lines.append(name+" & "+" & ".join(thumbnail(clip[t]) for t in (0,6,8,10,15))+r"\\[1pt]")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\endgroup",
                  fr"\caption{{Paired held-out scene {scene}. With identical endpoints and no waypoints, diffusion draw {draws[0]} went above and draw {draws[1]} went below. The zero-point regressor supplies the same prediction for both route requests and shows two disk responses around the fork. Both three-point fork requests are also shown. This is an illustrative selected pair. Thumbnails use binned intensities for legibility; scores use the original resolution.}}",
                  r"\label{fig:paired-holdout}",r"\end{figure*}"])
    return "\n".join(lines)

def build():
    text = (PAPER/"validated_manuscript.tex").read_text(encoding="utf-8")
    text = replace_between(text,r"\begin{abstract}",r"\end{abstract}",r"""
\begin{abstract}
The first and last frames of a video can leave object motion ambiguous. We test two routes around an obstacle with identical endpoints. On 150 held-out scenes, three fork points yielded 92.0\% gate accuracy for regression and 99.7\% for diffusion, compared with 0\% and 23.5\% for three shared-path points. Of 300 zero-point diffusion draws, 64 routed above, 73 below, and 163 were invalid. With three fork points, strict diffusion success rose from 11.8\% to 76.2\%. In the occlusion variant, training on occluded clips reduced false visibility from 215/300 to 91/300 fully hidden frames.""".strip())
    text = replace_between(text,r"\subsection{Diffusion and warm-start diagnostics}",r"\subsection{Scoring and controls}",r"""
\subsection{Diffusion prediction and sampling}
The forward process samples from a 1,000-step cosine-style schedule and constructs
\begin{equation}
 V_t = \sqrt{\bar\alpha_t}V_0+\sqrt{1-\bar\alpha_t}\epsilon,
 \qquad \epsilon\sim\mathcal{N}(0,I).
\end{equation}
The final model predicts the clean clip \(V_0\) using pixelwise squared error. Starting with Gaussian noise, it uses 50 deterministic DDIM steps and the exponential moving average (EMA) of its weights. At each step the network's clipped estimate \(\widehat V_0\) enters the transition directly. The sampler obtains the residual
\(\widehat\epsilon=(V_t-\sqrt{\bar\alpha_t}\widehat V_0)/\sqrt{1-\bar\alpha_t}\)
for the DDIM step, and returns the clean prediction at the last step. Endpoints and waypoints remain clean condition channels. The recorded output includes the generated first and last frames without replacing them with the supplied inputs.

The initial experiments predicted \(\epsilon\) and normally sampled with 20 DDIM steps. A separate warm-start experiment takes a noisy output from the pilot regressor and denoises it using the frozen initial guided diffusion model. It uses only predicted intermediate frames during inference. The diagnostic from corrupted ground truth measures response to a waypoint at a known state rather than success of sampling from noise.""".strip())
    text = replace_between(text,r"\section{Experiments}",r"\section{Results}",r"""
\section{Experiments}
The final diffusion model was trained from scratch on 480 scenes for 50,000 updates using the original 77,989-parameter backbone and training seed 67. Training used FP32 with TF32 disabled, batch size 32, AdamW with peak learning rate \(2\times10^{-4}\), a 1,000-update warmup, cosine decay, and EMA decay 0.999. Each batch samples scenes and routes with replacement, draws waypoint counts uniformly from zero to three, and chooses fork or shared placement with equal probability for nonzero counts. The final EMA checkpoint was fixed before the 150-scene evaluation. The earlier pilot and 10,000-update regression configurations used CUDA bfloat16 autocast and batch size eight. The regression results average weight initializations with seeds 17, 67, and 1071.

\begin{table}[t]
\caption{Training budgets and evaluation splits. Training scenes produce both route targets. Final holdout IDs are 17500--17649.}
\label{tab:protocol}
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
Training configuration & Scenes & Updates & Batch\\
\midrule
Pilot regression & 240 & 1,000 & 8\\
Initial diffusion pilot & 240 & 2,400 & 8\\
Initial loss ablation & 480 & 3,600 & 8\\
Short/long regression & 480 & 1k/10k & 8\\
Clean-target overfit & 1/8 & 30k/10k & 32\\
Final diffusion (EMA) & 480 & 50,000 & 32\\
Occlusion regression & 480 & 1,800 & 8\\
\bottomrule
\end{tabular}
\end{table}

The 150-scene evaluation has both routes per scene. Regression generates one deterministic clip per request per trained seed. Diffusion uses two draws per request, with each noise realization shared between routes and waypoint conditions. We report gate accuracy, strict accuracy (a gate hit and exactly one detected disk in all 16 frames), and invalid gate outputs. Wrong-route outputs are distinct from invalid outputs. Our paired bootstrap resamples whole scenes 10,000 times, keeping both requests and all draws or model seeds together. Intervals represent scene variation conditional on the checkpoints; regression figure bars instead summarize variation across the three trained seeds.

For the secondary comparisons, warm-start step 300 was selected on eight separate scenes using a fixed validation grid, then evaluated with the frozen pilot models. Occlusion uses the two frozen regression checkpoints trained on clean or occluded clips. Both comparisons were repeated on the same 150 underlying holdout scenes.""".strip())
    regfig = figure(TABLES/"regression-dose-response.csv")
    results = r"""
\section{Results}
\subsection{Fork waypoints control routes in both model classes}
With three fork points, gate accuracy reached 92.0\% for regression and 99.7\% for diffusion. With three shared points it was 0\% and 23.5\%, respectively (Table~\ref{tab:main}). The fork-minus-shared gate gap was 92.0 percentage points for regression (95\% scene bootstrap interval 88.7--95.0) and 76.2 points for diffusion (73.2--79.2). A single fork point already gave 78.8\% gate accuracy for regression and 86.8\% for diffusion. Increasing the count had the largest effect when the points revealed the branch (Figures~\ref{fig:count} and \ref{fig:diff-dose}).

\begin{table*}[t]
\caption{Main results on 150 held-out scenes. Each cell lists gate hits / strict hits / invalid gate outputs, all counted over the row's denominator. Regression pools three model seeds with 300 requests each. Diffusion uses one model seed and two noise draws per request.}
\label{tab:main}
\centering
\begin{tabular}{@{}lrrrr@{}}
\toprule
Model & Requests per condition & Zero points & Shared three & Fork three\\
\midrule
Regression & 900 & 0 / 0 / 900 & 0 / 0 / 900 & 828 / 618 / 72\\
Diffusion & 600 & 137 / 71 / 326 & 141 / 86 / 318 & 598 / 457 / 2\\
\bottomrule
\end{tabular}
\end{table*}

REGRESSION_FIGURE

DIFFUSION_FIGURE

Fork points also improved validity. Diffusion strict accuracy rose from 11.8\% without points to 76.2\% with three fork points. The valid-route fraction increased from 45.7\% to 99.7\%. Regression also showed a gap between route compliance and frame-level validity: 210 of 828 fork-three gate hits had at least one frame with a missing or duplicate detection. The metric pair captures both adhering to the requested route and producing a consistently visible disk.

\subsection{Longer regression training reduced the seed spread}
The three seeds scored 29/48, 45/48, and 0/48 on the development requests at 1,000 updates. At 10,000 updates with warmup and cosine decay, the same seeds scored 48/48, 45/48, and 44/48. Training duration and schedule changed together. Two seeds met the pre-specified two-percent check for a roughly flat validation loss across the last two windows. On the 150-scene holdout, gate hits with three fork points were 300, 266, and 262 out of 300; strict hits were 191, 216, and 211.

\subsection{From initial epsilon failures to clean-video diffusion}
The initial epsilon models often generated no valid route, including 0/256 gate and strict hits after 5,000 updates on eight training scenes. In a matched 480-scene pilot, foreground-balanced epsilon MSE reduced duplicate-frame rate from 79.3\% to 56.6\%, while gate hits remained 0/96 for both losses. With true noise, the DDIM transition matched the analytically constructed state with maximum absolute error below \(6\times10^{-6}\). With predicted noise at \(t=999\), converting to a clean video multiplies the error by approximately 100; about 90\% of raw clean estimates in a fixed noisy-state probe exceeded the allowed intensity range before clipping. This identifies a source of instability for the tested sampler. The older epsilon pilot and the revised training recipe also differ in batch size, precision and sampling budget.

Direct clean-video prediction gave 64/64 strict hits on one training scene after 30,000 updates and 256/256 on eight scenes after 10,000 updates. The full 480-scene model trained for 50,000 steps with EMA and reached 96/96 gate and 72/96 strict on 24 development scenes. Its frozen holdout results appear in Table~\ref{tab:main}. Table~\ref{tab:compute} gives the measured wall time and peak allocated memory.

\begin{table}[t]
\caption{Recorded wall time through the final optimizer update on one RTX 4090. Earlier checkpoint evaluations are included. Memory is peak PyTorch allocation.}
\label{tab:compute}
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
Run & Batch & Wall (min) & MiB\\
\midrule
Initial epsilon, 1 scene & 8 & 3.0 & 370\\
Regression, 10k (3 runs) & 8 & 4.7--4.8 & 368\\
Clean target, 1 scene & 32 & 50.7 & 1,189\\
Clean target, 8 scenes & 32 & 24.9 & 1,189\\
Final clean-target EMA & 32 & 64.3 & 1,189\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Without waypoints, valid diffusion samples use both routes}
Among 300 unique zero-point noise draws, 64 used the upper route, 73 the lower route, and 163 were invalid. Among the 137 valid draws, the split was 46.7\% upper and 53.3\% lower. For every valid draw, the same generated clip is scored once against each route request because the inputs are identical; exactly one request can match. The 137/600 gate score is consequently 50\% conditional on validity and 22.8\% over all scored requests. Without waypoints, all regression routes were invalid under the gate criterion. In the selected scene in Figure~\ref{fig:paired-holdout}, a zero-point regression clip exhibits two disk responses, while two noise draws from diffusion produce opposite valid routes. Across the full holdout, the two stored draws produced opposite valid routes in 16 of 150 scenes, so the observed split across valid draws does not imply balanced sampling in every scene.

QUALITATIVE

\subsection{Warm start trades fidelity for route hits}
The frozen pilot regressor and its DDIM warm start gave 264/300 and 295/300 gate hits on the 150-scene holdout. The scene-paired gain was 10.3 percentage points (95\% interval 6.0--15.0); foreground MAE rose from 14.80 to 33.86 (paired increase 19.06, interval 18.69--19.42). The warm start improves route hits for this configuration while making the object footprint less accurate.

\subsection{Occlusion training reduces false visibility}
Both frozen regressors recovered 300/300 objects on the first fully clear frame. Fully hidden frames with a detected disk decreased from 215/300 to 91/300 (Table~\ref{tab:occlusion}); the paired decrease was 41.3 percentage points (95\% interval 33.7--49.3). Recovery remained at ceiling in both conditions.

\begin{table}[t]
\caption{Frozen occlusion models on the 150-scene holdout. Each condition has 300 clips and 300 fully hidden frames.}
\label{tab:occlusion}
\centering\small
\begin{tabular}{@{}lrr@{}}
\toprule
Training & First-clear hits & False visibility\\
\midrule
Clean clips & 300/300 & 215/300\\
Occluded clips & 300/300 & 91/300\\
\bottomrule
\end{tabular}
\end{table}
""".replace("REGRESSION_FIGURE",regfig).replace("DIFFUSION_FIGURE",dose_diff()).replace("QUALITATIVE",qualitative())
    text = replace_between(text,r"\section{Results}",r"\section{Discussion}",results.strip())
    text = replace_between(text,r"\section{Discussion}",r"\section*{Contributions and Provenance}",r"""
\section{Discussion}
A timed point that separates the two routes provides information absent from the endpoint pair. On the shared portion, equally numerous points carry the same values for both requests. Fork points also reduce invalid outputs, especially for diffusion. Under zero conditioning, a valid diffusion sample commits to a route and can vary with the noise draw, while the deterministic predictor emits the same clip for both requests. Evaluating those properties separately prevents invalid generations from being mistaken for a preference for one side.

\section{Limitations}
The simulator uses one object type, a fixed camera, and a narrow geometry and appearance range. Fork markers are exact simulated coordinates and times. A gate hit does not guarantee collision-free motion throughout a clip, and thresholded components may miss distorted disks. The final diffusion model uses one training seed and two inference draws per scene. Its confidence intervals measure scene variation conditional on that one checkpoint; the regression comparison uses three training seeds. Zero-point sampling remains invalid in 54.3\% of unique draws. The occlusion test uses one static geometry, with saturated first-clear recovery. These results establish controlled synthetic behavior; generalization to natural videos would require independent tracking and appearance assessment.

\section{Conclusion}
On 150 held-out scenes, three fork waypoints strongly controlled routes for regression (92.0\% gate) and diffusion (99.7\% gate), compared with 0\% and 23.5\% for three shared points. With no waypoints, valid diffusion draws used both routes at nearly equal frequencies, with a substantial invalid fraction. Three fork points raised strict diffusion success to 76.2\%. In the fixed occlusion task, training with occluded clips reduced false visibility from 215/300 to 91/300 fully hidden frames.""".strip())
    (PAPER/"consolidated_manuscript.tex").write_text(text,encoding="utf-8")

if __name__ == "__main__":
    build()

