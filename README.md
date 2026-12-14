# Where Should Sparse Waypoints Go?

This DL4CV project generates a 16-frame clip from its endpoints and optional timed waypoints. Two routes around an obstacle share the same endpoint frames. A deterministic regressor and a clean-video diffusion model are evaluated on paired requests with the same scene and waypoint count. A point on the fork identifies the requested route, while a point on the shared path leaves both routes possible.

![Three fork points guide the final EMA model above the obstacle](diffusion-fork-above.gif)

[Report PDF](final_report_yh3848.pdf)

If browsing the GitHub web upload, download and extract [`trajectory-final-repository.zip`](trajectory-final-repository.zip). It contains the runnable tree and all paths listed below. The PDF in the extracted tree is `report/final_report_yh3848.pdf`.

## Main results on 150 held-out scenes

Cells show gate hits / strict hits / invalid gate outputs. Gate measures route agreement near the obstacle. Strict also requires exactly one detected object in every frame.

| Model | Requests per condition | Zero | Shared three | Fork three |
| --- | ---: | ---: | ---: | ---: |
| Regression, three training seeds | 900 | 0 / 0 / 900 | 0 / 0 / 900 | 828 / 618 / 72 |
| Diffusion, one training seed and two draws per request | 600 | 137 / 71 / 326 | 141 / 86 / 318 | 598 / 457 / 2 |

## Setup and demo

Create a Python 3.10.9 environment using your normal environment manager. Execute commands below at the repository root. CPU inference is available on Windows, macOS, and Linux. An RTX 4090 reproduction uses the [PyTorch 2.9.1 CUDA 12.8 build](https://pytorch.org/get-started/previous-versions/#v291). Device selection prefers CUDA, then MPS, then CPU. On an Apple Silicon Mac with an unsupported MPS operator, use `--device cpu`.

```sh
python -m pip install -r requirements.txt
python demo.py --scene 17510 --waypoints fork3 --route above --out demo.gif
```

Open `demo.gif` in a browser. The command generates the scene and waypoints, restores the EMA checkpoint, samples with 50-step DDIM, scores the result, and writes a 256×256 GIF. Use `--route below` with the same draw to change the waypoint route. With `--waypoints zero` use `--draw 0` and `--draw 1` to see two noise draws from the same endpoint pair.

## Files

| Path | Contents |
| --- | --- |
| `train_reference.py`, `score_reference.py`, `score_occlusion.py` | On-demand scene renderer, models, route and occlusion scoring |
| `followup/train_followup.py`, `followup/configs/` | Training, checkpoint-backed evaluation, and seeded experiment settings |
| `followup/results/` | Resolved configurations, training and development curves, frozen weights, and individual holdout scores |
| `followup/tables/`, `followup/consolidated/`, `followup/secondary-150/` | Aggregates, qualitative example, and secondary metrics |
| `reference-validated/`, `occlusion-followup/`, `foreground-loss-followup/` | Supplemental experiment manifests, metrics, and weights |
| `report/` | Report PDF, TeX, figure, and ICML style files |

## Reproduce

Scene IDs seed the renderer. Training and evaluation generate frames in memory, including both routes where applicable. No separate data download is needed. Start with `python -m followup.train_followup --check` to run the renderer and sampler checks. Each training/evaluation command needs a fresh output directory.

### Train the final models

```sh
python -m followup.train_followup --config followup/configs/p1-clean-ema.json --out fresh/diffusion
python -m followup.train_followup --config followup/configs/p0-regression-17.json --out fresh/regression-17
python -m followup.train_followup --config followup/configs/p0-regression-67.json --out fresh/regression-67
python -m followup.train_followup --config followup/configs/p0-regression-1071.json --out fresh/regression-1071
```

The recorded RTX 4090 run took about 64 minutes for the diffusion model and about 5 minutes per regression seed through the final optimizer update. CPU and MPS runtimes depend on hardware. Recorded settings use FP32 for the final diffusion model. The trainers report the device and settings to each run directory.

### Evaluate on the frozen 150-scene holdout

```sh
python -m followup.train_followup --config followup/configs/p2-clean-holdout.json --checkpoint fresh/diffusion/checkpoint-050000.pt --out fresh/holdout-diffusion
python -m followup.train_followup --config followup/configs/p2-holdout-regression.json --checkpoint fresh/regression-17/checkpoint-010000.pt --out fresh/holdout-regression-17
python -m followup.train_followup --config followup/configs/p2-holdout-regression.json --checkpoint fresh/regression-67/checkpoint-010000.pt --out fresh/holdout-regression-67
python -m followup.train_followup --config followup/configs/p2-holdout-regression.json --checkpoint fresh/regression-1071/checkpoint-010000.pt --out fresh/holdout-regression-1071
python -m followup.secondary_holdout --old-pilot reference-validated --old-occlusion occlusion-followup --out fresh/secondary-150
```

Use the corresponding checkpoint under `followup/results/` to evaluate the exact models in the report. See [followup/README.md](followup/README.md) for historical ablations. The archived per-example CSVs include the requested and predicted route for each draw.

### Rebuild tables and figures from recorded scores

```sh
python -m followup.aggregate_followup followup/results fresh/tables
python -m followup.consolidated_evidence
python report/plot_ema_development.py
```

The aggregate script reads frozen score records and builds the development and waypoint-count plots. The consolidated script computes the diffusion scene-bootstrap interval and regenerates the matched qualitative example from frozen weights. The report embeds its paired frames to keep the LaTeX project portable.

## Author contributions and AI use

Yve Hu proposed the project, designed the paired benchmark and its research questions, chose the experiments and evaluation criteria, and directed all revisions. OpenAI Codex was used as an AI coding and writing assistant. Under the author's direction, it implemented the code, ran the experiments, and drafted text. All reported numbers come from executed runs.
