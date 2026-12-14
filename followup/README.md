# Paired waypoint benchmark follow-up

Run from the bundle root. Install Python, torch, numpy, pillow, and matplotlib.
Select a PyTorch build with CUDA for the 4090 lab PC. The training script
selects CUDA, MPS, or CPU in that order and uses bfloat16 autocast only on CUDA.
Use `--device cpu` to force a CPU run when a local MPS build lacks an operator.
PyTorch also offers the optional
[`PYTORCH_ENABLE_MPS_FALLBACK=1` environment variable](https://docs.pytorch.org/docs/stable/mps_environment_variables.html).

```text
python -m followup.train_followup --check
python -m followup.train_followup --config followup/configs/p0-diffusion-1.json --out fresh/diffusion-1
python -m followup.train_followup --config followup/configs/p0-diffusion-8.json --out fresh/diffusion-8
python -m followup.train_followup --config followup/configs/p0-regression-17.json --out fresh/regression-17
python -m followup.train_followup --config followup/configs/p0-regression-67.json --out fresh/regression-67
python -m followup.train_followup --config followup/configs/p0-regression-1071.json --out fresh/regression-1071
python -m followup.train_followup --config followup/configs/diagnostic-original-ddim-50.json --checkpoint fresh/diffusion-1/checkpoint-005000.pt --out fresh/ddim-50
python -m followup.train_followup --config followup/configs/diagnostic-original-ddim-100.json --checkpoint fresh/diffusion-1/checkpoint-005000.pt --out fresh/ddim-100
python -m followup.train_followup --config followup/configs/diagnostic-original-clip-adjust.json --checkpoint fresh/diffusion-1/checkpoint-005000.pt --out fresh/clip-adjust
python -m followup.train_followup --config followup/configs/diagnostic-film-1.json --out fresh/film-1
python -m followup.probe_noise_bands fresh/diffusion-1/checkpoint-005000.pt fresh/noise-bands.csv
python -m followup.train_followup --config followup/configs/p2-holdout-regression.json --checkpoint fresh/regression-17/checkpoint-010000.pt --out fresh/holdout-regression-17
python -m followup.train_followup --config followup/configs/p2-holdout-regression.json --checkpoint fresh/regression-67/checkpoint-010000.pt --out fresh/holdout-regression-67
python -m followup.train_followup --config followup/configs/p2-holdout-regression.json --checkpoint fresh/regression-1071/checkpoint-010000.pt --out fresh/holdout-regression-1071
python -m followup.aggregate_followup fresh tables
```

The output directory for each run must be fresh. It contains resolved settings and
parameter count, CSV training and validation curves, PNG loss curves, checkpoints,
and route scores by scene and draw at each evaluated checkpoint. The one- and
eight-scene runs intentionally evaluate their training scenes with fresh draws.
The regression development set uses the previous follow-up scene IDs. A separate
150-scene holdout starts at ID 17500 and is used only with final frozen checkpoints.

The route score preserves the previous paper's gate definition. The strict score
additionally requires exactly one detected component in every frame. The two
conditions for each scene share initial noise for each sampling draw. The 90%
P0 criterion uses strict success. Diffusion loss is epsilon MSE by default. The
sampler diagnostics change one setting per run and load the same checkpoint.

The aggregate script uses scene-level bootstrap intervals. A one-scene overfit
run receives no across-scene confidence interval. Where a curve aggregates
multiple training seeds, its bars display sample standard deviation across those
seeds. These are distinct sources of uncertainty.

To regenerate the diagnostics section of the paper, place the previous
`full_manuscript.tex` next to the follow-up directory and run:

```text
python -m followup.build_revision full_manuscript.tex followup/results followup_manuscript.tex
```

The revision builder reads completed score CSVs only and writes a separate TeX
file. The figures assembled by `aggregate_followup` accompany the score tables.

When both overfit studies pass the sanity gate, run
`python -m followup.benchmark_followup tables/gpu-benchmark.csv` on the 4090
to measure batch feasibility for the wider architecture. Template configs
record planned long-run settings and are not completed experiments.

The FP32 prediction-target continuation uses:

```text
python -m followup.train_followup --config followup/configs/p0-clean-30k.json --out followup/results/p0-clean-30k
python -m followup.show_target_diagnostics x0-samples.png followup/results/p0-clean-30k
python -m followup.gate_target_runs followup/results
```

The gate runner uses the final 30,000-update clean-target score, tests
velocity only if that score falls short of 90% strict, and requires 90% strict
on eight training scenes before launching the 480-scene EMA run. An eight-scene
clean-target run can be started after an earlier one-scene pass using the same
`p0-clean-8.json` config and `followup/results/p0-clean-8` destination. The gate
runner then joins that exact run when it reaches the eight-scene stage.

The fixed 150-scene secondary evaluation reuses the two original pilot weights
and the two frozen occlusion weights. With those checkpoints, run:

```text
python -m followup.secondary_holdout --old-pilot reference-validated --old-occlusion occlusion-followup --out followup/secondary-150
```
