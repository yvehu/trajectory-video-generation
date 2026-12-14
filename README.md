# Trajectory-Controlled Video Generation

DL4CV project on generating short clips from first and last frames and optional sparse waypoints. The main experiment holds the endpoint frames and sampling seed fixed while switching the requested route.

## Lab GPU session

1. Add the project implementation and record the runnable commands, environment, seeds and scene splits.
2. Run a small CUDA pilot. Check one training step, checkpoint reload, and export of a paired upper/lower sample. Record peak GPU memory and seconds per step before choosing the training budget.
3. Prioritize the deterministic regression baseline and matched pilots for the two diffusion conditions. Run the full matched comparison if GPU time permits.
4. Sample the held-out upper/lower routes on the GPU. Export generated and target frames as lossless PNGs, scene IDs, seeds, requested routes, waypoints and ground-truth visibility. Also export a few paired MP4 examples.
5. Push code, configuration, per-sample CSV and small demo clips. Store any large prediction bundles or checkpoints separately and record the download location and SHA-256 checksum. Clone only downloads committed files.

## Continue on a CPU-only computer

    git clone https://github.com/yvehu/trajectory-video-generation.git
    cd trajectory-video-generation

Use the GitHub account with access to this private repository. Pull later updates with git pull --ff-only. Download the prediction bundle separately if needed.

Use the saved lossless frames and metadata to rerun segmentation, connected components, route scoring and waypoint error on CPU. Use the CSV to regenerate tables and plots and the paired MP4s to edit the presentation. Training and sampling can stay on the lab machine.

## Files to have before leaving the lab

- Run configuration, split manifest and training log, with seeds and code revision.
- Per-sample CSV with model, scene ID, seed, requested route, predicted route, waypoint count, placement and validity.
- Lossless target and output frames, with scene and visibility metadata.
- Paired upper/lower demo clips, plus a link and checksum for any separate bundle.

Open one exported pair before leaving and check that both scenes and seeds match the CSV. Verify that the pushed revision and prediction bundle are available from a second signed-in session. The course submission requires a public repository link.
