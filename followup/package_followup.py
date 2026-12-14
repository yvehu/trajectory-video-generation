"""Package verified completed runs, configs, code and reproducibility records."""
import argparse
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    followup = project / "followup"
    scripts = (sorted(followup.glob("*.py")) + sorted(followup.glob("*.ps1"))
               + sorted((followup / "configs").glob("*.json")))
    core = [project / file for file in ("train_reference.py", "score_reference.py", "score_occlusion.py")]
    core.append(project / "probe_warm_start.py")
    core.append(project / "audit_reference.py")
    records = [followup / "README.md", followup / "one-scene-noise-bands.csv",
               followup / "results/target-gates.json"]
    deliverable_folders = [followup / "tables", followup / "secondary-150", followup / "clean-5000-cpu-verified"]
    for folder in sorted((followup / "results").iterdir()):
        if (folder / "eval-vs-step.csv").exists() or (folder / "summary.csv").exists():
            deliverable_folders.append(folder)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in core + scripts + records:
            if path.is_file():
                archive.write(path, path.relative_to(project))
        for folder in deliverable_folders:
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix in {".csv", ".json", ".png", ".npz", ".pt"}:
                    archive.write(path, path.relative_to(project))
        source = project / "icml-final/icml2027"
        for name in ("full_manuscript.tex", "followup_manuscript.tex", "holdout_manuscript.tex", "target_manuscript.tex", "icml2027.sty"):
            if (source / name).exists():
                archive.write(source / name, name)
        for checkpoint in ("reference-validated/regression.pt", "reference-validated/diffusion_guided.pt",
                           "occlusion-followup/regression_clean.pt", "occlusion-followup/regression_occluded.pt"):
            file = project / checkpoint
            if file.exists():
                archive.write(file, checkpoint)
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
        print(f"Verified {len(archive.namelist())} files in {args.output.name}")


if __name__ == "__main__":
    main()

