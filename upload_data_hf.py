"""Upload the artefacts the dashboard needs to a public Hugging Face dataset.

The GitHub repository keeps the code small on purpose, so a hosted copy of the app
(Streamlit Community Cloud) downloads these files on its first run. See
``src/runtime_data.py`` for the client side.

Usage:
    .venv\\Scripts\\python.exe upload_data_hf.py --dry-run
    .venv\\Scripts\\python.exe upload_data_hf.py

Requires the same write token as the Space deploy:
    .venv\\Scripts\\hf.exe auth login
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGING = ROOT.parent / ".hf_dataset_staging"
DATASET_NAME = "landslide-susceptibility-data"

# Only generated data and results. Code and config stay in the GitHub repository;
# the dashboard only asks this dataset for files that are missing from its checkout.
ALLOW = [
    "data/processed/features_meta.json",
    "data/processed/training_set.csv",
    "data/processed/layers/*.npy",
    "data/raw/inventory.csv",
    "outputs/models/*.joblib",
    "outputs/susceptibility.npz",
    "outputs/overlay_rgba.png",
    "outputs/metrics.json",
    "outputs/ablation.json",
    "outputs/background_experiment.json",
    "outputs/susceptibility_summary.json",
    "outputs/feature_importance.csv",
    "outputs/figures/*.png",
]
IGNORE = ["outputs/figures/model_comparison.png"]

DATASET_README = """---
license: cc-by-4.0
pretty_name: Landslide susceptibility artefacts - Himachal Pradesh
tags:
  - landslide
  - geospatial
  - gis
  - susceptibility
  - himachal-pradesh
---

# Landslide susceptibility artefacts - Himachal Pradesh

Generated artefacts for the 65 m landslide susceptibility map of Himachal Pradesh
(India): 13 environmental covariate layers, four trained models, the probability
surface and map overlay, and the validation metrics and figures.

The code that produced them lives at
<https://github.com/kulwant-charan/landslide-susceptibility>. These files are kept
here rather than in git because they are generated and total about 1.35 GB.

The Streamlit dashboard downloads them at first run (it is told the dataset id by
the `data_repo` app secret). Paths inside this dataset mirror the repository, so a
download lands straight into `data/processed/layers/`, `outputs/models/` and so on.

## Contents

- `data/processed/layers/*.npy` - 13 covariate rasters on the 65 m grid (~25 M cells)
- `data/processed/features_meta.json`, `training_set.csv`
- `data/raw/inventory.csv` - cleaned GSI landslide inventory
- `outputs/models/*.joblib` - logistic regression, random forest, XGBoost, terrain-only
- `outputs/susceptibility.npz`, `overlay_rgba.png` - probability surface and map overlay
- `outputs/*.json`, `feature_importance.csv`, `figures/*.png` - validation results

## Sources and attribution

- Landslide inventory: Geological Survey of India, distributed by Chand et al.
  (Mendeley Data, `10.17632/mxpg845z62`, CC BY 4.0).
- Terrain: Copernicus DEM via the AWS Open Data programme.
- Rainfall: ERA5 reanalysis via the Open-Meteo archive API.
- Rivers, roads and the state boundary: OpenStreetMap contributors (ODbL).

The derived layers and model outputs are shared under CC BY 4.0. Respect the
upstream licences (notably ODbL for OpenStreetMap-derived road and river layers).
"""


def selected_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for pattern in ALLOW:
        for path in ROOT.glob(pattern):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel in seen or any(fnmatch(rel, ignore) for ignore in IGNORE):
                continue
            seen.add(rel)
            files.append((path, rel))
    return sorted(files, key=lambda item: item[1])


def stage(files: list[tuple[Path, str]]) -> None:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    for src, rel in files:
        dst = STAGING / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    (STAGING / "README.md").write_text(DATASET_README, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="list the files and total size without uploading")
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    args = parser.parse_args()

    files = selected_files()
    total = sum(path.stat().st_size for path, _ in files)
    print(f"{len(files)} files, {total / 1e6:.1f} MB")
    if args.dry_run:
        for _, rel in files:
            print("  " + rel)
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("huggingface_hub is not installed.", file=sys.stderr)
        return 1

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as exc:  # noqa: BLE001
        print(f"Not logged in to Hugging Face ({exc}).", file=sys.stderr)
        print(r"Run:  .venv\Scripts\hf.exe auth login", file=sys.stderr)
        return 1

    repo_id = f"{user}/{args.dataset_name}"
    print(f"Dataset: {repo_id} (public)")

    stage(files)
    print(f"staged {total / 1e6:.1f} MB in {STAGING}")

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False,
                    exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(STAGING),
        commit_message="Upload dashboard artefacts (layers, models, results)",
        ignore_patterns=[".git/**"],
    )

    print(f"\nUploaded: https://huggingface.co/datasets/{repo_id}")
    print("Use that id as the Streamlit secret:  data_repo = \"" + repo_id + "\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
