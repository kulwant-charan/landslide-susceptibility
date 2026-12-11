"""Create or update the Hugging Face Space for the dashboard.

The Space is a separate git repository on huggingface.co. This script stages the
files the dashboard actually needs (code, models, covariates, map products), adds
the Space-specific README and requirements, then uploads everything in one commit.

Usage:
    .venv\\Scripts\\python.exe deploy_hf.py --dry-run
    .venv\\Scripts\\python.exe deploy_hf.py

Requires a Hugging Face account and a write token:
    .venv\\Scripts\\hf.exe auth login

The first upload moves about 1.35 GB (the 13-layer covariate stack and the trained
models); later uploads only send what changed.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGING = ROOT.parent / ".hf_space_staging"
SPACE_NAME = "landslide-susceptibility"

# Exactly what the Streamlit app reads at runtime. Everything else (DEM, tiles,
# OSM caches, boundary mask, GeoTIFF) is not needed on the Space.
ALLOW = [
    "app/*.py",
    "src/*.py",
    "config.yaml",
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

# A stale figure from an earlier build; not referenced by the dashboard.
IGNORE = ["outputs/figures/model_comparison.png"]

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}

SPACE_README = """---
title: Landslide susceptibility - Himachal Pradesh
emoji: \U0001F3D4\uFE0F
colorFrom: green
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: 65 m landslide susceptibility map and risk assessor
---

# Landslide susceptibility - Himachal Pradesh

Interactive dashboard for a 65 m machine-learning landslide susceptibility map of
Himachal Pradesh, India (25.3 million grid cells, 13 environmental covariates,
5,701 mapped landslide records from the Geological Survey of India).

**Tabs**

- **Susceptibility map** - statewide probability surface, quantile zones, town pins
  and the GSI inventory as an overlay.
- **Assess a location** - pick a town or type coordinates; the app samples the
  covariates and returns a probability and class for XGBoost, random forest or
  logistic regression, plus SHAP contributions and a terrain-only second opinion.
- **Validation** - spatial-block CV, leave-one-district-out and a 2023 unseen-year
  hindcast, the accessibility ablation and the model-disagreement analysis.
- **Data & caveats** - sources, licences and the limitations of a susceptibility map.

**Headline result.** XGBoost reaches spatial-block ROC-AUC 0.969 and 0.932 under
district holdout, but removing the road and river accessibility proxies drops it to
0.840. The GSI inventory follows road corridors, so part of the score measures where
surveyors mapped rather than physical stability; 0.84 is the number to quote as
physical skill.

Full source, methodology and rebuild instructions:
<https://github.com/kulwant-charan/landslide-susceptibility>

Data: GSI inventory via Chand et al. (Mendeley `10.17632/mxpg845z62`, CC BY 4.0);
terrain from AWS Open Data; rainfall from ERA5 via Open-Meteo; rivers, roads and
boundary from OpenStreetMap (ODbL).
"""

SPACE_REQUIREMENTS = """\
streamlit==1.68.0
streamlit-folium==0.28.1
folium==1.0.0
numpy==2.4.6
pandas==3.1.2
scipy==1.17.1
scikit-learn==1.9.1
xgboost==3.2.0
shap==0.51.0
numba==0.68.1
llvmlite==0.50.0
joblib==1.6.0
matplotlib==3.11.2
PyYAML==6.0.4
requests==2.34.2
"""

# Hugging Face no longer offers a native "streamlit" SDK, so the Space runs a
# plain Python container. Streamlit must listen on 7860, which the README
# declares as app_port.
SPACE_DOCKERFILE = """\
FROM python:3.11-slim

# xgboost links against the GNU OpenMP runtime, which slim does not ship.
RUN apt-get update \\
    && apt-get install -y --no-install-recommends libgomp1 \\
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    MPLBACKEND=Agg \\
    STREAMLIT_SERVER_PORT=7860 \\
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \\
    STREAMLIT_SERVER_HEADLESS=true \\
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# HF Spaces runs the container as uid 1000.
RUN useradd -m -u 1000 user

WORKDIR /app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

USER user

EXPOSE 7860
CMD ["streamlit", "run", "app/dashboard.py", \\
     "--server.port=7860", "--server.address=0.0.0.0", \\
     "--server.headless=true", "--browser.gatherUsageStats=false"]
"""


def selected_files() -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if SKIP_DIRS.intersection(rel.split("/")):
            continue
        if any(fnmatch(rel, pattern) for pattern in IGNORE):
            continue
        if any(fnmatch(rel, pattern) for pattern in ALLOW):
            files.append((path, rel))
    return sorted(files, key=lambda item: item[1])


def stage(files: list[tuple[Path, str]]) -> None:
    """Build a hard-linked staging tree so the 1.35 GB is not copied twice."""
    if STAGING.exists():
        shutil.rmtree(STAGING)
    for src, rel in files:
        dst = STAGING / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    (STAGING / "README.md").write_text(SPACE_README, encoding="utf-8")
    (STAGING / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")
    (STAGING / "Dockerfile").write_text(SPACE_DOCKERFILE, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="list the files and total size without uploading")
    parser.add_argument("--private", action="store_true",
                        help="create the Space as private instead of public")
    parser.add_argument("--space-name", default=SPACE_NAME)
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
        print("huggingface_hub is not installed: "
              r".venv\Scripts\python.exe -m pip install -U huggingface_hub",
              file=sys.stderr)
        return 1

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as exc:  # noqa: BLE001
        print(f"Not logged in to Hugging Face ({exc}).", file=sys.stderr)
        print(r"Run:  .venv\Scripts\hf.exe auth login", file=sys.stderr)
        print("and use a token with write access.", file=sys.stderr)
        return 1

    repo_id = f"{user}/{args.space_name}"
    print(f"Space: {repo_id} ({'private' if args.private else 'public'})")

    stage(files)
    print(f"staged {total / 1e6:.1f} MB in {STAGING}")

    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker",
                    private=args.private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(STAGING),
        commit_message="Deploy landslide susceptibility dashboard",
        ignore_patterns=[".git/**"],
    )

    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"\nUploaded. Build starts automatically: {url}")
    print("Watch the build log on that page; first build takes a few minutes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
