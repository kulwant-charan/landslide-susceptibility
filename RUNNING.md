# Running this project from the zip

Everything below assumes you have Python 3.10 or newer and an internet connection.
The first run downloads about 150 MB of open geodata and takes 10–20 minutes depending on
your connection. After that, every step is cached and re-runs take seconds.

---

## 1. Unzip and open a terminal in the folder

```bash
unzip landslide-susceptibility.zip
cd landslide-susceptibility
```

You should see `src/`, `app/`, `config.yaml`, `requirements.txt` and `run_all.sh`.

## 2. Create a virtual environment (recommended)

**Windows**

```bat
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install the dependencies

```bash
pip install -r requirements.txt
```

This pulls in numpy, pandas, scikit-learn, XGBoost, SHAP, rasterio, Streamlit and folium.
If `rasterio` fails to build on Windows, install it first with
`pip install rasterio` on its own — it has prebuilt wheels for most systems now.

## 4. Rebuild the data pipeline

```bash
python -m src.fetch_terrain
python -m src.fetch_climate
python -m src.fetch_hydro
python -m src.fetch_roads
python -m src.features
python -m src.boundary
python -m src.inventory
python -m src.train
python -m src.predict
```

On macOS / Linux you can run all nine with:

```bash
bash run_all.sh
```

What each step does, and how long it takes:

| Step | What it does | Time |
|---|---|---|
| `fetch_terrain` | Downloads ~380 elevation tiles and builds the 65 m DEM | 1–2 min |
| `fetch_climate` | 60 requests of daily rainfall for 2018–2023 | 1–2 min |
| `fetch_hydro` | Rivers from OpenStreetMap, distance to drainage | 1 min |
| `fetch_roads` | Major roads from OpenStreetMap, distance to road | 1–2 min |
| `features` | Builds the 13-layer covariate stack (25 M cells) | 2 min |
| `boundary` | Rasterises the state boundary | 10 s |
| `inventory` | Cleans the inventory, draws background samples | 20 s |
| `train` | Trains three models, runs all validation tests | 3–5 min |
| `predict` | Maps the whole state and writes the GeoTIFF | 2 min |

**If a download fails** (OpenStreetMap occasionally rate-limits), just run that one step again.
Every step caches what it fetched, so nothing is lost.

## 5. Open the dashboard

```bash
streamlit run app/dashboard.py
```

Your browser opens at <http://localhost:8501>. If it does not open automatically, paste that
address in manually.

The page has four tabs: the map with town pins, a location assessor, the validation results, and
the data notes. The first load takes a few seconds while it reads the covariate stack.

## 6. Look at the outputs without running anything

The zip already contains the results of the build that produced the report:

- `outputs/figures/` — the maps, ROC and precision–recall curves, the ablation, the disagreement
  chart and the SHAP plots
- `outputs/metrics.json` — every number in the report
- `outputs/susceptibility.tif` — the map as a GeoTIFF: band 1 is probability × 10000 (int16,
  −1 = no data), band 2 is the class 1–5. It opens in QGIS, ArcGIS or Google Earth Pro.
- `outputs/ablation.json`, `outputs/background_experiment.json` — the two experiments

## 7. Common problems

**`ModuleNotFoundError: No module named 'src'`**
You are in the wrong folder, or running from inside `src/`. Go back to the project root — the one
containing `config.yaml` — and run from there.

**`Port 8501 is already in use`**
Another Streamlit is running. Either close it or use `streamlit run app/dashboard.py --server.port 8502`.

**Everything runs but the map is blank**
The overlay image is written by `src.predict`. If you skipped that step, run it.

**Memory errors on `src.features`**
The covariate stack is ~1.2 GB on disk. Close other applications; 4 GB of free RAM is enough.

**Re-running from scratch**
Delete `data/` and start again, or pass `force=True` inside a script. Cached downloads live in
`data/raw/tiles/` and `data/raw/osm_*.json` — deleting those forces a fresh download.

---

## Where things live

```
config.yaml            study area, grid resolution, model settings, seeds
src/                   the pipeline, one module per step
app/dashboard.py       the Streamlit dashboard
data/raw/              downloads and the cleaned inventory
data/processed/        the covariate stack, the training table, the boundary mask
outputs/               figures, metrics, the GeoTIFF, saved models
docs/                  data-source notes and the viva packs
```
