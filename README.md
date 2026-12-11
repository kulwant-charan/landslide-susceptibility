# Landslide Susceptibility Mapping and Risk Assessment System — v2

Machine-learning landslide susceptibility mapping for **Himachal Pradesh, India**.
This is the second iteration of the prototype: real agency inventory, 65 m terrain,
and validation that tries to break the map rather than flatter it.

---

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Inventory | NASA Global Landslide Catalog, 194 reported events | **GSI inventory, 5,905 events (5,701 grid cells)** |
| Grid | 260 m lattice | **65 m — native DEM resolution** |
| Covariates | 12 | **13** (adds distance to major road) |
| Negatives | uniform pseudo-absences | **elevation + road-distance matched, on terrain where failure is plausible** |
| Validation | spatial block CV | **+ leave-district-out, + unseen-year hindcast, + ablation, + background sweep** |
| Map | state-wide probability | state-wide probability at 65 m + zone classes + GeoTIFF |

## Results

Inventory: 5,905 GSI records → 5,701 unique grid cells; 17,103 pseudo-absences.

| Model | Spatial block CV | Leave-district-out | 2023 events (hindcast) | F1 |
|---|---|---|---|---|
| Logistic regression | 0.636 ± 0.028 | 0.490 ± 0.139 | 0.642 | 0.437 |
| Random forest | 0.926 ± 0.010 | 0.827 ± 0.058 | 0.952 | 0.774 |
| **XGBoost** | **0.969 ± 0.004** | **0.932 ± 0.029** | **0.981** (CI 0.96–1.00) | **0.871** |

These are the numbers this repository reproduces. The submitted report was built
against an earlier OpenStreetMap road/river snapshot and quoted 0.988 / 0.967 / 0.994;
the inventory and sample counts are unchanged (5,701 positives, 17,103 pseudo-absences).

Three findings matter more than the headline score:

**1. The score is largely accessibility, not physics.** Removing the survey-reachability
proxies from the covariate set moves AUC far more than changing the classifier does:

| Configuration | Features | Spatial-CV AUC |
|---|---|---|
| Full model | 13 | 0.969 |
| No road distance | 12 | 0.944 |
| No road, no river | 11 | 0.924 |
| Terrain + rainfall only | 10 | **0.840** |

The GSI inventory concentrates on road corridors — 58% of records sit within 250 m of a
major road — so a model that includes road distance is partly learning where the mapping
was done. **0.84 is the number to quote as physical skill; 0.97 is the number that
measures separation from sampled background.**

**2. Negative sampling barely moves the result here** (0.982 → 0.969 across four
defensible designs), which is unusual and worth stating: in this dataset the inflation
comes from accessibility covariates, not from easy negatives.

**3. Two models with similar accuracy produce different maps.** Random forest and
XGBoost differ in class on 51% of sampled cells, with high zones overlapping only
(Jaccard) 0.67. Logistic regression disagrees with XGBoost on 69% of cells and does not
transfer across districts at all (holdout AUC 0.490 — worse than chance). Accuracy
reported alone hides this.

## Outputs

- `outputs/figures/susceptibility_map.png`, `susceptibility_classes.png` — state map at 65 m
- `outputs/figures/validation_comparison.png` — block CV vs district holdout vs 2023 hindcast
- `outputs/figures/ablation.png` — what the accessibility proxies add
- `outputs/figures/background_designs.png` — four negative-sampling designs
- `outputs/figures/model_disagreement.png` — where the models disagree
- `outputs/figures/shap_beeswarm.png`, `shap_importance.png` — what drives the score
- `outputs/susceptibility.tif` — band 1 probability ×10000 (int16, −1 = nodata), band 2 class 1–5
- `app/dashboard.py` — Streamlit dashboard: map, location assessment, validation, caveats

## Run it

```bash
pip install -r requirements.txt
./run_all.sh                      # DEM → rainfall → rivers → roads → features → mask → samples → train → map
streamlit run app/dashboard.py
```

Each step caches into `data/`; re-runs are instant. `--force` on a builder refreshes a layer.

**What is in the repository.** Tracked: the pipeline code, `config.yaml`, the docs,
the result figures, `outputs/*.json`, the cleaned GSI inventory, the rainfall samples
and `data/processed/training_set.csv`. Not tracked, because it is generated and large:
the DEM, OSM caches, the 13-layer covariate stack, trained models and map products.
`RUNNING.md` has the rebuild commands; a full rebuild from a fresh clone takes about
10 minutes and downloads roughly 150 MB of open geodata. The demo runbook is in
`DEMO.md`, and Windows users can start the dashboard with `start_demo.bat`.

**Hosted dashboard.** `DEPLOY.md` describes the free Streamlit Community Cloud
deployment. There the app downloads the generated artefacts from a public Hugging
Face dataset on first run (`src/runtime_data.py`), so the hosted copy does not need
the 1.35 GB in git. Local runs never download anything: the files are already on
disk and no `data_repo` is configured.

## Data sources

| Layer | Source | Licence |
|---|---|---|
| Landslide inventory | Geological Survey of India, distributed by Chand et al. (Mendeley `10.17632/mxpg845z62`) | CC BY 4.0 |
| Elevation | AWS Open Data terrain tiles (SRTM/Copernicus composite, zoom 11 ≈ 65 m) | public domain / ODbL |
| Rainfall | ERA5 reanalysis via Open-Meteo archive, 2018–2023 | CC BY 4.0 |
| Rivers, roads, boundary | OpenStreetMap (Overpass, Nominatim) | ODbL |

## Honest limitations

- **Survey geography** dominates the inventory's spatial pattern; the ablation quantifies
  it but cannot remove it. A field-checked or InSAR-derived inventory would.
- **Pseudo-absences**, not verified stable ground — probabilities are relative.
- **Static** — no trigger or timing; a susceptibility map does not say when.
- **No lithology, soil or land-cover layers**; those are the next covariates worth adding.
- **Not an operational warning system.** Academic decision-support prototype.
