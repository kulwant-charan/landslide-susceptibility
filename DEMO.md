# Demo runbook — landslide susceptibility (exam / viva)

Everything here is real and already computed on this machine. Do not claim a live
download if the data is cached; say "the pipeline caches every step, so re-runs
take seconds" — that is a legitimate engineering point.

---

## 1. Before the examiners arrive (5 minutes, do this once)

1. Open the project folder:
   `D:\Minor Project\landslide-susceptibility-final\landslide-susceptibility`
2. Double-click **`start_demo.bat`**.
3. Wait for the browser to open at <http://localhost:8501>.
4. Click through all four tabs once, and assess one town, so the first-load
   caches (map overlay, SHAP explainer) are warm. Leave the dashboard open.
5. If the room has no Wi-Fi, connect a phone hotspot: the basemap tiles need
   internet. The susceptibility overlay, town pins and all numbers are local.
6. Backup if anything fails: `docs/Viva_Pack_Complete.pdf` plus the PNGs in
   `outputs/figures/` (they open without the app).

## 2. Starting it on the day

**Easiest:** double-click `start_demo.bat`.

**Command line (PowerShell):**

```powershell
cd "D:\Minor Project\landslide-susceptibility-final\landslide-susceptibility"
.\.venv\Scripts\streamlit.exe run app\dashboard.py
```

If port 8501 is busy:

```powershell
.\.venv\Scripts\streamlit.exe run app\dashboard.py --server.port 8502
```

Then open <http://localhost:8501> manually if the browser does not open itself.

## 3. Five-minute demo script

### Susceptibility map tab (0:00–1:30)

- "This is Himachal Pradesh at **65 m** — the native DEM resolution, about
  25 million cells."
- Point at the legend: five quantile classes, 20% of the mapped area each.
- Tick **Show landslide records**: "The 5,701 GSI records cluster in the warm
  colours — that is the inventory the model was trained on, so this is a sanity
  check, not independent proof."
- Towns table: Manali, Mandi, Rampur are Very high; toggle a couple of pins.

### Assess a location tab (1:30–2:45)

- Pick **Shimla** (or Manali) → High, probability ~0.56 for XGBoost.
- Switch **Model** to `terrain_only`: the score drops — "this is the model with
  the road and river accessibility proxies removed; the gap is the point."
- Explain the bars: SHAP contributions in log-odds, red pushes risk up, blue down.
  Distance to road dominates — the honest caveat.

### Validation tab (2:45–4:00)

- Table: spatial-block CV, leave-district-out, 2023 hindcast.
  XGBoost 0.969 / 0.932 / 0.981; random forest 0.926 / 0.827 / 0.952.
- "Spatial blocks, not random rows: neighbouring cells never sit in train and
  test at once."
- Ablation figure: full model 0.969 → terrain + rainfall only **0.840**.
  "0.84 is the number I quote as physical skill; 0.97 measures separation from
  sampled background. The inventory follows roads, so road distance partly
  encodes where surveyors mapped."
- Background sweep: 0.982 → 0.969 across four negative-sampling designs — the
  inflation is accessibility, not easy negatives.
- Disagreement figure: RF and XGBoost differ in class on ~51% of cells with
  similar accuracy — accuracy alone hides map disagreement.

### Data & caveats tab (4:00–5:00)

- Sources and licences: GSI inventory (CC BY 4.0), AWS terrain tiles, ERA5 via
  Open-Meteo, OpenStreetMap.
- Limitations: pseudo-absences not verified stable ground; static map (no
  trigger/timing); no lithology/soil/land-cover yet; academic prototype, not an
  operational warning system.
- Exports: `outputs/susceptibility.tif` opens in QGIS/ArcGIS (band 1 probability
  × 10000, band 2 class 1–5).

## 4. Questions they are likely to ask

| Question | Short answer |
|---|---|
| Why is AUC 0.97 — suspiciously high? | Negatives are sampled background and road distance encodes survey reachability. The ablation gives physical skill ≈ 0.84. |
| What does the probability mean? | Relative likelihood of failure versus sampled background, not an annual probability. |
| How did you avoid spatial leakage? | 8 km spatial blocks in CV, whole-district holdout, and a 2023 temporal hindcast (events never seen in training). |
| Why 65 m? | Native resolution of the zoom-11 terrain tiles; 25 M cells, streamed inference in row blocks. |
| Why XGBoost? | Best spatial CV; RF is close but produces a different map (51% class disagreement). Logistic regression does not transfer across districts. |
| Why 13 features — where is lithology? | It is the next covariate to add; currently terrain, hydrology, roads and rainfall. |
| Is this operational? | No — decision-support prototype; static susceptibility, no timing or warning. |

## 5. Troubleshooting on the spot

- **Port 8501 in use:** add `--server.port 8502`, open that address.
- **Blank map:** basemap tiles need internet; the overlay still loads. Check the
  hotspot, or present `outputs/figures/susceptibility_map.png`.
- **First click is slow:** the 24 MB probability grid and SHAP explainer load
  once; pre-warm before the examiners arrive.
- **Browser did not open:** paste <http://localhost:8501> manually.
- **Everything looks stale:** outputs are from the current rebuild; do not
  re-run `src.train` during the viva unless asked (it takes ~2.5 min).
