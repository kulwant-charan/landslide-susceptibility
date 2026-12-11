#!/usr/bin/env bash
# End-to-end rebuild of the v2 susceptibility system.
set -euo pipefail
python -m src.fetch_terrain       # DEM mosaic at zoom 11 (~65 m)
python -m src.fetch_climate       # ERA5 rainfall samples
python -m src.fetch_hydro         # rivers -> distance / density
python -m src.fetch_roads         # major roads -> distance
python -m src.features            # 13-layer covariate stack
python -m src.boundary            # state mask (scanline fill)
python -m src.inventory           # GSI inventory + matched background
python -m src.background_experiment   # four negative-sampling designs
python -m src.train               # models, district + temporal validation, SHAP
python -m src.predict             # 65 m map, zones, GeoTIFF
echo "Done. Start the dashboard with: streamlit run app/dashboard.py"
