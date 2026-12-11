# Data sources, endpoints and how to swap them

## 1. Elevation — AWS Open Data terrain tiles
`https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png`

Terrarium-encoded PNG tiles (SRTM + national DEM composite). Decode:

```
elevation_m = R * 256 + G + B / 256 - 32768
```

Zoom 10 ≈ 130 m/pixel in this latitude band; the pipeline block-averages 2×2 to ~260 m so
that coarser rainfall and river layers are not over-resolved by the DEM.

**Upgrade:** 30 m SRTM/Copernicus via Google Earth Engine
(`ee.Image('USGS/SRTMGL1_003')`), export as GeoTIFF, then point `features.py` at the raster.
Higher resolution mainly improves slope and curvature — the two features SHAP ranks highest.

## 2. Rainfall — ERA5 via Open-Meteo archive
`https://archive-api.open-meteo.com/v1/archive?latitude=..&longitude=..&start_date=..&end_date=..&daily=precipitation_sum`

Free for non-commercial use, ~9–25 km native resolution (ERA5/ERA5-Land). The pipeline
samples a 0.15° lattice over the study area for 2018–2023 and IDW-interpolates onto the
DEM grid.

Derived: annual total, monsoon (Jun–Sep) total, mean annual 1-day maximum, mean number of
days ≥ 50 mm.

**Upgrade:** IMERG (0.1°, satellite-gauge) or IMD 0.25° gridded daily rainfall for India;
both are closer to the ground than ERA5 in Himalayan terrain.

## 3. Hydrography — OpenStreetMap
Overpass query:

```
[out:json][timeout:180];
way["waterway"~"^(river|stream|canal)$"](south,west,north,east);
out geom;
```

Rasterised to the DEM grid, then `dist_river_km` from a Euclidean distance transform and a
buffered drainage-density layer.

**Caveat:** OSM stream coverage in high Himalaya is uneven; it is best in populated valleys,
which is also where the inventory is densest — so distance-to-river may partially encode
"where people are".

**Upgrade:** HydroSHEDS / HydroRIVERS (WWF), or a DEM-derived flow-accumulation network.

## 4. State boundary — Nominatim
`https://nominatim.openstreetmap.org/search?q=Himachal Pradesh, India&format=json&polygon_geojson=1&limit=1`

Used only to mask the final surface and the map. Rasterised with an even-odd point-in-polygon
test so enclaves/holes are handled.

## 5. Landslide inventory — NASA Global Landslide Catalog
Media-reported landslides with coordinates. This pipeline uses the mirror at
`raw.githubusercontent.com/ankitaS11/Landslide-Inventory` (`Scrapped Datasets/Nasadata.csv`),
filtered to `State == "Himachal Pradesh"` inside the study bbox → 203 events, 194 unique
grid cells.

Known biases:
- reporting is denser near roads, towns and tourist routes;
- coordinates are approximate (often the nearest named place);
- small, rain-triggered slope failures away from settlements are under-represented.

**Upgrade (recommended):** GSI / Bhukosh landslide inventory for Himachal Pradesh —
several thousand mapped events, the standard input for this study area. Reference dataset:
Chand et al., *A Geo-Environmental Feature Dataset for Landslide Susceptibility* (Mendeley
Data, `10.17632/mxpg845z62`), 6,539 records derived from the GSI inventory.

Format expected by `src/inventory.py`:

```csv
lat,lon,date
31.1048,77.1734,2023-08-14
```

Put it at `data/raw/inventory.csv`, set `labels.source: real` in `config.yaml`, re-run
`src.inventory` → `src.train` → `src.predict`.

## 6. Not included yet (next covariates)

| Layer | Source | Why it matters |
|---|---|---|
| Lithology / geology | GSI Bhukosh, or GLiM (global lithological map) | rock strength controls slope failure |
| Soil depth / texture | SoilGrids 2.0 (ISRIC REST API) | regolith thickness, infiltration |
| Land cover / NDVI | ESA WorldCover 10 m, MODIS | root cohesion, vegetation change |
| Seismicity | USGS / IMD catalogue | co-seismic triggering |
| Road proximity | OSM roads | undercuts slopes; also the inventory's own bias |
