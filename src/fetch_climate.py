"""Rainfall covariates from ERA5 (Open-Meteo historical archive).

v2 stores the sampled lattice only — interpolation onto the (much finer) DEM grid
happens in src.features, in chunks.

Covariates
    rain_annual_mm     mean annual precipitation (mm/yr)
    rain_monsoon_mm    mean June–September total (mm/yr)
    rain_rx1day_mm     mean of the yearly maximum 1-day rainfall (mm)
    rain_heavy_days    mean number of days >= heavy_rain_threshold_mm per year

Cached output: data/raw/rainfall_grid.npz  (samples array + meta string)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .common import chunked, ensure_dir, http_get_json, load_config, log, resolve

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
COLS = ["rain_annual_mm", "rain_monsoon_mm", "rain_rx1day_mm", "rain_heavy_days"]


def sample_lattice(bbox, step_deg: float) -> pd.DataFrame:
    west, south, east, north = bbox
    lats = np.arange(south, north + 1e-9, step_deg)
    lons = np.arange(west, east + 1e-9, step_deg)
    return pd.MultiIndex.from_product([lats, lons], names=["lat", "lon"]).to_frame(index=False)


def fetch_year(points: pd.DataFrame, year: int, *, batch: int, pause: float,
               heavy_mm: float) -> pd.DataFrame:
    rows = []
    for part in chunked(list(range(len(points))), batch):
        chunk = points.iloc[part]
        q = {
            "latitude": ",".join(f"{v:.3f}" for v in chunk["lat"]),
            "longitude": ",".join(f"{v:.3f}" for v in chunk["lon"]),
            "start_date": f"{year}-01-01",
            "end_date": f"{year}-12-31",
            "daily": "precipitation_sum",
            "timezone": "UTC",
        }
        payload = http_get_json(ARCHIVE_URL, q, pause=pause)
        if isinstance(payload, dict):
            payload = [payload]
        for rec, (_, row) in zip(payload, chunk.iterrows()):
            precip = np.array([p if p is not None else 0.0
                               for p in rec["daily"]["precipitation_sum"]], dtype=float)
            dates = pd.to_datetime(rec["daily"]["time"])
            monsoon = precip[(dates.month >= 6) & (dates.month <= 9)]
            rows.append({
                "lat": row["lat"], "lon": row["lon"], "year": year,
                "rain_annual_mm": precip.sum(),
                "rain_monsoon_mm": monsoon.sum(),
                "rain_rx1day_mm": precip.max() if len(precip) else 0.0,
                "rain_heavy_days": float((precip >= heavy_mm).sum()),
            })
        time.sleep(pause)
        log.info("rainfall %d: %d/%d points", year, len(rows), len(points))
    return pd.DataFrame(rows)


def build_rainfall(cfg: dict | None = None, force: bool = False) -> dict:
    import json

    cfg = cfg or load_config()
    out_npz = resolve(cfg, "data/raw/rainfall_grid.npz")
    out_csv = resolve(cfg, "data/raw/rainfall_samples.csv")
    if out_npz.exists() and not force:
        log.info("using cached rainfall samples: %s", out_npz)
        return json.loads(str(np.load(out_npz, allow_pickle=True)["meta"]))

    rc = cfg["climate"]
    lattice = sample_lattice(cfg["study_area"]["bbox"], rc["sample_step_deg"])
    log.info("rainfall sample lattice: %d points, years %s", len(lattice), rc["years"])

    frames = [fetch_year(lattice, y, batch=rc["points_per_request"],
                         pause=rc["request_pause_s"],
                         heavy_mm=rc["heavy_rain_threshold_mm"]) for y in rc["years"]]
    all_years = pd.concat(frames, ignore_index=True)
    ensure_dir(out_csv.parent)
    all_years.to_csv(out_csv, index=False)

    agg = all_years.groupby(["lat", "lon"], as_index=False).mean(numeric_only=True)
    samples = agg[["lat", "lon"] + COLS].to_numpy(dtype=float)

    meta = {"cols": COLS, "years": rc["years"], "source": "Open-Meteo ERA5 archive",
            "n_samples": int(len(samples))}
    ensure_dir(out_npz.parent)
    np.savez_compressed(out_npz, samples=samples, meta=np.array(json.dumps(meta)))
    log.info("rainfall samples: %d points, annual %.0f–%.0f mm", len(samples),
             samples[:, 2].min(), samples[:, 2].max())
    return meta


if __name__ == "__main__":
    build_rainfall(force=True)
