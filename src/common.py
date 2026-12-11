"""Shared helpers: config loading, logging, HTTP with retries, geo maths."""
from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EARTH_RADIUS_KM = 6371.0088


# --------------------------------------------------------------------------- #
# config / paths
# --------------------------------------------------------------------------- #
def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_root"] = str(PROJECT_ROOT)
    return cfg


def resolve(cfg: dict, rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_logger(name: str = "landslide") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = get_logger()


# --------------------------------------------------------------------------- #
# geo maths
# --------------------------------------------------------------------------- #
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def build_grid(bbox: Sequence[float], step_deg: float) -> pd.DataFrame:
    """Regular lat/lon lattice covering bbox = [west, south, east, north]."""
    west, south, east, north = bbox
    lats = np.arange(south, north + 1e-9, step_deg)
    lons = np.arange(west, east + 1e-9, step_deg)
    grid = pd.MultiIndex.from_product([lats, lons], names=["lat", "lon"]).to_frame(index=False)
    grid["row"] = ((grid["lat"] - south) / step_deg).round().astype(int)
    grid["col"] = ((grid["lon"] - west) / step_deg).round().astype(int)
    grid["cell_id"] = grid["row"] * (grid["col"].max() + 1) + grid["col"]
    return grid


def km_per_deg_lat() -> float:
    return 111.32


def km_per_deg_lon(lat_deg: float) -> float:
    return 111.32 * math.cos(math.radians(lat_deg))


def idw_interpolate(src: pd.DataFrame, dst_lat: np.ndarray, dst_lon: np.ndarray,
                    value_cols: Iterable[str], power: float = 2.0,
                    k: int = 6) -> pd.DataFrame:
    """Inverse-distance-weighted interpolation from scattered samples to target points."""
    from scipy.spatial import cKDTree

    value_cols = list(value_cols)
    # project to approximate km so IDW is isotropic
    lat0 = float(np.mean(src["lat"]))
    sx = src["lon"].to_numpy() * km_per_deg_lon(lat0)
    sy = src["lat"].to_numpy() * km_per_deg_lat()
    tx = dst_lon * km_per_deg_lon(lat0)
    ty = dst_lat * km_per_deg_lat()

    tree = cKDTree(np.column_stack([sx, sy]))
    k = min(k, len(src))
    dist, idx = tree.query(np.column_stack([tx, ty]), k=k)
    if dist.ndim == 1:
        dist, idx = dist[:, None], idx[:, None]
    dist = np.maximum(dist, 1e-6)
    w = 1.0 / dist ** power
    w /= w.sum(axis=1, keepdims=True)

    out = {}
    for col in value_cols:
        vals = src[col].to_numpy(dtype=float)[idx]
        out[col] = np.nansum(vals * w, axis=1)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# http
# --------------------------------------------------------------------------- #
def http_get_json(url: str, params: dict | None = None, *, retries: int = 4,
                  timeout: int = 60, headers: dict | None = None,
                  pause: float = 1.0) -> dict | list:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=headers)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait = pause * (2 ** attempt)
            log.warning("request failed (%s) — retry %d/%d in %.1fs", exc, attempt + 1, retries, wait)
            time.sleep(wait)
    raise RuntimeError(f"request failed after {retries} attempts: {last_err}")


def chunked(seq: Sequence, size: int):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


# --------------------------------------------------------------------------- #
# Overpass: public instances rate-limit and occasionally return 502/504, so the
# download is retried across mirrors with backoff before it is allowed to fail.
# --------------------------------------------------------------------------- #
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def overpass_query(query: str, user_agent: str, *, timeout: int = 300,
                   retries_per_mirror: int = 2) -> dict:
    import requests as _rq

    last: Exception | None = None
    for mirror in OVERPASS_MIRRORS:
        for attempt in range(retries_per_mirror):
            try:
                log.info("overpass: %s (attempt %d)", mirror.split("/")[2], attempt + 1)
                r = _rq.post(mirror, data={"data": query},
                             headers={"User-Agent": user_agent}, timeout=timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}")
                r.raise_for_status()
                return r.json()
            except Exception as exc:  # noqa: BLE001
                last = exc
                wait = 3 * (attempt + 1)
                log.warning("overpass failed on %s (%s) — retrying in %ds",
                            mirror.split("/")[2], exc, wait)
                time.sleep(wait)
    raise RuntimeError(f"all Overpass mirrors failed: {last}")
