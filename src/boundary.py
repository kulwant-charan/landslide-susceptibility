"""State boundary mask, drawn by scanline fill of the OSM polygon.

At ~65 m the study grid is 25 M cells; a point-in-polygon test per cell is slow,
so the polygon is filled scanline by scanline instead: for every raster row we
intersect the polygon edges with that latitude and fill the spans between pairs
of crossings (even-odd rule, so holes and enclaves are handled).

Output: data/processed/boundary_mask.npy
"""
from __future__ import annotations

import json

import numpy as np

from .common import ensure_dir, load_config, log, resolve

NOMINATIM = "https://nominatim.openstreetmap.org/search"
CHUNK_ROWS = 400


def fetch_boundary(cfg: dict, force: bool = False) -> dict:
    path = resolve(cfg, "data/raw/state_boundary.geojson")
    if path.exists() and not force:
        return json.loads(path.read_text())

    import requests

    params = {"q": cfg["study_area"]["name"], "format": "json",
              "polygon_geojson": 1, "limit": 1}
    r = requests.get(NOMINATIM, params=params,
                     headers={"User-Agent": "landslide-susceptibility-research/0.1"},
                     timeout=90)
    r.raise_for_status()
    payload = r.json()
    if not payload:
        raise RuntimeError("boundary not found on Nominatim")
    geo = payload[0]["geojson"]
    ensure_dir(path.parent)
    path.write_text(json.dumps(geo))
    log.info("state boundary: %s", payload[0]["display_name"])
    return geo


def _rings(geo: dict) -> list[np.ndarray]:
    polys = [geo["coordinates"]] if geo["type"] == "Polygon" else geo["coordinates"]
    return [np.asarray(ring, dtype=float) for poly in polys for ring in poly]


def _fill_rows(rings, row_lats, west, dlon, n_cols) -> np.ndarray:
    """Even-odd scanline fill for a band of rows."""
    out = np.zeros((len(row_lats), n_cols), dtype=bool)
    cols = np.arange(n_cols)
    lon_centres = west + (cols + 0.5) * dlon
    for i, lat in enumerate(row_lats):
        xs = []
        for ring in rings:
            y1, y2 = ring[:-1, 1], ring[1:, 1]
            x1, x2 = ring[:-1, 0], ring[1:, 0]
            crosses = (y1 > lat) != (y2 > lat)
            if not crosses.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (lat - y1[crosses]) / (y2[crosses] - y1[crosses])
            xs.append(x1[crosses] + t * (x2[crosses] - x1[crosses]))
        if not xs:
            continue
        x = np.sort(np.concatenate(xs))
        if len(x) % 2:
            x = x[:-1]
        for a, b in zip(x[0::2], x[1::2]):
            out[i] |= (lon_centres >= a) & (lon_centres < b)
    return out


def build_mask(cfg: dict | None = None, force: bool = False) -> np.ndarray:
    cfg = cfg or load_config()
    out = resolve(cfg, "data/processed/boundary_mask.npy")
    if out.exists() and not force:
        return np.load(out)

    meta = json.loads(resolve(cfg, "data/processed/features_meta.json").read_text())
    h, w = meta["shape"]
    west, north = meta["west"], meta["north"]
    dlon, dlat = meta["res_deg_lon"], meta["res_deg_lat"]
    geo = fetch_boundary(cfg, force=force)
    rings = _rings(geo)

    mask = np.zeros((h, w), dtype=bool)
    for start in range(0, h, CHUNK_ROWS):
        stop = min(start + CHUNK_ROWS, h)
        lats = north - (np.arange(start, stop) + 0.5) * dlat
        mask[start:stop] = _fill_rows(rings, lats, west, dlon, w)
        if start % (CHUNK_ROWS * 10) == 0:
            log.info("boundary scanline %d/%d", stop, h)

    ensure_dir(out.parent)
    np.save(out, mask)
    log.info("boundary mask: %.1f%% of grid cells inside %s",
             100 * mask.mean(), cfg["study_area"]["name"])
    return mask


if __name__ == "__main__":
    build_mask(force=True)
