"""Distance-to-waterway and drainage density from OpenStreetMap hydrography.

v2 rasterises *densified* river segments: at 65 m cells, plotting only the raw OSM
vertices would leave a dotted line and inflate every distance. Each segment is
interpolated at half a cell spacing before it is burned in.

Cached output: data/raw/hydro_grid.npz  (dist_river_km, river_density)
"""
from __future__ import annotations

import json

import numpy as np

from .common import ensure_dir, load_config, log, resolve


def fetch_overpass(cfg: dict) -> dict:
    path = resolve(cfg, "data/raw/osm_waterways.json")
    if path.exists():
        return json.loads(path.read_text())

    from .common import overpass_query

    west, south, east, north = cfg["study_area"]["bbox"]
    values = "|".join(cfg["hydro"]["waterway_values"])
    query = (f'[out:json][timeout:180];'
             f'way["waterway"~"^({values})$"]({south},{west},{north},{east});out geom;')
    log.info("querying Overpass for waterway=%s", values)
    data = overpass_query(query, cfg["hydro"]["user_agent"])
    ensure_dir(path.parent)
    path.write_text(json.dumps(data))
    return data


def _burn_segments(mask: np.ndarray, geom: list[dict], west: float, north: float,
                   dlon: float, dlat: float, step_deg: float) -> int:
    """Burn densely interpolated line segments into a boolean mask."""
    h, w = mask.shape
    n = 0
    for a, b in zip(geom[:-1], geom[1:]):
        lat1, lon1, lat2, lon2 = a["lat"], a["lon"], b["lat"], b["lon"]
        span = max(abs(lat2 - lat1), abs(lon2 - lon1))
        steps = max(1, int(span / step_deg) + 1)
        lats = np.linspace(lat1, lat2, steps)
        lons = np.linspace(lon1, lon2, steps)
        cols = np.round((lons - west) / dlon).astype(int)
        rows = np.round((north - lats) / dlat).astype(int)
        keep = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        mask[rows[keep], cols[keep]] = True
        n += int(keep.sum())
    return n


def build_hydro(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    out_npz = resolve(cfg, "data/raw/hydro_grid.npz")
    if out_npz.exists() and not force:
        log.info("using cached hydro grid")
        return {"file": str(out_npz)}

    from scipy.ndimage import distance_transform_edt, uniform_filter

    meta = json.loads(resolve(cfg, "data/raw/dem_meta.json").read_text())
    shape = tuple(meta["shape"][:2])
    dem = np.load(resolve(cfg, "data/raw/dem.npy"), mmap_mode="r")
    west, north = meta["west"], meta["north"]
    dlon, dlat = meta["res_deg_lon"], meta["res_deg_lat"]

    osm = fetch_overpass(cfg)
    mask = np.zeros(shape, dtype=bool)
    n_ways = n_pts = 0
    for el in osm.get("elements", []):
        geom = el.get("geometry") or []
        if len(geom) < 2:
            continue
        n_ways += 1
        n_pts += _burn_segments(mask, geom, west, north, dlon, dlat,
                                step_deg=0.5 * min(dlon, dlat))
    log.info("rasterised %d waterway ways (%d burned vertices) on %s", n_ways, n_pts, shape)

    dist = distance_transform_edt(~mask, sampling=(meta["res_m_lat"], meta["res_m_lon"]))
    dist_km = (dist / 1000.0).astype(np.float32)
    del dist

    # drainage density: fraction of a ~1 km window occupied by waterway pixels
    win = max(3, int(round(1000.0 / meta["res_m_lat"])))
    density = uniform_filter(mask.astype(np.float32), size=win, mode="constant")

    np.savez_compressed(out_npz, dist_river_km=dist_km, river_density=density.astype(np.float32),
                        meta=np.array(json.dumps({"n_ways": n_ways,
                                                  "source": "OpenStreetMap via Overpass"})))
    log.info("hydro grid: distance median %.2f km, p99 %.1f km", float(np.median(dist_km)),
             float(np.percentile(dist_km, 99)))
    return {"file": str(out_npz)}


if __name__ == "__main__":
    build_hydro(force=True)
