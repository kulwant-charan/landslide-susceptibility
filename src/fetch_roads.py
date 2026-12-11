"""Distance to the major road network (bias diagnostic + covariate).

GSI landslide mapping follows roads and inhabited valleys. Distance to road is
therefore both a genuine conditioning factor (roads undercut slopes) and a proxy
for *where surveyors looked*. v2 keeps it in the covariate set but reports how
much of the model's skill it alone explains, so the mapping bias is measurable
rather than hidden.

Source: OpenStreetMap, highway=trunk|primary|secondary|tertiary, densified and
burned onto the 65 m grid.
"""
from __future__ import annotations

import json

import numpy as np

from .common import ensure_dir, load_config, log, resolve

ROADS_CACHE = "data/raw/osm_roads.json"


def fetch_roads(cfg: dict) -> dict:
    path = resolve(cfg, ROADS_CACHE)
    if path.exists():
        return json.loads(path.read_text())

    from .common import overpass_query

    west, south, east, north = cfg["study_area"]["bbox"]
    query = ('[out:json][timeout:190];'
             'way["highway"~"^(trunk|primary|secondary|tertiary)$"]'
             f'({south},{west},{north},{east});out geom;')
    log.info("querying Overpass for major roads")
    data = overpass_query(query, cfg["hydro"]["user_agent"], timeout=600)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data))
    return data


def build_roads(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    out_npz = resolve(cfg, "data/raw/road_grid.npz")
    if out_npz.exists() and not force:
        log.info("using cached road grid")
        return {"file": str(out_npz)}

    from scipy.ndimage import distance_transform_edt

    from .fetch_hydro import _burn_segments

    meta = json.loads(resolve(cfg, "data/raw/dem_meta.json").read_text())
    shape = tuple(meta["shape"][:2])
    osm = fetch_roads(cfg)
    mask = np.zeros(shape, dtype=bool)
    n = 0
    for el in osm.get("elements", []):
        geom = el.get("geometry") or []
        if len(geom) >= 2:
            n += _burn_segments(mask, geom, meta["west"], meta["north"],
                                meta["res_deg_lon"], meta["res_deg_lat"],
                                step_deg=0.5 * min(meta["res_deg_lon"], meta["res_deg_lat"]))
    log.info("burned %d road vertices", n)
    del osm

    dist = distance_transform_edt(~mask, sampling=(meta["res_m_lat"], meta["res_m_lon"]))
    dist_km = (dist / 1000.0).astype(np.float32)
    np.savez_compressed(out_npz, dist_road_km=dist_km)
    log.info("road distance: median %.2f km, p90 %.2f km", float(np.median(dist_km)),
             float(np.percentile(dist_km, 90)))
    return {"file": str(out_npz)}


if __name__ == "__main__":
    build_roads(force=True)
