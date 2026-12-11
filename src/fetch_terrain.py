"""Build a DEM mosaic for the study area from AWS Open Data terrain tiles.

Tiles: https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png
Encoding: elevation_m = (R * 256 + G + B / 256) - 32768

v2 uses zoom 11 (~76 m/pixel at this latitude) instead of v1's block-averaged
260 m grid. Tiles are streamed one at a time into a single mosaic array, so peak
memory is the mosaic itself (~100 MB for Himachal) rather than the tile set.

Cached outputs:
    data/raw/dem.npy            float32 elevation mosaic (cropped to the bbox)
    data/raw/dem_meta.json      extent / resolution / zoom
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from .common import ensure_dir, load_config, log, resolve

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def lon_to_tile_x(lon: float, z: int) -> int:
    return int((lon + 180.0) / 360.0 * 2 ** z)


def lat_to_tile_y(lat: float, z: int) -> int:
    r = math.radians(lat)
    return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** z)


def tile_bounds(x: int, y: int, z: int) -> tuple[float, float, float, float]:
    n = 2 ** z

    def x_to_lon(xt: float) -> float:
        return xt / n * 360.0 - 180.0

    def y_to_lat(yt: float) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * yt / n))))

    return x_to_lon(x), y_to_lat(y + 1), x_to_lon(x + 1), y_to_lat(y)


def _decode(raw: bytes) -> np.ndarray:
    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32)
    return arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0 - 32768.0


def _get_tile(session: requests.Session, x: int, y: int, z: int, cache_dir: Path) -> np.ndarray:
    path = cache_dir / f"{z}_{x}_{y}.png"
    if not path.exists():
        for attempt in range(4):
            try:
                r = session.get(TILE_URL.format(z=z, x=x, y=y), timeout=90)
                r.raise_for_status()
                path.write_bytes(r.content)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    raise
                log.warning("tile %d/%d/%d failed (%s) — retrying", z, x, y, exc)
    return _decode(path.read_bytes())


def build_dem(cfg: dict | None = None, force: bool = False) -> tuple[np.ndarray, dict]:
    cfg = cfg or load_config()
    dem_path = resolve(cfg, "data/raw/dem.npy")
    meta_path = resolve(cfg, "data/raw/dem_meta.json")
    if dem_path.exists() and meta_path.exists() and not force:
        log.info("using cached DEM: %s", dem_path)
        return np.load(dem_path, mmap_mode="r"), json.loads(meta_path.read_text())

    z = int(cfg["grid"]["zoom"])
    downsample = int(cfg["grid"].get("downsample", 1))
    west, south, east, north = cfg["study_area"]["bbox"]
    x0, x1 = lon_to_tile_x(west, z), lon_to_tile_x(east, z)
    y0, y1 = lat_to_tile_y(north, z), lat_to_tile_y(south, z)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    log.info("tile window z%d: x %d-%d, y %d-%d (%d tiles, %d x %d px)",
             z, x0, x1, y0, y1, nx * ny, nx * 256, ny * 256)

    cache_dir = ensure_dir(resolve(cfg, "data/raw/tiles"))
    session = requests.Session()
    mosaic = np.empty((ny * 256, nx * 256), dtype=np.float32)
    for iy, y in enumerate(range(y0, y1 + 1)):
        for ix, x in enumerate(range(x0, x1 + 1)):
            mosaic[iy * 256:(iy + 1) * 256, ix * 256:(ix + 1) * 256] = _get_tile(
                session, x, y, z, cache_dir)
        log.info("mosaic row %d/%d", iy + 1, ny)

    if downsample > 1:
        f = downsample
        h, w = (mosaic.shape[0] // f) * f, (mosaic.shape[1] // f) * f
        mosaic = mosaic[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))

    w_deg, n_deg = tile_bounds(x0, y0, z)[0], tile_bounds(x0, y0, z)[3]
    e_deg, s_deg = tile_bounds(x1, y0, z)[2], tile_bounds(x1, y1, z)[1]
    res_lon = (e_deg - w_deg) / mosaic.shape[1]
    res_lat = (n_deg - s_deg) / mosaic.shape[0]

    # crop to the requested bbox so the grid is exactly the study area
    c0 = int(round((west - w_deg) / res_lon))
    c1 = int(round((east - w_deg) / res_lon))
    r0 = int(round((n_deg - north) / res_lat))
    r1 = int(round((n_deg - south) / res_lat))
    c0, c1 = max(0, c0), min(mosaic.shape[1], c1)
    r0, r1 = max(0, r0), min(mosaic.shape[0], r1)
    cropped = np.ascontiguousarray(mosaic[r0:r1, c0:c1])

    meta = {
        "west": w_deg + c0 * res_lon,
        "north": n_deg - r0 * res_lat,
        "east": w_deg + c1 * res_lon,
        "south": n_deg - r1 * res_lat,
        "shape": list(cropped.shape),
        "res_deg_lon": res_lon,
        "res_deg_lat": res_lat,
        "zoom": z, "downsample": downsample,
        "res_m_lat": res_lat * 111_320,
        "res_m_lon": res_lon * 111_320 * math.cos(math.radians((north + south) / 2)),
    }

    ensure_dir(dem_path.parent)
    np.save(dem_path, cropped)
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info("DEM %s, %.0f–%.0f m elevation, ~%.0f m cells", cropped.shape,
             float(np.nanmin(cropped)), float(np.nanmax(cropped)), meta["res_m_lat"])
    return cropped, meta


if __name__ == "__main__":
    build_dem(force=True)
