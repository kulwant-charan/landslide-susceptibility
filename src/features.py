"""Assemble the covariate stack on the DEM grid and sample it at points.

v2 runs at the native DEM resolution (~65 m for zoom 11), roughly 25 million
cells. Layers are computed one at a time and written to disk individually so
peak memory stays near a few arrays, not a dozen.

Stack layers
    elevation_m, slope_deg, northness, eastness, curvature,
    relief_2km_m, tpi_6km_m, dist_river_km,
    rain_annual_mm, rain_monsoon_mm, rain_rx1day_mm, rain_heavy_days

Outputs: data/processed/layers/<name>.npy  +  features_meta.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import ensure_dir, load_config, log, resolve

FEATURES = [
    "elevation_m", "slope_deg", "northness", "eastness", "curvature",
    "relief_2km_m", "tpi_6km_m", "dist_river_km", "dist_road_km",
    "rain_annual_mm", "rain_monsoon_mm", "rain_rx1day_mm", "rain_heavy_days",
]

FEATURE_LABELS = {
    "elevation_m": "Elevation (m)",
    "slope_deg": "Slope (°)",
    "northness": "Aspect – northness",
    "eastness": "Aspect – eastness",
    "curvature": "Profile curvature",
    "relief_2km_m": "Relative relief, 2 km (m)",
    "tpi_6km_m": "Topographic position, 6 km (m)",
    "dist_river_km": "Distance to river (km)",
    "dist_road_km": "Distance to major road (km)",
    "rain_annual_mm": "Annual rainfall (mm)",
    "rain_monsoon_mm": "Monsoon rainfall, JJAS (mm)",
    "rain_rx1day_mm": "Max 1-day rainfall (mm)",
    "rain_heavy_days": "Heavy-rain days ≥50 mm",
}

RELIEF_KM = 2.0
TPI_KM = 6.0


def _conv(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    from scipy.ndimage import convolve

    return convolve(a, kernel, mode="nearest")


def _decimated_windows(dem: np.ndarray, cells_per_km: float):
    """Min/max/mean over 2 km and 6 km windows, computed on a 4x decimated DEM.

    Full-resolution window filters over 25 M cells are too slow and memory-hungry;
    relative relief and topographic position vary smoothly, so computing them on a
    260 m decimation and upsampling loses nothing that matters for a 65 m map.
    """
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter, zoom

    f = 4
    h, w = (dem.shape[0] // f) * f, (dem.shape[1] // f) * f
    small = dem[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
    cell_km = f / cells_per_km

    def radius(km: float) -> int:
        return max(1, int(round(km / cell_km / 2)))

    def up(a: np.ndarray) -> np.ndarray:
        out = zoom(a, (dem.shape[0] / a.shape[0], dem.shape[1] / a.shape[1]), order=1)
        return out[: dem.shape[0], : dem.shape[1]].astype(np.float32)

    r2 = radius(RELIEF_KM)
    relief = up(maximum_filter(small, size=2 * r2 + 1, mode="nearest")
                - minimum_filter(small, size=2 * r2 + 1, mode="nearest"))
    r6 = radius(TPI_KM)
    tpi = up(small - uniform_filter(small, size=2 * r6 + 1, mode="nearest"))
    return relief, tpi


def _require(cfg: dict, rel: str, step: str) -> None:
    """Fail with the command to run rather than a bare FileNotFoundError."""
    if not resolve(cfg, rel).exists():
        raise SystemExit(
            f"\nMissing {rel}.\nRun this step first:\n\n    {step}\n")


def build_features(cfg: dict | None = None, force: bool = False) -> dict:
    cfg = cfg or load_config()
    meta_path = resolve(cfg, "data/processed/features_meta.json")
    layer_dir = resolve(cfg, "data/processed/layers")
    if meta_path.exists() and not force and all(
            (layer_dir / f"{n}.npy").exists() for n in FEATURES):
        log.info("using cached feature stack")
        return json.loads(meta_path.read_text())

    ensure_dir(layer_dir)
    dem = np.load(resolve(cfg, "data/raw/dem.npy"), mmap_mode="r")
    meta = json.loads(resolve(cfg, "data/raw/dem_meta.json").read_text())
    dem_f = np.asarray(dem, dtype=np.float32)
    h, w = dem_f.shape
    dx, dy = meta["res_m_lon"], meta["res_m_lat"]
    log.info("computing covariates on %d x %d grid (%.0f m)", h, w, dy)

    def save(name: str, arr: np.ndarray) -> None:
        np.save(layer_dir / f"{name}.npy", arr.astype(np.float32))
        del arr

    # --- gradient-based terrain -------------------------------------------
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / (8 * dx)
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32) / (8 * dy)
    dzdx = _conv(dem_f, kx)
    dzdy = _conv(dem_f, ky)

    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    np.clip(slope, 0, 75, out=slope)
    save("slope_deg", slope)
    del slope

    aspect = np.arctan2(dzdx, dzdy)
    del dzdx, dzdy
    save("northness", np.cos(aspect))
    save("eastness", np.sin(aspect))
    del aspect

    # general (Laplacian) curvature, signed-log scaled: a hard clip would saturate
    # most of the state at the bound and turn the layer into a crude flag
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32) / (dx * dy)
    curv = _conv(dem_f, lap) * 1e4
    curv = np.sign(curv) * np.log1p(np.abs(curv))
    save("curvature", curv)
    del curv

    save("elevation_m", dem_f.astype(np.float32))

    cells_per_km = 1000.0 / dy
    relief, tpi = _decimated_windows(dem_f, cells_per_km)
    save("relief_2km_m", relief)
    save("tpi_6km_m", tpi)
    del relief, tpi, dem_f
    log.info("terrain layers done")

    # --- rainfall: IDW from the coarse sample lattice ----------------------
    from .common import idw_interpolate

    _require(cfg, "data/raw/dem_meta.json", "python -m src.fetch_terrain")
    _require(cfg, "data/raw/rainfall_grid.npz", "python -m src.fetch_climate")

    rain = np.load(resolve(cfg, "data/raw/rainfall_grid.npz"), allow_pickle=True)
    lats = meta["north"] - (np.arange(h) + 0.5) * meta["res_deg_lat"]
    lons = meta["west"] + (np.arange(w) + 0.5) * meta["res_deg_lon"]
    lon2d, lat2d = np.meshgrid(lons, lats)

    samples = rain["samples"] if "samples" in rain else None
    if samples is None:
        raise RuntimeError("rainfall samples missing — re-run src.fetch_climate")
    import pandas as pd

    samples = pd.DataFrame(samples, columns=["lat", "lon", "rain_annual_mm",
                                              "rain_monsoon_mm", "rain_rx1day_mm",
                                              "rain_heavy_days"])
    cols = ["rain_annual_mm", "rain_monsoon_mm", "rain_rx1day_mm", "rain_heavy_days"]

    # chunked IDW: 25 M query points would otherwise need several GB at once
    flat_lat, flat_lon = lat2d.ravel(), lon2d.ravel()
    chunk = 2_000_000
    parts = {c: [] for c in cols}
    for start in range(0, len(flat_lat), chunk):
        stop = min(start + chunk, len(flat_lat))
        interp = idw_interpolate(samples, flat_lat[start:stop], flat_lon[start:stop],
                                 cols, power=2.0, k=6)
        for c in cols:
            parts[c].append(interp[c].to_numpy(dtype=np.float32))
        log.info("rainfall IDW %d/%d", stop, len(flat_lat))
    for c in cols:
        save(c, np.concatenate(parts[c]).reshape(h, w))
    del parts, lat2d, lon2d, flat_lat, flat_lon

    # --- hydrography -------------------------------------------------------
    _require(cfg, "data/raw/hydro_grid.npz", "python -m src.fetch_hydro")

    hydro = np.load(resolve(cfg, "data/raw/hydro_grid.npz"), allow_pickle=True)
    save("dist_river_km", hydro["dist_river_km"].astype(np.float32))

    _require(cfg, "data/raw/road_grid.npz", "python -m src.fetch_roads")

    roads = np.load(resolve(cfg, "data/raw/road_grid.npz"), allow_pickle=True)
    save("dist_road_km", roads["dist_road_km"].astype(np.float32))

    meta.update({"features": FEATURES, "labels": FEATURE_LABELS,
                 "layer_dir": str(layer_dir.relative_to(resolve(cfg, '.')))})
    meta_path.write_text(json.dumps(meta, indent=2))

    for name in FEATURES:
        a = np.load(layer_dir / f"{name}.npy", mmap_mode="r")
        log.info("  %-18s %9.2f … %9.2f", name, float(a.min()), float(a.max()))
    log.info("feature stack complete")
    return meta


# --------------------------------------------------------------------------- #
# point sampling
# --------------------------------------------------------------------------- #
class FeatureStack:
    """Bilinear sampler over the covariate stack (layers read from .npy files)."""

    def __init__(self, layer_dir, meta: dict):
        self.dir = Path(layer_dir)
        self.layers = {n: np.load(self.dir / f"{n}.npy", mmap_mode="r")
                       for n in meta["features"]}
        self.meta = meta
        self.h, self.w = meta["shape"]
        self._mask = None

    def to_pixel(self, lat: np.ndarray, lon: np.ndarray):
        dlon, dlat = self.meta["res_deg_lon"], self.meta["res_deg_lat"]
        x = (lon - self.meta["west"]) / dlon - 0.5
        y = (self.meta["north"] - lat) / dlat - 0.5
        return x, y

    def row_col(self, lat: np.ndarray, lon: np.ndarray):
        x, y = self.to_pixel(np.asarray(lat, float), np.asarray(lon, float))
        return np.round(y).astype(int), np.round(x).astype(int)

    def sample(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        lat = np.atleast_1d(np.asarray(lat, float))
        lon = np.atleast_1d(np.asarray(lon, float))
        x, y = self.to_pixel(lat, lon)
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        out = np.full((len(x), len(self.meta["features"])), np.nan, dtype=np.float32)
        inside = (x0 >= 0) & (x0 < self.w - 1) & (y0 >= 0) & (y0 < self.h - 1)
        if not inside.any():
            return out
        xi, yi = x0[inside], y0[inside]
        fxi = (x - x0)[inside][:, None]
        fyi = (y - y0)[inside][:, None]
        for j, name in enumerate(self.meta["features"]):
            a = self.layers[name]
            # read only the 2x2 neighbourhoods needed for these points
            v00 = np.asarray(a[yi, xi], dtype=np.float32)[:, None]
            v01 = np.asarray(a[yi, xi + 1], dtype=np.float32)[:, None]
            v10 = np.asarray(a[yi + 1, xi], dtype=np.float32)[:, None]
            v11 = np.asarray(a[yi + 1, xi + 1], dtype=np.float32)[:, None]
            out[inside, j] = ((v00 * (1 - fxi) + v01 * fxi) * (1 - fyi)
                              + (v10 * (1 - fxi) + v11 * fxi) * fyi)[:, 0]
        return out

    def masked_cells(self, max_points: int | None = None, seed: int = 0):
        from .boundary import build_mask

        if self._mask is None:
            self._mask = build_mask()
        idx = np.flatnonzero(self._mask.ravel())
        if max_points and len(idx) > max_points:
            rng = np.random.default_rng(seed)
            idx = rng.choice(idx, size=max_points, replace=False)
            idx.sort()
        return idx


def load_stack(cfg: dict | None = None) -> FeatureStack:
    cfg = cfg or load_config()
    meta = build_features(cfg)
    layer_dir = resolve(cfg, "data/processed/layers")
    return FeatureStack(layer_dir, meta)


if __name__ == "__main__":
    build_features(force=True)
