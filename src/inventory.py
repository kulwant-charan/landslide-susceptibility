"""Landslide inventory and labelled samples.

Inventory (v2)
    Geological Survey of India inventory for Himachal Pradesh, distributed with
    Chand et al., "Geo-environmental landslide dataset for Himachal Pradesh"
    (Mendeley Data 10.17632/mxpg845z62, CC BY 4.0).
    6,539 records; 5,915 unique coordinates; district, material, movement and
    (for a subset) year are given.

    This is a mapped agency inventory rather than a media catalogue, so the
    reported-event bias of v1 is largely removed — though GSI mapping is itself
    concentrated along roads and inhabited valleys, which is reported honestly.

Negatives
    Pseudo-absences drawn from inside the state boundary, at least
    `min_absence_distance_km` from every mapped event, with a fixed seed.

    v2 offers two background designs, because the choice dominates the score:
      - `background: random`   — uniform over the state. Easy negatives: most of
        Himachal is high alpine terrain where GSI never mapped a landslide, so a
        model can score very highly without learning anything useful.
      - `background: elevation_matched` — importance-sampled so the background
        elevation distribution matches the events'. This is the target-group
        background idea from species distribution modelling, and it is the honest
        number to quote.

Outputs
    data/raw/inventory.csv            cleaned inventory
    data/processed/training_set.csv   labelled samples with covariates
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import ensure_dir, load_config, log, resolve

INVENTORY_COLUMNS = ["lat", "lon", "district", "material", "movement", "year"]


def load_inventory(cfg: dict, force: bool = False) -> pd.DataFrame:
    path = resolve(cfg, "data/raw/inventory.csv")
    if path.exists() and not force:
        log.info("using cached inventory: %s", path)
        return pd.read_csv(path)

    src = resolve(cfg, cfg["labels"]["gsi_inventory"])
    raw = pd.read_csv(src)
    inv = pd.DataFrame({
        "lat": pd.to_numeric(raw["latitude"], errors="coerce"),
        "lon": pd.to_numeric(raw["longitude"], errors="coerce"),
        "district": raw.get("district"),
        "material": raw.get("material"),
        "movement": raw.get("movement"),
        "year": pd.to_numeric(raw.get("year"), errors="coerce"),
    }).dropna(subset=["lat", "lon"])

    west, south, east, north = cfg["study_area"]["bbox"]
    inv = inv[inv["lat"].between(south, north) & inv["lon"].between(west, east)]
    inv = inv.drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)

    ensure_dir(path.parent)
    inv.to_csv(path, index=False)
    log.info("inventory: %d unique events in %s (%.0f%% dated, %s–%s)",
             len(inv), cfg["study_area"]["name"], 100 * inv["year"].notna().mean(),
             int(np.nanmin(inv["year"])), int(np.nanmax(inv["year"])))
    return inv


DESIGNS = ("uniform", "elevation", "accessibility", "eligible")


def make_training_set(cfg: dict, stack, inv: pd.DataFrame, seed: int = 42,
                      design: str = "eligible") -> pd.DataFrame:
    """Build labelled samples under one of four negative-sampling designs.

    uniform       background from anywhere inside the state
    elevation     background matched to the events' elevation distribution
    accessibility elevation + distance-to-road matched (survey reachability)
    eligible      accessibility matching, restricted to terrain where a landslide
                  is physically plausible (slope >= 5 degrees, below 5,500 m)
    """
    from scipy.spatial import cKDTree

    from .common import km_per_deg_lat, km_per_deg_lon

    feats = stack.meta["features"]
    rng = np.random.default_rng(seed)
    ratio = float(cfg["labels"].get("absences_ratio", 3.0))
    min_km = float(cfg["labels"].get("min_absence_distance_km", 1.0))

    # ---- positives, one per grid cell --------------------------------
    X_pos = stack.sample(inv["lat"].to_numpy(), inv["lon"].to_numpy())
    ok = np.isfinite(X_pos).all(axis=1)
    pos = inv[ok].reset_index(drop=True)
    X_pos = X_pos[ok]

    rows, cols = stack.row_col(pos["lat"].to_numpy(), pos["lon"].to_numpy())
    _, keep = np.unique(np.column_stack([rows, cols]), axis=0, return_index=True)
    keep = np.sort(keep)
    pos, X_pos = pos.iloc[keep].reset_index(drop=True), X_pos[keep]
    log.info("positives: %d unique grid cells", len(pos))

    # ---- pseudo-absences inside the state, away from every event ------
    cells = stack.masked_cells(seed=seed)          # valid cells inside Himachal
    w = stack.w
    a_rows, a_cols = np.divmod(cells, w)
    lat_abs = stack.meta["north"] - (a_rows + 0.5) * stack.meta["res_deg_lat"]
    lon_abs = stack.meta["west"] + (a_cols + 0.5) * stack.meta["res_deg_lon"]

    if design == "eligible":
        slope = np.asarray(stack.layers["slope_deg"][a_rows, a_cols], dtype=float)
        elev_all = np.asarray(stack.layers["elevation_m"][a_rows, a_cols], dtype=float)
        plausible = (slope >= 5.0) & (elev_all <= 5500.0)
        cells = cells[plausible]
        a_rows, a_cols = a_rows[plausible], a_cols[plausible]
        lat_abs = stack.meta["north"] - (a_rows + 0.5) * stack.meta["res_deg_lat"]
        lon_abs = stack.meta["west"] + (a_cols + 0.5) * stack.meta["res_deg_lon"]
        log.info("eligible terrain: %d candidate cells (slope>=5 deg, <=5500 m)",
                 len(cells))

    if design in ("elevation", "accessibility", "eligible"):
        # Match the background on elevation AND distance to road: both drive where
        # surveyors could reach, so leaving either unmatched lets the model learn
        # "was this mapped" instead of "is this unstable".
        weights = np.ones(len(cells), dtype=float)
        layers = (("elevation_m", 20),) if design == "elevation" else \
                 (("elevation_m", 20), ("dist_road_km", 10))
        for layer, n_bins in layers:
            cand = np.asarray(stack.layers[layer][a_rows, a_cols], dtype=float)
            pos_vals = X_pos[:, feats.index(layer)]
            edges = np.quantile(pos_vals, np.linspace(0, 1, n_bins + 1))
            edges[0], edges[-1] = -np.inf, np.inf
            pos_hist, _ = np.histogram(pos_vals, bins=edges)
            pos_share = pos_hist / pos_hist.sum()
            cand_bin = np.digitize(cand, edges[1:-1])
            cand_share = np.bincount(cand_bin, minlength=n_bins) / max(1, len(cand_bin))
            lift = pos_share / np.maximum(cand_share, 1e-9)
            weights *= np.clip(lift[cand_bin], 0, None)
        log.info("background design: elevation + road-distance matched")
    else:
        weights = None
        log.info("background design: uniform (no matching)")

    lat0 = float(np.mean(pos["lat"]))
    tree = cKDTree(np.column_stack([pos["lon"] * km_per_deg_lon(lat0),
                                    pos["lat"] * km_per_deg_lat()]))
    dist, _ = tree.query(np.column_stack([lon_abs * km_per_deg_lon(lat0),
                                          lat_abs * km_per_deg_lat()]))
    eligible = np.flatnonzero(dist >= min_km)
    n_abs = min(int(round(len(pos) * ratio)), len(eligible))
    if weights is not None:
        p_sel = weights[eligible]
        if p_sel.sum() <= 0:
            p_sel = None
        else:
            p_sel = p_sel / p_sel.sum()
        pick = rng.choice(eligible, size=n_abs, replace=False, p=p_sel)
    else:
        pick = rng.choice(eligible, size=n_abs, replace=False)
    lat_abs, lon_abs = lat_abs[pick], lon_abs[pick]
    X_abs = stack.sample(lat_abs, lon_abs)
    ok = np.isfinite(X_abs).all(axis=1)

    data = pd.DataFrame(np.vstack([X_pos, X_abs[ok]]), columns=feats)
    data.insert(0, "lon", np.concatenate([pos["lon"].to_numpy(), lon_abs[ok]]))
    data.insert(0, "lat", np.concatenate([pos["lat"].to_numpy(), lat_abs[ok]]))
    data["label"] = [1] * len(X_pos) + [0] * int(ok.sum())
    data["district"] = list(pos["district"].fillna("unknown")) + ["background"] * int(ok.sum())
    data["year"] = list(pos["year"]) + [np.nan] * int(ok.sum())

    px, py = stack.to_pixel(data["lat"].to_numpy(), data["lon"].to_numpy())
    block_cells = max(1, int(round(8000 / stack.meta["res_m_lat"])))   # ~8 km blocks
    data["block_row"] = (py // block_cells).astype(int)
    data["block_col"] = (px // block_cells).astype(int)
    data["block_id"] = data["block_row"] * 100_000 + data["block_col"]
    log.info("training set: %d rows (%d positive / %d absence), %d blocks of ~8 km",
             len(data), int(data.label.sum()), int((1 - data.label).sum()),
             data.block_id.nunique())
    return data


def build_dataset(cfg: dict | None = None, force: bool = False,
                  design: str | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    from .features import load_stack

    design = design or cfg["labels"].get("background", "eligible")
    suffix = "" if design == "eligible" else f"_{design}"
    out = resolve(cfg, f"data/processed/training_set{suffix}.csv")
    if out.exists() and not force:
        log.info("using cached training set: %s", out)
        return pd.read_csv(out)

    stack = load_stack(cfg)
    inv = load_inventory(cfg)
    data = make_training_set(cfg, stack, inv, seed=cfg["model"]["random_state"],
                             design=design)
    ensure_dir(out.parent)
    data.to_csv(out, index=False)
    return data


def build_all_designs(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    return {d: build_dataset(cfg, design=d) for d in DESIGNS}


if __name__ == "__main__":
    build_dataset(force=True)
