"""Map susceptibility over the whole state, clip to Himachal, classify zones.

v2 runs at ~65 m (25.3 M cells), so inference is streamed in row blocks and the
exports are written compactly: probability as scaled int16, class as uint8.

Outputs
    outputs/susceptibility.npz / .tif
    outputs/figures/susceptibility_map.png, susceptibility_classes.png
    outputs/figures/agreement_full_vs_terrain.png
    outputs/overlay_rgba.png            (downsampled for the web map)
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from .common import ensure_dir, load_config, log, resolve

CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
CLASS_COLORS = ["#1a9850", "#91cf60", "#fee08b", "#fc8d59", "#d73027"]
CLASS_BREAKS = [0.2, 0.4, 0.6, 0.8]
ROW_BLOCK = 400


def _predict_rows(model, layers, features, r0: int, r1: int) -> np.ndarray:
    X = np.stack([np.asarray(layers[f][r0:r1]).ravel() for f in features], axis=1)
    out = np.full(len(X), np.nan, dtype=np.float32)
    ok = np.isfinite(X).all(axis=1)
    if ok.any():
        out[ok] = model.predict_proba(X[ok])[:, 1]
    return out.reshape(r1 - r0, layers[features[0]].shape[1])


def predict_surface(cfg: dict, model_name: str | None = None, drop=(),
                    model_override=None, features_override=None) -> dict:
    from .boundary import build_mask
    from .features import load_stack

    stack = load_stack(cfg)
    meta = stack.meta
    h, w = meta["shape"]
    all_features = meta["features"]
    features = [f for f in all_features if f not in drop]

    if model_override is not None:
        model, thr = model_override, 0.5
        features = features_override
        model_name = model_name or "terrain_only"
    else:
        model_name = model_name or cfg.get("model", {}).get("selected", "xgboost")
        artifact = joblib.load(resolve(cfg, cfg["outputs"]["models_dir"]) / f"{model_name}.joblib")
        model, thr = artifact["model"], artifact["threshold"]

    prob = np.full((h, w), np.nan, dtype=np.float32)
    for r0 in range(0, h, ROW_BLOCK):
        r1 = min(r0 + ROW_BLOCK, h)
        prob[r0:r1] = _predict_rows(model, stack.layers, features, r0, r1)
        if r0 % (ROW_BLOCK * 5) == 0:
            log.info("inference %d/%d rows", r1, h)

    mask = build_mask(cfg) & np.isfinite(prob)
    prob = np.where(mask, prob, np.nan).astype(np.float32)

    sigma = float(cfg.get("model", {}).get("smooth_sigma", 0))
    if sigma > 0:
        from scipy.ndimage import gaussian_filter

        wgt = mask.astype(np.float32)
        num = gaussian_filter(np.nan_to_num(prob, nan=0.0) * wgt, sigma=sigma, mode="constant")
        den = gaussian_filter(wgt, sigma=sigma, mode="constant")
        prob = np.where(mask, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)

    breaks = np.nanquantile(prob, CLASS_BREAKS)
    klass = np.full((h, w), np.nan, dtype=np.float32)
    klass[mask] = np.digitize(prob[mask], breaks) + 1

    return {
        "prob": prob, "class": klass, "mask": mask,
        "breaks": [float(b) for b in breaks],
        "bounds": [meta["west"], meta["south"], meta["east"], meta["north"]],
        "res_m": round(float(meta["res_m_lat"]), 1),
        "n_cells_inside": int(mask.sum()),
        "mean_probability_inside": float(np.nanmean(prob)),
        "class_share": {CLASS_NAMES[i]: float((klass == i + 1).sum() / mask.sum() * 100)
                        for i in range(5)},
        "model": model_name, "features": features, "threshold": float(thr),
    }


def _write_map(cfg, out, path, title, figsize=(8.6, 7.0), points=True, dpi=200,
               kind="prob"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "sus", ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#a50026"])
    if kind == "class":
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(CLASS_COLORS)

    prob = out["prob"] if kind == "prob" else out["class"]
    bounds = out["bounds"]
    extent = [bounds[0], bounds[2], bounds[1], bounds[3]]
    step = max(1, int(round(max(out["prob"].shape) / 1500)))   # display downsample

    fig, ax = plt.subplots(figsize=figsize)
    if kind == "class":
        ax.imshow(np.ma.masked_invalid(prob[::step, ::step]), extent=extent,
                  cmap=cmap, vmin=0.5, vmax=5.5, interpolation="nearest")
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.5, 5.5)),
                          ax=ax, shrink=.8, ticks=[1, 2, 3, 4, 5])
        cb.ax.set_yticklabels(CLASS_NAMES)
        cb.set_label("Susceptibility class")
    else:
        vmax = float(np.nanpercentile(prob, 98)) or 1.0
        ax.imshow(np.ma.masked_invalid(prob[::step, ::step]), extent=extent,
                  cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,
                                                 norm=plt.Normalize(0, vmax)),
                          ax=ax, shrink=.8)
        cb.set_label("Susceptibility (probability)")
        ax.text(0.01, 0.985, f"colour saturates at the 98th percentile ({vmax:.2f})",
                transform=ax.transAxes, fontsize=6.5, va="top", color="#333")

    if points:
        inv = pd.read_csv(resolve(cfg, "data/raw/inventory.csv"))
        ax.scatter(inv["lon"], inv["lat"], s=1.2, c="black", alpha=.35, linewidths=0,
                   label=f"GSI landslide records (n={len(inv):,})")
        ax.legend(loc="lower left", fontsize=7, framealpha=.85, markerscale=4)

    ax.set(xlabel="Longitude", ylabel="Latitude", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _write_outputs(cfg: dict, out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig_dir = ensure_dir(resolve(cfg, cfg["outputs"]["figures_dir"]))
    out_dir = ensure_dir(resolve(cfg, "outputs"))
    prob, klass, mask = out["prob"], out["class"], out["mask"]
    bounds = out["bounds"]

    np.savez_compressed(out_dir / "susceptibility.npz",
                        prob=prob.astype(np.float16), klass=klass.astype(np.uint8),
                        mask=mask, breaks=np.array(out["breaks"]),
                        bounds=np.array(bounds), res_m=np.array([out["res_m"]]))

    # ---- GeoTIFF: probability scaled to int16 keeps the file shippable -------
    try:
        import rasterio
        from rasterio.transform import from_origin

        res_lon = (bounds[2] - bounds[0]) / prob.shape[1]
        res_lat = (bounds[3] - bounds[1]) / prob.shape[0]
        p16 = np.where(np.isfinite(prob), np.round(np.nan_to_num(prob) * 10000), -1).astype("int16")
        c8 = np.where(np.isfinite(klass), np.nan_to_num(klass), 0).astype("uint8")
        with rasterio.open(out_dir / "susceptibility.tif", "w", driver="GTiff",
                           height=prob.shape[0], width=prob.shape[1], count=2,
                           dtype="int16", crs="EPSG:4326",
                           transform=from_origin(bounds[0], bounds[3], res_lon, res_lat),
                           compress="deflate", predictor=2) as dst:
            dst.write(p16, 1)
            dst.write(c8.astype("int16"), 2)
            dst.set_band_description(1, "susceptibility_probability_x10000 (-1 = nodata)")
            dst.set_band_description(2, "susceptibility_class_1to5")
        log.info("wrote outputs/susceptibility.tif")
    except Exception as exc:  # noqa: BLE001
        log.warning("GeoTIFF export skipped: %s", exc)

    _write_map(cfg, out, fig_dir / "susceptibility_map.png",
               f"Landslide susceptibility — {cfg['study_area']['name']}")
    _write_map(cfg, out, fig_dir / "susceptibility_classes.png",
               "Susceptibility zones (quantile classes)", kind="class")

    # ---- web overlay, downsampled -------------------------------------------
    from PIL import Image
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "sus", ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#a50026"])
    step = max(1, int(round(max(prob.shape) / 1800)))
    small = prob[::step, ::step]
    rgba = (cmap(np.nan_to_num(small, nan=0.0)) * 255).astype(np.uint8)
    rgba[:, :, 3] = np.where(np.isfinite(small), 200, 0).astype(np.uint8)
    Image.fromarray(rgba).save(out_dir / "overlay_rgba.png")
    log.info("wrote overlay_rgba.png (%s)", rgba.shape)


def compare_full_vs_terrain(cfg: dict) -> None:
    """Map the full model against the terrain-only model — the ablation, drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ensure_dir(resolve(cfg, cfg["outputs"]["figures_dir"]))
    from sklearn.model_selection import train_test_split

    from .train import NON_FEATURE, build_models

    full = predict_surface(cfg)

    data = pd.read_csv(resolve(cfg, "data/processed/training_set.csv"))
    drop = {"dist_road_km", "dist_river_km", "curvature"}
    terr_feats = [c for c in data.columns if c not in NON_FEATURE and c not in drop]
    terr_model = build_models(cfg)["xgboost"]
    terr_model.fit(data[terr_feats].to_numpy(), data["label"].to_numpy())
    terr = predict_surface(cfg, model_name="terrain_only", model_override=terr_model,
                           features_override=terr_feats)

    bounds = full["bounds"]
    extent = [bounds[0], bounds[2], bounds[1], bounds[3]]
    step = max(1, int(round(max(full["prob"].shape) / 900)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True)
    for ax, out, title in zip(
            axes, (full, terr),
            ("Full model (road + river + curvature)",
             "Terrain and rainfall only")):
        im = ax.imshow(np.ma.masked_invalid(out["prob"][::step, ::step]), extent=extent,
                       cmap="RdYlGn_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    cb = fig.colorbar(im, ax=axes, shrink=.72)
    cb.set_label("Susceptibility (probability)")
    fig.suptitle("What the accessibility proxies add to the map", fontsize=12)
    fig.savefig(fig_dir / "agreement_full_vs_terrain.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    best = "xgboost"
    mp = resolve(cfg, "outputs/metrics.json")
    if mp.exists():
        best = json.loads(mp.read_text()).get("best_model", best)
    out = predict_surface(cfg, model_name=best)
    _write_outputs(cfg, out)
    out2 = {k: v for k, v in out.items() if k not in ("prob", "class", "mask")}
    json.dump(out2, open(resolve(cfg, "outputs/susceptibility_summary.json"), "w"), indent=2)
    log.info("inside %s: %d cells at %.0f m, mean probability %.3f",
             cfg["study_area"]["name"], out["n_cells_inside"], out["res_m"],
             out["mean_probability_inside"])
    log.info("class shares: %s", {k: f"{v:.1f}%" for k, v in out["class_share"].items()})
    compare_full_vs_terrain(cfg)


if __name__ == "__main__":
    main()
