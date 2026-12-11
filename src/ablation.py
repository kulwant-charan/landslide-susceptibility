"""Ablation: how much of the score comes from accessibility rather than terrain?

Distance to road, distance to river and curvature are all conditioned by human
activity — roads undercut slopes, and the GSI inventory is mapped where surveyors
could reach. This experiment re-trains the model with those layers progressively
removed and reports spatial-CV AUC for each configuration, so the share of the
score that is survey geography rather than physical susceptibility is explicit.

Output: outputs/ablation.json + outputs/figures/ablation.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import ensure_dir, load_config, log, resolve, save_json
from .train import NON_FEATURE, best_threshold, build_models, score_fold

CONFIGS = [
    ("full model", []),
    ("no road distance", ["dist_road_km"]),
    ("no road, no river", ["dist_road_km", "dist_river_km"]),
    ("terrain + rainfall only", ["dist_road_km", "dist_river_km", "curvature"]),
]


def run(cfg: dict | None = None) -> dict:
    from sklearn.model_selection import GroupKFold

    cfg = cfg or load_config()
    data = pd.read_csv(resolve(cfg, "data/processed/training_set.csv"))
    base = [c for c in data.columns if c not in NON_FEATURE]
    y = data["label"].to_numpy()
    g = data["block_id"].to_numpy()

    results = {}
    for label, drop in CONFIGS:
        feats = [c for c in base if c not in drop]
        rows = []
        for tr, te in GroupKFold(5).split(data, y, g):
            model = build_models(cfg)["xgboost"]
            model.fit(data.iloc[tr][feats].to_numpy(), y[tr])
            thr = best_threshold(y[tr], model.predict_proba(data.iloc[tr][feats].to_numpy())[:, 1])
            rows.append(score_fold(y[te],
                                   model.predict_proba(data.iloc[te][feats].to_numpy())[:, 1],
                                   thr))
        aucs = [r["roc_auc"] for r in rows]
        results[label] = {
            "dropped": drop,
            "features": len(feats),
            "roc_auc": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs)),
            "f1": float(np.mean([r["f1"] for r in rows])),
        }
        log.info("%-24s (%2d features) AUC %.3f", label, len(feats),
                 results[label]["roc_auc"])

    save_json(results, resolve(cfg, "outputs/ablation.json"))
    _plot(cfg, results)
    return results


def _plot(cfg: dict, results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ensure_dir(resolve(cfg, cfg["outputs"]["figures_dir"]))
    labels = list(results)
    vals = [results[k]["roc_auc"] for k in labels]
    errs = [results[k]["roc_auc_std"] for k in labels]
    colors = ["#d73027", "#f46d43", "#fdae61", "#4575b4"]

    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    ax.bar(labels, vals, yerr=errs, capsize=4, color=colors, width=0.58)
    for x, v in enumerate(vals):
        ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("ROC-AUC (spatial block CV)")
    ax.set_title("Accuracy that survives removing the accessibility proxies")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
