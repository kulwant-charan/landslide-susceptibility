"""How much of a susceptibility score is an artefact of how negatives were drawn?

Presence–background designs differ wildly between papers, and the reported AUC
moves with the choice far more than it moves with the classifier. This script
trains the same model on the same events under four defensible background
designs and reports spatial-block AUC for each:

    uniform        background anywhere inside the state
    elevation      background matched to the events' elevation
    accessibility  elevation + distance-to-road matched (where surveyors could go)
    eligible       accessibility matching, restricted to slope >= 5 deg

Output: outputs/background_experiment.json + outputs/figures/background_designs.png
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import ensure_dir, load_config, log, resolve, save_json
from .inventory import DESIGNS, build_dataset
from .train import NON_FEATURE, build_models, score_fold, best_threshold


def run(cfg: dict | None = None) -> dict:
    from sklearn.model_selection import GroupKFold

    cfg = cfg or load_config()
    results = {}
    for design in DESIGNS:
        data = build_dataset(cfg, design=design)
        feats = [c for c in data.columns if c not in NON_FEATURE]
        X, y = data[feats].to_numpy(), data["label"].to_numpy()
        g = data["block_id"].to_numpy()

        rows = []
        for tr, te in GroupKFold(5).split(X, y, g):
            model = build_models(cfg)["xgboost"]
            model.fit(X[tr], y[tr])
            thr = best_threshold(y[tr], model.predict_proba(X[tr])[:, 1])
            rows.append(score_fold(y[te], model.predict_proba(X[te])[:, 1], thr))

        aucs = [r["roc_auc"] for r in rows]
        results[design] = {
            "roc_auc": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs)),
            "pr_auc": float(np.mean([r["pr_auc"] for r in rows])),
            "f1": float(np.mean([r["f1"] for r in rows])),
            "n_background": int((1 - y).sum()),
            "background_median_slope": float(data.loc[data.label == 0, "slope_deg"].median()),
            "background_median_elev": float(data.loc[data.label == 0, "elevation_m"].median()),
        }
        log.info("%-14s AUC %.3f (+/-%.3f)  median background slope %.1f deg",
                 design, results[design]["roc_auc"], results[design]["roc_auc_std"],
                 results[design]["background_median_slope"])

    save_json(results, resolve(cfg, "outputs/background_experiment.json"))
    _plot(cfg, results)
    return results


def _plot(cfg: dict, results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ensure_dir(resolve(cfg, cfg["outputs"]["figures_dir"]))
    names = list(results)
    vals = [results[n]["roc_auc"] for n in names]
    errs = [results[n]["roc_auc_std"] for n in names]

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    bars = ax.bar(names, vals, yerr=errs, capsize=4, color="#4575b4", width=0.55)
    bars[0].set_color("#d73027")
    for x, v in zip(range(len(names)), vals):
        ax.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("ROC-AUC (spatial block CV)")
    ax.set_xlabel("negative-sampling design")
    ax.set_title("The same events, the same model — only the background changes")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "background_designs.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
