"""Train and evaluate landslide-susceptibility classifiers.

Validation design (v2)
    1. Spatial block CV      — 5 folds over ~8 km blocks (the standard protocol)
    2. Leave-district-out CV — train without a whole district, test inside it;
                               the honest test of whether the map extrapolates
    3. 2023 event hindcast   — drop every event dated 2023 from training, then
                               ask whether the model ranks those unseen events
                               above background
    4. Model disagreement    — how much the three maps actually differ, which
                               accuracy metrics hide

Outputs
    outputs/models/<name>.joblib
    outputs/metrics.json
    outputs/figures/*.png
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd

from .common import ensure_dir, load_config, log, resolve, save_json
from .features import FEATURE_LABELS

warnings.filterwarnings("ignore", category=UserWarning)

TARGET = "label"
NON_FEATURE = {"lat", "lon", TARGET, "district", "year",
               "block_row", "block_col", "block_id"}


def build_models(cfg: dict) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rs = cfg["model"]["random_state"]
    n_est = cfg["model"]["n_estimators"]
    depth = cfg["model"]["max_depth"]
    lr = cfg["model"]["learning_rate"]
    return {
        "logistic_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                       random_state=rs)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=n_est, max_depth=None,
                                           min_samples_leaf=5, max_features="sqrt",
                                           class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=rs)),
        ]),
        "xgboost": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", __import__("xgboost").XGBClassifier(
                n_estimators=n_est, max_depth=depth, learning_rate=lr,
                subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
                min_child_weight=3, objective="binary:logistic", eval_metric="logloss",
                tree_method="hist", n_jobs=-1, random_state=rs)),
        ]),
    }


def best_threshold(y_true, p) -> float:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.05, 0.95, 37)
    scores = [f1_score(y_true, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def score_fold(y_true, p, threshold) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 f1_score, precision_score, recall_score, roc_auc_score)

    y_hat = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "brier": float(brier_score_loss(y_true, p)),
        "accuracy": float((y_hat == y_true).mean()),
        "threshold": float(threshold),
        "n": int(len(y_true)),
    }


def _summ(rows: list[dict]) -> dict:
    keys = ("roc_auc", "pr_auc", "f1", "precision", "recall", "brier", "accuracy")
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["roc_auc_std"] = float(np.std([r["roc_auc"] for r in rows]))
    out["f1_std"] = float(np.std([r["f1"] for r in rows]))
    out["folds"] = rows
    return out


# --------------------------------------------------------------------------- #
# 1. spatial block CV
# --------------------------------------------------------------------------- #
def spatial_cv(cfg, data, features) -> dict:
    from sklearn.model_selection import GroupKFold

    X, y = data[features].to_numpy(), data[TARGET].to_numpy()
    groups = data["block_id"].to_numpy()
    n_splits = min(cfg["model"]["cv_folds"], len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    results, oof = {}, {}
    for name in build_models(cfg):
        rows, oof_p = [], np.full(len(y), np.nan)
        for fold, (tr, te) in enumerate(gkf.split(X, y, groups), start=1):
            model = build_models(cfg)[name]
            model.fit(X[tr], y[tr])
            thr = best_threshold(y[tr], model.predict_proba(X[tr])[:, 1])
            p = model.predict_proba(X[te])[:, 1]
            oof_p[te] = p
            rows.append(score_fold(y[te], p, thr))
            log.info("%-20s block fold %d/%d  AUC %.3f  F1 %.3f", name, fold, n_splits,
                     rows[-1]["roc_auc"], rows[-1]["f1"])
        results[name] = _summ(rows)
        oof[name] = oof_p
    return results, oof


# --------------------------------------------------------------------------- #
# 2. leave-one-district-out
# --------------------------------------------------------------------------- #
def district_cv(cfg, data, features) -> dict:
    """Train on every district except one, test inside the held-out district."""
    X, y = data[features].to_numpy(), data[TARGET].to_numpy()
    districts = [d for d in data["district"].unique() if d not in ("background", "unknown")]
    out = {}
    for name in build_models(cfg):
        rows = []
        for d in districts:
            mask_pos = (data["district"] == d).to_numpy()
            # held-out district events + a proportional slice of background
            bg = data.index[data["district"] == "background"].to_numpy()
            rng = np.random.default_rng(abs(hash(d)) % (2 ** 32))
            n_bg = min(len(bg), int(mask_pos.sum() * 3))
            bg_sel = rng.choice(bg, size=n_bg, replace=False)
            te = np.zeros(len(data), dtype=bool)
            te[np.flatnonzero(mask_pos)] = True
            te[bg_sel] = True
            tr = ~te
            model = build_models(cfg)[name]
            model.fit(X[tr], y[tr])
            thr = best_threshold(y[tr], model.predict_proba(X[tr])[:, 1])
            p = model.predict_proba(X[te])[:, 1]
            row = score_fold(y[te], p, thr)
            row["district"] = d
            rows.append(row)
            log.info("%-20s held-out %-14s AUC %.3f  F1 %.3f  (n=%d)",
                     name, d, row["roc_auc"], row["f1"], row["n"])
        out[name] = _summ(rows)
        out[name]["per_district"] = rows
    return out


# --------------------------------------------------------------------------- #
# 3. unseen-year hindcast
# --------------------------------------------------------------------------- #
def temporal_holdout(cfg, data, features, year: int = 2023) -> dict:
    events = data[(data["label"] == 1) & (data["year"] == year)]
    if len(events) < 15:
        log.warning("only %d dated %d events — hindcast skipped", len(events), year)
        return {}

    # Background is split by spatial block, never row-wise: a test background cell
    # that also appeared in training would make the hindcast meaningless.
    bg = data[data["label"] == 0].copy()
    blocks = bg["block_id"].unique()
    rng_split = np.random.default_rng(7)
    test_blocks = set(rng_split.choice(blocks, size=max(1, int(len(blocks) * 0.2)),
                                       replace=False))
    bg_test = bg[bg["block_id"].isin(test_blocks)]
    bg_train = bg[~bg["block_id"].isin(test_blocks)]

    train = pd.concat([data[(data["label"] == 1) & (data["year"] != year)], bg_train])
    test = pd.concat([events, bg_test])

    X_tr, y_tr = train[features].to_numpy(), train[TARGET].to_numpy()
    X_te, y_te = test[features].to_numpy(), test[TARGET].to_numpy()

    out = {"n_events": int(len(events)), "year": year, "models": {}}
    for name in build_models(cfg):
        model = build_models(cfg)[name]
        model.fit(X_tr, y_tr)
        thr = best_threshold(y_tr, model.predict_proba(X_tr)[:, 1])
        p = model.predict_proba(X_te)[:, 1]
        row = score_fold(y_te, p, thr)

        # bootstrap CI on the AUC, since n is small
        rng = np.random.default_rng(0)
        aucs = []
        for _ in range(300):
            idx = rng.integers(0, len(y_te), len(y_te))
            if y_te[idx].min() == y_te[idx].max():
                continue
            from sklearn.metrics import roc_auc_score as _auc
            aucs.append(_auc(y_te[idx], p[idx]))
        row["roc_auc_ci"] = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
        out["models"][name] = row
        log.info("%-20s %d hindcast  AUC %.3f (95%% CI %.2f–%.2f)  n=%d",
                 name, year, row["roc_auc"], *row["roc_auc_ci"], row["n"])
    return out


# --------------------------------------------------------------------------- #
# 4. model disagreement on the map
# --------------------------------------------------------------------------- #
def model_disagreement(cfg, data, features, models, n_cells: int = 200_000) -> dict:
    from .features import load_stack

    stack = load_stack(cfg)
    cells = stack.masked_cells(max_points=n_cells, seed=1)
    w = stack.w
    rows, cols = np.divmod(cells, w)
    lat = stack.meta["north"] - (rows + 0.5) * stack.meta["res_deg_lat"]
    lon = stack.meta["west"] + (cols + 0.5) * stack.meta["res_deg_lon"]
    X = stack.sample(lat, lon)
    ok = np.isfinite(X).all(axis=1)
    X = X[ok]

    probs = {}
    for name, model in models.items():
        probs[name] = model.predict_proba(X)[:, 1]

    def classes(p):
        breaks = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
        return np.digitize(p, breaks)

    out = {"n_cells": int(len(X)), "pairs": {}}
    names = list(models)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ca, cb = classes(probs[a]), classes(probs[b])
            hi_a, hi_b = ca >= 3, cb >= 3
            out["pairs"][f"{a}__{b}"] = {
                "class_disagreement_pct": float((ca != cb).mean() * 100),
                "high_zone_jaccard": float((hi_a & hi_b).sum() / max(1, (hi_a | hi_b).sum())),
                "spearman": float(pd.Series(probs[a]).corr(pd.Series(probs[b]), method="spearman")),
            }
            log.info("%s vs %s: %.1f%% of cells differ in class, high-zone Jaccard %.2f",
                     a, b, out["pairs"][f"{a}__{b}"]["class_disagreement_pct"],
                     out["pairs"][f"{a}__{b}"]["high_zone_jaccard"])
    # ensemble spread: std of predicted probability across models
    out["ensemble_spread_mean"] = float(np.mean(np.std(np.stack(list(probs.values())), axis=0)))
    return out


# --------------------------------------------------------------------------- #
# figures / explanation
# --------------------------------------------------------------------------- #
def plot_curves(data, oof, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    y = data[TARGET].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, p in oof.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name.replace('_', ' ')} (AUC {np.trapezoid(tpr, fpr):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, lw=2, label=f"{name.replace('_', ' ')} (AP {np.mean(prec):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=.6)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="ROC — spatial block CV")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall — spatial block CV")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_pr_curves.png", dpi=200)
    plt.close(fig)


def plot_validation(cfg, spatial, district, temporal, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(spatial)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x = np.arange(len(names))
    w = 0.26
    for i, (label, res, color) in enumerate([
            ("Spatial block CV", spatial, "#4575b4"),
            ("Leave-district-out", district, "#d73027")]):
        vals = [res[n]["roc_auc"] for n in names]
        errs = [res[n]["roc_auc_std"] for n in names]
        axes[0].bar(x + (i - 0.5) * w, vals, w, yerr=errs, capsize=3, label=label, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    axes[0].set_ylim(0.4, 1.0)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Does the map extrapolate?")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=.25)

    if temporal.get("models"):
        vals = [temporal["models"][n]["roc_auc"] for n in names]
        lo = [temporal["models"][n]["roc_auc"] - temporal["models"][n]["roc_auc_ci"][0] for n in names]
        hi = [temporal["models"][n]["roc_auc_ci"][1] - temporal["models"][n]["roc_auc"] for n in names]
        axes[1].bar(x, vals, 0.45, yerr=[lo, hi], capsize=4, color="#4d9221")
        axes[1].axhline(0.5, ls=":", color="k", lw=1)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        axes[1].set_ylim(0.4, 1.0)
        axes[1].set_ylabel("ROC-AUC")
        axes[1].set_title(f"{temporal['year']} events never seen in training (n={temporal['n_events']})")
        axes[1].grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "validation_comparison.png", dpi=200)
    plt.close(fig)


def plot_disagreement(dis, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = list(dis["pairs"])
    vals = [dis["pairs"][p]["class_disagreement_pct"] for p in pairs]
    jac = [dis["pairs"][p]["high_zone_jaccard"] for p in pairs]

    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    y = np.arange(len(pairs))
    ax.barh(y - 0.18, vals, 0.34, color="#d73027", label="cells in a different class (%)")
    ax.barh(y + 0.18, [j * 100 for j in jac], 0.34, color="#4575b4",
            label="high-zone agreement (Jaccard, %)")
    ax.set_yticks(y)
    ax.set_yticklabels([p.replace("__", " vs ").replace("_", " ") for p in pairs], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("percent")
    ax.set_title("Models with similar accuracy produce different hazard maps")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "model_disagreement.png", dpi=200)
    plt.close(fig)


def shap_analysis(cfg, data, features, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    X, y = data[features].to_numpy(), data[TARGET].to_numpy()
    model = build_models(cfg)["xgboost"]
    model.fit(X, y)
    Xt = model.named_steps["impute"].transform(X)
    sv = shap.TreeExplainer(model.named_steps["clf"]).shap_values(Xt)
    labels = [FEATURE_LABELS.get(f, f) for f in features]

    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=labels, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    plt.figure()
    shap.summary_plot(sv, Xt, feature_names=labels, plot_type="bar", show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_importance.png", dpi=200, bbox_inches="tight")
    plt.close("all")

    imp = pd.DataFrame({"feature": features, "label": labels,
                        "mean_abs_shap": np.abs(sv).mean(axis=0)}
                       ).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(fig_dir.parent / "feature_importance.csv", index=False)
    return imp


def train_all(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    data = pd.read_csv(resolve(cfg, "data/processed/training_set.csv"))
    features = [c for c in data.columns if c not in NON_FEATURE]
    log.info("training: %d samples (%d positive), %d features", len(data),
             int(data[TARGET].sum()), len(features))

    models_dir = ensure_dir(resolve(cfg, cfg["outputs"]["models_dir"]))
    fig_dir = ensure_dir(resolve(cfg, cfg["outputs"]["figures_dir"]))

    spatial, oof = spatial_cv(cfg, data, features)
    district = district_cv(cfg, data, features)
    temporal = temporal_holdout(cfg, data, features, year=2023)

    plot_curves(data, oof, fig_dir)
    plot_validation(cfg, spatial, district, temporal, fig_dir)

    # final models on all samples
    final, thresholds = {}, {}
    X, y = data[features].to_numpy(), data[TARGET].to_numpy()
    for name, model in build_models(cfg).items():
        model.fit(X, y)
        thresholds[name] = best_threshold(y, model.predict_proba(X)[:, 1])
        joblib.dump({"model": model, "features": features, "threshold": thresholds[name]},
                    models_dir / f"{name}.joblib")
        final[name] = model

    dis = model_disagreement(cfg, data, features, final)
    plot_disagreement(dis, fig_dir)

    from .ablation import run as run_ablation
    abl = run_ablation(cfg)

    # the "terrain + rainfall only" model is shipped alongside the three main ones:
    # the dashboard shows it next to every prediction as a second opinion
    terr_feats = [f for f in features if f not in ("dist_road_km", "dist_river_km", "curvature")]
    terr = build_models(cfg)["xgboost"]
    terr.fit(data[terr_feats].to_numpy(), y)
    terr_p = terr.predict_proba(data[terr_feats].to_numpy())[:, 1]
    joblib.dump({"model": terr, "features": terr_feats, "threshold": 0.5,
                 "breaks": np.quantile(terr_p, [0.2, 0.4, 0.6, 0.8])},
                models_dir / "terrain_only.joblib")
    log.info("wrote terrain_only model (%d features)", len(terr_feats))

    best = max(spatial, key=lambda k: spatial[k]["roc_auc"])
    imp = shap_analysis(cfg, data, features, fig_dir)

    metrics = {
        "study_area": cfg["study_area"]["name"],
        "grid_m": round(float(json.loads(resolve(cfg, "data/processed/features_meta.json")
                                         .read_text())["res_m_lat"]), 1),
        "n_samples": int(len(data)),
        "n_positive": int(y.sum()),
        "n_features": len(features),
        "features": features,
        "inventory": {"events": int((data[TARGET] == 1).sum()),
                      "source": "GSI inventory (Chand et al., Mendeley 10.17632/mxpg845z62)"},
        "spatial_cv": {k: {kk: vv for kk, vv in v.items()} for k, v in spatial.items()},
        "district_cv": {k: {kk: vv for kk, vv in v.items()} for k, v in district.items()},
        "temporal_holdout": temporal,
        "disagreement": dis,
        "ablation": abl,
        "best_model": best,
        "best_threshold": thresholds[best],
        "thresholds": thresholds,
        "top_features": imp.head(8).to_dict(orient="records"),
    }
    save_json(metrics, resolve(cfg, "outputs/metrics.json"))
    log.info("best model by spatial CV: %s (AUC %.3f); district CV %.3f",
             best, spatial[best]["roc_auc"], district[best]["roc_auc"])
    return metrics


if __name__ == "__main__":
    train_all()
