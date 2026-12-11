"""Interactive dashboard for the landslide susceptibility system (v2).

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import load_config, resolve  # noqa: E402
from src.features import FEATURE_LABELS, FeatureStack  # noqa: E402
from src.runtime_data import ensure_runtime_data  # noqa: E402

CLASS_NAMES = ["Very low", "Low", "Moderate", "High", "Very high"]
CLASS_COLORS = ["#1a9850", "#91cf60", "#fee08b", "#fc8d59", "#d73027"]

TOWNS = {
    # (latitude, longitude, district)
    "Shimla": (31.1048, 77.1734, "Shimla"),
    "Manali": (32.2396, 77.1887, "Kullu"),
    "Kullu": (31.9578, 77.1093, "Kullu"),
    "Mandi": (31.7080, 76.9319, "Mandi"),
    "Dharamshala": (32.2190, 76.3234, "Kangra"),
    "McLeod Ganj": (32.2427, 76.3197, "Kangra"),
    "Kangra": (32.0998, 76.2691, "Kangra"),
    "Palampur": (32.1109, 76.5363, "Kangra"),
    "Solan": (30.9045, 77.0967, "Solan"),
    "Baddi": (30.9578, 76.7914, "Solan"),
    "Kasauli": (30.8988, 76.9656, "Solan"),
    "Parwanoo": (30.8370, 76.9570, "Solan"),
    "Chamba": (32.5534, 76.1258, "Chamba"),
    "Dalhousie": (32.5380, 75.9700, "Chamba"),
    "Una": (31.4685, 76.2708, "Una"),
    "Hamirpur": (31.6817, 76.5219, "Hamirpur"),
    "Bilaspur": (31.3300, 76.7560, "Bilaspur"),
    "Sundernagar": (31.5300, 76.8880, "Mandi"),
    "Jogindernagar": (31.9860, 76.7890, "Mandi"),
    "Nahan": (30.5590, 77.2950, "Sirmaur"),
    "Paonta Sahib": (30.4368, 77.6246, "Sirmaur"),
    "Rampur": (31.4497, 77.6309, "Shimla"),
    "Rohru": (31.2039, 77.7546, "Shimla"),
    "Theog": (31.1185, 77.3575, "Shimla"),
    "Narkanda": (31.2660, 77.4540, "Shimla"),
    "Chail": (30.9660, 77.1980, "Solan"),
    "Reckong Peo": (31.5383, 78.2678, "Kinnaur"),
    "Kaza": (32.2260, 78.0700, "Lahaul and Spiti"),
    "Keylong": (32.5710, 77.0330, "Lahaul and Spiti"),
    "Udaipur": (32.7250, 76.6600, "Lahaul and Spiti"),
}


@st.cache_resource
def get_cfg():
    return load_config()


@st.cache_resource
def get_stack():
    cfg = get_cfg()
    meta = json.loads(resolve(cfg, "data/processed/features_meta.json").read_text())
    return FeatureStack(resolve(cfg, "data/processed/layers"), meta)


@st.cache_resource
def get_surface():
    """Load only what the UI needs — the full probability grid is 50 MB and the
    dashboard never displays it directly (the overlay PNG already holds it)."""
    path = resolve(get_cfg(), "outputs/susceptibility.npz")
    with np.load(path) as d:
        return {k: d[k] for k in ("klass", "breaks", "bounds", "res_m", "mask")}


@st.cache_resource
def get_model(name: str):
    cfg = get_cfg()
    return joblib.load(resolve(cfg, cfg["outputs"]["models_dir"]) / f"{name}.joblib")


@st.cache_resource
def get_explainer(name: str):
    """TreeExplainer for the tree models; the linear model gets its exact
    coefficient-times-standardised-value attribution instead."""
    import shap

    clf = get_model(name)["model"].named_steps["clf"]
    if name == "logistic_regression":
        return "linear", clf
    return "tree", shap.TreeExplainer(clf)


def shap_contributions(name: str, xf) -> "np.ndarray":
    """Per-feature contributions in log-odds, whatever the model family."""
    art = get_model(name)
    kind, obj = get_explainer(name)
    if kind == "linear":
        z = art["model"].named_steps["scale"].transform(xf)[0]
        return obj.coef_[0] * z
    sv = obj.shap_values(art["model"].named_steps["impute"].transform(xf))
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                      # (n_samples, n_features, n_classes)
        sv = sv[:, :, 1]
    return sv[0]


@st.cache_data
def get_model_breaks(name: str):
    """Quantile class breaks from that model's own probabilities, so “Very high”
    means the same thing whichever model is selected."""
    art = get_model(name)
    data = get_training()
    feats = art["features"]
    p = art["model"].predict_proba(data[feats].to_numpy())[:, 1]
    return np.quantile(p, [0.2, 0.4, 0.6, 0.8])


@st.cache_data
def town_table(model_name: str) -> pd.DataFrame:
    """Susceptibility at every major place, computed once per model."""
    art = get_model(model_name)
    feats = art["features"]
    names = list(TOWNS)
    lat = np.array([TOWNS[n][0] for n in names])
    lon = np.array([TOWNS[n][1] for n in names])
    X = stack.sample(lat, lon)
    idx = [stack.meta["features"].index(f) for f in feats]
    Xf = X[:, idx]
    ok = np.isfinite(Xf).all(axis=1)
    prob = np.full(len(names), np.nan)
    if ok.any():
        prob[ok] = art["model"].predict_proba(Xf[ok])[:, 1]
    breaks = get_model_breaks(model_name)
    klass = np.where(np.isfinite(prob), np.digitize(np.nan_to_num(prob), breaks) + 1, 0)
    # second opinion from the ablation model: no road, river or curvature.
    # Optional — an older build may not have it, and the page must still work.
    prob_t = np.full(len(names), np.nan)
    klass_t = np.zeros(len(names), dtype=int)
    try:
        terr = get_model("terrain_only")
        Xt = X[:, [stack.meta["features"].index(f) for f in terr["features"]]]
        ok_t = np.isfinite(Xt).all(axis=1)
        if ok_t.any():
            prob_t[ok_t] = terr["model"].predict_proba(Xt[ok_t])[:, 1]
        klass_t = np.where(np.isfinite(prob_t),
                           np.digitize(np.nan_to_num(prob_t), terr["breaks"]) + 1, 0)
    except FileNotFoundError:
        pass

    e = stack.meta["features"].index("elevation_m")
    sl = stack.meta["features"].index("slope_deg")
    rn = stack.meta["features"].index("rain_annual_mm")
    return pd.DataFrame({
        "place": names, "district": [TOWNS[n][2] for n in names],
        "lat": lat, "lon": lon, "prob": prob, "klass": klass,
        "prob_terrain": prob_t, "klass_terrain": klass_t,
        "elevation_m": X[:, e], "slope_deg": X[:, sl], "rain_annual_mm": X[:, rn],
    })


def town_popup(row) -> str:
    name = CLASS_NAMES[int(row["klass"]) - 1] if row["klass"] else "no data"
    colour = CLASS_COLORS[int(row["klass"]) - 1] if row["klass"] else "#888"
    return (
        f'<div style="font-family:system-ui,sans-serif;font-size:12px;line-height:1.45;'
        f'width:210px">'
        f'<div style="font-weight:700;font-size:13px">{row["place"]}</div>'
        f'<div style="color:#555">{row["district"]} district</div>'
        f'<div style="margin-top:6px"><span style="background:{colour};color:white;'
        f'padding:2px 7px;border-radius:9px;font-weight:600">{name}</span>'
        f'<span style="margin-left:6px;color:#333">p = {row["prob"]:.3f}</span></div>'
        f'<div style="margin-top:6px;color:#333">Elevation {row["elevation_m"]:,.0f} m · '
        f'slope {row["slope_deg"]:.1f}° · rain {row["rain_annual_mm"]:,.0f} mm/yr</div>'
        f'<div style="margin-top:7px;padding-top:6px;border-top:1px solid #ddd;color:#333">'
        f'Terrain and rainfall only: <b>{row["prob_terrain"]:.3f}</b> '
        f'({CLASS_NAMES[int(row["klass_terrain"]) - 1] if row["klass_terrain"] else "—"})<br>'
        f'<span style="color:#666;font-size:11px">excludes road and river proximity, which '
        f'partly reflect where landslides get reported</span></div></div>'
    )


@st.cache_data
def get_metrics():
    return json.loads(resolve(get_cfg(), "outputs/metrics.json").read_text())


@st.cache_data
def get_training():
    return pd.read_csv(resolve(get_cfg(), "data/processed/training_set.csv"))


@st.cache_data
def get_inventory():
    return pd.read_csv(resolve(get_cfg(), "data/raw/inventory.csv"))


st.set_page_config(page_title="Landslide susceptibility — Himachal Pradesh",
                   page_icon="⛰️", layout="wide")

# On a hosted copy the generated artefacts are not in git; fetch them first.
ensure_runtime_data()

cfg = get_cfg()
stack = get_stack()
surface = get_surface()
metrics = get_metrics()
best = metrics["best_model"]
bounds = [float(v) for v in surface["bounds"]]
res_m = float(surface["res_m"][0]) if "res_m" in surface else 0
blocks = metrics["spatial_cv"][best]
district = metrics["district_cv"][best]
temporal = metrics.get("temporal_holdout") or {}
ablation = metrics.get("ablation", {})

st.title("Landslide susceptibility — Himachal Pradesh")
st.caption(
    f"{metrics['n_positive']:,} mapped landslide records (GSI) · {metrics['n_features']} "
    f"environmental covariates · {res_m:.0f} m grid · {best.replace('_', ' ')} · "
    f"spatial-block ROC-AUC {blocks['roc_auc']:.3f}"
)

tab_map, tab_point, tab_val, tab_data = st.tabs(
    ["Susceptibility map", "Assess a location", "Validation", "Data & caveats"])

# --------------------------------------------------------------------------- #
with tab_map:
    c1, c2 = st.columns([3, 1])
    with c2:
        opacity = st.slider("Overlay opacity", 0.3, 1.0, 0.8, 0.05)
        show_places = st.checkbox("Show major places", value=True)
        show_events = st.checkbox("Show landslide records", value=False)
        shares = pd.Series({n: float((surface["klass"] == i + 1).sum()) for i, n in
                            enumerate(CLASS_NAMES)})
        shares = (shares / shares.sum() * 100).round(1)
        st.markdown("**Share of mapped area**")
        st.dataframe(shares.to_frame("%"), height=210)
        st.caption(
            "Classes are quantiles of the predicted surface, so each band is 20% of the "
            "mapped area by construction."
        )
    with c1:
        m = folium.Map(location=[(bounds[1] + bounds[3]) / 2, (bounds[0] + bounds[2]) / 2],
                       zoom_start=7, tiles="Esri.WorldShadedRelief", control_scale=True)
        folium.raster_layers.ImageOverlay(
            image=str(resolve(cfg, "outputs/overlay_rgba.png")),
            bounds=[[bounds[1], bounds[0]], [bounds[3], bounds[2]]],
            opacity=opacity, name="Susceptibility").add_to(m)
        if show_places:
            places = town_table(best)
            fg_places = folium.FeatureGroup(name=f"Major places ({len(places)})")
            for _, row in places.iterrows():
                if row["klass"] == 0:
                    continue
                folium.CircleMarker(
                    [row["lat"], row["lon"]], radius=5.5,
                    color="#1a1a1a", weight=1.2,
                    fill=True, fill_opacity=1.0,
                    fill_color=CLASS_COLORS[int(row["klass"]) - 1],
                    tooltip=f"{row['place']} — {CLASS_NAMES[int(row['klass']) - 1]}",
                    popup=folium.Popup(town_popup(row), max_width=245),
                ).add_to(fg_places)
            fg_places.add_to(m)
        if show_events:
            inv = get_inventory()
            fg = folium.FeatureGroup(name=f"Landslide records (n={len(inv):,})")
            for _, r in inv.iloc[::2].iterrows():
                folium.CircleMarker([r["lat"], r["lon"]], radius=1.6, color="#111",
                                    weight=0, fill=True, fill_opacity=.55).add_to(fg)
            fg.add_to(m)
        legend = "".join(
            f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0">'
            f'<span style="width:14px;height:10px;background:{c};display:inline-block"></span>'
            f'<span style="font-size:12px">{n}</span></div>'
            for n, c in zip(CLASS_NAMES, CLASS_COLORS))
        m.get_root().html.add_child(folium.Element(
            f'<div style="position:fixed;bottom:30px;left:30px;z-index:9999;background:white;'
            f'padding:8px 10px;border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3)">'
            f'<b style="font-size:12px">Susceptibility</b>{legend}</div>'))
        folium.LayerControl(collapsed=True).add_to(m)
        clk = st_folium(m, height=620, use_container_width=True,
                        returned_objects=["last_clicked"])
        if clk and clk.get("last_clicked"):
            pt = (round(clk["last_clicked"]["lat"], 4), round(clk["last_clicked"]["lng"], 4))
            st.session_state["clicked_loc"] = pt
        st.caption("Every pin is a major place — click it for its susceptibility. Clicking "
                   "anywhere else sends that point to “Assess a location”.")

        st.markdown("**Major places**")
        tbl = town_table(best).copy()
        tbl["place"] = tbl["place"]
        tbl["susceptibility"] = [CLASS_NAMES[int(k) - 1] if k else "—" for k in tbl["klass"]]
        tbl["probability"] = tbl["prob"].map(lambda v: f"{v:.3f}")
        tbl["terrain only"] = [f"{p:.2f} ({CLASS_NAMES[int(k) - 1]})" if k else "—"
                               for p, k in zip(tbl["prob_terrain"], tbl["klass_terrain"])]
        tbl = tbl.sort_values("prob", ascending=False)
        st.dataframe(tbl[["place", "district", "susceptibility", "probability", "terrain only"]],
                     hide_index=True, height=280)

# --------------------------------------------------------------------------- #
with tab_point:
    left, right = st.columns([1, 2])
    with left:
        clicked = st.session_state.get("clicked_loc")
        options = list(TOWNS) + (["From the map"] if clicked else []) + ["Custom coordinates"]
        town = st.selectbox("Pick a place", options)
        if town == "From the map" and clicked:
            lat, lon = clicked
            st.write(f"Clicked: **{lat:.4f}**, **{lon:.4f}**")
        elif town == "Custom coordinates":
            lat = st.number_input("Latitude", 30.2, 33.4,
                                  float(clicked[0]) if clicked else 31.10, 0.01, format="%.4f")
            lon = st.number_input("Longitude", 75.3, 79.2,
                                  float(clicked[1]) if clicked else 77.17, 0.01, format="%.4f")
        else:
            lat, lon = TOWNS[town][:2]
            st.write(f"Latitude **{lat:.4f}**, longitude **{lon:.4f}**")
        model_name = st.selectbox("Model", [best] + [m for m in metrics["spatial_cv"] if m != best],
                                  format_func=lambda s: s.replace("_", " "))
        st.button("Assess this location", type="primary", width="stretch")

    with right:
        in_area = (bounds[0] <= lon <= bounds[2]) and (bounds[1] <= lat <= bounds[3])
        art = get_model(model_name)
        x = stack.sample(np.array([lat]), np.array([lon]))
        if not in_area:
            st.warning("That point is outside the study area.")
        elif not np.isfinite(x).all():
            st.warning("No covariate data at this point (outside the mapped grid).")
        else:
            feats = art["features"]
            idx = [stack.meta["features"].index(f) for f in feats]
            xf = x[:, idx]
            prob = float(art["model"].predict_proba(xf)[0, 1])
            klass = int(np.digitize(prob, get_model_breaks(model_name))) + 1
            c1, c2, c3 = st.columns(3)
            c1.metric("Susceptibility", CLASS_NAMES[klass - 1])
            c2.metric("Probability", f"{prob:.3f}")
            c3.metric("Model", model_name.replace("_", " "))
            st.progress(min(max(prob, 0.0), 1.0))

            st.markdown("**Why this score** — factors pushing it up (red) or down (blue)")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                contrib = pd.Series(shap_contributions(model_name, xf),
                                    index=[FEATURE_LABELS.get(f, f) for f in feats])
                contrib = contrib.reindex(contrib.abs().sort_values().index).tail(9)
                fig, ax = plt.subplots(figsize=(6.4, 3.6))
                ax.barh(contrib.index, contrib.values,
                        color=["#d73027" if v > 0 else "#4575b4" for v in contrib])
                ax.axvline(0, color="k", lw=.8)
                ax.set_xlabel("SHAP value (log-odds)")
                ax.tick_params(labelsize=8)
                ax.grid(axis="x", alpha=.25)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            except Exception as exc:  # noqa: BLE001
                st.info(f"Explanation unavailable for this model ({exc}).")

            st.markdown("**Covariates here**")
            st.dataframe(pd.DataFrame({
                "factor": [FEATURE_LABELS.get(f, f) for f in feats],
                "value": [f"{v:,.2f}" for v in xf[0]]}), hide_index=True, height=380)

# --------------------------------------------------------------------------- #
with tab_val:
    st.markdown("#### Three ways of asking whether the map works")
    rows = []
    for name in metrics["spatial_cv"]:
        b = metrics["spatial_cv"][name]
        d = metrics["district_cv"][name]
        t = temporal.get("models", {}).get(name, {})
        rows.append({
            "Model": name.replace("_", " "),
            "Spatial block CV": f"{b['roc_auc']:.3f} ± {b['roc_auc_std']:.3f}",
            "Leave-district-out": f"{d['roc_auc']:.3f} ± {d['roc_auc_std']:.3f}",
            "2023 events (hindcast)": f"{t.get('roc_auc', float('nan')):.3f}",
            "F1 (block CV)": f"{b['f1']:.3f}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    c1.image(resolve(cfg, "outputs/figures/validation_comparison.png"), width="stretch")
    c2.image(resolve(cfg, "outputs/figures/ablation.png"), width="stretch")

    st.markdown("#### The same events, different backgrounds")
    c1, c2 = st.columns([1.2, 1])
    c1.image(resolve(cfg, "outputs/figures/background_designs.png"), width="stretch")
    if ablation:
        c2.markdown(
            "Removing the accessibility proxies changes the headline number more than "
            "changing the classifier does:\n\n"
            + "\n".join(f"- **{k}**: AUC {v['roc_auc']:.3f}" for k, v in ablation.items())
        )

    st.markdown("#### Do the models agree where it matters?")
    c1, c2 = st.columns([1.2, 1])
    c1.image(resolve(cfg, "outputs/figures/model_disagreement.png"), width="stretch")
    c2.image(resolve(cfg, "outputs/figures/roc_pr_curves.png"), width="stretch")

    st.markdown("#### What the model looks at")
    c1, c2 = st.columns([1.3, 1])
    c1.image(resolve(cfg, "outputs/figures/shap_beeswarm.png"), width="stretch")
    c2.image(resolve(cfg, "outputs/figures/shap_importance.png"), width="stretch")

# --------------------------------------------------------------------------- #
with tab_data:
    st.markdown("### Covariates")
    st.markdown(
        "**Terrain** — elevation, slope, aspect (northness/eastness), general curvature, "
        "relative relief over 2 km, topographic position over 6 km, derived from a "
        "SRTM/Copernicus composite at ~65 m.\n\n"
        "**Rainfall** — annual and monsoon (JJAS) totals, mean annual 1-day maximum and "
        "heavy-rain days ≥50 mm from ERA5, 2018–2023.\n\n"
        "**Accessibility** — distance to river and to major road, from OpenStreetMap. "
        "These are kept as covariates because both undercut slopes, but they also encode "
        "where surveyors could reach — the ablation panel shows how much that matters."
    )

    data = get_training()
    inv = get_inventory()
    st.markdown("### Inventory")
    st.write(
        f"{len(inv):,} Geological Survey of India landslide records inside the study area "
        f"({len(data[data.label == 1]):,} distinct grid cells after de-duplication), against "
        f"{len(data[data.label == 0]):,} pseudo-absences matched on elevation and road distance."
    )
    c1, c2 = st.columns(2)
    feats = [c for c in data.columns
             if c not in ("lat", "lon", "label", "district", "year",
                          "block_row", "block_col", "block_id")]
    pick = c1.selectbox("Factor", feats, index=feats.index("slope_deg"),
                        format_func=lambda f: FEATURE_LABELS.get(f, f))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    bins = np.histogram_bin_edges(data[pick], bins=40)
    ax.hist(data.loc[data.label == 0, pick], bins=bins, alpha=.55, label="background",
            color="#4575b4", density=True)
    ax.hist(data.loc[data.label == 1, pick], bins=bins, alpha=.55, label="landslide",
            color="#d73027", density=True)
    ax.set(xlabel=FEATURE_LABELS.get(pick, pick), ylabel="density")
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    fig.tight_layout()
    c2.pyplot(fig)
    plt.close(fig)

    st.markdown("### Limitations")
    st.markdown(
        "- **Survey geography.** The GSI inventory follows roads and settled valleys, so "
        "the model partly learns where landslides were mapped. The ablation quantifies this: "
        "removing road, river and curvature drops AUC from 0.969 to 0.840.\n"
        "- **Pseudo-absences, not verified stable ground.** Probabilities reflect the "
        "sampled prevalence, not an annual frequency.\n"
        "- **Static.** No rainfall-trigger or event timing; a susceptibility map says "
        "nothing about when.\n"
        "- **No lithology, soil or land cover.** Those are the next covariates worth adding.\n"
        "- **Not an operational warning system.** Academic decision-support prototype."
    )
