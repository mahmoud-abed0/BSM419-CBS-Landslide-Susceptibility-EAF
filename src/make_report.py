"""
Step 4 - Final report
Builds report/Final_Report.md from the real results in results/ (tables, numbers, figures),
then converts it to Word (.docx) and HTML if pandoc is installed.

Before running, fill in the settings below (your name, how you made the landslide inventory,
the numbers printed in the GEE console).
Run:  python src/make_report.py
"""
import json
import shutil
import subprocess
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import config, is_synthetic, warn_if_synthetic

# ── Fill these in ────────────────────────────────────────────────────────────
STUDENTS = [
    ("Mahmoud M H Abed", "2110205622"),
    ("Ahmad Shadab Nazari", "2110205502"),
    ("Faizullah Faizy", "2010205652"),
]
STUDENT = {"name": "; ".join(f"{n} ({i})" for n, i in STUDENTS), "id": ""}
COURSE = "BSM419 — Geographic Information Systems"
DEPARTMENT = "Department of Computer Engineering, Karabük University"
INSTRUCTOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
LABEL_SOURCE = "inventory"     # same as in the GEE script: 'inventory', 'manual' or 'candidates'
N_LANDSLIDES_MAPPED = 9015     # coseismic landslides inside the study area (tools/make_training_points.py)
N_PRESEISMIC = 883             # pre-existing landslides touching the study area
INVENTORY_REFERENCE = (
    "Yılmaz, A., Tanyas, H., Karabacak, F., Suzen, L., & Gorum, T. (2026). Comprehensive Inventory of Coseismic Landslides triggered by the 2023 Kahramanmaraş Earthquake Doublet, Türkiye (Version v2.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18532071")
N_VERIFIED = 3              # how many inventory landslides you checked yourself on the S2 images
GEE_LANDSLIDE_AREA_KM2 = 13.65 # total area of the coseismic landslides in the study area
# Map produced by the model chosen automatically (LightGBM), before switching to Random Forest:
AUTO_MODEL_MAP_PCT = {"very_low": 80.8, "very_high": 11.3}
# Google Earth Pro check of one landslide (Figure 3c): put the figure in results/figures/
GE_FIGURE = "Figure_3c_Final_Ready.png"
GE_POINT = "37.9806° N, 38.2636° E"
GE_DATES = ("11 July 2022", "22 August 2025")
# Web-app screenshots: save them in results/figures/ with these names (missing ones are skipped)
DSS_SCREENSHOTS = [
    ("dss_login.png", "Login page of the decision support system."),
    ("dss_map.png", "Main map view with the susceptibility layer, active faults and legend."),
    ("dss_point.png", "Point analysis: factor values and predicted landslide probability at a selected location."),
    ("dss_whatif.png", "What-if scenario: change in landslide probability after changing the earthquake shaking or rainfall."),
    ("dss_stats.png", "Area statistics: share of each susceptibility class and frequency-ratio validation."),
    ("dss_model.png", "Model page: test-set performance and the most influential factors."),
]
GEE_SCRIPT_LINK = "https://code.earthengine.google.com/9c8e42a0ce8d563c7feb33937d8ab51e"
GITHUB_LINK = "https://github.com/mahmoud-abed0/BSM419-CBS-Landslide-Susceptibility-EAF"   # e.g. "https://github.com/<user>/<repo>" (leave empty to leave it out)

R = config.RESULTS_DIR
FIG = "../results/figures/"    # figure paths relative to report/


def read_json(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def md_table(df, floatfmt=3, max_width=95):
    """Markdown pipe table. The dashes of the separator line are proportional to the longest text in
    each column, so pandoc gives wide columns to long text (no words broken over several lines)."""
    cols = list(df.columns)
    rows = [[f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
            for _, row in df.iterrows()]
    # each column starts at its natural width; if the table is wider than the page (~95 characters),
    # the columns with the most room are narrowed, never below their longest word, so words are not broken
    words = lambda t: [len(w) for w in str(t).split()] or [1]
    floor = [max(words(c) + [max(words(r[i])) for r in rows]) + 3 for i, c in enumerate(cols)]
    width = [max([len(str(c))] + [len(r[i]) for r in rows]) + 4 for i, c in enumerate(cols)]
    while sum(width) > max_width:
        room = [w - f for w, f in zip(width, floor)]
        if max(room) <= 0:
            break
        width[room.index(max(room))] -= 1
    sep = "|" + "|".join("-" * w for w in width) + "|"
    out = ["| " + " | ".join(str(c) for c in cols) + " |", sep]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def satellite_figures():
    """Turn the Sentinel-2 and inventory GEE exports (if present) into PNG figures for the report."""
    import rasterio
    made = {}

    def show_rgb(ax, path):
        with rasterio.open(path) as src:
            b = src.bounds
            ax.imshow(np.moveaxis(src.read([1, 2, 3]), 0, -1), extent=[b.left, b.right, b.bottom, b.top])
        ax.set_aspect(1 / np.cos(np.deg2rad((b.top + b.bottom) / 2)))
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")

    for key, path, title in [("before", config.S2_BEFORE, "before the earthquake (spring 2022)"),
                             ("after", config.S2_AFTER, "after the earthquake (spring 2023)")]:
        if path.exists():
            fig, ax = plt.subplots(figsize=(9, 7))
            show_rgb(ax, path)
            ax.set_title("Sentinel-2 true colour — " + title)
            fig.tight_layout()
            fig.savefig(config.FIG_DIR / f"s2_{key}.png", dpi=150)
            plt.close(fig)
            made[key] = f"s2_{key}.png"

    if config.INVENTORY_TIF.exists():
        with rasterio.open(config.INVENTORY_TIF) as src:
            inv = src.read(1)
            b = src.bounds
        fig, ax = plt.subplots(figsize=(9, 7))
        if config.S2_AFTER.exists():
            show_rgb(ax, config.S2_AFTER)
        ax.imshow(np.ma.masked_equal(inv, 0), cmap=matplotlib.colors.ListedColormap(["#ff00ff"]),
                  extent=[b.left, b.right, b.bottom, b.top], interpolation="nearest")
        ax.set_aspect(1 / np.cos(np.deg2rad((b.top + b.bottom) / 2)))
        ax.set_title("Landslide inventory (magenta) on the post-earthquake image")
        fig.tight_layout()
        fig.savefig(config.FIG_DIR / "landslide_inventory.png", dpi=150)
        plt.close(fig)
        made["inventory"] = "landslide_inventory.png"
    return made


def overview_figure():
    """Study-area map: inventory, training points, active faults and PGA (from gee_assets/)."""
    try:
        import geopandas as gpd
        import rasterio
        from rasterio.windows import from_bounds
    except ImportError:
        return None
    ga = config.ROOT / "gee_assets"
    inv_zip, pts_zip, pga_tif = ga / "Landslide_Inventory_EAF.zip", ga / "Training_Points_EAF.zip", \
        ga / "PGA_2023_Kahramanmaras.tif"
    if not (inv_zip.exists() and config.FAULTS_ZIP.exists()):
        return None
    lon0, lat0, lon1, lat1 = config.AOI_BOUNDS
    fig, ax = plt.subplots(figsize=(11, 7.5))
    if pga_tif.exists():
        with rasterio.open(pga_tif) as src:
            pga = src.read(1, window=from_bounds(lon0, lat0, lon1, lat1, src.transform))
        im = ax.imshow(pga, extent=[lon0, lon1, lat0, lat1], cmap="YlOrRd", alpha=0.55)
        fig.colorbar(im, ax=ax, shrink=0.7, label="PGA (%g), USGS ShakeMap (max of Mw 7.8 and Mw 7.5)")
    inv = gpd.read_file(f"zip://{inv_zip}")
    inv.representative_point().plot(ax=ax, color="k", markersize=0.3, alpha=0.6)
    faults = gpd.read_file(f"zip://{config.FAULTS_ZIP}").cx[lon0 - 0.3:lon1 + 0.3, lat0 - 0.3:lat1 + 0.3]
    faults.plot(ax=ax, color="red", linewidth=1.8)
    if pts_zip.exists():
        pts = gpd.read_file(f"zip://{pts_zip}")
        pts[pts.label == 1].plot(ax=ax, color="magenta", markersize=6, label="Landslide points (1)")
        pts[pts.label == 0].plot(ax=ax, color="#1a9850", markersize=6, label="Non-landslide points (0)")
    ax.plot([], [], color="red", label="Active faults (GEM)")
    ax.plot([], [], "k.", label=f"Coseismic landslides ({len(inv)})")
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians((lat0 + lat1) / 2)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Study area: landslide inventory, active faults and peak ground acceleration")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "study_area_overview.png", dpi=150)
    plt.close(fig)
    return "study_area_overview.png"


def main():
    config.ensure_dirs()
    warn_if_synthetic()
    data = read_json("data_summary.json")
    metrics = read_json("metrics.json")
    susc = read_json("susceptibility_summary.json")
    if not (data and metrics and susc):
        raise SystemExit("Run prepare_data.py, train_models.py and susceptibility_map.py first.")
    sat = satellite_figures()
    overview = overview_figure()

    best = metrics["best_model"]
    b2, b1 = metrics["round2"][best], metrics["round1"][best]
    imp = metrics["feature_importance"]
    top3 = [x["factor"] for x in imp[:3]]
    rank = {x["factor"]: i + 1 for i, x in enumerate(imp)}
    vif = pd.read_csv(R / "vif.csv")
    t1 = pd.read_csv(R / "metrics_round1_default.csv")
    t2 = pd.read_csv(R / "metrics_round2_pso.csv")
    show = ["Model", "Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC", "Kappa", "CV_AUC_mean"]
    short = {"Accuracy": "Acc.", "Precision": "Prec.", "Specificity": "Spec.", "CV_AUC_mean": "CV AUC"}
    stats = pd.DataFrame(susc["stats"])
    hv = stats.iloc[3:]["area_pct"].sum()
    hv_pts = stats.iloc[3:]["event_points_pct"].sum() if "event_points_pct" in stats else None
    s = metrics["pso_settings"]
    auto_best = metrics.get("auto_best_model", best)
    if metrics.get("selection_note") == "manual" and auto_best != best:
        ab = metrics["round2"][auto_best]
        selection_text = (f"The highest cross-validated AUC after PSO was obtained by **{auto_best}** "
                          f"(CV-AUC = {ab['CV_AUC_mean']:.4f}, test AUC = {ab['AUC']:.4f}). However, {auto_best} "
                          f"gives probabilities very close to 0 or 1, which produces a map with almost no intermediate "
                          f"classes. **{best}** was therefore chosen for mapping: its accuracy is almost the same "
                          f"(CV-AUC = {b2['CV_AUC_mean']:.4f}, test AUC = {b2['AUC']:.4f}), but averaging the votes of "
                          f"many independent trees gives a smoother, more interpretable susceptibility map and more "
                          f"meaningful what-if scenarios in the DSS.")
    else:
        selection_text = ("The final model was selected by the **highest cross-validated AUC after PSO** (not by "
                          "the test score, to avoid choosing a model that is lucky on one split).")
    ls_area = (f"{GEE_LANDSLIDE_AREA_KM2:.2f} km²" if GEE_LANDSLIDE_AREA_KM2
               else "[landslide area from the GEE console] km²")
    n_mapped = f"{N_LANDSLIDES_MAPPED:,}" if N_LANDSLIDES_MAPPED else "[number]"

    fr = stats["frequency_ratio"].tolist() if "frequency_ratio" in stats else []
    if fr and all(a is not None and b is not None and b >= a for a, b in zip(fr, fr[1:])):
        fr_sentence = ("The frequency ratio (share of landslide points ÷ share of area) increases steadily from "
                       "the Very Low to the Very High class, which shows that the map ranks the terrain "
                       "consistently with the observed landslides.")
    elif fr:
        fr_sentence = ("The frequency ratio is highest in the "
                       f"{stats.loc[stats['frequency_ratio'].idxmax(), 'class']} class; it does not increase "
                       "steadily across all classes, so the lower classes should be interpreted with care.")
    else:
        fr_sentence = ""

    inventory_text = {
        "manual": (f"The landslides were mapped **manually** by visual interpretation of the Sentinel-2 images. "
                   f"An automatic change-detection layer was used only as a guide: pixels whose NDVI dropped by "
                   f"more than 0.20 and whose visible reflectance rose by more than 0.03 between spring 2022 and "
                   f"spring 2023, on slopes steeper than 12°, outside built-up areas and cropland. Each candidate "
                   f"was checked by switching between the before and after images, and only fresh scars on "
                   f"slopes that were vegetated before the earthquake were digitised. In total **{n_mapped} "
                   f"landslide polygons** were mapped, covering **{ls_area}**."),
        "inventory": (f"The landslides were taken from the published polygon inventory of Yılmaz et al. (2026; Scientific Data, dataset v2.0.0 on Zenodo), "
                      f"which maps 20,270 coseismic landslides of the 2023 earthquake doublet as full-footprint "
                      f"polygons by expert visual interpretation of high-resolution (0.3 m) pre- and post-event aerial "
                      f"imagery, and, in a separate layer, landslides that existed before the earthquakes. The study area was "
                      f"placed where this inventory is densest: it contains **{n_mapped} coseismic landslides** "
                      f"covering **{ls_area}** (rock falls, debris and rock avalanches, earth slides and flows). "
                      f"{('The ' + str(N_VERIFIED) + ' largest inventory landslides were first checked visually on the 10 m Sentinel-2 before/after images (Figure 3b), and the largest of them on very-high-resolution Google Earth imagery (Figure 3c). ') if N_VERIFIED else '[Write here how many inventory landslides you checked visually on the Sentinel-2 images.] '}"
                      f"The automatic change-detection layer of the GEE script (NDVI loss > 0.20, brightness increase > 0.03, "
                      f"slope > 12°) was used as an additional visual check."),
        "candidates": (f"The landslides were detected **semi-automatically** by change detection between spring "
                       f"2022 and spring 2023 Sentinel-2 composites: NDVI loss greater than 0.20, visible "
                       f"reflectance increase greater than 0.03, slope steeper than 12°, outside built-up areas "
                       f"and cropland, and clusters of at least 6 pixels (600 m²). The detected area is "
                       f"**{ls_area}**. Because no manual verification was made, some false detections "
                       f"(e.g. forest clearing, quarries) may remain; see Section 7."),
    }[LABEL_SOURCE]

    feat_rows = pd.DataFrame([{"#": i + 1, "Factor": f, "Group": v[0], "Unit": v[1],
                               "Description": v[2], "Source": v[3]}
                              for i, (f, v) in enumerate(config.FEATURE_INFO.items())])
    param_rows = pd.DataFrame([{"Model": n,
                                "Optimised hyper-parameters": ", ".join(
                                    f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                                    for k, v in (metrics["round2"][n].get("best_params") or {}).items())}
                               for n in metrics["round2"]])
    stats_show = stats.rename(columns={"class": "Class", "range": "Probability range",
                                       "area_km2": "Area (km²)", "area_pct": "Area (%)",
                                       "event_points_pct": "Landslide points (%)",
                                       "frequency_ratio": "Frequency ratio"})
    imp_df = pd.DataFrame(imp)[["factor", "importance", "std"]].rename(
        columns={"factor": "Factor", "importance": "Mean AUC decrease", "std": "Std"})
    high_vif = data["high_vif_factors"]
    vif_text = (f"Factors with VIF > 10: **{', '.join(high_vif)}**. Factors derived from the same DEM "
                "(e.g. TWI and SPI, or elevation and rainfall, which increases with altitude) are naturally "
                "related. They were kept because tree-based models and regularised models are robust to "
                "multicollinearity, and the factor importance of related factors is interpreted together."
                if high_vif else "All factors have VIF < 10, so no factor was removed.")

    def fig(name, caption):
        return f"![{caption}]({FIG}{name})\n"   # pandoc turns the alt text into the caption

    # ── Google Earth check (Section 3.1) ──
    ge_text = ""
    if (config.FIG_DIR / GE_FIGURE).exists():
        ge_text = (f"The landslide shown in Figure 3c ({GE_POINT}) was also checked on very-high-resolution "
                   f"Google Earth Pro imagery from before ({GE_DATES[0]}) and after ({GE_DATES[1]}) the earthquakes. "
                   f"A large area of fresh, bright debris appears on the slope below the Adıyaman–Çelikhan road, "
                   f"where the 2022 image shows an undisturbed, partly vegetated hillside. This confirms that the "
                   f"inventory polygon at this location corresponds to a real slope failure triggered by the 2023 "
                   f"earthquakes and shows how close such landslides can be to important transport routes.\n\n"
                   + f"![]({FIG}{GE_FIGURE})\\\n")          # the caption is already inside the image

    # ── Google Earth Pro check of a sample of inventory landslides (Section 3.1 + Appendix) ──
    ver_text, ver_appendix = "", ""
    vpath = config.RESULTS_DIR / "verification_results.csv"
    if vpath.exists():
        v = pd.read_csv(vpath, dtype=str, sep=None, engine="python", encoding="utf-8-sig").fillna("")
        v.columns = [str(c).strip() for c in v.columns]
        low = {c.lower(): c for c in v.columns}
        for want in ["ID", "lat", "lon", "Type", "area_ha", "Before_image_date", "After_image_date", "Note"]:
            if want not in v.columns:
                v[want] = v[low[want.lower()]] if want.lower() in low else ""
        rcol = [c for c in v.columns if c.lower().startswith("result")][0]
        res = v[rcol].str.strip().str.lower()
        n, nc, npart, nn = len(v), int((res == "clear").sum()), int((res == "partial").sum()), \
            int((res == "not visible").sum())
        rf = v["Type"].str.contains("Rock_Fall")
        rf_clear, ot_clear = int((res[rf] == "clear").sum()), int((res[~rf] == "clear").sum())
        rf_word = "none" if rf_clear == 0 else f"only {rf_clear}"
        ver_text = (f"In addition, a spatially stratified random sample of 25 inventory landslides (larger than "
                    f"2,000 m², spread over the whole study area, random seed 42) was prepared, and {n} of them were "
                    f"checked on pre- and post-event Google Earth Pro imagery: **{nc} showed a clear new scar or deposit, {npart} a partial or "
                    f"uncertain change, and {nn} could not be confirmed**. {ot_clear} of the {int((~rf).sum())} sampled "
                    f"slides and avalanches showed a clear change, but {rf_word} of the {int(rf.sum())} rock "
                    f"falls: rock falls are mostly scattered boulders that could not be confirmed because of the image resolution, cliff shadows, missing images close to the event and "
                    f"colour differences between satellite sensors. \"Not confirmed\" therefore does not mean that "
                    f"the landslide does not exist; it shows that freely available imagery is not sufficient to map "
                    f"such small landslides, which supports the use of the published inventory mapped on 0.3 m aerial "
                    f"imagery. The full list is given in the Appendix.")
        tab = v[["ID", "lat", "lon", "Type", "area_ha", "Before_image_date", "After_image_date", rcol, "Note"]].rename(
            columns={"lat": "Lat (°N)", "lon": "Lon (°E)", "area_ha": "Area (ha)", "Before_image_date": "Before",
                     "After_image_date": "After", rcol: "Result"})
        tab["Type"] = tab["Type"].str.replace("Complex(Rock_Slide-Debris_Avalanche)", "Complex", regex=False) \
            .str.replace("_", " ")
        tab[["Before", "After"]] = tab[["Before", "After"]].replace("", "n/a")
        ver_appendix = ("\n## Appendix A. Visual verification of inventory landslides on Google Earth Pro\n\n"
                        + f"Spatially stratified random sample of 25 inventory landslides (seed 42); {n} were checked. The sample "
                        "can be opened in Google Earth Pro with `Verification_25_Landslides.kml`.\n\n"
                        + md_table(tab, max_width=150) + "\n")

    # ── Web-app screenshots (Section 6.2) ──
    shots = [(f, c) for f, c in DSS_SCREENSHOTS if (config.FIG_DIR / f).exists()]
    dss_text = "\n".join(fig(f, f"Figure {16 + i}. {c}") for i, (f, c) in enumerate(shots)) if shots else \
        "*[Insert screenshots of the running web application here.]*"

    # ── Discussion (Section 7) ──
    disc = []
    if metrics.get("selection_note") == "manual" and auto_best != best:
        ab = metrics["round2"][auto_best]
        disc.append(
            f"**Choice of model for mapping.** {auto_best} reached the highest cross-validated AUC after PSO "
            f"({ab['CV_AUC_mean']:.3f}; test AUC {ab['AUC']:.3f}), but its predicted probabilities were concentrated "
            f"near 0 and 1: its map placed {AUTO_MODEL_MAP_PCT['very_low']} % of the area in the Very Low class and "
            f"{AUTO_MODEL_MAP_PCT['very_high']} % in the Very High class, with almost nothing in between. {best} was "
            f"only slightly less accurate (CV-AUC {b2['CV_AUC_mean']:.3f}; test AUC {b2['AUC']:.3f}) and, because it "
            f"averages the votes of many independent trees, it produced a smoother and more interpretable map"
            + (f": the High and Very High classes cover {hv:.1f} % of the study area but contain {hv_pts:.1f} % of "
               f"the landslide points" if hv_pts is not None else "")
            + (f", and the frequency ratio rises from {fr[0]:.2f} (Very Low) to {fr[-1]:.2f} (Very High)" if fr else "")
            + ". For a decision support system, a map with meaningful intermediate classes is more useful than a "
              f"nearly binary one, so {best} was used.")
    disc.append(
        f"**Effect of PSO.** PSO changed the {best} model only slightly (CV-AUC from {b1['CV_AUC_mean']:.3f} to "
        f"{b2['CV_AUC_mean']:.3f}; test AUC from {b1['AUC']:.3f} to {b2['AUC']:.3f}). With default parameters the "
        f"tree-based models already perform very well on this data set, so the main benefit of PSO is a more "
        f"stable model rather than a large gain in accuracy.")
    elev_txt = ""
    if config.DATASET_CSV.exists():
        dd = pd.read_csv(config.DATASET_CSV)
        if {"elevation", "label"} <= set(dd.columns):
            m1, m0 = dd.loc[dd.label == 1, "elevation"].median(), dd.loc[dd.label == 0, "elevation"].median()
            elev_txt = f" (median elevation {m1:,.0f} m at landslide points against {m0:,.0f} m at non-landslide points)"
    disc.append(
        f"**Factor importance.** {(', '.join(top3[:-1]) + ' and ' + top3[-1]).capitalize()} were the most important factors."
        + (f" The high importance of elevation should be interpreted with care: landslides are concentrated in "
           f"the deep valleys cut along the East Anatolian Fault{elev_txt}, so elevation partly acts as a proxy for "
           f"the fault valley." if "elevation" in top3 else "")
        + f" PGA ranked {rank.get('pga', '-')} of 15, not because shaking is unimportant, but because the ShakeMap "
          f"grid (~1 km) is very smooth and almost the whole study area experienced strong shaking, so PGA varies "
          f"little between nearby landslide and non-landslide points; the landslides follow the steep valleys "
          f"around the faults more closely than the PGA maximum (Figure 0).")
    disc.append("**No-data areas.** Pixels where at least one factor has no value, mainly water bodies "
                "(reservoirs), were not classified and appear grey on the map.")
    discussion_text = "\n\n".join(disc) + "\n\n**Limitations:**\n"

    github_line = f"\\\n**GitHub repository:** <{GITHUB_LINK}>" if GITHUB_LINK else ""

    demo_warning = ("> ⚠️ **SYNTHETIC DEMO DATA — THESE ARE NOT REAL RESULTS. DO NOT SUBMIT.** "
                    "Replace `data/raw/` with your Google Earth Engine exports and run the pipeline again.\n\n"
                    if is_synthetic() else "")

    md = f"""{demo_warning}# FINAL PROJECT REPORT

**{COURSE}**\\
**{DEPARTMENT}**\\
**Instructor:** {INSTRUCTOR}\\
**Students:** {STUDENT['name']}\\
**Date:** {date.today():%d %B %Y}{github_line}

**Project title:** {config.PROJECT_TITLE}

---

## 1. Project Goal

Large earthquakes in mountainous regions trigger landslides that block roads and rivers, bury
villages and slow down rescue operations. The 6 February 2023 Kahramanmaraş earthquakes ruptured the
East Anatolian Fault through steep, mountainous terrain and triggered a large number of landslides.
The goal of this project is to build an integrated GIS and machine-learning framework that
(i) maps the landslides triggered by the earthquakes from satellite images, (ii) learns the relationship
between landslide occurrence and 15 topographic, hydrological, seismic, climatic and environmental
conditioning factors, (iii) produces an earthquake-triggered landslide susceptibility map, and
(iv) delivers the result through a web-based decision support system (DSS) for planners, road
authorities and emergency managers.

## 2. Study Area & Incident

### 2.1 Study area
- **Location:** {config.STUDY_AREA}
- **Extent:** {config.AOI_BOUNDS[1]}°–{config.AOI_BOUNDS[3]}° N, {config.AOI_BOUNDS[0]}°–{config.AOI_BOUNDS[2]}° E
  (≈ {susc['total_area_km2']:.0f} km² of land analysed)
- **Setting:** mountainous terrain of the Southeast Taurus range crossed by several strands of the
  East Anatolian Fault, with steep slopes, deep valleys and strong earthquake shaking in 2023
  (ShakeMap PGA in the study area ranges from about 12 to 80 %g).

{fig(overview, 'Figure 0. Study area with the coseismic landslide inventory, training points, active faults and peak ground acceleration.') if overview else ''}

### 2.2 Incident
The project uses the **{config.EVENT}**. Two main shocks struck about nine hours apart and caused
very strong ground shaking along several hundred kilometres of the East Anatolian Fault system.
The dates used in the satellite analysis are:

| Period | Dates | Use |
|---|---|---|
| Before the earthquake | 1 Apr – 30 Jun 2022 | Sentinel-2 reference image, pre-event NDVI |
| Earthquakes | 6 Feb 2023 | Mw 7.8 and Mw 7.5 main shocks (USGS ShakeMap PGA) |
| After the earthquake | 1 Apr – 30 Jun 2023 | Sentinel-2 image for landslide mapping |

The before and after images were taken in the **same season** of consecutive years, so that seasonal
vegetation changes are not mistaken for landslides.

### 2.3 Satellite imagery (Google Earth Engine)
All satellite processing was done in Google Earth Engine (GEE). Script: <{GEE_SCRIPT_LINK}> (the script uses private assets — faults, PGA and the landslide inventory — and is provided to document the processing steps).

{fig(sat['before'], 'Figure 1. Sentinel-2 RGB image before the earthquake.') if 'before' in sat else '*[Figure 1: run the GEE export S2_RGB_Before_Earthquake and re-run this script]*'}
{fig(sat['after'], 'Figure 2. Sentinel-2 RGB image after the earthquake.') if 'after' in sat else '*[Figure 2: run the GEE export S2_RGB_After_Earthquake and re-run this script]*'}

## 3. Data Preparation

### 3.1 Landslide inventory
{inventory_text}

{fig(sat['inventory'], 'Figure 3. Landslide inventory used in this study.') if 'inventory' in sat else ''}
{fig('before_after_landslides.png', 'Figure 3b. Sentinel-2 images before (spring 2022) and after (spring 2023) the earthquakes at three of the largest inventory landslides.') if (config.FIG_DIR / 'before_after_landslides.png').exists() else ''}
{ge_text}

{ver_text}

### 3.2 Label preparation
{('The training points were prepared in Python (tools/make_training_points.py, seed 42): **one random point inside each of 600 randomly chosen landslides**, so that one large landslide cannot contribute many near-identical points, and 700 random points located **more than 200 m from any coseismic or pre-existing landslide** (' + str(N_PRESEISMIC) + ' pre-existing landslides were excluded as well). In GEE the 15 factors were extracted at every point and the first 500 valid points of each class were kept.' if LABEL_SOURCE == 'inventory' else 'A balanced set of sample points was drawn with stratified random sampling in GEE (seed 42, 30 m grid). Non-landslide points were taken at least 200 m away from any mapped landslide, so that the edges of landslides are not labelled as stable ground.')}

| Category | Points | Label | Source |
|---|---|---|---|
| Landslide | {data['n_pos']} | 1 | {'One random point inside each sampled landslide' if LABEL_SOURCE == 'inventory' else 'Pixels inside the landslide inventory'} |
| Non-landslide | {data['n_neg']} | 0 | Random land points > 200 m from any landslide |

After removing {data['dropped_missing']} points with missing values and {data['dropped_duplicates']}
duplicates, **{data['n_points']} points** remained. They were saved as `Inputs.txt`
({data['n_points']} rows × 15 factors) and `Label.txt` (1 = landslide, 0 = non-landslide).

{fig('sample_points.png', 'Figure 4. Location of the landslide and non-landslide sample points.')}

### 3.3 Landslide conditioning factors (15)
The factors were chosen from the landslide susceptibility literature. Two **seismic factors** make
this an earthquake-specific model: the **distance to active faults** (GEM Global Active Faults
Database) and the **peak ground acceleration (PGA)** recorded in the USGS ShakeMaps of the two main
shocks (the larger value of the two at every pixel). All layers were resampled to a common 30 m grid in GEE.

{md_table(feat_rows)}

{fig('factor_boxplots.png', 'Figure 5. Distribution of each factor at landslide and non-landslide points.')}

### 3.4 Multicollinearity analysis
Pearson correlation and the Variance Inflation Factor (VIF) were calculated. The highest VIF was
**{data['max_vif']['VIF']:.2f} ({data['max_vif']['factor']})**. {vif_text}

{md_table(vif[['factor', 'VIF', 'tolerance']].rename(columns={'factor': 'Factor', 'tolerance': 'Tolerance'}))}

{fig('correlation_matrix.png', 'Figure 6. Pearson correlation matrix of the 15 factors.')}

## 4. Model Development, Training & Testing

### 4.1 Training strategy
- **Split:** {metrics['split']['train']} points for training (70 %) and {metrics['split']['test']} for testing (30 %),
  stratified so both sets keep the 50/50 class balance (random seed 42).
- **Pre-processing:** numeric factors standardised (z-score) and land cover one-hot encoded for the
  Logistic Regression, SVM and MLP models; tree models use the raw values.
- **Validation:** {config.CV_FOLDS}-fold stratified cross-validation on the training set; the test set is
  used only once, for the final evaluation.
- **Metrics:** Accuracy, Precision, Recall (sensitivity), Specificity, F1-score, Cohen's Kappa and the
  area under the ROC curve (AUC).

### 4.2 Classifiers
Six classifiers from different families were compared: **Logistic Regression** (linear baseline),
**Support Vector Machine** (RBF kernel, Platt-calibrated probabilities), **Random Forest** (bagging),
**XGBoost** and **LightGBM** (gradient boosting), and a **Multilayer Perceptron** (artificial neural network).

### 4.3 Round 1 — default parameters
{md_table(t1[show].rename(columns=short))}

*Acc. = accuracy, Prec. = precision, Spec. = specificity, CV AUC = mean 5-fold cross-validated AUC on the training set.*

{fig('roc_round1_default.png', 'Figure 7. ROC curves of the six models with default parameters.')}

### 4.4 Round 2 — hyper-parameters optimised with Particle Swarm Optimization (PSO)
PSO (Kennedy & Eberhart, 1995) is a population-based metaheuristic inspired by bird flocking. Each
particle is one candidate set of hyper-parameters. At every iteration a particle's velocity is updated
towards its own best position and the best position of the whole swarm:

v ← w·v + c₁·r₁·(pbest − x) + c₂·r₂·(gbest − x),  x ← x + v

Settings: {s['particles']} particles, {s['iterations']} iterations, inertia weight w decreasing linearly
from 0.9 to 0.4, c₁ = c₂ = 1.5. The fitness function was the **{s['objective']}**, so the test set
was never seen during optimisation. Learning rates, C and gamma were searched on a log scale.

{md_table(param_rows)}

{md_table(t2[show].rename(columns=short))}

{fig('pso_convergence.png', 'Figure 8. PSO convergence (best cross-validated AUC per iteration).')}
{fig('roc_round2_pso.png', 'Figure 9. ROC curves of the PSO-optimised models.')}
{fig('confusion_matrices_round2.png', 'Figure 10. Confusion matrices of the PSO-optimised models on the test set.')}

### 4.5 Model comparison & selection
{fig('model_comparison.png', 'Figure 11. Test AUC and accuracy before and after PSO optimisation.')}

{selection_text} The selected model is **{best}**:
cross-validated AUC = {b2['CV_AUC_mean']:.4f} ± {b2['CV_AUC_std']:.4f}, test AUC = {b2['AUC']:.4f},
accuracy = {b2['Accuracy']:.4f}, F1 = {b2['F1']:.4f} and Kappa = {b2['Kappa']:.4f}
(default parameters: test AUC = {b1['AUC']:.4f}, accuracy = {b1['Accuracy']:.4f}).

### 4.6 Factor importance
Permutation importance measures how much the test AUC of the selected model drops when one factor is
randomly shuffled. The three most influential factors are **{', '.join(top3)}**. The seismic factors
rank **{rank.get('pga', '-')}** (PGA) and **{rank.get('dist_fault', '-')}** (distance to fault) out of 15.

{md_table(imp_df, 4)}

{fig('feature_importance.png', 'Figure 12. Permutation importance of the 15 factors.')}

## 5. Landslide Susceptibility Mapping

### 5.1 Methodology
The 15 factors were exported from GEE as one 15-band GeoTIFF (30 m). The selected {best} model was
applied to every land pixel to obtain the probability of landslide occurrence (0–1). The probabilities
were grouped into five classes with **Jenks natural breaks**. The final map layout (Figure 13b), with a
hillshade, the active faults and the landslide inventory, was prepared in Python (rasterio, geopandas and
matplotlib; `tools/map_layout.py`). The probability and class rasters (`results/maps/*.tif`) are standard
GeoTIFFs with an embedded colour table and can be opened directly in ArcGIS or QGIS.

### 5.2 Output
{fig('susceptibility_map_classes.png', 'Figure 13. Earthquake-triggered landslide susceptibility map (five classes).')}
{fig('susceptibility_map_layout.png', 'Figure 13b. Final landslide susceptibility map layout with active faults and the coseismic landslide inventory.') if (config.FIG_DIR / 'susceptibility_map_layout.png').exists() else ''}
{fig('susceptibility_map_probability.png', 'Figure 14. Landslide probability map.')}

### 5.3 Class distribution and validation
{md_table(stats_show, 3)}

**{hv:.1f} %** of the study area falls into the High and Very High classes{f', and these classes contain **{hv_pts:.1f} %** of the landslide points' if hv_pts is not None else ''}.
{fr_sentence}

{fig('class_area_vs_events.png', 'Figure 15. Area of each class compared with the share of landslide points.')}

## 6. Decision Support System (Web-Based GIS)

### 6.1 Architecture
- **Back end:** Python Flask REST API that loads the trained model (joblib) and reads the 15-band
  factor GeoTIFF with rasterio.
- **Front end:** HTML/CSS/JavaScript with Leaflet; the susceptibility layer is served as a Web Mercator
  image overlay on OpenStreetMap or satellite base maps, together with the active fault lines.
- **Security:** user accounts with salted password hashes (Werkzeug), session cookie signed with a
  secret key read from an environment variable, login required for every page and API call.

### 6.2 Key features
1. Interactive landslide susceptibility map with adjustable opacity, legend and active-fault layer.
2. **Point analysis:** clicking any location returns the 15 factor values at that pixel, the predicted
   landslide probability and the susceptibility class — useful to check a road section, a village or a
   planned building site.
3. **What-if scenarios:** the user can change the earthquake shaking (PGA 0–200 %), the mean annual
   rainfall (50–200 %) or the land cover (e.g. forest → bare ground after a wildfire) and immediately
   see the new landslide probability.
4. Area statistics per class and the frequency-ratio validation.
5. Model performance page with the round 1 / round 2 comparison and factor importance.

{dss_text}

## 7. Discussion & Limitations

{discussion_text}
- **Inventory:** {('the published inventory is used as ground truth; its completeness depends on the imagery used by its authors.' if LABEL_SOURCE == 'inventory' else 'optical images cannot show landslides under cloud, in deep shadow or under forest canopy, and small landslides are missed. ' + ('Manual checking reduced false detections, but the inventory is still likely incomplete.' if LABEL_SOURCE == 'manual' else 'Automatic candidates may include forest clearing, quarries or road works.'))}
- **Spatial autocorrelation:** {'only one point was taken per landslide, but landslides occur in clusters, so' if LABEL_SOURCE == 'inventory' else 'large landslides contribute several 30 m points and'} neighbouring
  points are similar; the random train/test split therefore gives optimistic accuracy. Spatial
  cross-validation (splitting by area) would give a more realistic estimate.
- **Small landslides:** the inventory was mapped on 0.3 m aerial imagery, so it contains many very small
  landslides (median smaller than one 30 m pixel, mostly rock falls) that cannot be seen on 10 m Sentinel-2
  images; the 30 m factors describe the slope around such landslides rather than the landslide itself.
- **Lithology** (rock type) is an important landslide factor but no open geological map was available
  in Google Earth Engine; adding the MTA 1:500,000 geological map is the main suggested improvement.
- **PGA** comes from the ShakeMap model (~1 km grid), so local site amplification is not captured.

## 8. Conclusion
A complete GIS–machine-learning workflow was developed to map landslides triggered by the 2023
Kahramanmaraş earthquakes and to model their susceptibility along the East Anatolian Fault. Six
classifiers were trained on {data['n_points']} landslide/non-landslide points described by 15
conditioning factors, including peak ground acceleration and distance to active faults, and their
hyper-parameters were optimised with Particle Swarm Optimization. The {best} model achieved a test
AUC of {b2['AUC']:.3f}. The most influential factors were {', '.join(top3)}. {hv:.1f} % of the study
area has high or very high susceptibility, and the web-based DSS makes this information available for
planning, road maintenance and emergency response in future earthquakes.

## 9. References
- Yılmaz, A., Tanyaş, H., Karabacak, F. et al. (2026). Comprehensive Inventory of Coseismic Landslides Triggered by the 2023 Kahramanmaraş Earthquakes, Türkiye. *Scientific Data*. https://doi.org/10.1038/s41597-026-08188-x
- Yılmaz, A., Tanyas, H., Karabacak, F., Suzen, L., & Gorum, T. (2026). Comprehensive Inventory of Coseismic Landslides triggered by the 2023 Kahramanmaraş Earthquake Doublet, Türkiye (Version v2.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18532071
- Reichenbach, P., Rossi, M., Malamud, B. D., Mihir, M., & Guzzetti, F. (2018). A review of statistically-based landslide susceptibility models. *Earth-Science Reviews*, 180, 60–91.
- Styron, R., & Pagani, M. (2020). The GEM Global Active Faults Database. *Earthquake Spectra*, 36(1_suppl), 160–180.
- U.S. Geological Survey. ShakeMap — 2023 Kahramanmaraş earthquakes (Mw 7.8 and Mw 7.5). earthquake.usgs.gov
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. 22nd ACM SIGKDD*, 785–794.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 30*.
- Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *Proc. ICNN'95*, 1942–1948.
- Beven, K. J., & Kirkby, M. J. (1979). A physically based, variable contributing area model of basin hydrology. *Hydrological Sciences Bulletin*, 24(1), 43–69.
- Yamazaki, D., et al. (2019). MERIT Hydro: A high-resolution global hydrography map. *Water Resources Research*, 55, 5053–5073.
- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS). *Scientific Data*, 2, 150066.
- Farr, T. G., et al. (2007). The Shuttle Radar Topography Mission. *Reviews of Geophysics*, 45, RG2004.
- Zanaga, D., et al. (2021). ESA WorldCover 10 m 2020 v100. Zenodo.
- Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment*, 202, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
- Drusch, M., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment*, 120, 25–36. https://doi.org/10.1016/j.rse.2011.11.026
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
- Jenks, G. F. (1967). The data model concept in statistical mapping. *International Yearbook of Cartography*, 7, 186–190.
- Hengl, T. (2018). Clay content in % (kg/kg) at 6 standard depths at 250 m resolution (v0.2) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.2525663
{ver_appendix}
"""
    out = config.REPORT_DIR / "Final_Report.md"
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out}")

    if shutil.which("pandoc"):
        for ext, extra in [("docx", []), ("html", ["--standalone", "--embed-resources",
                                                   "--metadata", "title=Final Project Report"])]:
            target = config.REPORT_DIR / f"Final_Report.{ext}"
            r = subprocess.run(["pandoc", out.name, "-o", target.name, *extra],
                               cwd=config.REPORT_DIR, capture_output=True, text=True)
            print(f"Wrote {target}" if r.returncode == 0 else f"pandoc {ext} failed: {r.stderr[:300]}")
            if ext == "docx" and r.returncode == 0:
                try:
                    import sys
                    sys.path.insert(0, str(config.ROOT / "tools"))
                    from polish_docx import polish
                    polish(target, highlight=[best, "High", "Very High", *high_vif])
                    print("  layout polished (tools/polish_docx.py)")
                except ImportError:
                    print("  plain layout - run  pip install python-docx  and this script again for the polished layout")
    else:
        print("pandoc not found - install it (https://pandoc.org) to get Word/HTML versions, "
              "or open Final_Report.md in VS Code / Typora.")


if __name__ == "__main__":
    main()
