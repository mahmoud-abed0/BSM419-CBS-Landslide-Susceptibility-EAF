"""
Step 3 - Landslide susceptibility mapping
  * applies the best model to every pixel of the 15-band factor stack
  * probability map (0-1) -> 5 classes with Jenks natural breaks
  * class areas, frequency-ratio validation with the landslide points
  * GeoTIFFs for ArcGIS, PNG maps for the report, overlay for the web DSS

Run:  python src/susceptibility_map.py
"""
import json
import sys

import jenkspy
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window

from common import config, warn_if_synthetic

NODATA_IN = -9999.0
NODATA_PROB = -1.0
BLOCK_ROWS = 256


def band_order(src):
    """Return the 1-based band index of every feature (uses band names if GEE wrote them)."""
    if src.count != len(config.FEATURES):
        sys.exit(f"The stack has {src.count} bands but {len(config.FEATURES)} factors are expected.")
    desc = list(src.descriptions)
    if all(desc) and set(desc) == set(config.FEATURES):
        return [desc.index(f) + 1 for f in config.FEATURES]
    return list(range(1, len(config.FEATURES) + 1))


def pixel_area_km2(src):
    """Area of one pixel for each row (km2). Works for geographic and projected rasters."""
    t = src.transform
    if src.crs and src.crs.is_geographic:
        rows = np.arange(src.height)
        lat = t.f + (rows + 0.5) * t.e
        return (abs(t.a) * 111.320 * np.cos(np.deg2rad(lat))) * (abs(t.e) * 110.574)
    return np.full(src.height, abs(t.a * t.e) / 1e6)


def main():
    config.ensure_dirs()
    warn_if_synthetic()
    if not config.FACTOR_STACK.exists():
        sys.exit(f"Not found: {config.FACTOR_STACK}\nExport '{config.FACTOR_STACK.stem}' from GEE.")
    model = joblib.load(config.BEST_MODEL)
    info = json.loads(config.BEST_MODEL_INFO.read_text())
    print(f"Model: {info['name']}")

    prob_path = config.MAP_DIR / f"{config.HAZARD}_susceptibility_probability.tif"
    cls_path = config.MAP_DIR / f"{config.HAZARD}_susceptibility_classes.tif"

    # ── 1. Predict pixel by pixel (block by block to save memory) ────────────
    with rasterio.open(config.FACTOR_STACK) as src:
        order = band_order(src)
        profile = src.profile.copy()
        H, W = src.height, src.width
        print(f"Stack: {W} x {H} pixels, CRS {src.crs}")
        prob = np.full((H, W), NODATA_PROB, dtype=np.float32)
        for r0 in range(0, H, BLOCK_ROWS):
            h = min(BLOCK_ROWS, H - r0)
            arr = src.read(order, window=Window(0, r0, W, h)).astype(np.float64)
            valid = np.all(np.isfinite(arr) & (arr != NODATA_IN), axis=0)
            if src.nodata is not None:
                valid &= np.all(arr != src.nodata, axis=0)
            if valid.any():
                df = pd.DataFrame(arr[:, valid].T, columns=config.FEATURES)
                df["landcover"] = df["landcover"].round().astype(int)
                prob[r0:r0 + h][valid] = model.predict_proba(df)[:, 1]
            print(f"  rows {r0:5d}-{r0 + h:5d} / {H}", end="\r")
        area_row = pixel_area_km2(src)
        transform, crs = src.transform, src.crs
    print()

    valid = prob >= 0
    if not valid.any():
        sys.exit("No valid pixels in the stack.")

    # ── 2. Five classes with Jenks natural breaks ────────────────────────────
    rng = np.random.default_rng(config.RANDOM_STATE)
    vals = prob[valid]
    sample = rng.choice(vals, size=min(20000, vals.size), replace=False)
    breaks = [float(b) for b in jenkspy.jenks_breaks(sample.astype(float), n_classes=5)]
    breaks[0], breaks[-1] = 0.0, 1.0
    classes = np.zeros((H, W), dtype=np.uint8)
    classes[valid] = np.digitize(prob[valid], breaks[1:-1], right=False) + 1
    print("Jenks breaks:", [round(b, 4) for b in breaks])

    profile.update(count=1, dtype="float32", nodata=NODATA_PROB, compress="deflate")
    with rasterio.open(prob_path, "w", **profile) as dst:
        dst.write(prob, 1)
        dst.set_band_description(1, f"{config.HAZARD}_probability")
    profile.update(dtype="uint8", nodata=0)
    with rasterio.open(cls_path, "w", **profile) as dst:
        dst.write(classes, 1)
        dst.set_band_description(1, "susceptibility_class_1_to_5")
        dst.write_colormap(1, {i + 1: tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)) + (255,)
                               for i, c in enumerate(config.CLASS_COLORS)})

    # ── 3. Area per class ────────────────────────────────────────────────────
    area_px = np.broadcast_to(area_row[:, None], (H, W))
    total_area = float(area_px[valid].sum())
    stats = []
    for k, name in enumerate(config.CLASS_NAMES, start=1):
        a = float(area_px[classes == k].sum())
        stats.append({"class": name, "range": f"{breaks[k - 1]:.3f} - {breaks[k]:.3f}",
                      "area_km2": round(a, 2), "area_pct": round(100 * a / total_area, 2)})

    # ── 4. Validation: where do the landslide points fall? (frequency ratio) ─────
    if config.DATASET_CSV.exists():
        pts = pd.read_csv(config.DATASET_CSV)
        if {"longitude", "latitude"} <= set(pts.columns):
            inv = ~transform
            cols, rows = inv * (pts.longitude.values, pts.latitude.values)
            rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
            inside = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            pc = np.zeros(len(pts), dtype=np.uint8)
            pc[inside] = classes[rows[inside], cols[inside]]
            pos = pts.label.values == 1
            n_pos = max(int((pos & (pc > 0)).sum()), 1)
            for k, s in enumerate(stats, start=1):
                pct_pos = 100 * int((pos & (pc == k)).sum()) / n_pos
                s["event_points_pct"] = round(pct_pos, 2)
                s["frequency_ratio"] = round(pct_pos / s["area_pct"], 3) if s["area_pct"] else None
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(config.RESULTS_DIR / "susceptibility_class_stats.csv", index=False)
    print("\n" + stats_df.to_string(index=False))
    hv = stats_df.iloc[3:]["area_pct"].sum()
    print(f"\nHigh + Very High susceptibility: {hv:.1f}% of the study area")

    # ── 5. Figures for the report ────────────────────────────────────────────
    west, north = transform.c, transform.f
    east, south = west + W * transform.a, north + H * transform.e
    extent = [west, east, south, north]
    aspect = 1 / np.cos(np.deg2rad((north + south) / 2)) if crs and crs.is_geographic else 1

    def base_axes(title):
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Longitude (°E)" if aspect != 1 else "Easting")
        ax.set_ylabel("Latitude (°N)" if aspect != 1 else "Northing")
        ax.annotate("N", xy=(0.95, 0.93), xytext=(0.95, 0.83), xycoords="axes fraction",
                    ha="center", fontsize=14, fontweight="bold",
                    arrowprops=dict(facecolor="black", width=4, headwidth=12))
        return fig, ax

    fig, ax = base_axes(f"{config.HAZARD_TITLE} susceptibility map - " + config.STUDY_AREA_SHORT)
    cmap = ListedColormap(config.CLASS_COLORS)
    ax.imshow(np.ma.masked_equal(classes, 0), cmap=cmap, vmin=0.5, vmax=5.5, extent=extent,
              aspect=aspect, interpolation="nearest")
    handles = [Patch(color=c, label=f"{n} ({s['area_pct']:.1f}%)")
               for n, c, s in zip(config.CLASS_NAMES, config.CLASS_COLORS, stats)]
    ax.legend(handles=handles, loc="lower left", title="Susceptibility", fontsize=9)
    fig.text(0.99, 0.01, f"Model: {info['name']} (PSO-optimised) | Jenks natural breaks",
             ha="right", fontsize=8, color="gray")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "susceptibility_map_classes.png", dpi=170)
    plt.close(fig)

    fig, ax = base_axes(f"{config.HAZARD_TITLE} probability - " + config.STUDY_AREA_SHORT)
    im = ax.imshow(np.ma.masked_less(prob, 0), cmap="RdYlGn_r", vmin=0, vmax=1, extent=extent,
                   aspect=aspect)
    fig.colorbar(im, ax=ax, shrink=0.75, label=f"Probability of {config.HAZARD} occurrence")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "susceptibility_map_probability.png", dpi=170)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = np.arange(5)
    ax1.bar(x - 0.2, stats_df.area_pct, 0.4, color=config.CLASS_COLORS, edgecolor="k", label="Area %")
    if "event_points_pct" in stats_df:
        ax1.bar(x + 0.2, stats_df.event_points_pct, 0.4, color="#2166ac", label=f"{config.POS_LABEL} points %")
    ax1.set_xticks(x, config.CLASS_NAMES)
    ax1.set_ylabel("%")
    ax1.set_title(f"Area of each susceptibility class vs share of {config.HAZARD} points")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "class_area_vs_events.png", dpi=150)
    plt.close(fig)

    # ── 6. Overlay for the web map (Web Mercator PNG + bounds) ───────────────
    dst_crs = "EPSG:3857"
    dt, dw, dh = calculate_default_transform(crs, dst_crs, W, H, west, south, east, north)
    merc = np.zeros((dh, dw), dtype=np.uint8)
    reproject(classes, merc, src_transform=transform, src_crs=crs, dst_transform=dt,
              dst_crs=dst_crs, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    lut = np.zeros((6, 4), dtype=np.uint8)
    for i, c in enumerate(config.CLASS_COLORS, start=1):
        lut[i] = [int(c[k:k + 2], 16) for k in (1, 3, 5)] + [255]
    plt.imsave(config.WEB_DATA_DIR / "susceptibility_overlay.png", lut[merc])
    l, b, r, t = transform_bounds(dst_crs, "EPSG:4326", dt.c, dt.f + dh * dt.e, dt.c + dw * dt.a, dt.f)
    meta = {"bounds": [[b, l], [t, r]], "classes": config.CLASS_NAMES, "colors": config.CLASS_COLORS,
            "breaks": breaks, "stats": stats, "total_area_km2": round(total_area, 2),
            "model": info["name"], "study_area": config.STUDY_AREA, "event": config.EVENT}
    (config.WEB_DATA_DIR / "susceptibility_meta.json").write_text(json.dumps(meta, indent=2))
    (config.RESULTS_DIR / "susceptibility_summary.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {prob_path.name}, {cls_path.name} (open them in ArcGIS) and the web overlay.")
    print("Next:  python src/make_report.py   and   python webapp/app.py")


if __name__ == "__main__":
    main()
