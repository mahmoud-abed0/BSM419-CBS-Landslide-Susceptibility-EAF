"""
Before / after figure of the largest landslides (no Google Earth Engine needed).

Uses the files you already exported from GEE and the inventory:
  data/raw/S2_RGB_Before_Earthquake.tif, data/raw/S2_RGB_After_Earthquake.tif
  gee_assets/Landslide_Inventory_EAF.zip
Picks the N landslides (> 5000 m2, at least 3 km apart) whose surface became brightest after the
earthquakes (= most visible change; use --by-area for the largest ones) and draws, for each one,
the Sentinel-2 image before (spring 2022) and after (spring 2023) with the landslide outline.

Run:  python tools/before_after_figure.py          (default 3 landslides)
      python tools/before_after_figure.py 4
Output: results/figures/before_after_landslides.png  (make_report.py adds it to the report)
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

INV_ZIP = config.ROOT / "gee_assets" / "Landslide_Inventory_EAF.zip"
OUT = config.FIG_DIR / "before_after_landslides.png"
MIN_SEP_M, MARGIN_M = 3000, 600
MIN_AREA_M2 = 5000      # only landslides big enough to be seen on 10-20 m images
BY = "area" if "--by-area" in sys.argv else "change"
UTM = 32637


BEFORE_10M = config.RAW_DIR / "S2_RGB_Before_10m.tif"   # optional sharper exports (see RUN_GUIDE)
AFTER_10M = config.RAW_DIR / "S2_RGB_After_10m.tif"


def read_window(path, bounds):
    with rasterio.open(path) as src:
        win = from_bounds(*bounds, transform=src.transform)
        img = src.read([1, 2, 3], window=win, boundless=True, fill_value=0).astype(float)
    return np.moveaxis(img, 0, -1)


def stretch(before, after):
    """Same 2-98 % contrast stretch for both images, so their colours stay comparable."""
    both = np.concatenate([before.ravel(), after.ravel()])
    lo, hi = np.percentile(both, 1), np.percentile(both, 99.5)   # one stretch for R, G, B -> natural colours
    f = lambda im: np.clip((im - lo) / np.maximum(hi - lo, 1e-6), 0, 1)  # noqa: E731
    return f(before), f(after)


def main():
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    n = int(nums[0]) if nums else 3
    for p in (config.S2_BEFORE, config.S2_AFTER, INV_ZIP):
        if not p.exists():
            sys.exit(f"Not found: {p}")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    have_10m = BEFORE_10M.exists() and AFTER_10M.exists()
    if have_10m:
        with rasterio.open(BEFORE_10M) as src:
            b10 = src.bounds

    inv = gpd.read_file(f"zip://{INV_ZIP}").to_crs(UTM)
    inv["area_m2"] = inv.area
    big = inv[inv.area_m2 >= MIN_AREA_M2].copy()

    # rank the big landslides by how much brighter they became (= most visible change)
    from rasterio.mask import mask as rio_mask
    shapes = big.to_crs(4326).geometry
    scores = []
    with rasterio.open(config.S2_BEFORE) as sb, rasterio.open(config.S2_AFTER) as sa:
        for geom in shapes:
            try:
                vb, _ = rio_mask(sb, [geom], crop=True, filled=False, all_touched=True)
                va, _ = rio_mask(sa, [geom], crop=True, filled=False, all_touched=True)
                scores.append(float(va[:3].mean() - vb[:3].mean()))
            except ValueError:
                scores.append(np.nan)
    big["change"] = scores
    order = big.sort_values("change", ascending=False) if BY == "change" else \
        big.sort_values("area_m2", ascending=False)
    chosen = []
    for _, row in order.iterrows():
        c = row.geometry.centroid
        if np.isfinite(row["change"]) and all(c.distance(o.geometry.centroid) > MIN_SEP_M for o in chosen):
            chosen.append(row)
        if len(chosen) == n:
            break
    print(f"Chose {len(chosen)} landslides by {'largest brightness change' if BY == 'change' else 'size'}")

    fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 5.2 * len(chosen)), squeeze=False)
    for i, row in enumerate(chosen):
        box_utm = row.geometry.buffer(MARGIN_M).envelope
        box = gpd.GeoSeries([box_utm], crs=UTM).to_crs(4326).total_bounds
        near = inv[inv.intersects(box_utm)].to_crs(4326)
        lon, lat = gpd.GeoSeries([row.geometry.centroid], crs=UTM).to_crs(4326).iloc[0].coords[0]
        inside_10m = have_10m and box[0] >= b10.left and box[2] <= b10.right and \
            box[1] >= b10.bottom and box[3] <= b10.top
        bp, ap, res = (BEFORE_10M, AFTER_10M, "10 m") if inside_10m else (config.S2_BEFORE, config.S2_AFTER, "20 m")
        imgs = stretch(read_window(bp, box), read_window(ap, box))
        for j, (img, label) in enumerate([(imgs[0], "BEFORE - spring 2022"),
                                          (imgs[1], "AFTER - spring 2023")]):
            ax = axes[i, j]
            ax.imshow(img, extent=[box[0], box[2], box[1], box[3]], interpolation="bilinear")
            near.boundary.plot(ax=ax, color="yellow", linewidth=1.2)
            ax.set_xlim(box[0], box[2])
            ax.set_ylim(box[1], box[3])
            ax.set_aspect(1 / np.cos(np.radians(lat)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_title(f"{label} ({res})", fontsize=11, fontweight="bold")
        axes[i, 0].set_ylabel(f"{lat:.4f}° N, {lon:.4f}° E\n{row['Type']}, {row['area_m2'] / 1e4:.1f} ha",
                              fontsize=9)
    fig.suptitle(f"Sentinel-2 images before and after the 6 February 2023 earthquakes\n"
                 "(yellow: landslides of the inventory of Yılmaz et al., 2026)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT, dpi=160)
    print(f"Saved {OUT}")
    for row in chosen:
        lon, lat = gpd.GeoSeries([row.geometry.centroid], crs=UTM).to_crs(4326).iloc[0].coords[0]
        print(f"  {row['Type']:<35s} {row['area_m2'] / 1e4:6.1f} ha  at {lat:.4f} N, {lon:.4f} E")
    print("Next:  python src/make_report.py   (the figure is added to section 3.1)")


if __name__ == "__main__":
    main()
