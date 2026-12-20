"""
Final map layout (Figure 13b), made in Python (rasterio, geopandas, matplotlib).

Draws the 5-class susceptibility map on a hillshade, with the active faults, the landslide
inventory, a legend (with the area of each class), north arrow, scale bar, coordinate grid
and data sources.

Run (from the project folder, after susceptibility_map.py):
    python tools/map_layout.py
    python tools/map_layout.py --no-inventory      # without the landslide outlines
Output: results/figures/susceptibility_map_layout.png  (300 dpi)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow, Patch, Rectangle

from common import config

TITLE = "Earthquake-Triggered Landslide Susceptibility Map"
SUBTITLE = "East Anatolian Fault zone (Malatya – Adıyaman), 6 February 2023 Kahramanmaraş earthquakes"
CREDITS = ("Model: Random Forest optimised with PSO (15 conditioning factors, 30 m).  "
           "Data: Sentinel-2, SRTM, MERIT Hydro, CHIRPS, ESA WorldCover, OpenLandMap (via Google Earth Engine);\n"
           "active faults: GEM Global Active Faults Database; PGA: USGS ShakeMap; "
           "landslide inventory: Yılmaz et al. (2026).\nCoordinate system: WGS 84 (EPSG:4326).  "
           "BSM419 Geographic Information Systems, Karabük University.")


def hillshade():
    """Hillshade from the elevation band of the factor stack (if present)."""
    if not config.FACTOR_STACK.exists():
        return None
    with rasterio.open(config.FACTOR_STACK) as src:
        desc = list(src.descriptions)
        band = desc.index("elevation") + 1 if "elevation" in desc else config.FEATURES.index("elevation") + 1
        dem = src.read(band).astype(float)
    dem[(dem == -9999) | ~np.isfinite(dem)] = np.nan
    if np.isnan(dem).all():
        return None
    dem = np.where(np.isnan(dem), np.nanmean(dem), dem)
    return LightSource(azdeg=315, altdeg=45).hillshade(dem, vert_exag=0.05, dx=30, dy=30)


def scale_bar(ax, lon0, lat0, lat_mid, km=10):
    deg = km / (111.320 * np.cos(np.radians(lat_mid)))
    h = 0.006
    ax.add_patch(Rectangle((lon0 - 0.012, lat0 - 0.008), deg + 0.045, h + 0.03, facecolor="w", alpha=0.8,
                           edgecolor="none", zorder=9))
    for i in range(2):
        ax.add_patch(Rectangle((lon0 + i * deg / 2, lat0), deg / 2, h, facecolor="k" if i == 0 else "w",
                               edgecolor="k", lw=0.8, zorder=10))
    for x, t in [(0, "0"), (deg / 2, f"{km // 2}"), (deg, f"{km} km")]:
        ax.text(lon0 + x, lat0 + h + 0.004, t, ha="center", va="bottom", fontsize=8, zorder=10)


def north_arrow(ax, x, y):
    ax.annotate("", xy=(x, y), xytext=(x, y - 0.075), xycoords="axes fraction",
                arrowprops=dict(facecolor="k", width=5, headwidth=14, headlength=14), zorder=10)
    ax.text(x, y + 0.01, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=13, fontweight="bold", zorder=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-inventory", action="store_true", help="do not draw the landslide outlines")
    args = ap.parse_args()

    cls_path = config.MAP_DIR / f"{config.HAZARD}_susceptibility_classes.tif"
    if not cls_path.exists():
        sys.exit(f"Not found: {cls_path}\nRun src/susceptibility_map.py first.")
    with rasterio.open(cls_path) as src:
        cls = src.read(1)
        b = src.bounds
    extent = [b.left, b.right, b.bottom, b.top]
    lat_mid = (b.top + b.bottom) / 2

    fig = plt.figure(figsize=(11.69, 8.27))          # A4 landscape
    ax = fig.add_axes([0.05, 0.15, 0.70, 0.72])
    ax.set_facecolor("#dfe6ec")

    hs = hillshade()
    if hs is not None and hs.shape == cls.shape:
        ax.imshow(hs, cmap="gray", extent=extent, interpolation="bilinear", zorder=1)
    ax.imshow(np.ma.masked_equal(cls, 0), cmap=ListedColormap(config.CLASS_COLORS), vmin=0.5, vmax=5.5,
              extent=extent, interpolation="nearest", alpha=0.72 if hs is not None else 1, zorder=2)

    handles = []
    stats_csv = config.RESULTS_DIR / "susceptibility_class_stats.csv"
    pct = pd.read_csv(stats_csv)["area_pct"].tolist() if stats_csv.exists() else [None] * 5
    for name, color, p in zip(config.CLASS_NAMES, config.CLASS_COLORS, pct):
        handles.append(Patch(facecolor=color, edgecolor="0.3", lw=0.5,
                             label=f"{name}" + (f"  ({p:.1f} %)" if p is not None else "")))

    handles.append(Patch(facecolor="#b0b0b0", edgecolor="0.3", lw=0.5, label="No data (water bodies)"))
    try:
        import geopandas as gpd
        if config.FAULTS_ZIP.exists():
            faults = gpd.read_file(f"zip://{config.FAULTS_ZIP}").cx[b.left - 0.2:b.right + 0.2,
                                                                     b.bottom - 0.2:b.top + 0.2]
            faults.plot(ax=ax, color="#7a0019", linewidth=1.6, zorder=4)
            handles.append(Line2D([], [], color="#7a0019", lw=1.6, label="Active faults (GEM)"))
        inv_zip = config.ROOT / "gee_assets" / "Landslide_Inventory_EAF.zip"
        if inv_zip.exists() and not args.no_inventory:
            inv = gpd.read_file(f"zip://{inv_zip}")
            inv.boundary.plot(ax=ax, color="k", linewidth=0.3, zorder=3)
            handles.append(Patch(facecolor="none", edgecolor="k", lw=0.6,
                                 label=f"Coseismic landslides ({len(inv):,})"))
    except ImportError:
        pass

    ax.set_xlim(b.left, b.right)
    ax.set_ylim(b.bottom, b.top)
    ax.set_aspect(1 / np.cos(np.radians(lat_mid)))
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)
    ax.grid(color="w", lw=0.5, ls="--", alpha=0.7)
    ax.tick_params(labelsize=8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}°E"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}°N"))
    for s in ax.spines.values():
        s.set_linewidth(1.2)

    scale_bar(ax, b.left + 0.03 * (b.right - b.left), b.bottom + 0.04 * (b.top - b.bottom), lat_mid)
    north_arrow(ax, 0.95, 0.90)

    fig.text(0.05, 0.945, TITLE, fontsize=17, fontweight="bold")
    fig.text(0.05, 0.905, SUBTITLE, fontsize=10.5, color="0.25")
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.775, 0.87), frameon=True,
                     title="Susceptibility class\n(share of area)", title_fontsize=10, fontsize=9,
                     borderpad=0.9, labelspacing=0.8)
    leg._legend_box.align = "left"
    fig.text(0.05, 0.022, CREDITS, fontsize=7.2, color="0.3", va="bottom", linespacing=1.5)

    out = config.FIG_DIR / "susceptibility_map_layout.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
