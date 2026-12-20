"""
SYNTHETIC DEMO DATA - for testing the code only. NOT REAL DATA. NEVER SUBMIT THESE RESULTS.

Creates fake versions of the Google Earth Engine exports in data/raw/ so you can check that every
script and the web app run before your real GEE data is ready. Every script then prints a warning
and every figure is stamped "SYNTHETIC DEMO DATA".

Run:  python demo/make_synthetic_data.py          /   python demo/make_synthetic_data.py --clean
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

MARKER = config.RAW_DIR / "SYNTHETIC_DEMO_DATA.txt"


def main():
    if "--clean" in sys.argv:
        for p in (config.SAMPLES_CSV, config.FACTOR_STACK, MARKER):
            p.unlink(missing_ok=True)
        print("Synthetic demo files removed from data/raw/.")
        return

    config.ensure_dirs()
    rng = np.random.default_rng(0)
    lon0, lat0, lon1, lat1 = config.AOI_BOUNDS
    res = 0.002
    W, H = int((lon1 - lon0) / res), int((lat1 - lat0) / res)
    lon = lon0 + (np.arange(W) + 0.5) * res
    lat = lat1 - (np.arange(H) + 0.5) * res
    LON, LAT = np.meshgrid(lon, lat)

    def noise(s, scale):
        return gaussian_filter(rng.normal(size=(H, W)), s) * scale

    elev = 1200 + noise(8, 9000) + noise(3, 2500) + 400 * np.sin(LON * 25) * np.cos(LAT * 30)
    elev = np.clip(gaussian_filter(elev, 1.5), 400, None)
    dy, dx = np.gradient(elev, 190.0)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    aspect = (np.degrees(np.arctan2(-dx, dy)) + 360) % 360
    curvature = -(np.roll(elev, 1, 0) + np.roll(elev, -1, 0) + np.roll(elev, 1, 1)
                  + np.roll(elev, -1, 1) - 4 * elev)
    tpi = elev - uniform_filter(elev, 5)
    relief = gaussian_filter(np.maximum.reduce([np.roll(elev, s, a) for s in (-3, 3) for a in (0, 1)])
                             - np.minimum.reduce([np.roll(elev, s, a) for s in (-3, 3) for a in (0, 1)]), 1)
    valleys = tpi < np.percentile(tpi, 8)
    dist_river = distance_transform_edt(~valleys) * 180.0
    upa = 0.5 + 200 * np.exp(-dist_river / 400)
    tan_b = np.maximum(np.tan(np.radians(slope)), 0.001)
    twi = np.log(upa * 1e6 / 90 / tan_b)
    spi = np.log(upa * 1e6 / 90 * tan_b + 1)
    # fault running SW-NE through the area
    fault_y = 37.98 + 0.15 * (LON - lon0)
    dist_fault = np.abs(LAT - fault_y) * 111000 * np.cos(np.radians(45))
    pga = np.clip(75 * np.exp(-dist_fault / 18000) + 8 + noise(10, 40), 3, 120)
    rainfall = 600 + 250 * (elev - 400) / 2000 + noise(25, 600)
    ndvi = np.clip(0.55 - 0.00012 * (elev - 1000) + noise(4, 1.2), -0.05, 0.9)
    landcover = np.where(ndvi > 0.55, 10, np.where(ndvi > 0.35, 30, np.where(elev < 900, 40, 60)))
    clay = np.clip(28 + noise(15, 120), 5, 60)

    stack = np.stack([elev, slope, aspect, curvature, tpi, relief, twi, spi, dist_river, dist_fault,
                      pga, rainfall, ndvi, landcover, clay]).astype(np.float32)

    z = (0.12 * (slope - 20) + 0.045 * (pga - 40) + 0.004 * (relief - 200) - 0.0008 * dist_river
         - 2.0 * (ndvi - 0.4) - 1.0 + rng.normal(0, 0.9, size=(H, W)))
    ls = 1 / (1 + np.exp(-z)) > 0.75
    pts = []
    for lab, mask in [(1, ls), (0, ~ls)]:
        r, c = np.nonzero(mask)
        pick = rng.choice(len(r), size=min(500, len(r)), replace=False)
        for i in pick:
            pts.append([lon[c[i]], lat[r[i]], *stack[:, r[i], c[i]], lab])
    df = pd.DataFrame(pts, columns=["longitude", "latitude"] + config.FEATURES + ["label"])
    df.sample(frac=1, random_state=0).to_csv(config.SAMPLES_CSV, index=False)

    profile = dict(driver="GTiff", width=W, height=H, count=15, dtype="float32", crs="EPSG:4326",
                   transform=from_origin(lon0, lat1, res, res), compress="deflate")
    with rasterio.open(config.FACTOR_STACK, "w", **profile) as dst:
        dst.write(stack)
        for i, f in enumerate(config.FEATURES, start=1):
            dst.set_band_description(i, f)
        dst.update_tags(WARNING="SYNTHETIC DEMO DATA - NOT REAL")
    MARKER.write_text("The files in this folder are SYNTHETIC demo data made by "
                      "demo/make_synthetic_data.py. They are NOT real. Replace them with your GEE exports.\n")
    print(f"Synthetic demo data written to data/raw/ ({len(df)} points, {W}x{H} raster).")
    print("Remember: these are FAKE. Run  python demo/make_synthetic_data.py --clean  when done testing.")


if __name__ == "__main__":
    main()
