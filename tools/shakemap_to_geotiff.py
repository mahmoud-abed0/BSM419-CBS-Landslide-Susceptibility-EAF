"""
Convert USGS ShakeMap grids of the 6 Feb 2023 earthquakes into ONE GeoTIFF of peak ground
acceleration (PGA, in %g) to upload to Google Earth Engine as the asset  PGA_2023_Kahramanmaras.

How to get the input files:
  1. Open the USGS event page of each main shock (search "M 7.8 Pazarcık earthquake 2023 USGS"
     and "M 7.5 Elbistan earthquake 2023 USGS").
  2. ShakeMap -> Downloads -> "XML Grid" (grid.xml). Save them, e.g. grid_m78.xml, grid_m75.xml.

Run:
  python tools/shakemap_to_geotiff.py grid_m78.xml grid_m75.xml
Output:
  gee_assets/PGA_2023_Kahramanmaras.tif   (the larger PGA of the two shocks at every pixel)
"""
import re
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

OUT = Path(__file__).resolve().parents[1] / "gee_assets" / "PGA_2023_Kahramanmaras.tif"
RES = 0.01  # degrees (~1 km), close to the ShakeMap grid spacing


def read_grid_xml(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    spec = re.search(r"<grid_specification([^>]*)/>", text)
    if not spec:
        sys.exit(f"{path}: no <grid_specification> - is this a ShakeMap grid.xml?")
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', spec.group(1)))
    fields = re.findall(r'<grid_field index="(\d+)" name="(\w+)" units="([^"]*)"', text)
    idx = {name.upper(): (int(i) - 1, units) for i, name, units in fields}
    if "PGA" not in idx:
        sys.exit(f"{path}: no PGA field found. Fields: {list(idx)}")
    col, units = idx["PGA"]
    body = re.search(r"<grid_data>(.*?)</grid_data>", text, re.S).group(1)
    data = np.array(body.split(), dtype=float).reshape(-1, len(fields))
    nlon, nlat = int(attrs["nlon"]), int(attrs["nlat"])
    dx, dy = float(attrs["nominal_lon_spacing"]), float(attrs["nominal_lat_spacing"])
    lon_min, lat_max = float(attrs["lon_min"]), float(attrs["lat_max"])
    grid = data[:, col].reshape(nlat, nlon)        # rows go from north to south in grid.xml
    if units.lower() in ("g",):
        grid = grid * 100.0
    print(f"{Path(path).name}: {nlon}x{nlat} cells, PGA units '{units}', "
          f"max {grid.max():.1f} %g")
    transform = from_origin(lon_min - dx / 2, lat_max + dy / 2, dx, dy)
    return grid.astype(np.float32), transform


def main():
    files = sys.argv[1:]
    if not files:
        sys.exit(__doc__)
    grids = [read_grid_xml(f) for f in files]
    lefts, tops, rights, bottoms = [], [], [], []
    for g, t in grids:
        lefts.append(t.c)
        tops.append(t.f)
        rights.append(t.c + g.shape[1] * t.a)
        bottoms.append(t.f + g.shape[0] * t.e)
    left, top, right, bottom = min(lefts), max(tops), max(rights), min(bottoms)
    W, H = int(np.ceil((right - left) / RES)), int(np.ceil((top - bottom) / RES))
    dst_t = from_origin(left, top, RES, RES)
    out = np.zeros((H, W), dtype=np.float32)
    for g, t in grids:
        tmp = np.zeros((H, W), dtype=np.float32)
        reproject(g, tmp, src_transform=t, src_crs="EPSG:4326", dst_transform=dst_t,
                  dst_crs="EPSG:4326", resampling=Resampling.bilinear, src_nodata=None, dst_nodata=0)
        out = np.maximum(out, tmp)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(OUT, "w", driver="GTiff", width=W, height=H, count=1, dtype="float32",
                       crs="EPSG:4326", transform=dst_t, compress="deflate") as dst:
        dst.write(out, 1)
        dst.set_band_description(1, "pga_pctg")
    print(f"Saved {OUT}  ({W}x{H}, max PGA {out.max():.1f} %g)")
    print("Upload it in GEE: Assets -> NEW -> GeoTIFF, name it  PGA_2023_Kahramanmaras")


if __name__ == "__main__":
    main()
