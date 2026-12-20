"""
Prepare the landslide inventory for Google Earth Engine.

Input : the Zenodo inventory of Yılmaz et al. (2026), version v2.0.0, doi:10.5281/zenodo.18532071 - folder with
        Coseismic_Landslides_Inventory_2023_EQ_Turkiye.shp and Preseismic_...shp
Output (in gee_assets/, upload both to GEE as Shape files):
  Landslide_Inventory_EAF.zip  - coseismic landslide polygons inside the study area
  Training_Points_EAF.zip      - label 1: ONE random point inside each of 600 randomly chosen
                                  coseismic landslides (one point per landslide -> less spatial
                                  autocorrelation than many pixels per landslide)
                                 label 0: 700 random points in the study area, at least 200 m
                                  from any coseismic OR preseismic landslide
  (GEE keeps the first 500 valid points of each class.)

Run:  python tools/make_training_points.py  path/to/inventory_folder

Licence: the README inside the download says CC BY-NC 4.0 (no redistribution), the Zenodo v2.0.0 page
lists CC BY 4.0. To be safe, do NOT publish these files (e.g. on GitHub); always cite the dataset.
"""
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Point, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

OUT = config.ROOT / "gee_assets"
N_POS, N_NEG, BUFFER_M = 600, 700, 200
UTM = 32637  # metres, for distances and areas


def random_point_in(poly, rng):
    minx, miny, maxx, maxy = poly.bounds
    for _ in range(200):
        p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if poly.contains(p):
            return p
    return poly.representative_point()


def zip_shp(gdf, name):
    tmp = OUT / f"_{name}"
    tmp.mkdir(parents=True, exist_ok=True)
    gdf.to_file(tmp / f"{name}.shp")
    with zipfile.ZipFile(OUT / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in tmp.iterdir():
            z.write(f, f.name)
            f.unlink()
    tmp.rmdir()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    rng = np.random.default_rng(config.RANDOM_STATE)
    aoi = box(*config.AOI_BOUNDS)

    co = gpd.read_file(folder / "Coseismic_Landslides_Inventory_2023_EQ_Turkiye.shp").to_crs(4326)
    pre = gpd.read_file(folder / "Preseismic_Landslides_Inventory_2023_EQ_Turkiye.shp").to_crs(4326)
    co = co[co.geometry.within(aoi)].reset_index(drop=True)
    pre = pre[pre.geometry.intersects(aoi)].reset_index(drop=True)
    area_m2 = co.to_crs(UTM).area
    print(f"Coseismic landslides inside the study area: {len(co)}  "
          f"(total area {area_m2.sum() / 1e6:.2f} km2, median {area_m2.median():.0f} m2)")
    print(f"Preseismic landslides touching the study area: {len(pre)}")

    # ── label 1: one random point inside each of N_POS random landslides
    pick = rng.choice(len(co), size=min(N_POS, len(co)), replace=False)
    pos = gpd.GeoDataFrame({"label": 1, "ls_id": co.loc[pick, "Id"].values},
                           geometry=[random_point_in(co.geometry[i], rng) for i in pick], crs=4326)

    # ── label 0: random points far (> BUFFER_M) from every known landslide
    all_ls = gpd.GeoSeries(list(co.geometry) + list(pre.geometry), crs=4326).to_crs(UTM)
    exclusion = all_ls.buffer(BUFFER_M).union_all()
    aoi_utm = gpd.GeoSeries([aoi], crs=4326).to_crs(UTM).iloc[0]
    minx, miny, maxx, maxy = aoi_utm.bounds
    neg = []
    while len(neg) < N_NEG:
        xs, ys = rng.uniform(minx, maxx, 5000), rng.uniform(miny, maxy, 5000)
        cand = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=UTM)
        ok = cand[cand.within(aoi_utm) & ~cand.within(exclusion)]
        neg.extend(ok.iloc[: N_NEG - len(neg)].tolist())
    neg = gpd.GeoDataFrame(geometry=gpd.GeoSeries(neg, crs=UTM).to_crs(4326))
    neg["label"], neg["ls_id"] = 0, -1

    pts = gpd.pd.concat([pos, neg], ignore_index=True).sample(frac=1, random_state=config.RANDOM_STATE)
    OUT.mkdir(exist_ok=True)
    zip_shp(co[["Id", "Type", "geometry"]], "Landslide_Inventory_EAF")
    zip_shp(pts.reset_index(drop=True), "Training_Points_EAF")
    print(f"Saved gee_assets/Landslide_Inventory_EAF.zip ({len(co)} polygons) and "
          f"gee_assets/Training_Points_EAF.zip ({len(pos)} landslide + {len(neg)} non-landslide points)")
    print("Upload both to GEE (Assets -> NEW -> Shape files) with the same names.")


if __name__ == "__main__":
    main()
