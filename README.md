# Earthquake-Triggered Landslide Susceptibility & Decision Support System — East Anatolian Fault

**BSM419 Geographic Information Systems — Final Project**

A GIS + machine-learning workflow that maps the landslides triggered by the **6 February 2023
Kahramanmaraş earthquakes** (Mw 7.8 and Mw 7.5), models landslide susceptibility in the
Malatya – Adıyaman section of the East Anatolian Fault (9,015 inventory landslides), and serves the result through a
web-based decision support system.

```
Published inventory (Yılmaz et al. 2026) + Sentinel-2 before/after check ─► training points
                                                │
GEE: 15 factors (terrain, hydrology, PGA, faults, rainfall, NDVI, land cover, soil)
                                                ▼
             500 landslide + 500 non-landslide points ─► Inputs.txt / Label.txt
                                                ▼
            6 classifiers: default ─► PSO-optimised ─► best model
                                                ▼
     15-band GeoTIFF ─► susceptibility map (5 classes) ─► Flask + Leaflet DSS
```

## Folder structure

| Path | Content |
|---|---|
| `gee/landslide_susceptibility_gee.js` | Google Earth Engine script |
| `gee_assets/Active_Faults_Turkiye.zip` | Active faults of Türkiye (GEM Global Active Faults, CC BY-SA 4.0) — upload to GEE |
| `tools/shakemap_to_geotiff.py` | Turns the USGS ShakeMap grid.xml files into the PGA GeoTIFF for GEE |
| `tools/make_training_points.py` | Clips the Zenodo landslide inventory to the study area and makes the training points |
| `gee_assets/` | Ready-made GEE assets: faults, PGA, inventory polygons, training points |
| `data/raw/` | Put the GEE exports here |
| `src/prepare_data.py` | Step 1 – cleaning, Inputs/Label, correlation + VIF |
| `src/train_models.py` | Step 2 – LR, SVM, RF, XGBoost, LightGBM, MLP; round 1 default, round 2 PSO |
| `src/pso.py` | Particle Swarm Optimization |
| `src/susceptibility_map.py` | Step 3 – pixel-wise prediction, Jenks classes, area stats, validation |
| `src/make_report.py` | Step 4 – final report (.md / .docx / .html) filled with the real results |
| `tools/use_model.py` | Choose the model used for the map (here Random Forest instead of the automatic LightGBM) |
| `tools/map_layout.py` | Final map layout (Figure 13b): classes, hillshade, faults, inventory, legend, north arrow, scale bar |
| `tools/before_after_figure.py` | Sentinel-2 before/after zoom on inventory landslides (Figure 3b) |
| `tools/polish_docx.py` | Layout of the Word report (called by make_report.py; needs python-docx) |
| `tools/check_scenario.py` | Prints how the model reacts to the what-if changes at one location |
| `results/verification_results.csv` | Google Earth Pro check of 19 randomly sampled inventory landslides (Appendix A) |
| `Landslide_Susceptibility_Notebook.ipynb` | Same workflow as a notebook |
| `webapp/` | Flask + Leaflet decision support system |
| `demo/make_synthetic_data.py` | FAKE test data to check that the code runs — never submit its results |

## The 15 conditioning factors

| Group | Factors |
|---|---|
| Topographic | elevation, slope, aspect, curvature, TPI, local relief |
| Hydrological | TWI, SPI, distance to stream |
| Seismic / tectonic | distance to active fault, peak ground acceleration (PGA) |
| Climatic | mean annual rainfall (CHIRPS) |
| Environmental | NDVI (Sentinel-2, spring 2022), land cover (ESA WorldCover) |
| Soil | clay % (OpenLandMap) |

## How to run

```bash
pip install -r requirements.txt

# 0) already done (files in gee_assets/):
#    python tools/shakemap_to_geotiff.py grid_m78.xml grid_m75.xml
#    python tools/make_training_points.py <inventory folder>

# 1) GEE: upload the 4 files of gee_assets/ as assets, run gee/landslide_susceptibility_gee.js,
#    run the exports, put the files in data/raw/

# 2) pipeline
python run_all.py
python tools/use_model.py "Random Forest"   # run_all picks LightGBM automatically; RF is used for the map
python src/susceptibility_map.py
python tools/map_layout.py
python src/make_report.py

# 3) web app
python webapp/create_user.py admin
python webapp/app.py          # http://127.0.0.1:5000
```

Test without real data: `python demo/make_synthetic_data.py` then `python run_all.py --fast`
(all outputs are stamped SYNTHETIC DEMO DATA); clean with `python demo/make_synthetic_data.py --clean`.

Fault data: Styron, R., & Pagani, M. (2020). The GEM Global Active Faults Database. *Earthquake Spectra*, 36(1_suppl). Licence CC BY-SA 4.0.

Landslide inventory: Yılmaz, A., Tanyas, H., Karabacak, F., Suzen, L., & Gorum, T. (2026). Comprehensive Inventory of Coseismic Landslides triggered by the 2023 Kahramanmaraş Earthquake Doublet, Türkiye (Version v2.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18532071. Paper: Yılmaz, A., Tanyaş, H., Karabacak, F. et al. (2026). Comprehensive Inventory of Coseismic Landslides Triggered by the 2023 Kahramanmaraş Earthquakes, Türkiye. *Scientific Data*. https://doi.org/10.1038/s41597-026-08188-x. The README inside the download states CC BY-NC 4.0 while the Zenodo v2.0.0 page lists CC BY 4.0 — to be safe, do not publish `gee_assets/Landslide_Inventory_EAF.zip` or `gee_assets/Training_Points_EAF.zip`.

## Not in this repository

- `data/raw/*.tif` (factor stack, Sentinel-2 images): too large for GitHub (the factor stack is 257 MB).
  Export them again with `gee/landslide_susceptibility_gee.js` (Tasks tab, Drive folder `GEE_Landslide_Project`)
  and put them in `data/raw/`. The web DSS needs `data/raw/Landslide_Factors_Stack_EAF.tif`.
- The landslide inventory and the training-point shapefiles: download the inventory from Zenodo
  (DOI 10.5281/zenodo.18532071) and run `tools/make_training_points.py`.
- `webapp/users.json`: create an account with `python webapp/create_user.py <name>`.
