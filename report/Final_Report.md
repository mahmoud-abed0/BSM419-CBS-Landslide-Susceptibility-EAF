# FINAL PROJECT REPORT

**BSM419 — Geographic Information Systems**\
**Department of Computer Engineering, Karabük University**\
**Instructor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab\
**Students:** Mahmoud M H Abed (2110205622); Ahmad Shadab Nazari (2110205502); Faizullah Faizy (2010205652)\
**Date:** 20 December 2026\
**GitHub repository:** <https://github.com/mahmoud-abed0/BSM419-CBS-Landslide-Susceptibility-EAF>

**Project title:** GIS and Machine Learning-Based Earthquake-Triggered Landslide Susceptibility Mapping and Decision Support System for the East Anatolian Fault Zone (Türkiye)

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
- **Location:** Malatya – Adıyaman section of the East Anatolian Fault zone, Türkiye
- **Extent:** 37.8°–38.3° N, 37.95°–38.75° E
  (≈ 3853 km² of land analysed)
- **Setting:** mountainous terrain of the Southeast Taurus range crossed by several strands of the
  East Anatolian Fault, with steep slopes, deep valleys and strong earthquake shaking in 2023
  (ShakeMap PGA in the study area ranges from about 12 to 80 %g).

![Figure 0. Study area with the coseismic landslide inventory, training points, active faults and peak ground acceleration.](../results/figures/study_area_overview.png)


### 2.2 Incident
The project uses the **6 February 2023 Kahramanmaraş earthquakes (Mw 7.8 and Mw 7.5)**. Two main shocks struck about nine hours apart and caused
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
All satellite processing was done in Google Earth Engine (GEE). Script: <https://code.earthengine.google.com/9c8e42a0ce8d563c7feb33937d8ab51e> (the script uses private assets — faults, PGA and the landslide inventory — and is provided to document the processing steps).

![Figure 1. Sentinel-2 RGB image before the earthquake.](../results/figures/s2_before.png)

![Figure 2. Sentinel-2 RGB image after the earthquake.](../results/figures/s2_after.png)


## 3. Data Preparation

### 3.1 Landslide inventory
The landslides were taken from the published polygon inventory of Yılmaz et al. (2026; Scientific Data, dataset v2.0.0 on Zenodo), which maps 20,270 coseismic landslides of the 2023 earthquake doublet as full-footprint polygons by expert visual interpretation of high-resolution (0.3 m) pre- and post-event aerial imagery, and, in a separate layer, landslides that existed before the earthquakes. The study area was placed where this inventory is densest: it contains **9,015 coseismic landslides** covering **13.65 km²** (rock falls, debris and rock avalanches, earth slides and flows). The 3 largest inventory landslides were first checked visually on the 10 m Sentinel-2 before/after images (Figure 3b), and the largest of them on very-high-resolution Google Earth imagery (Figure 3c). The automatic change-detection layer of the GEE script (NDVI loss > 0.20, brightness increase > 0.03, slope > 12°) was used as an additional visual check.

![Figure 3. Landslide inventory used in this study.](../results/figures/landslide_inventory.png)

![Figure 3b. Sentinel-2 images before (spring 2022) and after (spring 2023) the earthquakes at three of the largest inventory landslides.](../results/figures/before_after_landslides.png)

The landslide shown in Figure 3c (37.9806° N, 38.2636° E) was also checked on very-high-resolution Google Earth Pro imagery from before (11 July 2022) and after (22 August 2025) the earthquakes. A large area of fresh, bright debris appears on the slope below the Adıyaman–Çelikhan road, where the 2022 image shows an undisturbed, partly vegetated hillside. This confirms that the inventory polygon at this location corresponds to a real slope failure triggered by the 2023 earthquakes and shows how close such landslides can be to important transport routes.

![](../results/figures/Figure_3c_Final_Ready.png)\


In addition, a spatially stratified random sample of 25 inventory landslides (larger than 2,000 m², spread over the whole study area, random seed 42) was prepared, and 19 of them were checked on pre- and post-event Google Earth Pro imagery: **5 showed a clear new scar or deposit, 8 a partial or uncertain change, and 6 could not be confirmed**. 5 of the 12 sampled slides and avalanches showed a clear change, but none of the 7 rock falls: rock falls are mostly scattered boulders that could not be confirmed because of the image resolution, cliff shadows, missing images close to the event and colour differences between satellite sensors. "Not confirmed" therefore does not mean that the landslide does not exist; it shows that freely available imagery is not sufficient to map such small landslides, which supports the use of the published inventory mapped on 0.3 m aerial imagery. The full list is given in the Appendix.

### 3.2 Label preparation
The training points were prepared in Python (tools/make_training_points.py, seed 42): **one random point inside each of 600 randomly chosen landslides**, so that one large landslide cannot contribute many near-identical points, and 700 random points located **more than 200 m from any coseismic or pre-existing landslide** (883 pre-existing landslides were excluded as well). In GEE the 15 factors were extracted at every point and the first 500 valid points of each class were kept.

| Category | Points | Label | Source |
|---|---|---|---|
| Landslide | 490 | 1 | One random point inside each sampled landslide |
| Non-landslide | 500 | 0 | Random land points > 200 m from any landslide |

After removing 0 points with missing values and 10
duplicates, **990 points** remained. They were saved as `Inputs.txt`
(990 rows × 15 factors) and `Label.txt` (1 = landslide, 0 = non-landslide).

![Figure 4. Location of the landslide and non-landslide sample points.](../results/figures/sample_points.png)


### 3.3 Landslide conditioning factors (15)
The factors were chosen from the landslide susceptibility literature. Two **seismic factors** make
this an earthquake-specific model: the **distance to active faults** (GEM Global Active Faults
Database) and the **peak ground acceleration (PGA)** recorded in the USGS ShakeMaps of the two main
shocks (the larger value of the two at every pixel). All layers were resampled to a common 30 m grid in GEE.

| # | Factor | Group | Unit | Description | Source |
|------|--------------|----------------------|---------|----------------------|----------------------|
| 1 | elevation | Topographic | m | Height above sea level | SRTM 30 m |
| 2 | slope | Topographic | deg | Terrain steepness | SRTM 30 m |
| 3 | aspect | Topographic | deg | Slope direction (0-360) | SRTM 30 m |
| 4 | curvature | Topographic | - | Laplacian curvature (+ convex, - concave) | SRTM 30 m |
| 5 | tpi | Topographic | m | Topographic Position Index (300 m) | SRTM 30 m |
| 6 | relief | Topographic | m | Local relief: max - min elevation within 500 m | SRTM 30 m |
| 7 | twi | Hydrological | - | Topographic Wetness Index ln(a / tan b) | MERIT Hydro + SRTM |
| 8 | spi | Hydrological | - | Stream Power Index ln(a * tan b + 1) | MERIT Hydro + SRTM |
| 9 | dist_river | Hydrological | m | Distance to nearest stream | MERIT Hydro |
| 10 | dist_fault | Seismic / tectonic | m | Distance to nearest active fault | GEM Global Active Faults |
| 11 | pga | Seismic / tectonic | %g | Peak ground acceleration of the 2023 earthquakes | USGS ShakeMap |
| 12 | rainfall | Climatic | mm/yr | Mean annual rainfall 2000-2022 | CHIRPS pentad |
| 13 | ndvi | Environmental | - | Pre-event vegetation index (spring 2022) | Sentinel-2 L2A |
| 14 | landcover | Environmental | class | ESA WorldCover class code | ESA WorldCover 2020 |
| 15 | clay | Soil | % | Clay fraction at surface | OpenLandMap |

![Figure 5. Distribution of each factor at landslide and non-landslide points.](../results/figures/factor_boxplots.png)


### 3.4 Multicollinearity analysis
Pearson correlation and the Variance Inflation Factor (VIF) were calculated. The highest VIF was
**14.31 (twi)**. Factors with VIF > 10: **twi, spi**. Factors derived from the same DEM (e.g. TWI and SPI, or elevation and rainfall, which increases with altitude) are naturally related. They were kept because tree-based models and regularised models are robust to multicollinearity, and the factor importance of related factors is interpreted together.

| Factor | VIF | Tolerance |
|--------------|----------|-------------|
| twi | 14.307 | 0.070 |
| spi | 13.359 | 0.075 |
| slope | 7.373 | 0.136 |
| relief | 2.421 | 0.413 |
| tpi | 2.049 | 0.488 |
| rainfall | 1.789 | 0.559 |
| dist_fault | 1.664 | 0.601 |
| pga | 1.528 | 0.654 |
| dist_river | 1.442 | 0.694 |
| elevation | 1.417 | 0.706 |
| ndvi | 1.385 | 0.722 |
| landcover | 1.371 | 0.729 |
| curvature | 1.368 | 0.731 |
| clay | 1.345 | 0.743 |
| aspect | 1.027 | 0.974 |

![Figure 6. Pearson correlation matrix of the 15 factors.](../results/figures/correlation_matrix.png)


## 4. Model Development, Training & Testing

### 4.1 Training strategy
- **Split:** 693 points for training (70 %) and 297 for testing (30 %),
  stratified so both sets keep the 50/50 class balance (random seed 42).
- **Pre-processing:** numeric factors standardised (z-score) and land cover one-hot encoded for the
  Logistic Regression, SVM and MLP models; tree models use the raw values.
- **Validation:** 5-fold stratified cross-validation on the training set; the test set is
  used only once, for the final evaluation.
- **Metrics:** Accuracy, Precision, Recall (sensitivity), Specificity, F1-score, Cohen's Kappa and the
  area under the ROC curve (AUC).

### 4.2 Classifiers
Six classifiers from different families were compared: **Logistic Regression** (linear baseline),
**Support Vector Machine** (RBF kernel, Platt-calibrated probabilities), **Random Forest** (bagging),
**XGBoost** and **LightGBM** (gradient boosting), and a **Multilayer Perceptron** (artificial neural network).

### 4.3 Round 1 — default parameters
| Model | Acc. | Prec. | Recall | Spec. | F1 | AUC | Kappa | CV AUC |
|---------------------|---------|---------|----------|---------|---------|---------|---------|----------|
| Logistic Regression | 0.862 | 0.879 | 0.837 | 0.887 | 0.857 | 0.945 | 0.724 | 0.927 |
| SVM | 0.896 | 0.914 | 0.871 | 0.920 | 0.892 | 0.961 | 0.791 | 0.947 |
| Random Forest | 0.909 | 0.941 | 0.871 | 0.947 | 0.905 | 0.961 | 0.818 | 0.947 |
| XGBoost | 0.923 | 0.931 | 0.912 | 0.933 | 0.921 | 0.966 | 0.845 | 0.948 |
| LightGBM | 0.919 | 0.936 | 0.898 | 0.940 | 0.917 | 0.970 | 0.838 | 0.952 |
| MLP (ANN) | 0.872 | 0.898 | 0.837 | 0.907 | 0.866 | 0.942 | 0.744 | 0.945 |

*Acc. = accuracy, Prec. = precision, Spec. = specificity, CV AUC = mean 5-fold cross-validated AUC on the training set.*

![Figure 7. ROC curves of the six models with default parameters.](../results/figures/roc_round1_default.png)


### 4.4 Round 2 — hyper-parameters optimised with Particle Swarm Optimization (PSO)
PSO (Kennedy & Eberhart, 1995) is a population-based metaheuristic inspired by bird flocking. Each
particle is one candidate set of hyper-parameters. At every iteration a particle's velocity is updated
towards its own best position and the best position of the whole swarm:

v ← w·v + c₁·r₁·(pbest − x) + c₂·r₂·(gbest − x),  x ← x + v

Settings: 12 particles, 15 iterations, inertia weight w decreasing linearly
from 0.9 to 0.4, c₁ = c₂ = 1.5. The fitness function was the **mean 5-fold CV AUC on training set**, so the test set
was never seen during optimisation. Learning rates, C and gamma were searched on a log scale.

| Model | Optimised hyper-parameters |
|-----------------------|------------------------------------------------------------------------|
| Logistic Regression | C = 0.08855 |
| SVM | C = 5.723, gamma = 0.03485 |
| Random Forest | n_estimators = 284, max_depth = 16, min_samples_leaf = 1, max_features = 0.2 |
| XGBoost | n_estimators = 130, max_depth = 2, learning_rate = 0.1778, subsample = 0.8843, colsample_bytree = 0.9008 |
| LightGBM | n_estimators = 251, num_leaves = 48, learning_rate = 0.1626, min_child_samples = 28, colsample_bytree = 0.7443 |
| MLP (ANN) | hidden = 99, alpha = 0.0004022, learning_rate_init = 0.005495 |

| Model | Acc. | Prec. | Recall | Spec. | F1 | AUC | Kappa | CV AUC |
|---------------------|---------|---------|----------|---------|---------|---------|---------|----------|
| Logistic Regression | 0.852 | 0.881 | 0.809 | 0.893 | 0.844 | 0.943 | 0.703 | 0.928 |
| SVM | 0.879 | 0.894 | 0.857 | 0.900 | 0.875 | 0.959 | 0.757 | 0.949 |
| Random Forest | 0.899 | 0.933 | 0.857 | 0.940 | 0.894 | 0.965 | 0.798 | 0.951 |
| XGBoost | 0.879 | 0.917 | 0.830 | 0.927 | 0.871 | 0.964 | 0.757 | 0.952 |
| LightGBM | 0.906 | 0.916 | 0.891 | 0.920 | 0.903 | 0.968 | 0.811 | 0.953 |
| MLP (ANN) | 0.855 | 0.877 | 0.823 | 0.887 | 0.849 | 0.944 | 0.710 | 0.942 |

![Figure 8. PSO convergence (best cross-validated AUC per iteration).](../results/figures/pso_convergence.png)

![Figure 9. ROC curves of the PSO-optimised models.](../results/figures/roc_round2_pso.png)

![Figure 10. Confusion matrices of the PSO-optimised models on the test set.](../results/figures/confusion_matrices_round2.png)


### 4.5 Model comparison & selection
![Figure 11. Test AUC and accuracy before and after PSO optimisation.](../results/figures/model_comparison.png)


The highest cross-validated AUC after PSO was obtained by **LightGBM** (CV-AUC = 0.9528, test AUC = 0.9677). However, LightGBM gives probabilities very close to 0 or 1, which produces a map with almost no intermediate classes. **Random Forest** was therefore chosen for mapping: its accuracy is almost the same (CV-AUC = 0.9506, test AUC = 0.9645), but averaging the votes of many independent trees gives a smoother, more interpretable susceptibility map and more meaningful what-if scenarios in the DSS. The selected model is **Random Forest**:
cross-validated AUC = 0.9506 ± 0.0072, test AUC = 0.9645,
accuracy = 0.8990, F1 = 0.8936 and Kappa = 0.7978
(default parameters: test AUC = 0.9613, accuracy = 0.9091).

### 4.6 Factor importance
Permutation importance measures how much the test AUC of the selected model drops when one factor is
randomly shuffled. The three most influential factors are **elevation, slope, ndvi**. The seismic factors
rank **8** (PGA) and **5** (distance to fault) out of 15.

| Factor | Mean AUC decrease | Std |
|--------------|---------------------|----------|
| elevation | 0.0537 | 0.0080 |
| slope | 0.0252 | 0.0063 |
| ndvi | 0.0207 | 0.0047 |
| relief | 0.0160 | 0.0043 |
| dist_fault | 0.0115 | 0.0031 |
| dist_river | 0.0055 | 0.0038 |
| rainfall | 0.0045 | 0.0017 |
| pga | 0.0039 | 0.0014 |
| clay | 0.0035 | 0.0035 |
| aspect | 0.0034 | 0.0008 |
| landcover | 0.0012 | 0.0016 |
| tpi | 0.0009 | 0.0022 |
| spi | 0.0006 | 0.0019 |
| twi | 0.0001 | 0.0013 |
| curvature | -0.0009 | 0.0017 |

![Figure 12. Permutation importance of the 15 factors.](../results/figures/feature_importance.png)


## 5. Landslide Susceptibility Mapping

### 5.1 Methodology
The 15 factors were exported from GEE as one 15-band GeoTIFF (30 m). The selected Random Forest model was
applied to every land pixel to obtain the probability of landslide occurrence (0–1). The probabilities
were grouped into five classes with **Jenks natural breaks**. The final map layout (Figure 13b), with a
hillshade, the active faults and the landslide inventory, was prepared in Python (rasterio, geopandas and
matplotlib; `tools/map_layout.py`). The probability and class rasters (`results/maps/*.tif`) are standard
GeoTIFFs with an embedded colour table and can be opened directly in ArcGIS or QGIS.

### 5.2 Output
![Figure 13. Earthquake-triggered landslide susceptibility map (five classes).](../results/figures/susceptibility_map_classes.png)

![Figure 13b. Final landslide susceptibility map layout with active faults and the coseismic landslide inventory.](../results/figures/susceptibility_map_layout.png)

![Figure 14. Landslide probability map.](../results/figures/susceptibility_map_probability.png)


### 5.3 Class distribution and validation
| Class | Probability range | Area (km²) | Area (%) | Landslide points (%) | Frequency ratio |
|-------------|--------------------|--------------|------------|------------------|------------------|
| Very Low | 0.000 - 0.130 | 1402.260 | 36.390 | 0.000 | 0.000 |
| Low | 0.130 - 0.271 | 1078.710 | 28.000 | 1.430 | 0.051 |
| Moderate | 0.271 - 0.444 | 683.720 | 17.740 | 3.670 | 0.207 |
| High | 0.444 - 0.660 | 432.410 | 11.220 | 9.590 | 0.855 |
| Very High | 0.660 - 1.000 | 255.980 | 6.640 | 85.310 | 12.847 |

**17.9 %** of the study area falls into the High and Very High classes, and these classes contain **94.9 %** of the landslide points.
The frequency ratio (share of landslide points ÷ share of area) increases steadily from the Very Low to the Very High class, which shows that the map ranks the terrain consistently with the observed landslides.

![Figure 15. Area of each class compared with the share of landslide points.](../results/figures/class_area_vs_events.png)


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

![Figure 16. Login page of the decision support system.](../results/figures/dss_login.png)

![Figure 17. Main map view with the susceptibility layer, active faults and legend.](../results/figures/dss_map.png)

![Figure 18. Point analysis: factor values and predicted landslide probability at a selected location.](../results/figures/dss_point.png)

![Figure 19. What-if scenario: change in landslide probability after changing the earthquake shaking or rainfall.](../results/figures/dss_whatif.png)

![Figure 20. Area statistics: share of each susceptibility class and frequency-ratio validation.](../results/figures/dss_stats.png)

![Figure 21. Model page: test-set performance and the most influential factors.](../results/figures/dss_model.png)


## 7. Discussion & Limitations

**Choice of model for mapping.** LightGBM reached the highest cross-validated AUC after PSO (0.953; test AUC 0.968), but its predicted probabilities were concentrated near 0 and 1: its map placed 80.8 % of the area in the Very Low class and 11.3 % in the Very High class, with almost nothing in between. Random Forest was only slightly less accurate (CV-AUC 0.951; test AUC 0.965) and, because it averages the votes of many independent trees, it produced a smoother and more interpretable map: the High and Very High classes cover 17.9 % of the study area but contain 94.9 % of the landslide points, and the frequency ratio rises from 0.00 (Very Low) to 12.85 (Very High). For a decision support system, a map with meaningful intermediate classes is more useful than a nearly binary one, so Random Forest was used.

**Effect of PSO.** PSO changed the Random Forest model only slightly (CV-AUC from 0.947 to 0.951; test AUC from 0.961 to 0.965). With default parameters the tree-based models already perform very well on this data set, so the main benefit of PSO is a more stable model rather than a large gain in accuracy.

**Factor importance.** Elevation, slope and ndvi were the most important factors. The high importance of elevation should be interpreted with care: landslides are concentrated in the deep valleys cut along the East Anatolian Fault (median elevation 1,218 m at landslide points against 1,472 m at non-landslide points), so elevation partly acts as a proxy for the fault valley. PGA ranked 8 of 15, not because shaking is unimportant, but because the ShakeMap grid (~1 km) is very smooth and almost the whole study area experienced strong shaking, so PGA varies little between nearby landslide and non-landslide points; the landslides follow the steep valleys around the faults more closely than the PGA maximum (Figure 0).

**No-data areas.** Pixels where at least one factor has no value, mainly water bodies (reservoirs), were not classified and appear grey on the map.

**Limitations:**

- **Inventory:** the published inventory is used as ground truth; its completeness depends on the imagery used by its authors.
- **Spatial autocorrelation:** only one point was taken per landslide, but landslides occur in clusters, so neighbouring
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
classifiers were trained on 990 landslide/non-landslide points described by 15
conditioning factors, including peak ground acceleration and distance to active faults, and their
hyper-parameters were optimised with Particle Swarm Optimization. The Random Forest model achieved a test
AUC of 0.965. The most influential factors were elevation, slope, ndvi. 17.9 % of the study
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

## Appendix A. Visual verification of inventory landslides on Google Earth Pro

Spatially stratified random sample of 25 inventory landslides (seed 42); 19 were checked. The sample can be opened in Google Earth Pro with `Verification_25_Landslides.kml`.

| ID | Lat (°N) | Lon (°E) | Type | Area (ha) | Before | After | Result | Note |
|-------|------------|------------|--------------------|-------------|-----------|-----------|---------------|-------------------------------------------------|
| V01 | 38.28897 | 38.54922 | Earth Slide | 1.45 | 2022-10 | 2024-11 | not visible | same morphology in 2022, no fresh scar visible |
| V02 | 38.25179 | 38.22542 | Rock Fall | 2.05 | 2022-04 | 2023-06 | not visible | rock fall, scattered boulders possible but no clear new scar |
| V03 | 38.25064 | 38.21299 | Rock Fall | 0.72 | 2018-03 | 2023-06 | partial | light debris near top and possible rockfall tracks, nearest pre-event image 2018 |
| V04 | 38.20538 | 38.44706 | Earth Slide | 0.57 | 2020-08 | 2024-11 | not visible | low-resolution pre-event image, post-event image mostly in shadow |
| V05 | 38.18129 | 38.659 | Rock Avalanche | 0.67 | n/a | n/a | clear | vegetation removed along the track, fresh rock debris at the toe |
| V06 | 38.1804 | 37.98863 | Rock Fall | 0.29 | n/a | 2025-08 | partial | boulders along the runout path in 2025, pre-event image too blurry to confirm |
| V07 | 38.16991 | 37.99068 | Rock Fall | 1.45 | 2022-10 | 2025-08 | not visible | vegetation intact, pre-event image blurry |
| V11 | 38.1262 | 38.59685 | Debris Avalanche | 0.74 | 2020-08 | n/a | partial | lighter strip with fewer shrubs, no distinct scar, different viewing angles |
| V12 | 38.12043 | 38.59686 | Debris Avalanche | 0.35 | n/a | n/a | partial | light debris tongue matching the polygon after the event, pre-event image too blurry |
| V13 | 38.05592 | 38.45163 | Complex | 1.22 | 2020-08 | 2024-11 | clear | new hummocky debris surface, trees removed, road section crossing the landslide rebuilt |
| V14 | 38.04018 | 38.71165 | Debris Avalanche | 0.57 | 2020-12 | 2024-07 | partial | possible debris track with fewer shrubs, sensor colour difference |
| V15 | 37.99158 | 38.38021 | Rock Avalanche | 2.8 | 2020-08 | 2025-08 | clear | fresh bright rock debris in the lower half, shrubs buried |
| V18 | 37.92795 | 38.00637 | Earth Slide | 0.34 | 2022-09 | n/a | clear | smooth slope replaced by a head scarp and fresh debris streaks |
| V19 | 37.92754 | 38.14259 | Complex | 3.53 | 2022-09 | 2025-10 | clear | new head scarp at the plateau edge, gullies buried, debris lobe reaching the valley |
| V20 | 37.9212 | 38.66886 | Rock Fall | 0.41 | 2020-12 | 2024-07 | not visible | bare rocky area already present in 2020, shrubs unchanged |
| V21 | 37.91664 | 38.56001 | Debris Avalanche | 1.22 | 2020-12 | 2023-11 | partial | grey flow-textured deposit in the lower lobe, sensor colour difference |
| V23 | 37.88234 | 38.08599 | Rock Fall | 0.62 | 2020-10 | 2025-10 | partial | grey debris streaks in the upper part in 2025, resolution difference |
| V24 | 37.88099 | 38.04374 | Debris Avalanche | 0.36 | n/a | 2025-10 | not visible | post-event image in cliff shadow |
| V25 | 37.87044 | 38.26188 | Rock Fall | 0.23 | 2020-09 | 2025-08 | partial | scattered boulders in the lower part in 2025, upper part in shadow in 2020 |

