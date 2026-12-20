/*******************************************************************************
 * BSM419 - Geographic Information Systems - Final Project
 * Earthquake-Triggered Landslide Susceptibility Mapping (GIS + Machine Learning)
 * Study area : Malatya - Adıyaman section of the East Anatolian Fault zone
 * Event      : 6 February 2023 Kahramanmaraş earthquakes (Mw 7.8 and Mw 7.5)
 *
 * What this script does (run in https://code.earthengine.google.com):
 *   1. Defines the study area (AOI).
 *   2. Builds Sentinel-2 images of the SAME SEASON before (spring 2022) and after
 *      (spring 2023) the earthquake, and highlights NEW bare-soil scars on slopes
 *      = landslide CANDIDATES (to help you map the landslides).
 *   3. Takes the landslide inventory from one of three sources (LABEL_SOURCE):
 *        'inventory'  -> published inventory of Yılmaz et al. (2026), Zenodo v2.0.0 + training points made
 *                        with tools/make_training_points.py   (DEFAULT, recommended)
 *        'manual'     -> polygons you draw yourself (see STEP A below)
 *        'candidates' -> the automatic candidates only (quick test, more errors)
 *   4. Builds 15 landslide conditioning factors (incl. distance to active faults
 *      and peak ground acceleration of the earthquake).
 *   5. Samples 500 landslide (1) + 500 non-landslide (0) points  -> CSV for Python.
 *   6. Exports the 15-band factor stack (GeoTIFF) used to draw the final map.
 *
 * BEFORE RUNNING - upload these assets (Assets tab -> NEW), all files are in gee_assets/:
 *   a) Shape files from Active_Faults_Turkiye.zip     -> asset  Active_Faults_Turkiye
 *   b) GeoTIFF   PGA_2023_Kahramanmaras.tif           -> asset  PGA_2023_Kahramanmaras
 *   c) Shape files from Landslide_Inventory_EAF.zip   -> asset  Landslide_Inventory_EAF
 *   d) Shape files from Training_Points_EAF.zip       -> asset  Training_Points_EAF
 *   Then replace YOUR_USERNAME below with your own Earth Engine user / project path.
 ******************************************************************************/

// =============================================================================
// 0. SETTINGS
// =============================================================================
var ASSET_ROOT = 'projects/omega-baton-477422-r5/assets/';           // e.g. 'users/ali/' or 'projects/my-gee-project/assets/'
var FAULTS_ALL = ee.FeatureCollection(ASSET_ROOT + 'Active_Faults_Turkiye');
var PGA = ee.Image(ASSET_ROOT + 'PGA_2023_Kahramanmaras');  // peak ground acceleration (%g)

// Study area chosen where the published inventory is densest (9,015 coseismic landslides)
var AOI = ee.Geometry.Rectangle([37.95, 37.80, 38.75, 38.30]);

var LABEL_SOURCE = 'inventory';   // 'inventory', 'manual' or 'candidates'
var INVENTORY = ee.FeatureCollection(ASSET_ROOT + 'Landslide_Inventory_EAF');
var TRAIN_POINTS = ee.FeatureCollection(ASSET_ROOT + 'Training_Points_EAF');
// Big landslides (> 2500 m2) for the visual check on Sentinel-2 (yellow outlines)
var BIG = INVENTORY.map(function (f) { return f.set('area_m2', f.area(1)); })
  .filter(ee.Filter.gt('area_m2', 2500));

// Same season before and after -> avoids confusing spring growth with landslides
var BEFORE_START = '2022-04-01', BEFORE_END = '2022-06-30';
var AFTER_START  = '2023-04-01', AFTER_END  = '2023-06-30';

var NDVI_DROP = -0.20;      // NDVI after - before (vegetation loss)
var BRIGHT_RISE = 0.03;     // reflectance increase (fresh soil / rock is brighter)
var MIN_SLOPE = 12;         // degrees - landslides need slopes
var MIN_PIXELS = 6;         // at 10 m -> at least 600 m2
var BUFFER_NON = 200;       // m - non-landslide points stay this far from landslides
var N_POINTS = 500;
var SEED = 42;
var EXPORT_SCALE = 30;
var DRIVE_FOLDER = 'GEE_Landslide_Project';

// only the faults near the study area -> much faster distance computation
var FAULTS = FAULTS_ALL.filterBounds(AOI.buffer(80000));

Map.centerObject(AOI, 10);
Map.addLayer(ee.Image().paint(AOI, 0, 2), {palette: ['yellow']}, 'Study area');
Map.addLayer(FAULTS, {color: 'red'}, 'Active faults (GEM)');

var srtm = ee.Image('USGS/SRTMGL1_003');
var slopeDeg = ee.Terrain.slope(srtm);
var worldcover = ee.ImageCollection('ESA/WorldCover/v100').first().select('Map');
var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0);
var land = jrc.lt(50).clip(AOI);

// =============================================================================
// 1. SENTINEL-2 BEFORE / AFTER (same season)
// =============================================================================
function maskS2(img) {
  var scl = img.select('SCL');
  var ok = scl.eq(4).or(scl.eq(5)).or(scl.eq(6)).or(scl.eq(7));  // vegetation, bare soil, water, unclassified
  return img.updateMask(ok).divide(10000).copyProperties(img, ['system:time_start']);
}
function s2(start, end) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(AOI).filterDate(start, end)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
    .map(maskS2).median().clip(AOI);
}
var before = s2(BEFORE_START, BEFORE_END);
var after = s2(AFTER_START, AFTER_END);
var rgbVis = {bands: ['B4', 'B3', 'B2'], min: 0, max: 0.3};
Map.addLayer(before, rgbVis, 'S2 RGB BEFORE (spring 2022)', false);
Map.addLayer(after, rgbVis, 'S2 RGB AFTER (spring 2023)', true);

var ndviB = before.normalizedDifference(['B8', 'B4']);
var ndviA = after.normalizedDifference(['B8', 'B4']);
var dNDVI = ndviA.subtract(ndviB).rename('dNDVI');
var brightB = before.select(['B2', 'B3', 'B4']).reduce(ee.Reducer.mean());
var brightA = after.select(['B2', 'B3', 'B4']).reduce(ee.Reducer.mean());
var dBright = brightA.subtract(brightB);
Map.addLayer(dNDVI, {min: -0.5, max: 0.5, palette: ['red', 'white', 'green']}, 'NDVI change (after - before)', false);

// =============================================================================
// 2. LANDSLIDE CANDIDATES (automatic) -> help for mapping
// =============================================================================
var candidates = dNDVI.lt(NDVI_DROP)
  .and(dBright.gt(BRIGHT_RISE))
  .and(slopeDeg.gt(MIN_SLOPE))
  .and(worldcover.neq(50))    // not built-up (collapsed buildings are not landslides)
  .and(worldcover.neq(40))    // not cropland (harvest / ploughing)
  .and(land);
candidates = candidates.updateMask(candidates.connectedPixelCount(50).gte(MIN_PIXELS)).selfMask();
Map.addLayer(candidates, {palette: ['ff00ff']}, 'Landslide candidates (automatic)');

/* STEP A - MANUAL MAPPING (recommended, makes the inventory reliable):
 *   1. Zoom in on each magenta candidate. Switch between the BEFORE and AFTER
 *      RGB layers. A landslide = a fresh, bright scar on a slope that was green before.
 *   2. With the polygon tool (top-left of the map) draw the real landslides.
 *      Name the geometry layer  landslides  and set "Import as" FeatureCollection.
 *   3. Set LABEL_SOURCE = 'manual' and run again.
 *   Aim for 100-200 landslides; each gives several 30 m points.               */
var landslideMask;
if (LABEL_SOURCE === 'manual') {
  landslideMask = ee.Image(0).paint(landslides, 1).selfMask();          // eslint-disable-line no-undef
} else if (LABEL_SOURCE === 'inventory') {
  landslideMask = ee.Image(0).paint(INVENTORY, 1).selfMask();
  Map.addLayer(INVENTORY.style({color: 'ff0000', fillColor: 'ff000055', width: 1}), {}, 'Inventory polygons', false);
} else {
  landslideMask = candidates;
}
landslideMask = landslideMask.clip(AOI).rename('landslide');
Map.addLayer(landslideMask, {palette: ['ff0000']}, 'Landslide inventory used (' + LABEL_SOURCE + ')');
Map.addLayer(BIG.style({color: 'yellow', fillColor: '00000000', width: 2}), {}, 'Big landslides (> 2500 m2)');

var lsArea = landslideMask.multiply(ee.Image.pixelArea()).divide(1e6)
  .reduceRegion({reducer: ee.Reducer.sum(), geometry: AOI, scale: 10, maxPixels: 1e10, tileScale: 4});
print('Landslide area (km2):', lsArea);

// =============================================================================
// 3. FIFTEEN LANDSLIDE CONDITIONING FACTORS
// =============================================================================
var dem = srtm.toFloat().clip(AOI);
var merit = ee.Image('MERIT/Hydro/v1_0_1');
var upa = merit.select('upa');
var proj30 = ee.Projection('EPSG:4326').atScale(EXPORT_SCALE);

// --- Topographic
var elevation = dem.rename('elevation');                                         // 1
var slope = ee.Terrain.slope(dem).rename('slope');                               // 2
var aspect = ee.Terrain.aspect(dem).rename('aspect');                            // 3
var curvature = dem.convolve(ee.Kernel.laplacian8({normalize: false}))
  .multiply(-1).rename('curvature');                                             // 4
var tpi = dem.subtract(dem.focal_mean(300, 'circle', 'meters')).rename('tpi');   // 5
var relief = dem.focal_max(500, 'circle', 'meters')
  .subtract(dem.focal_min(500, 'circle', 'meters')).rename('relief');            // 6 local relief (m)

// --- Hydrological
var tanSlope = slope.multiply(Math.PI / 180).tan().max(0.001);
var sca = upa.multiply(1e6).divide(90);
var twi = sca.divide(tanSlope).log().rename('twi');                              // 7
var spi = sca.multiply(tanSlope).add(1).log().rename('spi');                     // 8
var streams = upa.gt(1).unmask(0);
var distRiver = streams.fastDistanceTransform(512, 'pixels', 'squared_euclidean')
  .sqrt().multiply(ee.Image.pixelArea().sqrt()).reproject(proj30).rename('dist_river'); // 9

// --- Seismic / tectonic
var distFault = FAULTS.distance(60000, 50).unmask(60000).rename('dist_fault');   // 10 (m)
var pga = PGA.rename('pga');                                                     // 11 (%g)

// --- Climate, vegetation, land cover, soil
var rainfall = ee.ImageCollection('UCSB-CHG/CHIRPS/PENTAD')                    // 5-day totals (lighter than daily)
  .filterDate('2000-01-01', '2023-01-01').select('precipitation')
  .sum().divide(23).rename('rainfall');                                          // 12 mean annual (mm)
var ndvi = ndviB.rename('ndvi');                                                 // 13 pre-event NDVI
var landcover = worldcover.rename('landcover');                                  // 14 ESA class code
var clay = ee.Image('OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02')
  .select('b0').rename('clay');                                                  // 15 % clay

// ORDER MUST MATCH FEATURES in config.py
var factors = ee.Image.cat([
  elevation, slope, aspect, curvature, tpi, relief,
  twi, spi, distRiver, distFault, pga,
  rainfall, ndvi, landcover, clay
]).toFloat().clip(AOI);
factors = factors.updateMask(land).updateMask(factors.mask().reduce(ee.Reducer.min()));
print('Factor bands:', factors.bandNames());

Map.addLayer(pga, {min: 0, max: 100, palette: ['white', 'yellow', 'red']}, 'PGA (%g)', false);
Map.addLayer(distFault, {min: 0, max: 30000, palette: ['red', 'white']}, 'Distance to fault', false);

// =============================================================================
// 4. TRAINING / TESTING POINTS (500 landslide + 500 non-landslide)
// =============================================================================
var near = landslideMask.unmask(0).focal_max(BUFFER_NON, 'circle', 'meters');
var label = ee.Image(0).where(near, -1).where(landslideMask.unmask(0), 1)
  .rename('label').toInt();
label = label.updateMask(label.neq(-1));     // buffer zone is excluded from sampling
var samples;
if (LABEL_SOURCE === 'inventory') {
  // Points prepared in Python: one random point inside each landslide (label 1) and random
  // points > 200 m from any co- or pre-seismic landslide (label 0). Keep 500 valid points each.
  var sampled = factors.addBands(ee.Image.pixelLonLat()).sampleRegions({
    collection: TRAIN_POINTS, properties: ['label'], scale: EXPORT_SCALE, geometries: true,
    tileScale: 4   // smaller tiles -> avoids 'memory limit' errors in the export
  });
  samples = sampled.filter(ee.Filter.eq('label', 1)).limit(N_POINTS)
    .merge(sampled.filter(ee.Filter.eq('label', 0)).limit(N_POINTS));
} else {
  var stack = factors.addBands(label).addBands(ee.Image.pixelLonLat());
  samples = stack.stratifiedSample({
    numPoints: 0, classBand: 'label', classValues: [0, 1], classPoints: [N_POINTS, N_POINTS],
    region: AOI, scale: EXPORT_SCALE, seed: SEED, geometries: true, dropNulls: true, tileScale: 4
  });
}
// Counting the sampled points interactively can exceed the 5-minute limit of the Code Editor
// ("Computation timed out"). The export below has no such limit: run Landslide_Samples_EAF in
// the Tasks tab and check the counts in the CSV. To try the counts here, set SHOW_COUNTS = true.
var SHOW_COUNTS = false;
if (SHOW_COUNTS) {
  print('Landslide points (1):', samples.filter(ee.Filter.eq('label', 1)).size());
  print('Non-landslide points (0):', samples.filter(ee.Filter.eq('label', 0)).size());
}
Map.addLayer(TRAIN_POINTS.filter(ee.Filter.eq('label', 1)), {color: 'red'}, 'Landslide points', false);
Map.addLayer(TRAIN_POINTS.filter(ee.Filter.eq('label', 0)), {color: 'green'}, 'Non-landslide points', false);

// =============================================================================
// 5. EXPORTS  (Tasks tab -> RUN each one)
// =============================================================================
var columns = ['longitude', 'latitude', 'elevation', 'slope', 'aspect', 'curvature', 'tpi',
  'relief', 'twi', 'spi', 'dist_river', 'dist_fault', 'pga', 'rainfall', 'ndvi',
  'landcover', 'clay', 'label'];

Export.table.toDrive({collection: samples, description: 'Landslide_Samples_EAF',
  folder: DRIVE_FOLDER, fileFormat: 'CSV', selectors: columns});
Export.table.toDrive({collection: samples, description: 'Landslide_Samples_EAF_SHP',
  folder: DRIVE_FOLDER, fileFormat: 'SHP'});
Export.image.toDrive({image: factors.unmask(-9999, false), description: 'Landslide_Factors_Stack_EAF',
  folder: DRIVE_FOLDER, region: AOI, scale: EXPORT_SCALE, crs: 'EPSG:4326', maxPixels: 1e10});
Export.image.toDrive({image: landslideMask.unmask(0).toByte(), description: 'Landslide_Inventory_EAF',
  folder: DRIVE_FOLDER, region: AOI, scale: 10, crs: 'EPSG:4326', maxPixels: 1e10});
Export.image.toDrive({image: before.visualize(rgbVis), description: 'S2_RGB_Before_Earthquake',
  folder: DRIVE_FOLDER, region: AOI, scale: 20, crs: 'EPSG:4326', maxPixels: 1e10});
Export.image.toDrive({image: after.visualize(rgbVis), description: 'S2_RGB_After_Earthquake',
  folder: DRIVE_FOLDER, region: AOI, scale: 20, crs: 'EPSG:4326', maxPixels: 1e10});
// If you drew polygons, also save them (Shapefile) for ArcGIS and the report:
// Export.table.toDrive({collection: landslides, description: 'Landslide_Polygons_Manual',
//   folder: DRIVE_FOLDER, fileFormat: 'SHP'});