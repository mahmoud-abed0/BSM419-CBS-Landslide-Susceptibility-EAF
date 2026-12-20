"""Project-wide settings. Every script imports from here, so names and paths live in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ── Hazard wording (used in figures, report and web app) ─────────────────────
HAZARD = "landslide"
HAZARD_TITLE = "Landslide"
POS_LABEL = "Landslide"          # label 1
NEG_LABEL = "Non-landslide"      # label 0

# ── Study area / event ───────────────────────────────────────────────────────
PROJECT_TITLE = ("GIS and Machine Learning-Based Earthquake-Triggered Landslide Susceptibility "
                 "Mapping and Decision Support System for the East Anatolian Fault Zone (Türkiye)")
STUDY_AREA = "Malatya – Adıyaman section of the East Anatolian Fault zone, Türkiye"
STUDY_AREA_SHORT = "East Anatolian Fault zone"
EVENT = "6 February 2023 Kahramanmaraş earthquakes (Mw 7.8 and Mw 7.5)"
AOI_BOUNDS = (37.95, 37.80, 38.75, 38.30)  # lon_min, lat_min, lon_max, lat_max (same as the GEE script)
MAP_CENTER = (38.05, 38.35)                # lat, lon for the web map "zoom" button

# ── The 15 conditioning factors (ORDER MUST MATCH THE GEE EXPORT) ─────────────
FEATURES = [
    "elevation", "slope", "aspect", "curvature", "tpi",
    "relief", "twi", "spi", "dist_river", "dist_fault",
    "pga", "rainfall", "ndvi", "landcover", "clay",
]

FEATURE_INFO = {  # name: (group, unit, short description, source)
    "elevation": ("Topographic", "m", "Height above sea level", "SRTM 30 m"),
    "slope": ("Topographic", "deg", "Terrain steepness", "SRTM 30 m"),
    "aspect": ("Topographic", "deg", "Slope direction (0-360)", "SRTM 30 m"),
    "curvature": ("Topographic", "-", "Laplacian curvature (+ convex, - concave)", "SRTM 30 m"),
    "tpi": ("Topographic", "m", "Topographic Position Index (300 m)", "SRTM 30 m"),
    "relief": ("Topographic", "m", "Local relief: max - min elevation within 500 m", "SRTM 30 m"),
    "twi": ("Hydrological", "-", "Topographic Wetness Index ln(a / tan b)", "MERIT Hydro + SRTM"),
    "spi": ("Hydrological", "-", "Stream Power Index ln(a * tan b + 1)", "MERIT Hydro + SRTM"),
    "dist_river": ("Hydrological", "m", "Distance to nearest stream", "MERIT Hydro"),
    "dist_fault": ("Seismic / tectonic", "m", "Distance to nearest active fault", "GEM Global Active Faults"),
    "pga": ("Seismic / tectonic", "%g", "Peak ground acceleration of the 2023 earthquakes", "USGS ShakeMap"),
    "rainfall": ("Climatic", "mm/yr", "Mean annual rainfall 2000-2022", "CHIRPS pentad"),
    "ndvi": ("Environmental", "-", "Pre-event vegetation index (spring 2022)", "Sentinel-2 L2A"),
    "landcover": ("Environmental", "class", "ESA WorldCover class code", "ESA WorldCover 2020"),
    "clay": ("Soil", "%", "Clay fraction at surface", "OpenLandMap"),
}

# ── Files ────────────────────────────────────────────────────────────────────
RAW_DIR = ROOT / "data" / "raw"
SAMPLES_CSV = RAW_DIR / "Landslide_Samples_EAF.csv"           # from GEE
FACTOR_STACK = RAW_DIR / "Landslide_Factors_Stack_EAF.tif"    # from GEE
INVENTORY_TIF = RAW_DIR / "Landslide_Inventory_EAF.tif"       # from GEE (optional, for figures)
S2_BEFORE = RAW_DIR / "S2_RGB_Before_Earthquake.tif"
S2_AFTER = RAW_DIR / "S2_RGB_After_Earthquake.tif"
FAULTS_ZIP = ROOT / "gee_assets" / "Active_Faults_Turkiye.zip"

DATA_DIR = ROOT / "data"
INPUTS_TXT = DATA_DIR / "Inputs.txt"
LABEL_TXT = DATA_DIR / "Label.txt"
DATASET_CSV = DATA_DIR / "dataset_clean.csv"

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MAP_DIR = RESULTS_DIR / "maps"
MODEL_DIR = ROOT / "models"
BEST_MODEL = MODEL_DIR / "best_model.joblib"
BEST_MODEL_INFO = MODEL_DIR / "best_model_info.json"

WEB_DATA_DIR = ROOT / "webapp" / "static" / "data"
REPORT_DIR = ROOT / "report"

# ── Modelling ────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

LANDCOVER_CLASSES = {  # ESA WorldCover codes
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
    60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water",
    90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen",
}

CLASS_NAMES = ["Very Low", "Low", "Moderate", "High", "Very High"]
CLASS_COLORS = ["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"]


def ensure_dirs():
    for d in (RAW_DIR, RESULTS_DIR, FIG_DIR, MAP_DIR, MODEL_DIR, WEB_DATA_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
