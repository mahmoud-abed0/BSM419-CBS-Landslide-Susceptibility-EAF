"""
Checks how the selected model reacts to the what-if changes at one location.
Run:  python tools/check_scenario.py 38.05146 38.25853
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from common import config

lat, lon = (float(a) for a in sys.argv[1:3]) if len(sys.argv) >= 3 else (38.05146, 38.25853)
model = joblib.load(config.BEST_MODEL)
print("Model:", type(model).__name__, "| trees:", getattr(model, "n_estimators", "-"))

with rasterio.open(config.FACTOR_STACK) as src:
    desc = list(src.descriptions)
    order = [desc.index(f) + 1 for f in config.FEATURES] if set(desc) == set(config.FEATURES) else range(1, 16)
    r, c = src.index(lon, lat)
    vals = src.read(list(order), window=Window(c, r, 1, 1))[:, 0, 0].astype(float)
base = dict(zip(config.FEATURES, vals))


def p(**change):
    row = pd.DataFrame([{**base, **change}], columns=config.FEATURES)
    row["landcover"] = row["landcover"].round().astype(int)
    return 100 * model.predict_proba(row)[0, 1]


p0 = p()
print(f"\nPoint {lat}, {lon}: probability {p0:.1f} %  (pga {base['pga']:.1f}, rainfall {base['rainfall']:.0f}, "
      f"landcover {int(base['landcover'])})")
for m in (0.5, 0.75, 1.5, 2.0):
    print(f"  PGA x{m:<4}      -> {p(pga=base['pga'] * m):5.1f} %   ({p(pga=base['pga'] * m) - p0:+.1f})")
for m in (0.5, 1.5, 2.0):
    print(f"  rainfall x{m:<4} -> {p(rainfall=base['rainfall'] * m):5.1f} %   "
          f"({p(rainfall=base['rainfall'] * m) - p0:+.1f})")
for code in (10, 20, 30, 40, 60):
    print(f"  landcover {config.LANDCOVER_CLASSES[code]:<26} -> {p(landcover=code):5.1f} %   ({p(landcover=code) - p0:+.1f})")

if config.DATASET_CSV.exists():
    d = pd.read_csv(config.DATASET_CSV)
    for f in ("pga", "rainfall"):
        print(f"\nTraining range of {f}: {d[f].min():.1f} - {d[f].max():.1f}")
    print("Land-cover classes in the training points:", sorted(d["landcover"].round().astype(int).unique()))
