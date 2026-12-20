"""Small helpers shared by the pipeline scripts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

DEMO_MARKER = config.RAW_DIR / "SYNTHETIC_DEMO_DATA.txt"


def is_synthetic() -> bool:
    """True when data/raw holds the fake demo data made by demo/make_synthetic_data.py."""
    return DEMO_MARKER.exists()


def _watermark_figures():
    """With demo data, stamp every saved figure so it can never be mistaken for a real result."""
    from matplotlib.figure import Figure
    original = Figure.savefig

    def savefig(self, *args, **kwargs):
        self.text(0.5, 0.5, "SYNTHETIC DEMO DATA\nNOT REAL RESULTS", ha="center", va="center",
                  fontsize=34, color="red", alpha=0.35, rotation=25, fontweight="bold",
                  transform=self.transFigure, zorder=1000)
        return original(self, *args, **kwargs)

    Figure.savefig = savefig


if DEMO_MARKER.exists():
    _watermark_figures()


def warn_if_synthetic():
    if is_synthetic():
        print("\n" + "!" * 78)
        print("!!  WARNING: data/raw contains SYNTHETIC DEMO DATA. Results are NOT real.   !!")
        print("!!  Replace it with your Google Earth Engine exports before submitting.     !!")
        print("!" * 78 + "\n")


def load_xy():
    """Read Inputs.txt / Label.txt written by prepare_data.py."""
    if not config.INPUTS_TXT.exists():
        sys.exit("Inputs.txt not found - run  python src/prepare_data.py  first.")
    X = pd.read_csv(config.INPUTS_TXT, sep="\t")
    y = np.loadtxt(config.LABEL_TXT, dtype=int)
    missing = [f for f in config.FEATURES if f not in X.columns]
    if missing:
        sys.exit(f"Inputs.txt is missing columns: {missing}")
    return X[config.FEATURES], y
