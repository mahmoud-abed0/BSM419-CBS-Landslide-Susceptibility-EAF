"""
Step 1 - Data preparation
  * reads the sample points exported from Google Earth Engine
  * cleans them (missing values, duplicates) and checks class balance
  * writes Inputs.txt (15 factors) and Label.txt (1 = landslide, 0 = non-landslide)
  * multicollinearity check (Pearson correlation + VIF) and descriptive figures

Run:  python src/prepare_data.py
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import config, warn_if_synthetic

F = config.FEATURES


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Variance Inflation Factor: VIF_j = 1 / (1 - R2_j), R2_j from regressing factor j on the others."""
    Z = (X - X.mean()) / X.std(ddof=0)
    rows = []
    for col in Z.columns:
        y = Z[col].values
        A = np.column_stack([np.ones(len(Z)), Z.drop(columns=col).values])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - ((y - A @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        vif = np.inf if r2 >= 1 else 1 / (1 - r2)
        rows.append({"factor": col, "R2": round(r2, 4), "VIF": round(vif, 3),
                     "tolerance": round(1 - r2, 4)})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def main():
    config.ensure_dirs()
    warn_if_synthetic()
    if not config.SAMPLES_CSV.exists():
        sys.exit(f"Not found: {config.SAMPLES_CSV}\nExport '{config.SAMPLES_CSV.stem}' from GEE "
                 "and put the CSV in data/raw/.")

    raw = pd.read_csv(config.SAMPLES_CSV)
    print(f"Read {len(raw)} rows from {config.SAMPLES_CSV.name}")
    need = F + ["label"]
    missing = [c for c in need if c not in raw.columns]
    if missing:
        sys.exit(f"CSV is missing columns {missing}. Did you change the GEE 'columns' list?")

    keep = [c for c in ["longitude", "latitude"] if c in raw.columns] + need
    df = raw[keep].replace([np.inf, -np.inf], np.nan)
    n0 = len(df)
    df = df.dropna()
    dropped_nan = n0 - len(df)
    if {"longitude", "latitude"} <= set(df.columns):
        n1 = len(df)
        df = df.drop_duplicates(subset=["longitude", "latitude"])
        dropped_dup = n1 - len(df)
    else:
        dropped_dup = 0
    df["label"] = df["label"].astype(int)
    df["landcover"] = df["landcover"].round().astype(int)
    df = df.reset_index(drop=True)

    counts = df["label"].value_counts().to_dict()
    print(f"Removed {dropped_nan} rows with missing values and {dropped_dup} duplicates")
    print(f"Final dataset: {len(df)} points  ->  {config.POS_LABEL.lower()} (1): {counts.get(1, 0)}, "
          f"{config.NEG_LABEL.lower()} (0): {counts.get(0, 0)}")
    if min(counts.get(0, 0), counts.get(1, 0)) < 50:
        sys.exit("Too few points in one class - check the inventory / sampling in GEE.")

    # ── Deliverables: Inputs.txt + Label.txt (tab separated, same style as the course) ──
    df[F].to_csv(config.INPUTS_TXT, sep="\t", index=False)
    np.savetxt(config.LABEL_TXT, df["label"].values, fmt="%d")
    df.to_csv(config.DATASET_CSV, index=False)
    print(f"Wrote {config.INPUTS_TXT.name} ({len(df)} x {len(F)}) and {config.LABEL_TXT.name}")

    # ── Descriptive statistics by class ──
    desc = df.groupby("label")[F].agg(["mean", "std"]).T.round(3)
    desc.to_csv(config.RESULTS_DIR / "descriptive_stats_by_class.csv")

    # ── Multicollinearity ──
    corr = df[F].corr(method="pearson")
    corr.round(3).to_csv(config.RESULTS_DIR / "correlation_matrix.csv")
    vif = vif_table(df[F])
    vif.to_csv(config.RESULTS_DIR / "vif.csv", index=False)
    print("\nVariance Inflation Factor (VIF > 10 means strong multicollinearity):")
    print(vif.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(F)), F, rotation=60, ha="right")
    ax.set_yticks(range(len(F)), F)
    for i in range(len(F)):
        for j in range(len(F)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title(f"Correlation matrix of the 15 {config.HAZARD} conditioning factors")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "correlation_matrix.png", dpi=150)
    plt.close(fig)

    # ── Factor distributions: class 1 vs class 0 ──
    fig, axes = plt.subplots(3, 5, figsize=(17, 10))
    for ax, f in zip(axes.ravel(), F):
        data = [df.loc[df.label == 0, f], df.loc[df.label == 1, f]]
        bp = ax.boxplot(data, tick_labels=[config.NEG_LABEL, config.POS_LABEL], patch_artist=True, widths=0.6,
                        showfliers=False)
        for patch, c in zip(bp["boxes"], ["#74add1", "#d73027"]):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)
        unit = config.FEATURE_INFO[f][1]
        ax.set_title(f"{f} ({unit})", fontsize=10)
    fig.suptitle(f"Distribution of each factor at {config.HAZARD} and {config.NEG_LABEL.lower()} points", fontsize=14)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "factor_boxplots.png", dpi=130)
    plt.close(fig)

    # ── Point locations ──
    if {"longitude", "latitude"} <= set(df.columns):
        fig, ax = plt.subplots(figsize=(8, 6))
        for lab, c, name in [(0, "#1a9850", f"{config.NEG_LABEL} (0)"), (1, "#d73027", f"{config.POS_LABEL} (1)")]:
            s = df[df.label == lab]
            ax.scatter(s.longitude, s.latitude, s=8, c=c, label=f"{name}: {len(s)}", alpha=0.8)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_aspect(1 / np.cos(np.deg2rad(df.latitude.mean())))
        ax.legend()
        ax.set_title("Training / testing points")
        fig.tight_layout()
        fig.savefig(config.FIG_DIR / "sample_points.png", dpi=150)
        plt.close(fig)

    summary = {"n_points": int(len(df)), "n_pos": int(counts.get(1, 0)),
               "n_neg": int(counts.get(0, 0)), "dropped_missing": int(dropped_nan),
               "dropped_duplicates": int(dropped_dup),
               "max_vif": {"factor": vif.iloc[0]["factor"], "VIF": float(vif.iloc[0]["VIF"])},
               "high_vif_factors": vif.loc[vif.VIF > 10, "factor"].tolist()}
    (config.RESULTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nFigures saved to results/figures/. Next:  python src/train_models.py")


if __name__ == "__main__":
    main()
