"""
Make another trained model the "selected" model (no retraining needed).

By default train_models.py selects the model with the highest cross-validated AUC.
Use this tool if you prefer another model, e.g. Random Forest for a smoother map:

    python tools/use_model.py "Random Forest"
    python src/susceptibility_map.py
    python src/make_report.py

It copies models/<model>_pso.joblib to models/best_model.joblib, updates
models/best_model_info.json and results/metrics.json, and recomputes the permutation
importance for the chosen model (same 70/30 split as in training).
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import config, load_xy  # noqa: E402

RS = config.RANDOM_STATE


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    metrics_path = config.RESULTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if name not in metrics["round2"]:
        sys.exit(f"Unknown model '{name}'. Choose one of: {list(metrics['round2'])}")
    src = config.MODEL_DIR / f"{name.split(' ')[0].lower()}_pso.joblib"
    if not src.exists():
        sys.exit(f"{src} not found - run src/train_models.py first.")

    auto_best = metrics.get("auto_best_model", metrics["best_model"])
    shutil.copyfile(src, config.BEST_MODEL)
    model = joblib.load(config.BEST_MODEL)

    # same split as train_models.py -> same test set
    X, y = load_xy()
    _, X_te, _, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=RS)
    pi = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=RS)
    imp = pd.DataFrame({"factor": config.FEATURES, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance")
    imp.to_csv(config.RESULTS_DIR / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.factor, imp.importance, xerr=imp["std"], color="#2171b5")
    ax.set_xlabel("Mean decrease in AUC when the factor is shuffled")
    ax.set_title(f"Permutation importance - {name}")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    r2 = metrics["round2"][name]
    metrics["auto_best_model"] = auto_best
    metrics["best_model"] = name
    metrics["selection_note"] = "manual" if name != auto_best else "auto"
    metrics["feature_importance"] = imp.sort_values("importance", ascending=False).to_dict("records")
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))

    info = json.loads(config.BEST_MODEL_INFO.read_text())
    info.update({"name": name, "params": r2.get("best_params"),
                 "test_metrics": {k: float(v) for k, v in r2.items() if isinstance(v, (int, float))}})
    config.BEST_MODEL_INFO.write_text(json.dumps(info, indent=2))

    print(f"Selected model is now: {name}  (test AUC = {r2['AUC']:.4f}, CV-AUC = {r2['CV_AUC_mean']:.4f})")
    print(f"Automatic choice was: {auto_best}")
    print("Top factors:", ", ".join(imp.sort_values('importance', ascending=False).factor.head(5)))
    print("Next:  python src/susceptibility_map.py   then   python src/make_report.py")


if __name__ == "__main__":
    main()
