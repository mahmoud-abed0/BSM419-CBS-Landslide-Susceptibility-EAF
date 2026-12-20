"""
Step 2 - Model development, training and testing
  Round 1: six classifiers with DEFAULT hyper-parameters
  Round 2: the same classifiers tuned with Particle Swarm Optimization (PSO)
  The best model (highest cross-validated AUC in round 2) is saved for mapping
  and for the web decision-support system.

Run:  python src/train_models.py            (full PSO: 12 particles x 15 iterations)
      python src/train_models.py --fast     (quick test: 5 particles x 4 iterations)
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from common import config, load_xy, warn_if_synthetic
from pso import Param, pso_optimize

warnings.filterwarnings("ignore", category=UserWarning)
RS = config.RANDOM_STATE
NUMERIC = [f for f in config.FEATURES if f != "landcover"]

MODELS = ["Logistic Regression", "SVM", "Random Forest", "XGBoost", "LightGBM", "MLP (ANN)"]

SEARCH_SPACE = {
    "Logistic Regression": [Param("C", 1e-3, 100, "log")],
    "SVM": [Param("C", 0.1, 1000, "log"), Param("gamma", 1e-4, 1, "log")],
    "Random Forest": [Param("n_estimators", 50, 400, "int"), Param("max_depth", 3, 30, "int"),
                      Param("min_samples_leaf", 1, 10, "int"), Param("max_features", 0.2, 1.0)],
    "XGBoost": [Param("n_estimators", 50, 400, "int"), Param("max_depth", 2, 10, "int"),
                Param("learning_rate", 0.01, 0.3, "log"), Param("subsample", 0.5, 1.0),
                Param("colsample_bytree", 0.5, 1.0)],
    "LightGBM": [Param("n_estimators", 50, 400, "int"), Param("num_leaves", 8, 64, "int"),
                 Param("learning_rate", 0.01, 0.3, "log"), Param("min_child_samples", 5, 40, "int"),
                 Param("colsample_bytree", 0.5, 1.0)],
    "MLP (ANN)": [Param("hidden", 8, 128, "int"), Param("alpha", 1e-5, 1e-1, "log"),
                  Param("learning_rate_init", 1e-4, 1e-2, "log")],
}


def preprocessor():
    """Scale numeric factors; one-hot encode land cover (a category, not a number)."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["landcover"]),
    ])


def make_model(name, params=None):
    p = dict(params or {})
    if name == "Logistic Regression":
        return Pipeline([("prep", preprocessor()),
                         ("clf", LogisticRegression(max_iter=5000, random_state=RS, **p))])
    if name == "SVM":
        return Pipeline([("prep", preprocessor()),
                         # Platt-calibrated SVM -> gives probabilities for the map
                         ("clf", CalibratedClassifierCV(SVC(random_state=RS, **p), ensemble=False, cv=5))])
    if name == "MLP (ANN)":
        h = p.pop("hidden", 100)
        return Pipeline([("prep", preprocessor()),
                         ("clf", MLPClassifier(hidden_layer_sizes=(h, max(h // 2, 4)) if params else (100,),
                                               max_iter=2000, random_state=RS,
                                               early_stopping=bool(params), **p))])
    if name == "Random Forest":
        return RandomForestClassifier(random_state=RS, n_jobs=-1, **p)
    if name == "XGBoost":
        return XGBClassifier(random_state=RS, n_jobs=-1, eval_metric="logloss", **p)
    if name == "LightGBM":
        return LGBMClassifier(random_state=RS, n_jobs=-1, verbose=-1, **p)
    raise ValueError(name)


def evaluate(model, X_test, y_test):
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "Specificity": tn / (tn + fp) if tn + fp else 0.0,
        "F1": f1_score(y_test, pred),
        "AUC": roc_auc_score(y_test, prob),
        "Kappa": cohen_kappa_score(y_test, pred),
    }, prob, pred


def plot_roc(probs, y_test, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, prob):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(preds, y_test, title, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, (name, pred) in zip(axes.ravel(), preds.items()):
        cm = confusion_matrix(y_test, pred)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], [config.NEG_LABEL, config.POS_LABEL])
        ax.set_yticks([0, 1], [config.NEG_LABEL, config.POS_LABEL])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=12)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--fast", action="store_true", help="quick run for testing")
    args = ap.parse_args(argv)
    if args.fast:
        args.particles, args.iters = 5, 4

    config.ensure_dirs()
    warn_if_synthetic()
    X, y = load_xy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE,
                                              stratify=y, random_state=RS)
    print(f"Training set: {len(X_tr)} points | Testing set: {len(X_te)} points (70/30, stratified)")
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=RS)

    results = {"split": {"train": len(X_tr), "test": len(X_te)},
               "pso_settings": {"particles": args.particles, "iterations": args.iters,
                                "w": "0.9 -> 0.4", "c1": 1.5, "c2": 1.5,
                                "objective": f"mean {config.CV_FOLDS}-fold CV AUC on training set"},
               "round1": {}, "round2": {}}

    # ── ROUND 1: default parameters ───────────────────────────────────────────
    print("\n=== ROUND 1 - default hyper-parameters ===")
    probs1, preds1 = {}, {}
    for name in MODELS:
        t = time.time()
        cv_auc = cross_val_score(make_model(name), X_tr, y_tr, cv=cv, scoring="roc_auc")
        model = make_model(name).fit(X_tr, y_tr)
        m, probs1[name], preds1[name] = evaluate(model, X_te, y_te)
        m.update({"CV_AUC_mean": cv_auc.mean(), "CV_AUC_std": cv_auc.std(),
                  "train_time_s": time.time() - t})
        results["round1"][name] = m
        print(f"  {name:20s} test AUC={m['AUC']:.4f}  Acc={m['Accuracy']:.4f}  CV-AUC={cv_auc.mean():.4f}")

    # ── ROUND 2: PSO-optimised parameters ─────────────────────────────────────
    print(f"\n=== ROUND 2 - PSO optimisation ({args.particles} particles x {args.iters} iterations) ===")
    probs2, preds2, fitted2, histories = {}, {}, {}, {}
    for name in MODELS:
        print(f"  {name}")
        t = time.time()

        def objective(params, _name=name):
            return cross_val_score(make_model(_name, params), X_tr, y_tr, cv=cv,
                                   scoring="roc_auc").mean()

        res = pso_optimize(objective, SEARCH_SPACE[name], n_particles=args.particles,
                           n_iter=args.iters, seed=RS)
        model = make_model(name, res.best_params).fit(X_tr, y_tr)
        m, probs2[name], preds2[name] = evaluate(model, X_te, y_te)
        cv_auc = cross_val_score(make_model(name, res.best_params), X_tr, y_tr, cv=cv, scoring="roc_auc")
        m.update({"CV_AUC_mean": cv_auc.mean(), "CV_AUC_std": cv_auc.std(),
                  "train_time_s": time.time() - t, "best_params": res.best_params,
                  "pso_evaluations": res.n_evaluations})
        results["round2"][name] = m
        fitted2[name] = model
        histories[name] = res.history
        joblib.dump(model, config.MODEL_DIR / f"{name.split(' ')[0].lower()}_pso.joblib")
        print(f"    -> test AUC={m['AUC']:.4f}  Acc={m['Accuracy']:.4f}  params={res.best_params}")

    # ── Tables ────────────────────────────────────────────────────────────────
    cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC", "Kappa",
            "CV_AUC_mean", "CV_AUC_std", "train_time_s"]
    t1 = pd.DataFrame(results["round1"]).T[cols].astype(float).round(4)
    t2 = pd.DataFrame(results["round2"]).T[cols].astype(float).round(4)
    t1.to_csv(config.RESULTS_DIR / "metrics_round1_default.csv", index_label="Model")
    t2.to_csv(config.RESULTS_DIR / "metrics_round2_pso.csv", index_label="Model")
    print("\nRound 1 (default):\n", t1.to_string())
    print("\nRound 2 (PSO):\n", t2.to_string())

    # ── Best model: chosen by cross-validated AUC (not by the test set) ───────
    best = max(MODELS, key=lambda n: (results["round2"][n]["CV_AUC_mean"], results["round2"][n]["AUC"]))
    results["best_model"] = best
    print(f"\nBest model (highest CV-AUC after PSO): {best}")
    joblib.dump(fitted2[best], config.BEST_MODEL)

    df_all = pd.read_csv(config.DATASET_CSV) if config.DATASET_CSV.exists() else X.assign(label=y)
    ranges = {f: {"min": float(df_all[f].quantile(0.01)), "max": float(df_all[f].quantile(0.99)),
                  "median": float(df_all[f].median())} for f in config.FEATURES}
    info = {"name": best, "features": config.FEATURES, "params": results["round2"][best]["best_params"],
            "test_metrics": {k: float(v) for k, v in results["round2"][best].items()
                             if isinstance(v, (int, float))},
            "feature_ranges": ranges}
    config.BEST_MODEL_INFO.write_text(json.dumps(info, indent=2))

    # ── Figures ───────────────────────────────────────────────────────────────
    plot_roc(probs1, y_te, "ROC curves - Round 1 (default parameters)", config.FIG_DIR / "roc_round1_default.png")
    plot_roc(probs2, y_te, "ROC curves - Round 2 (PSO-optimised)", config.FIG_DIR / "roc_round2_pso.png")
    plot_confusion(preds2, y_te, "Confusion matrices on the test set - Round 2 (PSO)",
                   config.FIG_DIR / "confusion_matrices_round2.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    xpos = np.arange(len(MODELS))
    for ax, metric in zip(axes, ["AUC", "Accuracy"]):
        a = [results["round1"][n][metric] for n in MODELS]
        b = [results["round2"][n][metric] for n in MODELS]
        ax.bar(xpos - 0.2, a, 0.4, label="Round 1 - default", color="#9ecae1")
        ax.bar(xpos + 0.2, b, 0.4, label="Round 2 - PSO", color="#08519c")
        for i, (va, vb) in enumerate(zip(a, b)):
            ax.text(i - 0.2, va + 0.005, f"{va:.3f}", ha="center", fontsize=7, rotation=90, va="bottom")
            ax.text(i + 0.2, vb + 0.005, f"{vb:.3f}", ha="center", fontsize=7, rotation=90, va="bottom")
        ax.set_xticks(xpos, MODELS, rotation=20)
        lo = min(a + b)
        ax.set_ylim(max(0, lo - 0.1), 1.05)
        ax.set_title(f"Test {metric}: default vs PSO")
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, h in histories.items():
        ax.plot(range(len(h)), h, marker="o", ms=3, label=name)
    ax.set_xlabel("PSO iteration")
    ax.set_ylabel(f"Best {config.CV_FOLDS}-fold CV AUC")
    ax.set_title("PSO convergence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "pso_convergence.png", dpi=150)
    plt.close(fig)

    pi = permutation_importance(fitted2[best], X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=RS)
    imp = pd.DataFrame({"factor": config.FEATURES, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance")
    imp.to_csv(config.RESULTS_DIR / "feature_importance.csv", index=False)
    results["feature_importance"] = imp.sort_values("importance", ascending=False).to_dict("records")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp.factor, imp.importance, xerr=imp["std"], color="#2171b5")
    ax.set_xlabel("Mean decrease in AUC when the factor is shuffled")
    ax.set_title(f"Permutation importance - {best}")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    results["pso_history"] = histories
    (config.RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print("\nSaved models/, results/metrics*.csv and figures. Next:  python src/susceptibility_map.py")


if __name__ == "__main__":
    main()
