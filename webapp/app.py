"""
Landslide Decision Support System (web GIS)
  * interactive map with the landslide susceptibility layer and active faults
  * click anywhere -> the 15 factors at that pixel + landslide probability + class
  * what-if scenarios (stronger / weaker earthquake shaking, rainfall, land-cover change)
  * class area statistics and model performance

First time:  python webapp/create_user.py admin      (choose a password)
Run:         python webapp/app.py                     -> http://127.0.0.1:5000
"""
import json
import os
import secrets
import sys
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from flask import (Flask, abort, jsonify, redirect, render_template, request, send_from_directory,
                   session, url_for)
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from werkzeug.security import check_password_hash

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

USERS_FILE = Path(__file__).parent / "users.json"
DEMO_MARKER = config.RAW_DIR / "SYNTHETIC_DEMO_DATA.txt"

app = Flask(__name__)
# A secret key signs the login cookie. Never hard-code it: read it from the environment,
# otherwise make a random one (users then log in again after every restart).
app.secret_key = os.environ.get("DSS_SECRET_KEY") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")


# ── Lazy-loaded resources ────────────────────────────────────────────────────
_cache = {}


def resource(name):
    if name not in _cache:
        if name == "model":
            _cache[name] = joblib.load(config.BEST_MODEL) if config.BEST_MODEL.exists() else None
        elif name == "model_info":
            p = config.BEST_MODEL_INFO
            _cache[name] = json.loads(p.read_text()) if p.exists() else None
        elif name == "meta":
            p = config.WEB_DATA_DIR / "susceptibility_meta.json"
            _cache[name] = json.loads(p.read_text()) if p.exists() else None
        elif name == "metrics":
            p = config.RESULTS_DIR / "metrics.json"
            _cache[name] = json.loads(p.read_text()) if p.exists() else None
        elif name == "stack":
            _cache[name] = rasterio.open(config.FACTOR_STACK) if config.FACTOR_STACK.exists() else None
    return _cache[name]


def load_users():
    return json.loads(USERS_FILE.read_text()) if USERS_FILE.exists() else {}


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            if request.path.startswith("/api/"):
                return jsonify(error="login required"), 401
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


# ── Helpers ──────────────────────────────────────────────────────────────────
def classify(prob):
    meta = resource("meta")
    breaks = meta["breaks"] if meta else [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    k = int(np.digitize([prob], breaks[1:-1])[0])
    return {"index": k + 1, "name": config.CLASS_NAMES[k], "color": config.CLASS_COLORS[k]}


def predict(factors: dict):
    model = resource("model")
    if model is None:
        abort(503, "Model not trained yet - run src/train_models.py")
    row = pd.DataFrame([[float(factors[f]) for f in config.FEATURES]], columns=config.FEATURES)
    row["landcover"] = row["landcover"].round().astype(int)
    prob = float(model.predict_proba(row)[0, 1])
    return {"probability": prob, "class": classify(prob)}


def factors_at(lat, lon):
    src = resource("stack")
    if src is None:
        return None
    xs, ys = [lon], [lat]
    if src.crs and src.crs.to_epsg() != 4326:
        xs, ys = warp_transform("EPSG:4326", src.crs, xs, ys)
    row, col = src.index(xs[0], ys[0])
    if not (0 <= row < src.height and 0 <= col < src.width):
        return None
    desc = list(src.descriptions)
    order = ([desc.index(f) + 1 for f in config.FEATURES]
             if all(desc) and set(desc) == set(config.FEATURES) else range(1, 16))
    vals = src.read(list(order), window=Window(col, row, 1, 1))[:, 0, 0].astype(float)
    if not np.all(np.isfinite(vals)) or np.any(vals == -9999) or (
            src.nodata is not None and np.any(vals == src.nodata)):
        return None
    return dict(zip(config.FEATURES, vals.tolist()))


# ── Pages ────────────────────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    users = load_users()
    error = None
    if request.method == "POST":
        u, p = request.form.get("username", ""), request.form.get("password", "")
        if u in users and check_password_hash(users[u], p):
            session.clear()
            session["user"] = u
            return redirect(url_for("index"))
        error = "Wrong username or password."
    return render_template("login.html", error=error, no_users=not users)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    return render_template("dashboard.html", user=session["user"], title=config.PROJECT_TITLE,
                           synthetic=DEMO_MARKER.exists())


@app.route("/figures/<path:name>")
@login_required
def figures(name):
    return send_from_directory(config.FIG_DIR, name)


# ── API ──────────────────────────────────────────────────────────────────────
@app.route("/api/meta")
@login_required
def api_meta():
    info = resource("model_info") or {}
    return jsonify(
        susceptibility=resource("meta"),
        model={"name": info.get("name"), "test_metrics": info.get("test_metrics"),
               "params": info.get("params")},
        features=config.FEATURES,
        feature_info={k: {"group": v[0], "unit": v[1], "description": v[2], "source": v[3]}
                      for k, v in config.FEATURE_INFO.items()},
        feature_ranges=info.get("feature_ranges"),
        landcover_classes=config.LANDCOVER_CLASSES,
        aoi=config.AOI_BOUNDS, study_area=config.STUDY_AREA, event=config.EVENT,
        map_center=config.MAP_CENTER, hazard=config.HAZARD, pos_label=config.POS_LABEL,
    )


@app.route("/api/point")
@login_required
def api_point():
    try:
        lat, lon = float(request.args["lat"]), float(request.args["lon"])
    except (KeyError, ValueError):
        return jsonify(error="lat and lon are required numbers"), 400
    f = factors_at(lat, lon)
    if f is None:
        return jsonify(error="No data here (outside the study area, sea or permanent water)."), 404
    return jsonify(lat=lat, lon=lon, factors=f, **predict(f))


@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    data = request.get_json(silent=True) or {}
    factors = data.get("factors", {})
    missing = [f for f in config.FEATURES if f not in factors]
    if missing:
        return jsonify(error=f"missing factors: {missing}"), 400
    try:
        return jsonify(predict(factors))
    except (TypeError, ValueError):
        return jsonify(error="factors must be numbers"), 400


@app.route("/api/metrics")
@login_required
def api_metrics():
    m = resource("metrics")
    if not m:
        return jsonify(error="no metrics yet"), 404
    keys = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC", "Kappa", "CV_AUC_mean"]
    table = lambda r: {n: {k: v[k] for k in keys} for n, v in m[r].items()}  # noqa: E731
    return jsonify(round1=table("round1"), round2=table("round2"), best=m["best_model"],
                   params={n: v.get("best_params") for n, v in m["round2"].items()},
                   importance=m.get("feature_importance", []), pso=m.get("pso_settings"))


if __name__ == "__main__":
    if not load_users():
        print("No users yet. Create one first:  python webapp/create_user.py admin")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
