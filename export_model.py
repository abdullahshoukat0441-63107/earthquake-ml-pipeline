# export_model.py
# The bridge between the Python model and the web app (Project 2).
#
# ml.py saves the trained pipeline as a joblib file - great for Python, but a
# browser cannot read it. This script unpacks the fitted pipeline into plain
# JSON numbers (web/data/ml_model.json): the imputer medians, the scaler
# parameters, the region -> one-hot column mapping and every tree node of the
# forest. web/ml_predict.js replays those numbers in JavaScript, so the site
# can predict magnitudes with no server involved.
#
# Run it after ml.py (it is also Step 6 of python main.py, or run it alone
# with python export_model.py). The file is a few MB but Vercel compresses it
# well, and one prediction in the browser takes well under a millisecond.
#
# Why thresholds are stored at full precision: rows from the training set sit
# exactly on split thresholds, so even a 10th-decimal rounding would flip some
# comparisons and change predictions. JSON numbers round-trip exactly, so the
# browser walks the same splits as sklearn. (sklearn also casts the prepared
# feature vector to float32 before comparing - ml_predict.js frounds to match.)

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLEAN_CSV_FILE, MODEL_FILE, ML_RESULTS_FILE, WEB_DATA_FILE

WEB_MODEL_FILE = "web/data/ml_model.json"   # what ml_predict.js downloads

RANDOM_STATE = 42
TEST_SIZE = 0.2
NUMERIC_FEATURES = ["depth_km", "latitude", "longitude"]
EVAL_SAMPLE = 400   # dots for the predicted-vs-actual chart on the web page


def export_model():
    model = joblib.load(MODEL_FILE)
    pre = model.named_steps["preprocessing"]
    rf = model.named_steps["model"]

    imputer = pre.named_transformers_["num"].named_steps["imputer"]
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]

    feature_names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]

    # Region -> one-hot column, found by letting each known category pass
    # through the fitted encoder alone. Rare regions all land in the shared
    # "infrequent" bucket (the last column); anything unknown switches nothing
    # on, because the encoder was built with handle_unknown="ignore".
    region_cats = [str(c) for c in ohe.categories_[0]]
    Z = ohe.transform(pd.DataFrame({"region": region_cats}))
    region_map = {}
    for i, cat in enumerate(region_cats):
        row = np.asarray(Z[i].todense() if hasattr(Z, "todense") else Z[i]).ravel()
        region_map[cat] = int(np.argmax(row)) if row.max() > 0.5 else None

    used_cols = {col for col in region_map.values() if col is not None}
    infrequent = ohe.infrequent_categories_
    infrequent_col = max(used_cols) if (infrequent and len(infrequent[0])) else None
    n_frequent = len(used_cols) - (1 if infrequent_col is not None else 0)
    frequent_regions = [c for c, col in region_map.items() if col is not None and col < n_frequent]

    trees = []
    for est in rf.estimators_:
        t = est.tree_
        trees.append({
            "f": t.feature.tolist(),                       # -2 marks a leaf
            "t": [float(x) for x in t.threshold],          # full precision, see above
            "l": t.children_left.tolist(),
            "r": t.children_right.tolist(),
            "v": [float(v[0][0]) for v in t.value],        # leaf value = average magnitude
        })
    n_nodes = sum(len(tr["f"]) for tr in trees)

    # Human-readable feature importances for the web chart.
    readable = {"depth_km": "Depth", "latitude": "Latitude", "longitude": "Longitude"}
    importances = []
    for name, w in sorted(zip(feature_names, rf.feature_importances_), key=lambda p: -p[1]):
        label = readable.get(name, "Region: " + name.replace("region_", "").replace("_sklearn", " (other)"))
        importances.append([label, round(float(w), 4)])

    # Reproduce the exact same train/test split as ml.py, then keep a small
    # sample of the held-out test set for the predicted-vs-actual chart.
    df = pd.read_csv(CLEAN_CSV_FILE)
    df["region"] = df["region"].fillna("Unknown")
    X = df[NUMERIC_FEATURES + ["region"]]
    y = df["magnitude"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_test), size=min(EVAL_SAMPLE, len(X_test)), replace=False)
    Xs = X_test.iloc[idx].reset_index(drop=True)
    eval_sample = [
        {
            "a": round(float(a), 2),   # actual magnitude
            "p": round(float(p), 2),   # predicted magnitude
            "d": None if pd.isna(r.depth_km) else round(float(r.depth_km), 1),
            "g": str(r.region),
        }
        for r, a, p in zip(Xs.itertuples(), y_test.iloc[idx].to_numpy(), model.predict(Xs))
    ]

    with open(ML_RESULTS_FILE) as f:
        results = json.load(f)

    try:
        with open(WEB_DATA_FILE) as f:
            data_window = json.load(f).get("generated_at", "")
    except OSError:
        data_window = ""

    payload = {
        "meta": {
            "target": results["target"],
            "n_train": results["n_train"],
            "n_test": results["n_test"],
            "best_params": {k.replace("model__", ""): v for k, v in results["best_params"].items()},
            "cv_mae": results["cv_mae"],
            "test_mae": results["test_mae"],
            "test_rmse": results["test_rmse"],
            "test_r2": results["test_r2"],
            "tree_count": len(trees),
            "total_nodes": n_nodes,
            "n_output_features": len(feature_names),
            "frequent_regions": frequent_regions,
            "data_window": data_window,
            # full precision so the browser scales numbers bit-for-bit like sklearn
            "imputer_median": [float(v) for v in imputer.statistics_],
            "scaler_mean": [float(v) for v in scaler.mean_],
            "scaler_scale": [float(v) for v in scaler.scale_],
        },
        "region_map": region_map,
        "trees": trees,
        "importances": importances,
        "eval_sample": eval_sample,
    }

    with open(WEB_MODEL_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Exported {len(trees)} trees ({n_nodes} nodes) to {WEB_MODEL_FILE}")


if __name__ == "__main__":
    export_model()
