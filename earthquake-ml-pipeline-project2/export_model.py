import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from config import CLEAN_CSV_FILE, MODEL_FILE, ML_RESULTS_FILE, WEB_DATA_FILE

WEB_MODEL_FILE = "web/data/ml_model.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
NUMERIC_FEATURES = ["depth_km", "latitude", "longitude"]
EVAL_SAMPLE = 400 

def export_model():
    model = joblib.load(MODEL_FILE)
    pre = model.named_steps["preprocessing"]
    rf = model.named_steps["model"]

    imputer = pre.named_transformers_["num"].named_steps["imputer"]
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    ohe = pre.named_transformers_["cat"].named_steps["onehot"]

    feature_names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]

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
            "f": t.feature.tolist(),                      
            "t": [float(x) for x in t.threshold],          
            "l": t.children_left.tolist(),
            "r": t.children_right.tolist(),
            "v": [float(v[0][0]) for v in t.value],        
        })
    n_nodes = sum(len(tr["f"]) for tr in trees)

    readable = {"depth_km": "Depth", "latitude": "Latitude", "longitude": "Longitude"}
    importances = []
    for name, w in sorted(zip(feature_names, rf.feature_importances_), key=lambda p: -p[1]):
        label = readable.get(name, "Region: " + name.replace("region_", "").replace("_sklearn", " (other)"))
        importances.append([label, round(float(w), 4)])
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
            "a": round(float(a), 2),   
            "p": round(float(p), 2),   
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
