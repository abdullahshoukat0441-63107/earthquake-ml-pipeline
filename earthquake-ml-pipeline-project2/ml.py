import json
import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import CHARTS_FOLDER, CLEAN_CSV_FILE, ML_RESULTS_FILE, MODEL_FILE

sns.set_theme(style="whitegrid", context="notebook")
BLUE = "#3f86a8"

RANDOM_STATE = 42    
TEST_SIZE = 0.2     

NUMERIC_FEATURES = ["depth_km", "latitude", "longitude"]
CATEGORICAL_FEATURES = ["region"]
TARGET = "magnitude"

PARAM_GRID = {
    "model__n_estimators": [50, 100],      
    "model__max_depth": [10, 20],           
    "model__min_samples_leaf": [1, 5],      
}


def load_clean_data():
    df = pd.read_csv(CLEAN_CSV_FILE)
    df["region"] = df["region"].fillna("Unknown")
    return df


def build_pipeline():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
    ])

    preprocessing = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def tune_hyperparameters(pipeline, X_train, y_train):
    print("Searching hyperparameters (GridSearchCV, 3-fold cross-validation)...")
    search = GridSearchCV(
        pipeline,
        param_grid=PARAM_GRID,
        cv=3,                                 
        scoring="neg_mean_absolute_error",     
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_on_test(model, X_test, y_test):
    predictions = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": mean_squared_error(y_test, predictions) ** 0.5,
        "r2": r2_score(y_test, predictions),
    }
    return metrics, predictions


def print_top_features(model):
    names = model.named_steps["preprocessing"].get_feature_names_out()
    importances = model.named_steps["model"].feature_importances_
    pairs = sorted(zip(names, importances), key=lambda pair: pair[1], reverse=True)[:5]
    print("\nMost useful features:")
    for name, weight in pairs:
        print(f"  {name.split('__', 1)[-1]}: {weight:.2f}")


def save_chart(y_test, predictions):
    os.makedirs(CHARTS_FOLDER, exist_ok=True)
    path = f"{CHARTS_FOLDER}/6_predicted_vs_actual.png"

    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, predictions, alpha=0.25, s=8, color=BLUE)
    limit = max(y_test.max(), predictions.max()) + 0.5
    plt.plot([0, limit], [0, limit], color="#c4243b", linewidth=1)   # perfect-guess line
    plt.xlim(0, limit)
    plt.ylim(0, limit)
    plt.title("Predicted vs actual magnitude (held-out test set)")
    plt.xlabel("Actual magnitude")
    plt.ylabel("Predicted magnitude")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved chart to", path)


def run_ml():
    df = load_clean_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training rows: {len(X_train)} | held-out test rows: {len(X_test)}")

    search = tune_hyperparameters(build_pipeline(), X_train, y_train)

    print("Best hyperparameters:", search.best_params_)
    print(f"Best cross-validated MAE (training folds): {-search.best_score_:.3f}")

    best_model = search.best_estimator_
    metrics, predictions = evaluate_on_test(best_model, X_test, y_test)
    print("\n--- Held-out test set (data the model never saw) ---")
    print(f"MAE:  {metrics['mae']:.3f}   (average miss, in magnitude units)")
    print(f"RMSE: {metrics['rmse']:.3f}")
    print(f"R^2:  {metrics['r2']:.3f}   (1.0 = perfect, 0.0 = no better than guessing the mean)")

    print_top_features(best_model)

    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    joblib.dump(best_model, MODEL_FILE)
    print("\nSaved model to", MODEL_FILE)

    report = {
        "target": TARGET,
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "best_params": search.best_params_,
        "cv_mae": -search.best_score_,
        "test_mae": metrics["mae"],
        "test_rmse": metrics["rmse"],
        "test_r2": metrics["r2"],
    }
    with open(ML_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved metrics to", ML_RESULTS_FILE)

    save_chart(y_test, predictions)


if __name__ == "__main__":
    run_ml()
