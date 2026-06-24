from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional dependency
    XGBRegressor = None

from database import initialize_database, save_model_metrics


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEFAULT_DATA_PATHS = [
    BASE_DIR / "data" / "yield_df.csv",
    BASE_DIR / "data" / "crop_yield.csv",
    BASE_DIR / "data" / "yield.csv",
]
TARGET_CANDIDATES = ["yield", "Yield", "production", "Production"]


def find_dataset_path(provided_path: str | None) -> Path:
    if provided_path:
        path = Path(provided_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path

    for candidate in DEFAULT_DATA_PATHS:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No dataset found. Put the Kaggle CSV in crop_yield_agent/data/ or pass --data-path."
    )


def infer_target_column(dataframe: pd.DataFrame) -> str:
    for candidate in TARGET_CANDIDATES:
        if candidate in dataframe.columns:
            return candidate

    numeric_columns = dataframe.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_columns:
        raise ValueError("Could not infer a numeric target column from the dataset.")
    return numeric_columns[-1]


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical_columns = features.select_dtypes(exclude=[np.number]).columns.tolist()
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def build_model_candidates() -> dict[str, object]:
    models: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=250, random_state=42),
        "SVR": SVR(kernel="rbf"),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "MLP Regressor": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42),
    }
    if XGBRegressor is not None:
        models["XGBoost Regressor"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="reg:squarederror",
        )
    return models


def evaluate_models(features: pd.DataFrame, target: pd.Series) -> tuple[list[dict], str, dict]:
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    preprocessor = build_preprocessor(x_train)

    results: list[dict] = []
    best_model_name = ""
    best_score = float("-inf")
    best_bundle: dict = {}

    for model_name, estimator in build_model_candidates().items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        mae = float(mean_absolute_error(y_test, predictions))
        rmse = float(mean_squared_error(y_test, predictions, squared=False))
        r2 = float(r2_score(y_test, predictions))

        result = {
            "model_name": model_name,
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        }
        results.append(result)

        if r2 > best_score:
            best_score = r2
            best_model_name = model_name
            best_bundle = {
                "pipeline": pipeline,
                "feature_columns": features.columns.tolist(),
                "target_column": target.name,
                "model_name": model_name,
                "metrics": result,
            }

    return results, best_model_name, best_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train crop yield regression models and compare their performance.")
    parser.add_argument("--data-path", help="Path to the Kaggle CSV file.")
    args = parser.parse_args()

    initialize_database()
    dataset_path = find_dataset_path(args.data_path)
    dataframe = pd.read_csv(dataset_path)

    target_column = infer_target_column(dataframe)
    features = dataframe.drop(columns=[target_column]).copy()
    target = pd.to_numeric(dataframe[target_column], errors="coerce")

    valid_rows = target.notna()
    features = features.loc[valid_rows].reset_index(drop=True)
    target = target.loc[valid_rows].reset_index(drop=True)
    target.name = target_column

    if features.empty:
        raise ValueError("The dataset does not contain usable rows after cleaning.")

    metrics, best_model_name, best_bundle = evaluate_models(features, target)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_bundle, MODELS_DIR / "best_yield_model.joblib")
    joblib.dump(metrics, MODELS_DIR / "model_metrics.joblib")

    created_at = datetime.now(timezone.utc).isoformat()
    save_model_metrics(metrics, best_model_name, created_at)

    summary = {
        "dataset": str(dataset_path),
        "target_column": target_column,
        "best_model": best_model_name,
        "metrics": metrics,
    }
    (MODELS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
