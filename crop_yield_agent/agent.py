from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from database import fetch_model_metrics, fetch_prediction_history, initialize_database, save_prediction


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_yield_model.joblib"


@dataclass(slots=True)
class YieldAgent:
    """Load the trained regression pipeline and provide forecasts plus reports."""

    def __post_init__(self) -> None:
        initialize_database()
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing trained model at {MODEL_PATH}. Run train.py after placing the dataset in data/."
            )
        self.bundle = joblib.load(MODEL_PATH)
        self.pipeline = self.bundle["pipeline"]
        self.feature_columns = self.bundle["feature_columns"]
        self.target_column = self.bundle["target_column"]
        self.model_name = self.bundle["model_name"]

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        input_frame = pd.DataFrame([payload])
        missing = [column for column in self.feature_columns if column not in input_frame.columns]
        if missing:
            raise ValueError(f"Missing required feature fields: {', '.join(missing)}")

        input_frame = input_frame[self.feature_columns]
        predicted_value = float(self.pipeline.predict(input_frame)[0])

        report = self.generate_report(predicted_value, payload)
        confidence = self._confidence_score(predicted_value)
        timestamp = datetime.now(timezone.utc).isoformat()
        save_prediction(timestamp, json.dumps(payload, default=str), predicted_value, confidence, report)

        return {
            "predicted_yield": round(predicted_value, 4),
            "confidence": round(confidence, 2),
            "model_used": self.model_name,
            "report": report,
        }

    def generate_report(self, predicted_yield: float, payload: dict[str, Any]) -> str:
        crop = payload.get("Crop") or payload.get("crop") or payload.get("Item") or payload.get("item") or "the crop"
        area = payload.get("Area") or payload.get("area")
        rainfall = payload.get("Average_Rainfall") or payload.get("rainfall") or payload.get("Rainfall")

        parts = [
            f"Forecast for {crop}: expected yield is {predicted_yield:.2f}.",
            f"Model used: {self.model_name}.",
        ]
        if area is not None:
            parts.append(f"Planned area: {area}.")
        if rainfall is not None:
            parts.append(f"Observed rainfall context: {rainfall}.")
        parts.append("Use this forecast for fertilizer timing, harvest planning, and market scheduling.")
        return " ".join(parts)

    @staticmethod
    def _confidence_score(predicted_value: float) -> float:
        if predicted_value <= 0:
            return 0.0
        return min(99.0, 65.0 + np.log1p(predicted_value) * 5.0)

    def history(self) -> list[dict[str, Any]]:
        return fetch_prediction_history()

    def model_metrics(self) -> list[dict[str, Any]]:
        return fetch_model_metrics()
