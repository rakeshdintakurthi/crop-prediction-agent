from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from database import fetch_all_records, initialize_database, save_cultivation_record
from predict import CropPredictor


@dataclass(slots=True)
class CropRecommendationAgent:
    """Coordinate prediction, persistence, and user-facing advice."""

    model_path: Path
    encoder_path: Path

    def __post_init__(self) -> None:
        initialize_database()
        self.predictor = CropPredictor(self.model_path, self.encoder_path)

    @staticmethod
    def build_advice(confidence: float) -> str:
        if confidence >= 75:
            return "Suitable soil and weather conditions detected."
        if confidence >= 50:
            return "Conditions look moderately suitable. Consider local agronomy guidance."
        return "The model is less confident. Review soil testing and local climate data before planting."

    def recommend(self, payload) -> dict:
        features = [
            payload.N,
            payload.P,
            payload.K,
            payload.temperature,
            payload.humidity,
            payload.ph,
            payload.rainfall,
        ]

        recommended_crop, confidence = self.predictor.predict(features)
        advice = self.build_advice(confidence)
        timestamp = datetime.now(timezone.utc).isoformat()

        save_cultivation_record(
            timestamp=timestamp,
            nitrogen=payload.N,
            phosphorus=payload.P,
            potassium=payload.K,
            temperature=payload.temperature,
            humidity=payload.humidity,
            ph=payload.ph,
            rainfall=payload.rainfall,
            recommended_crop=recommended_crop,
        )

        return {
            "recommended_crop": recommended_crop,
            "confidence": confidence,
            "advice": advice,
        }

    def history(self) -> list[dict]:
        return fetch_all_records()