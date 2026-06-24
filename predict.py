from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "crop_model.pkl"
DEFAULT_ENCODER_PATH = BASE_DIR / "models" / "label_encoder.pkl"


@dataclass(slots=True)
class CropPredictor:
    """Load the trained model and label encoder once, then reuse them for predictions."""

    model_path: Path = DEFAULT_MODEL_PATH
    encoder_path: Path = DEFAULT_ENCODER_PATH
    model: Any = field(init=False)
    label_encoder: Any = field(init=False)

    def __post_init__(self) -> None:
        self.model = self._load_artifact(self.model_path, "crop model")
        self.label_encoder = self._load_artifact(self.encoder_path, "label encoder")

    @staticmethod
    def _load_artifact(path: Path, friendly_name: str):
        if not path.exists():
            raise FileNotFoundError(f"Could not find {friendly_name} at: {path}")
        return joblib.load(path)

    @staticmethod
    def _encode_prediction(raw_prediction) -> str:
        if isinstance(raw_prediction, (str, bytes)):
            return raw_prediction.decode("utf-8") if isinstance(raw_prediction, bytes) else raw_prediction
        if np.isscalar(raw_prediction):
            return str(raw_prediction)
        if isinstance(raw_prediction, np.ndarray) and raw_prediction.size == 1:
            item = raw_prediction.item()
            return item.decode("utf-8") if isinstance(item, bytes) else str(item)
        return str(raw_prediction)

    def predict(self, features: Sequence[float]) -> tuple[str, float]:
        """Return the decoded crop label and a confidence score in percent."""
        feature_array = np.array([list(features)], dtype=float)

        raw_prediction = self.model.predict(feature_array)[0]
        if hasattr(self.label_encoder, "inverse_transform"):
            try:
                predicted_crop = self.label_encoder.inverse_transform([int(raw_prediction)])[0]
            except (TypeError, ValueError):
                predicted_crop = self._encode_prediction(raw_prediction)
        else:
            predicted_crop = self._encode_prediction(raw_prediction)

        confidence = 0.0
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(feature_array)[0]
            confidence = float(np.max(probabilities) * 100)

        return str(predicted_crop), round(confidence, 2)