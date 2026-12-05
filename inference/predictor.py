import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np


@dataclass(frozen=True)
class GesturePrediction:
    label: str
    vote_score: float


class GesturePredictor:
    def __init__(
        self,
        model_path: Path,
        metadata_path: Path,
        expected_features: list[str],
    ) -> None:
        self.model = joblib.load(model_path)
        self.metadata = self._load_metadata(metadata_path)

        self._validate_model(expected_features)

        self.classes = [str(label) for label in self.model.classes_]

    @staticmethod
    def _load_metadata(metadata_path: Path) -> dict[str, Any]:
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Metadata model tidak ditemukan: {metadata_path}")

        with metadata_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _validate_model(
        self,
        expected_features: list[str],
    ) -> None:
        metadata_features = self.metadata.get("feature_columns")
        metadata_feature_count = self.metadata.get("feature_count")

        if metadata_features != expected_features:
            raise ValueError(
                "Urutan fitur LandmarkProcessor tidak cocok dengan metadata model."
            )

        if metadata_feature_count != len(expected_features):
            raise ValueError("Jumlah fitur pada metadata tidak konsisten.")

        if len(expected_features) != 130:
            raise ValueError(
                f"Model membutuhkan 130 fitur, "
                f"tetapi ditemukan {len(expected_features)}."
            )

        model_feature_count = getattr(
            self.model,
            "n_features_in_",
            None,
        )

        if model_feature_count != len(expected_features):
            raise ValueError("Jumlah fitur model tidak cocok dengan LandmarkProcessor.")

        metadata_classes = [str(label) for label in self.metadata.get("classes", [])]

        model_classes = [str(label) for label in self.model.classes_]

        if metadata_classes != model_classes:
            raise ValueError("Daftar kelas model tidak cocok dengan metadata.")

        if not hasattr(self.model, "predict_proba"):
            raise TypeError("Model harus menyediakan method predict_proba().")

    def predict(
        self,
        features: np.ndarray,
    ) -> GesturePrediction:
        feature_vector = np.asarray(
            features,
            dtype=np.float32,
        )

        if feature_vector.shape != (130,):
            raise ValueError(
                f"Bentuk feature vector harus (130,), bukan {feature_vector.shape}."
            )

        if not np.isfinite(feature_vector).all():
            raise ValueError("Feature vector mengandung nilai non-finite.")

        probabilities = self.model.predict_proba(feature_vector.reshape(1, -1))[0]

        predicted_index = int(np.argmax(probabilities))

        return GesturePrediction(
            label=self.classes[predicted_index],
            vote_score=float(probabilities[predicted_index]),
        )
