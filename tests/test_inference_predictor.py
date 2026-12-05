import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from inference.predictor import GesturePredictor


@pytest.fixture
def feature_names() -> list[str]:
    return [f"feature_{index}" for index in range(130)]


@pytest.fixture
def model_metadata(
    tmp_path: Path,
    feature_names: list[str],
) -> Path:
    metadata = {
        "feature_count": 130,
        "feature_columns": feature_names,
        "classes": ["Heart", "Metal", "Thumb Down"],
    }

    metadata_path = tmp_path / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    return metadata_path


@pytest.fixture
def mock_model() -> Mock:
    model = Mock()

    model.classes_ = np.array(
        [
            "Heart",
            "Metal",
            "Thumb Down",
        ]
    )

    model.n_features_in_ = 130

    model.predict_proba.return_value = np.array(
        [
            [0.1, 0.8, 0.1],
        ]
    )

    return model


@pytest.fixture
def predictor(
    tmp_path: Path,
    model_metadata: Path,
    feature_names: list[str],
    mock_model: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> GesturePredictor:
    model_path = tmp_path / "model.joblib"
    model_path.touch()

    monkeypatch.setattr(
        "inference.predictor.joblib.load",
        lambda _: mock_model,
    )

    return GesturePredictor(
        model_path=model_path,
        metadata_path=model_metadata,
        expected_features=feature_names,
    )


def test_predict_returns_highest_scoring_class(
    predictor: GesturePredictor,
) -> None:
    prediction = predictor.predict(np.zeros(130, dtype=np.float32))

    assert prediction.label == "Metal"
    assert prediction.vote_score == pytest.approx(0.8)


def test_predict_rejects_invalid_feature_shape(
    predictor: GesturePredictor,
) -> None:
    with pytest.raises(ValueError):
        predictor.predict(np.zeros(63))


def test_predict_rejects_non_finite_features(
    predictor: GesturePredictor,
) -> None:
    features = np.zeros(130, dtype=np.float32)
    features[0] = np.nan

    with pytest.raises(ValueError):
        predictor.predict(features)


def test_predict_rejects_wrong_feature_order(
    tmp_path: Path,
    model_metadata: Path,
    mock_model: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "model.joblib"
    model_path.touch()

    monkeypatch.setattr(
        "inference.predictor.joblib.load",
        lambda _: mock_model,
    )

    wrong_features = [
        f"wrong_feature_{index}"
        for index in range(130)
    ]

    with pytest.raises(ValueError, match="Urutan fitur"):
        GesturePredictor(
            model_path=model_path,
            metadata_path=model_metadata,
            expected_features=wrong_features,
        )


def test_predict_rejects_wrong_model_feature_count(
    tmp_path: Path,
    model_metadata: Path,
    feature_names: list[str],
    mock_model: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "model.joblib"
    model_path.touch()

    mock_model.n_features_in_ = 129

    monkeypatch.setattr(
        "inference.predictor.joblib.load",
        lambda _: mock_model,
    )

    with pytest.raises(ValueError, match="Jumlah fitur model"):
        GesturePredictor(
            model_path=model_path,
            metadata_path=model_metadata,
            expected_features=feature_names,
        )
