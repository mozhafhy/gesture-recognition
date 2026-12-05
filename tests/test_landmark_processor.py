
import numpy as np
import pytest

from vision.hand_detector import DetectedHand
from vision.landmark_processor import LandmarkProcessor


def test_processor_returns_130_features(detected_hands):
    processor = LandmarkProcessor()

    features = processor.process(detected_hands)

    assert features is not None
    assert features.shape == (130,)
    assert features.dtype == np.float32


def test_processor_returns_none_without_right_hand(detected_hands):
    processor = LandmarkProcessor()

    detected_hands.pop("Right")

    assert processor.process(detected_hands) is None


def test_processor_returns_none_without_left_hand(detected_hands):
    processor = LandmarkProcessor()

    detected_hands.pop("Left")

    assert processor.process(detected_hands) is None


def test_processor_uses_right_then_left_order(detected_hands):
    processor = LandmarkProcessor()

    features = processor.process(detected_hands)

    right_features = features[:65]
    left_features = features[65:]

    np.testing.assert_array_equal(
        right_features,
        processor._build_hand_features(
            detected_hands["Right"]
        ),
    )

    np.testing.assert_array_equal(
        left_features,
        processor._build_hand_features(
            detected_hands["Left"]
        ),
    )


def test_processor_normalizes_wrist_to_origin(sample_landmarks):
    processor = LandmarkProcessor()

    normalized = processor._normalize_shape(sample_landmarks)

    np.testing.assert_array_equal(
        normalized[0],
        np.zeros(3),
    )


def test_processor_normalizes_scale(sample_landmarks):
    processor = LandmarkProcessor()

    normalized = processor._normalize_shape(sample_landmarks)

    distances = np.linalg.norm(normalized, axis=1)

    assert np.max(distances) == pytest.approx(1.0)


def test_processor_rejects_invalid_landmark_shape():
    processor = LandmarkProcessor()

    invalid_hand = DetectedHand(
        handedness="Right",
        confidence=0.95,
        landmarks=np.zeros((20, 3), dtype=np.float32),
    )

    with pytest.raises(ValueError):
        processor._normalize_shape(invalid_hand.landmarks)


def test_processor_rejects_nan_landmarks(detected_hands):
    processor = LandmarkProcessor()

    detected_hands["Right"].landmarks[5][0] = np.nan

    with pytest.raises(ValueError):
        processor.process(detected_hands)


def test_processor_rejects_zero_scale():
    processor = LandmarkProcessor()

    landmarks = np.zeros((21, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        processor._normalize_shape(landmarks)


def test_feature_names_match_feature_count():
    processor = LandmarkProcessor()

    names = processor.feature_names()

    assert len(names) == 130
    assert len(set(names)) == 130


def test_feature_names_follow_hand_order():
    processor = LandmarkProcessor()

    names = processor.feature_names()

    assert names[0].startswith("right_")
    assert names[64].startswith("right_")
    assert names[65].startswith("left_")
    assert names[-1] == "left_wrist_y"
