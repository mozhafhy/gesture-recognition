import numpy as np
import pytest

from vision.hand_detector import DetectedHand


@pytest.fixture
def sample_landmarks():
    landmarks = np.zeros((21, 3), dtype=np.float32)

    for index in range(21):
        landmarks[index] = [
            index * 0.01,
            index * 0.02,
            index * 0.005,
        ]

    return landmarks


@pytest.fixture
def detected_hands(sample_landmarks):
    right = DetectedHand(
        handedness="Right",
        confidence=0.98,
        landmarks=sample_landmarks.copy(),
    )

    left = DetectedHand(
        handedness="Left",
        confidence=0.97,
        landmarks=sample_landmarks.copy() + 0.1,
    )

    return {
        "Right": right,
        "Left": left,
    }


@pytest.fixture
def fake_frame():
    return np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )
