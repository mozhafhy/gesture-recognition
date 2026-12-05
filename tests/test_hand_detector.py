from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import vision.hand_detector as detector_module
from vision.hand_detector import HandDetector


def create_landmarks():
    return [
        SimpleNamespace(
            x=index / 100,
            y=index / 200,
            z=index / 300,
        )
        for index in range(21)
    ]


def create_result(labels=("Right", "Left")):
    return SimpleNamespace(
        hand_landmarks=[
            create_landmarks()
            for _ in labels
        ],
        handedness=[
            [
                SimpleNamespace(
                    category_name=label,
                    score=0.95,
                )
            ]
            for label in labels
        ],
    )


def create_detector(result):
    detector = HandDetector.__new__(HandDetector)
    detector.landmarker = MagicMock()
    detector.landmarker.detect_for_video.return_value = result
    detector.last_timestamp_ms = -1

    return detector


def test_detector_returns_both_hands(monkeypatch):
    result = create_result()
    detector = create_detector(result)

    monkeypatch.setattr(
        detector_module.cv2,
        "cvtColor",
        lambda frame, code: frame,
    )

    monkeypatch.setattr(
        detector_module.mp,
        "Image",
        lambda **kwargs: object(),
    )

    monkeypatch.setattr(
        detector_module.time,
        "monotonic_ns",
        lambda: 1_000_000_000,
    )

    hands = detector.detect(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    assert set(hands.keys()) == {"Right", "Left"}

    assert hands["Right"].handedness == "Right"
    assert hands["Left"].handedness == "Left"

    assert hands["Right"].confidence == 0.95
    assert hands["Right"].landmarks.shape == (21, 3)


def test_detector_returns_empty_when_no_hands(monkeypatch):
    detector = create_detector(create_result(()))

    monkeypatch.setattr(
        detector_module.cv2,
        "cvtColor",
        lambda frame, code: frame,
    )

    monkeypatch.setattr(
        detector_module.mp,
        "Image",
        lambda **kwargs: object(),
    )

    monkeypatch.setattr(
        detector_module.time,
        "monotonic_ns",
        lambda: 1_000_000_000,
    )

    hands = detector.detect(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    assert hands == {}


def test_detector_uses_increasing_timestamps(monkeypatch):
    detector = create_detector(create_result())

    monkeypatch.setattr(
        detector_module.cv2,
        "cvtColor",
        lambda frame, code: frame,
    )

    monkeypatch.setattr(
        detector_module.mp,
        "Image",
        lambda **kwargs: object(),
    )

    timestamps = iter([1_000_000, 1_000_000])

    monkeypatch.setattr(
        detector_module.time,
        "monotonic_ns",
        lambda: next(timestamps),
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detector.detect(frame)
    detector.detect(frame)

    calls = detector.landmarker.detect_for_video.call_args_list

    first_timestamp = calls[0].args[1]
    second_timestamp = calls[1].args[1]

    assert second_timestamp > first_timestamp


def test_detector_close_releases_landmarker():
    detector = create_detector(create_result())

    detector.close()

    assert detector.landmarker is None
