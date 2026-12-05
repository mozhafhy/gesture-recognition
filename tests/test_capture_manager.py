
import numpy as np
import pytest

from collector.capture_manager import CaptureManager
from collector.dataset_writer import DatasetWriter
from collector.gesture_registry import GestureRegistry


class FakeClock:
    def __init__(self, step=0.1):
        self.current = 0.0
        self.step = step

    def monotonic(self):
        self.current += self.step
        return self.current


class FakeCamera:
    def read(self):
        return True, np.zeros((480, 640, 3), dtype=np.uint8)


class FakeDetector:
    def __init__(self, detections=None):
        self.detections = iter(detections or [])

    def detect(self, frame):
        return next(self.detections, {})

    def draw_landmarks(self, frame, detected_hands):
        return frame


class FakeProcessor:
    def process(self, detected_hands):
        if len(detected_hands) != 2:
            return None

        return np.zeros(130, dtype=np.float32)


class FakeUI:
    def __init__(self, keys=None):
        self.keys = iter(keys or [])
        self.messages = []
        self.capture_updates = []

    def show_message(self, title, lines):
        self.messages.append((title, lines))

    def show_countdown(self, frame, gesture, remaining):
        pass

    def show_capture(self, **kwargs):
        self.capture_updates.append(kwargs)

    def get_key(self, delay=30):
        return next(self.keys, 255)

    def show_next_gesture(self, completed, next_gesture, samples):
        return True


@pytest.fixture
def capture_dependencies(tmp_path, monkeypatch):
    import collector.capture_manager as module

    monkeypatch.setattr(module, "COUNTDOWN_SECONDS", 0)
    monkeypatch.setattr(module, "CAPTURE_DURATION_SECONDS", 0.15)
    monkeypatch.setattr(module, "MIN_SAMPLES_PER_CLASS", 2)
    monkeypatch.setattr(module, "TARGET_FPS", 30)

    clock = FakeClock()

    monkeypatch.setattr(
        module.time,
        "monotonic",
        clock.monotonic,
    )

    writer = DatasetWriter(
        tmp_path / "gestures.csv",
        [f"feature_{index}" for index in range(130)],
    )

    ui = FakeUI()

    manager = CaptureManager(
        camera=FakeCamera(),
        detector=FakeDetector(),
        processor=FakeProcessor(),
        writer=writer,
        ui=ui,
    )

    return manager, writer, ui


def test_capture_collects_minimum_samples(
    capture_dependencies,
):
    manager, writer, ui = capture_dependencies

    manager.detector = FakeDetector(
        [
            {"Right": object(), "Left": object()},
            {"Right": object(), "Left": object()},
        ]
    )

    result = manager.capture_gesture("metal")

    assert result is True
    assert writer.get_sample_count("metal") == 2


def test_capture_skips_frames_without_both_hands(
    capture_dependencies,
):
    manager, writer, ui = capture_dependencies

    manager.detector = FakeDetector(
        [
            {"Right": object()},
            {"Right": object(), "Left": object()},
            {"Right": object(), "Left": object()},
        ]
    )

    manager.capture_gesture("metal")

    assert writer.get_sample_count("metal") == 2


def test_capture_enters_overtime_when_samples_insufficient(
    capture_dependencies,
):
    manager, writer, ui = capture_dependencies

    manager.detector = FakeDetector(
        [
            {"Right": object()},
            {"Right": object(), "Left": object()},
            {"Right": object(), "Left": object()},
        ]
    )

    manager.capture_gesture("heart_hands")

    overtime_updates = [
        update
        for update in ui.capture_updates
        if update["overtime"]
    ]

    assert len(overtime_updates) > 0
    assert writer.get_sample_count("heart_hands") == 2


def test_capture_does_not_stop_before_minimum_is_reached(
    capture_dependencies,
):
    manager, writer, ui = capture_dependencies

    manager.detector = FakeDetector(
        [
            {"Right": object()},
            {"Right": object()},
            {"Right": object(), "Left": object()},
            {"Right": object(), "Left": object()},
        ]
    )

    manager.capture_gesture("metal")

    assert writer.get_sample_count("metal") == 2


def test_capture_can_be_cancelled(
    capture_dependencies,
):
    manager, writer, ui = capture_dependencies

    ui.keys = iter([27])

    manager.detector = FakeDetector([{}])

    result = manager.capture_gesture("metal")

    assert result is False
    assert writer.get_sample_count("metal") == 0


def test_capture_preserves_previous_samples(
    capture_dependencies,
):
    manager, writer, ui = capture_dependencies

    writer.append_sample(
        "metal",
        np.zeros(130, dtype=np.float32),
    )

    manager.detector = FakeDetector(
        [
            {"Right": object(), "Left": object()},
        ]
    )

    manager.capture_gesture("metal")

    assert writer.get_sample_count("metal") >= 2

def test_name_length_is_limited():
    registry = GestureRegistry()

    result = registry.add_gesture("a" * 41)

    assert result is False
    assert registry.get_gestures() == []
