import time

from collector.capture_ui import CaptureUI
from collector.dataset_writer import DatasetWriter
from config import (
    CAPTURE_DURATION_SECONDS,
    COUNTDOWN_SECONDS,
    MIN_SAMPLES_PER_CLASS,
    TARGET_FPS,
)
from vision.camera import Camera
from vision.hand_detector import HandDetector
from vision.landmark_processor import LandmarkProcessor


class CaptureManager:
    def __init__(
        self,
        camera: Camera,
        detector: HandDetector,
        processor: LandmarkProcessor,
        writer: DatasetWriter,
        ui: CaptureUI,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.processor = processor
        self.writer = writer
        self.ui = ui

        self.frame_interval = 1.0 / TARGET_FPS

    def capture_all(self, gestures: list[str]) -> None:
        for index, gesture in enumerate(gestures):
            completed = self.capture_gesture(gesture)

            if not completed:
                break

            samples = self.writer.get_sample_count(gesture)

            if index + 1 < len(gestures):
                next_gesture = gestures[index + 1]

                should_continue = self.ui.show_next_gesture(
                    gesture,
                    next_gesture,
                    samples,
                )

                if not should_continue:
                    break

        self._show_finish()

    def capture_gesture(self, gesture: str) -> bool:
        self.ui.show_message(
            "PREPARING GESTURE",
            [
                f"Current gesture: {gesture}",
                "Keep both hands visible.",
                "Move your hands gently during capture.",
                "Press ESC to cancel.",
            ],
        )

        if not self._countdown(gesture):
            return False

        initial_samples = self.writer.get_sample_count(gesture)

        started_at = time.monotonic()
        next_sample_at = started_at

        detected_hands = {}
        while True:
            success, frame = self.camera.read()

            if not success or frame is None:
                raise RuntimeError("Failed to read camera frame")

            now = time.monotonic()
            elapsed = now - started_at

            current_samples = self.writer.get_sample_count(gesture)

            normal_capture_finished = elapsed >= CAPTURE_DURATION_SECONDS

            minimum_reached = current_samples >= MIN_SAMPLES_PER_CLASS

            if normal_capture_finished and minimum_reached:
                break

            overtime = normal_capture_finished

            if now >= next_sample_at:
                detected_hands = self.detector.detect(frame)

                try:
                    features = self.processor.process(detected_hands)
                except ValueError:
                    features = None

                if features is not None:
                    self.writer.append_sample(
                        gesture,
                        features,
                    )

                next_sample_at = now + self.frame_interval

            output = self.detector.draw_landmarks(
                frame,
                detected_hands,
            )

            current_samples = self.writer.get_sample_count(gesture)

            self.ui.show_capture(
                frame=output,
                gesture=gesture,
                elapsed=elapsed,
                duration=CAPTURE_DURATION_SECONDS,
                current_samples=current_samples,
                minimum_samples=MIN_SAMPLES_PER_CLASS,
                detected=len(detected_hands) == 2,
                overtime=overtime,
            )

            key = self.ui.get_key(1)

            if key == 27:
                return False

        final_samples = self.writer.get_sample_count(gesture)

        self.ui.show_message(
            "CAPTURE COMPLETED",
            [
                f"Gesture: {gesture}",
                f"Samples before: {initial_samples}",
                f"Samples after: {final_samples}",
                f"New valid samples: {final_samples - initial_samples}",
                f"Minimum requirement: {MIN_SAMPLES_PER_CLASS}",
                "Press any key to continue.",
            ],
        )

        self.ui.get_key(0)

        return True

    def _countdown(self, gesture: str) -> bool:
        started_at = time.monotonic()
        previous_remaining = None

        while True:
            success, frame = self.camera.read()

            if not success or frame is None:
                raise RuntimeError("Failed to read camera frame")

            elapsed = time.monotonic() - started_at

            remaining = COUNTDOWN_SECONDS - 1 - int(elapsed)

            if elapsed >= COUNTDOWN_SECONDS:
                return True

            if remaining != previous_remaining:
                previous_remaining = remaining

            self.ui.show_countdown(
                frame,
                gesture,
                remaining + 1,
            )

            key = self.ui.get_key(1)

            if key == 27:
                return False

    def _show_finish(self) -> None:
        self.ui.show_message(
            "DATASET CAPTURE FINISHED",
            [
                "All selected gestures have been processed.",
                f"Dataset: {self.writer.file_path}",
                f"Session ID: {self.writer.session_id}",
                "Press any key to close.",
            ],
        )

        self.ui.get_key(0)
