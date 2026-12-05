from collector.capture_manager import CaptureManager
from collector.capture_ui import CaptureUI
from collector.dataset_writer import DatasetWriter
from collector.gesture_registry import GestureRegistry
from config import (
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    DATASET_PATH,
    MAX_HANDS,
    MEDIAPIPE_MODEL_PATH,
    TARGET_FPS,
)
from vision.camera import Camera
from vision.hand_detector import HandDetector
from vision.landmark_processor import LandmarkProcessor


def register_gestures(
    registry: GestureRegistry,
    ui: CaptureUI,
) -> bool:
    while True:
        registry.register_gestures(ui)

        gestures = registry.get_gestures()

        if not gestures:
            ui.show_message(
                "NO GESTURES REGISTERED",
                [
                    "Press any key to close.",
                ],
            )
            ui.get_key(0)
            return False

        ui.show_capture_confirmation(gestures)

        key = ui.get_key(0)

        if key in (10, 13):
            return True

        if key in (ord("a"), ord("A")):
            continue

        if key == 27:
            return False


def main() -> None:
    ui = CaptureUI()

    try:
        registry = GestureRegistry()

        should_start = register_gestures(
            registry,
            ui,
        )

        if not should_start:
            return

        gestures = registry.get_gestures()

        processor = LandmarkProcessor()

        writer = DatasetWriter(
            file_path=DATASET_PATH,
            feature_names=processor.feature_names(),
        )

        camera = Camera(
            camera_index=CAMERA_INDEX,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            fps=TARGET_FPS,
        )

        detector = HandDetector(
            model_path=str(MEDIAPIPE_MODEL_PATH),
            max_hands=MAX_HANDS,
        )

        try:
            camera.open()

            manager = CaptureManager(
                camera=camera,
                detector=detector,
                processor=processor,
                writer=writer,
                ui=ui,
            )

            manager.capture_all(gestures)

        finally:
            detector.close()
            camera.release()

    finally:
        ui.close()


if __name__ == "__main__":
    main()
