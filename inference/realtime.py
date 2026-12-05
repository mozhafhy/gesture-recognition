import argparse
import time
from pathlib import Path

import cv2

from config import CAMERA_MIRROR
from inference.predictor import GesturePredictor
from inference.smoother import PredictionSmoother
from vision.camera import Camera
from vision.hand_detector import HandDetector
from vision.landmark_processor import LandmarkProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "trained" / "gesture_classifier.joblib"

DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "trained" / "metadata.json"

DEFAULT_HAND_MODEL_PATH = PROJECT_ROOT / "models" / "mediapipe" / "hand_landmarker.task"

WINDOW_NAME = "Two-Hand Gesture Recognition"
SMOOTHING_WINDOW_SIZE = 7


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time two-hand gesture recognition."
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Trained gesture classifier path.",
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Model metadata path.",
    )

    parser.add_argument(
        "--hand-model",
        type=Path,
        default=DEFAULT_HAND_MODEL_PATH,
        help="MediaPipe HandLandmarker model path.",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Camera frame width.",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Camera frame height.",
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Requested camera FPS.",
    )

    return parser.parse_args()


def draw_text(
    frame,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.8,
) -> None:
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )

def prepare_display_frame(frame, mirror: bool):
    if mirror:
        return cv2.flip(frame, 1)

    return frame


def draw_overlay(
    frame,
    label: str,
    vote_score: float | None,
    fps: float,
    hand_count: int,
) -> None:
    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (470, 150),
        (20, 20, 20),
        thickness=-1,
    )

    cv2.addWeighted(
        overlay,
        0.65,
        frame,
        0.35,
        0,
        frame,
    )

    draw_text(
        frame,
        f"Gesture: {label}",
        (25, 45),
        scale=0.9,
    )

    if vote_score is not None:
        draw_text(
            frame,
            f"Vote score: {vote_score:.1%}",
            (25, 80),
            color=(100, 255, 100),
        )

    draw_text(
        frame,
        f"Hands: {hand_count}/2",
        (25, 115),
    )

    draw_text(
        frame,
        f"FPS: {fps:.1f}",
        (25, 145),
        scale=0.6,
    )


def run_inference(
    camera_index: int,
    model_path: Path,
    metadata_path: Path,
    hand_model_path: str,
    width: int,
    height: int,
    requested_fps: int,
) -> None:
    processor = LandmarkProcessor()

    predictor = GesturePredictor(
        model_path=model_path,
        metadata_path=metadata_path,
        expected_features=processor.feature_names(),
    )

    smoother = PredictionSmoother(window_size=SMOOTHING_WINDOW_SIZE)

    camera = Camera(
        camera_index=camera_index,
        width=width,
        height=height,
        fps=requested_fps,
    )

    detector = HandDetector(
        model_path=hand_model_path,
        max_hands=2,
    )

    frame_count = 0
    previous_time = time.perf_counter()
    smoothed_fps = 0.0

    try:
        camera.open()

        print("Real-time inference dimulai.")
        print("Tekan Q atau ESC untuk keluar.")

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("Gagal membaca frame kamera.")
                break

            detected_hands = detector.detect(frame)

            annotated_frame = detector.draw_landmarks(
                frame,
                detected_hands,
            )

            hand_count = len(detected_hands)

            if hand_count == 2:
                features = processor.process(detected_hands)

                if features is not None:
                    prediction = predictor.predict(features)
                    smoothed_prediction = smoother.update(prediction)

                    label = smoothed_prediction.label
                    vote_score = smoothed_prediction.vote_score
                else:
                    smoother.reset()
                    label = "Processing..."
                    vote_score = None
            else:
                smoother.reset()
                label = "Two hands required"
                vote_score = None

            current_time = time.perf_counter()
            elapsed_time = current_time - previous_time
            previous_time = current_time

            if elapsed_time > 0:
                current_fps = 1.0 / elapsed_time

                if frame_count == 0:
                    smoothed_fps = current_fps
                else:
                    smoothed_fps = 0.9 * smoothed_fps + 0.1 * current_fps

            frame_count += 1

            display_frame = prepare_display_frame(
                annotated_frame,
                mirror=CAMERA_MIRROR,
            )

            draw_overlay(
                frame=display_frame,
                label=label,
                vote_score=vote_score,
                fps=smoothed_fps,
                hand_count=hand_count,
            )

            cv2.imshow(
                WINDOW_NAME,
                display_frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:
        camera.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Real-time inference dihentikan.")


def main() -> None:
    arguments = parse_arguments()

    required_paths = {
        "Model classifier": arguments.model,
        "Metadata": arguments.metadata,
        "MediaPipe model": arguments.hand_model,
    }

    for description, path in required_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{description} tidak ditemukan: {path}")

    run_inference(
        camera_index=arguments.camera,
        model_path=arguments.model,
        metadata_path=arguments.metadata,
        hand_model_path=arguments.hand_model,
        width=arguments.width,
        height=arguments.height,
        requested_fps=arguments.fps,
    )


if __name__ == "__main__":
    main()
