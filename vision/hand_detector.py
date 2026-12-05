import time
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class DetectedHand:
    handedness: str
    confidence: float
    landmarks: np.ndarray


class HandDetector:
    def __init__(
        self,
        model_path: str,
        max_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_file = Path(model_path)

        if not model_file.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {model_file}")

        self.max_hands = max_hands
        self.landmarker = None
        self.last_timestamp_ms = -1

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_file)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(
        self,
        frame: np.ndarray,
    ) -> dict[str, DetectedHand]:
        if self.landmarker is None:
            raise RuntimeError("Hand detector is closed")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = max(
            time.monotonic_ns() // 1_000_000,
            self.last_timestamp_ms + 1,
        )

        self.last_timestamp_ms = timestamp_ms

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        detected_hands = {}

        for index, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[index][0]

            label = handedness.category_name
            confidence = handedness.score

            if label not in ("Left", "Right"):
                continue

            coordinates = np.array(
                [[point.x, point.y, point.z] for point in landmarks],
                dtype=np.float32,
            )

            detected_hands[label] = DetectedHand(
                handedness=label,
                confidence=confidence,
                landmarks=coordinates,
            )

        return detected_hands

    def draw_landmarks(
        self,
        frame: np.ndarray,
        detected_hands: dict[str, DetectedHand],
    ) -> np.ndarray:
        output = frame.copy()

        connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

        height, width = output.shape[:2]

        for hand in detected_hands.values():
            points = hand.landmarks

            pixel_points = [
                (
                    int(np.clip(point[0] * width, 0, width - 1)),
                    int(np.clip(point[1] * height, 0, height - 1)),
                )
                for point in points
            ]

            for connection in connections:
                start = connection.start
                end = connection.end

                cv2.line(
                    output,
                    pixel_points[start],
                    pixel_points[end],
                    (0, 255, 0),
                    2,
                )

            for point in pixel_points:
                cv2.circle(
                    output,
                    point,
                    4,
                    (0, 0, 255),
                    -1,
                )

            wrist_x, wrist_y = pixel_points[0]

            cv2.putText(
                output,
                f"{hand.handedness} ({hand.confidence:.2f})",
                (wrist_x, wrist_y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2,
            )

        return output

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
