import numpy as np

from vision.hand_detector import DetectedHand


class LandmarkProcessor:
    HANDS_ORDER = ("Right", "Left")
    LANDMARK_COUNT = 21
    COORDINATE_COUNT = 3

    def process(
        self,
        detected_hands: dict[str, DetectedHand],
    ) -> np.ndarray | None:
        if not all(hand in detected_hands for hand in self.HANDS_ORDER):
            return None

        features = []

        for handedness in self.HANDS_ORDER:
            hand = detected_hands[handedness]

            normalized_landmarks = self._normalize_shape(hand.landmarks)

            wrist_position = hand.landmarks[0][:2]

            hand_features = np.concatenate(
                [
                    normalized_landmarks.flatten(),
                    wrist_position,
                ]
            )

            features.extend(hand_features)

        return np.asarray(features, dtype=np.float32)

    def _normalize_shape(
        self,
        landmarks: np.ndarray,
    ) -> np.ndarray:
        wrist = landmarks[0]

        relative_landmarks = landmarks - wrist

        distances = np.linalg.norm(
            relative_landmarks,
            axis=1,
        )

        scale = np.max(distances)

        if scale < 1e-6:
            raise ValueError("Invalid landmarks: hand scale is too small")

        return relative_landmarks / scale

    def feature_names(self) -> list[str]:
        names = []

        for handedness in self.HANDS_ORDER:
            prefix = handedness.lower()

            for landmark_index in range(self.LANDMARK_COUNT):
                for axis in ("x", "y", "z"):
                    names.append(f"{prefix}_shape_{landmark_index}_{axis}")

            for axis in ("x", "y"):
                names.append(f"{prefix}_wrist_{axis}")

        return names
