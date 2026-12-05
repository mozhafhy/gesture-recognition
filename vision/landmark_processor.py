import numpy as np

from vision.hand_detector import DetectedHand


class LandmarkProcessor:
    HANDS_ORDER = ("Right", "Left")
    LANDMARK_COUNT = 21

    
    def process(
        self,
        detected_hands: dict[str, DetectedHand],
    ) -> np.ndarray | None:
        if not all(
            handedness in detected_hands
            for handedness in self.HANDS_ORDER
        ):
            return None

        features = []

        for handedness in self.HANDS_ORDER:
            features.extend(
                self._build_hand_features(
                    detected_hands[handedness]
                )
            )

        result = np.asarray(features, dtype=np.float32)

        if result.shape != (130,):
            raise ValueError(
                f"Invalid feature vector: {result.shape}"
            )

        return result


    def _build_hand_features(
        self,
        hand: DetectedHand,
    ) -> np.ndarray:
        landmarks = hand.landmarks

        if landmarks.shape != (self.LANDMARK_COUNT, 3):
            raise ValueError(
                f"Invalid landmark shape: {landmarks.shape}"
            )

        if not np.isfinite(landmarks).all():
            raise ValueError(
                "Landmarks contain NaN or infinity"
            )

        normalized = self._normalize_shape(landmarks)

        return np.concatenate(
            [
                normalized.flatten(),
                landmarks[0][:2],
            ]
        )


    def _normalize_shape(
        self,
        landmarks: np.ndarray,
    ) -> np.ndarray:
        relative = landmarks - landmarks[0]

        scale = np.max(np.linalg.norm(relative, axis=1))

        if scale < 1e-6:
            raise ValueError("Hand scale is too small")

        return relative / scale

    def feature_names(self) -> list[str]:
        names = []

        for handedness in self.HANDS_ORDER:
            prefix = handedness.lower()

            for landmark_index in range(self.LANDMARK_COUNT):
                for axis in ("x", "y", "z"):
                    names.append(f"{prefix}_shape_{landmark_index}_{axis}")

            names.extend(
                [
                    f"{prefix}_wrist_x",
                    f"{prefix}_wrist_y",
                ]
            )

        return names
