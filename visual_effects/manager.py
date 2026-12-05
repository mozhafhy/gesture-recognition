from collections.abc import Callable

import numpy as np

from visual_effects.particles import DiscoLights, HeartConfetti, Thunderstorm


class VisualEffectManager:
    """Routes smoothed gesture labels to lightweight OpenCV effects."""

    LABELS = {
        "love": "love",
        "heart": "love",
        "heart_hands": "love",
        "metal_pose": "metal_pose",
        "metal": "metal_pose",
        "thumbs_down": "thumbs_down",
        "thumb_down": "thumbs_down",
    }

    def __init__(self) -> None:
        self.effects: dict[str, object] = {
            "love": HeartConfetti(),
            "thumbs_down": Thunderstorm(),
            "metal_pose": DiscoLights(),
        }
        self.active_label: str | None = None
        self.last_frame_time: float | None = None

    @classmethod
    def normalize_label(cls, label: str | None) -> str | None:
        if label is None:
            return None
        return cls.LABELS.get(label.strip().lower().replace(" ", "_"))

    def render(
        self,
        frame: np.ndarray,
        label: str | None,
        delta_time: float = 1.0 / 30.0,
    ) -> np.ndarray:
        normalized_label = self.normalize_label(label)

        if normalized_label != self.active_label:
            self.active_label = normalized_label
            if normalized_label is not None:
                effect = self.effects[normalized_label]
                effect.start(frame.shape)

        if self.active_label is not None:
            self.effects[self.active_label].render(
                frame,
                max(0.0, min(delta_time, 0.1)),
            )

        return frame

    def reset(self) -> None:
        self.active_label = None
