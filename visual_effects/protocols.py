from typing import Protocol

import numpy as np


class VisualEffect(Protocol):
    """Structural contract for gesture-triggered visual effects."""

    def start(self, frame_shape: tuple[int, ...]) -> None:
        """Initialize or reset the effect for a frame with the given shape."""
        ...

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        """Draw the effect onto the frame using elapsed time in seconds."""
        ...
