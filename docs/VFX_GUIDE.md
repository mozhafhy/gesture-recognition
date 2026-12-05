# Adding a Visual Effect (VFX)

This guide explains how to add a visual effect for a new gesture without putting every implementation in one file. Each effect has its own module under `visual_effects/particles/`. `VisualEffectManager` is responsible only for mapping gesture labels to effect instances and managing the active effect.

## Module structure

```text
visual_effects/
├── __init__.py
├── manager.py
├── protocols.py
└── particles/
    ├── __init__.py
    ├── heart_confetti.py
    ├── thunderstorm.py
    └── disco_lights.py
```

Use one module per effect, or per closely related family of effects. Keep dataclasses and private helpers used by only one effect in that effect's module. If a helper becomes shared by multiple effects, move it into a separate module whose name reflects its responsibility.

## Effect contract

Every effect must satisfy the structural `VisualEffect` protocol defined in `visual_effects/protocols.py`:

- `start(frame_shape)`: initializes or resets the effect when its gesture becomes active. `frame_shape` follows NumPy's shape convention: `(height, width, channels)`.
- `render(frame, delta_time)`: draws the effect directly onto the supplied OpenCV frame. `delta_time` is the elapsed time in seconds since the previous update.

An effect does not need to inherit from `VisualEffect`. Python's structural typing checks whether the class provides the required methods with compatible signatures. The manager's registry is annotated as `dict[str, VisualEffect]`, so incompatible implementations can be caught by Pyright.

Minimal implementation example:

```python
import cv2
import numpy as np


class Sparkles:
    def __init__(self) -> None:
        self.width = 0
        self.height = 0
        self.elapsed = 0.0

    def start(self, frame_shape: tuple[int, ...]) -> None:
        self.height, self.width = frame_shape[:2]
        self.elapsed = 0.0

    def render(self, frame: np.ndarray, delta_time: float) -> None:
        self.elapsed += delta_time
        center = (self.width // 2, self.height // 2)
        radius = int(20 + 10 * np.sin(self.elapsed * 4))
        cv2.circle(frame, center, radius, (255, 220, 100), 2, cv2.LINE_AA)
```

Save this class as `visual_effects/particles/sparkles.py`. This example only demonstrates the required contract; replace the circle with the simulation or composition required by your effect.

### Implementation rules

1. Draw onto the supplied `frame`. Do not open windows or capture camera input inside an effect class.
2. Do not change the frame's dimensions, channel count, or dtype. Inference expects a BGR `uint8` frame with the original shape.
3. Use `delta_time` for time-based motion. Do not assume that the frame rate is constant.
4. Reset all animation state in `start()`, including particle lists, timers, and accumulators.
5. Limit particle counts and per-frame work. Avoid allocating a full-frame image for every particle.
6. Use a controllable random seed when an effect requires randomness, so tests can be deterministic.
7. Add external assets only when necessary. Resolve asset paths independently of the process working directory.

## Register the effect with the manager

Open `visual_effects/manager.py`.

**1. Import the new class:**

```python
from visual_effects.particles.sparkles import Sparkles
```

**2. Add canonical labels and aliases to `LABELS`:**

```python
LABELS = {
    # Existing labels
    "sparkles": "sparkles",
    "sparkle_hands": "sparkles",
}
```

A key is a label that the classifier may produce after normalization to lowercase with spaces replaced by underscores. The value is the canonical effect name. Add aliases only when multiple label variants should map to the same effect.

**3. Register an effect instance in `__init__`:**

```python
self.effects: dict[str, VisualEffect] = {
    # Existing effects
    "sparkles": Sparkles(),
}
```

Import `VisualEffect` from `visual_effects.protocols` if it is not already imported. Every canonical value returned by `LABELS` must match a key in `self.effects`. Otherwise, the manager will fail when that gesture is detected.

## Add the gesture to the dataset and model

A VFX is activated only when the classifier predicts its corresponding gesture label. If the gesture is not part of the current model:

1. Run `uv run python collect_data.py`.
2. Register the new gesture name in the collector UI. Use a simple name such as `sparkles`. The registry converts spaces and hyphens to underscores and converts the name to lowercase.
3. Record samples across different positions, distances, orientations, lighting conditions, and users. Avoid collecting samples under only one condition.
4. Keep the sample distribution reasonably balanced across gesture labels.
5. Train the classifier with `uv run python -m training.train`.
6. Run inference and verify that the new label is actually predicted before evaluating the VFX.

If the gesture label is already present in the classifier and you only need to change its display name or add an alias, you do not need to collect data or retrain the model. Update `LABELS` instead.

## Add tests

Create or update `tests/test_visual_effects.py`. At minimum, verify that:

- the new label is normalized to its canonical effect name;
- the manager starts the correct effect when the active label changes;
- the same label does not call `start()` repeatedly;
- `render()` preserves the frame's shape and dtype;
- the effect draws onto a synthetic frame;
- the effect state is reset when it starts again.

Basic test example:

```python
import numpy as np

from visual_effects.particles.sparkles import Sparkles


def test_sparkles_preserves_frame_shape_and_dtype():
    effect = Sparkles()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    effect.start(frame.shape)
    effect.render(frame, 1.0 / 30.0)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    assert np.any(frame)
```

Run static contract checking and the relevant tests:

```bash
uvx --from pyright==1.1.407 pyright
uv run pytest tests/test_visual_effects.py
uv run pytest
```

## Checklist

- [ ] Create a module at `visual_effects/particles/<effect_name>.py`.
- [ ] Implement the `VisualEffect` protocol: `start(frame_shape)` and `render(frame, delta_time)`.
- [ ] Reset animation state in `start()`.
- [ ] Add classifier labels and aliases to `LABELS`.
- [ ] Register the effect in `self.effects` using the same canonical key.
- [ ] Collect data and retrain the model if the gesture label is not already supported.
- [ ] Add tests for the effect and manager.
- [ ] Run Pyright and `uv run pytest` and verify that both pass.
```
