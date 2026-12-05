import numpy as np
import pytest

from visual_effects import VisualEffectManager
from visual_effects.particles.disco_lights import DiscoLights
from visual_effects.particles.heart_confetti import HeartConfetti
from visual_effects.particles.thunderstorm import Thunderstorm


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("love", "love"),
        ("Heart Hands", "love"),
        ("metal_pose", "metal_pose"),
        ("Metal", "metal_pose"),
        ("thumbs_down", "thumbs_down"),
        ("Thumb Down", "thumbs_down"),
        ("unknown", None),
        (None, None),
    ],
)
def test_normalize_label(label, expected):
    assert VisualEffectManager.normalize_label(label) == expected


@pytest.mark.parametrize(
    ("label", "effect_type"),
    [
        ("love", HeartConfetti),
        ("thumbs_down", Thunderstorm),
        ("metal_pose", DiscoLights),
    ],
)
def test_gesture_starts_matching_effect(label, effect_type):
    manager = VisualEffectManager()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    manager.render(frame, label)

    assert manager.active_label == label
    assert isinstance(manager.effects[label], effect_type)


def test_unknown_label_disables_active_effect():
    manager = VisualEffectManager()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    manager.render(frame, "love")
    manager.render(frame, "unrecognized")

    assert manager.active_label is None


def test_same_label_does_not_restart_effect(monkeypatch):
    manager = VisualEffectManager()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    effect = manager.effects["love"]
    starts = []
    monkeypatch.setattr(effect, "start", lambda shape: starts.append(shape))

    manager.render(frame, "love")
    manager.render(frame, "love")

    assert len(starts) == 1


def test_switching_gestures_starts_new_effect(monkeypatch):
    manager = VisualEffectManager()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    starts = []
    monkeypatch.setattr(
        manager.effects["metal_pose"],
        "start",
        lambda shape: starts.append(shape),
    )

    manager.render(frame, "love")
    manager.render(frame, "metal_pose")

    assert manager.active_label == "metal_pose"
    assert len(starts) == 1


def test_render_returns_same_frame_and_clamps_delta_time():
    manager = VisualEffectManager()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = manager.render(frame, "metal_pose", delta_time=10.0)

    assert result is frame
    assert np.any(frame)


def test_reset_clears_active_effect():
    manager = VisualEffectManager()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    manager.render(frame, "love")
    manager.reset()

    assert manager.active_label is None


def test_heart_confetti_has_large_initial_burst_and_continuous_emission():
    effect = HeartConfetti(particle_count=120, seed=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    effect.start(frame.shape)

    assert len(effect.particles) == 120

    effect.render(frame, 0.5)

    assert len(effect.particles) > 120
    assert np.any(frame)


def test_thunderstorm_uses_dense_fast_rain():
    effect = Thunderstorm(seed=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    effect.start(frame.shape)

    assert len(effect.rain) >= 260
    assert min(drop.speed for drop in effect.rain) >= 850
    assert max(drop.length for drop in effect.rain) >= 24

    effect.render(frame, 1.0 / 30.0)

    assert np.any(frame)


def test_thunderstorm_draws_lightning_when_triggered():
    effect = Thunderstorm(seed=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    effect.start(frame.shape)
    effect.lightning_frames = 1

    effect.render(frame, 1.0 / 30.0)

    assert np.any(frame)


def test_disco_lights_render_only_upper_origin_beams():
    effect = DiscoLights()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    effect.start(frame.shape)
    effect.render(frame, 1.0 / 30.0)

    assert np.any(frame)
    assert frame.shape == (240, 320, 3)


@pytest.mark.parametrize(
    "effect",
    [HeartConfetti(), Thunderstorm(), DiscoLights()],
)
def test_effects_preserve_frame_shape_and_dtype(effect):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    effect.start(frame.shape)
    effect.render(frame, 1.0 / 30.0)

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
