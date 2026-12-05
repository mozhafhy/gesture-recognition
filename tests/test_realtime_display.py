import numpy as np

from inference.realtime import prepare_display_frame


def test_prepare_display_frame_mirrors_when_enabled() -> None:
    frame = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ],
        dtype=np.uint8,
    )

    result = prepare_display_frame(frame, mirror=True)

    expected = frame[:, ::-1]

    np.testing.assert_array_equal(result, expected)


def test_prepare_display_frame_preserves_original_when_disabled() -> None:
    frame = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ],
        dtype=np.uint8,
    )

    result = prepare_display_frame(frame, mirror=False)

    np.testing.assert_array_equal(result, frame)


def test_prepare_display_frame_does_not_modify_original() -> None:
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[0, 0] = [255, 0, 0]

    original = frame.copy()

    prepare_display_frame(frame, mirror=True)

    np.testing.assert_array_equal(frame, original)
