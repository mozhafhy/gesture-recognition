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


def test_create_video_window_preserves_aspect_ratio(monkeypatch) -> None:
    from unittest.mock import Mock

    import cv2

    from inference.realtime import WINDOW_NAME, create_video_window

    named_window = Mock()
    resize_window = Mock()
    monkeypatch.setattr(cv2, "namedWindow", named_window)
    monkeypatch.setattr(cv2, "resizeWindow", resize_window)

    create_video_window(width=1280, height=720)

    named_window.assert_called_once_with(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO,
    )
    resize_window.assert_called_once_with(WINDOW_NAME, 1280, 720)
