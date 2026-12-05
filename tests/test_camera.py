from unittest.mock import MagicMock

import pytest

from vision.camera import Camera


def test_camera_opens_successfully(monkeypatch):
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = True

    monkeypatch.setattr(
        "vision.camera.cv2.VideoCapture",
        lambda index: mock_capture,
    )

    camera = Camera()

    camera.open()

    assert camera.capture is mock_capture
    mock_capture.set.assert_any_call(3, 1280)
    mock_capture.set.assert_any_call(4, 720)
    mock_capture.set.assert_any_call(5, 30)


def test_camera_raises_when_unavailable(monkeypatch):
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = False

    monkeypatch.setattr(
        "vision.camera.cv2.VideoCapture",
        lambda index: mock_capture,
    )

    camera = Camera()

    with pytest.raises(RuntimeError):
        camera.open()

    mock_capture.release.assert_called_once()


def test_camera_reads_frame(fake_frame, monkeypatch):
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = True
    mock_capture.read.return_value = (True, fake_frame)

    camera = Camera()
    camera.capture = mock_capture

    success, frame = camera.read()

    assert success is True
    assert frame is fake_frame


def test_camera_returns_none_when_read_fails(monkeypatch):
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = True
    mock_capture.read.return_value = (False, None)

    camera = Camera()
    camera.capture = mock_capture

    success, frame = camera.read()

    assert success is False
    assert frame is None


def test_camera_raises_when_read_before_open():
    camera = Camera()

    with pytest.raises(RuntimeError):
        camera.read()


def test_camera_releases_resources():
    mock_capture = MagicMock()

    camera = Camera()
    camera.capture = mock_capture

    camera.release()

    mock_capture.release.assert_called_once()
    assert camera.capture is None


def test_camera_context_manager(monkeypatch):
    mock_capture = MagicMock()
    mock_capture.isOpened.return_value = True

    monkeypatch.setattr(
        "vision.camera.cv2.VideoCapture",
        lambda index: mock_capture,
    )

    with Camera() as camera:
        assert camera.capture is mock_capture

    mock_capture.release.assert_called_once()
