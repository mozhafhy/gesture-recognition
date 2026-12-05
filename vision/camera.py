from typing import Self

import cv2


class Camera:
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self.capture is not None and self.capture.isOpened():
            return

        capture = cv2.VideoCapture(self.camera_index)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open camera index {self.camera_index}")

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.fps)

        self.capture = capture

    def read(self) -> tuple[bool, cv2.typing.MatLike | None]:
        if self.capture is None or not self.capture.isOpened():
            raise RuntimeError("Camera is not opened")

        success, frame = self.capture.read()

        if not success:
            return False, None

        return True, frame

    def get_actual_fps(self) -> float:
        if self.capture is None or not self.capture.isOpened():
            raise RuntimeError("Camera is not opened")

        return self.capture.get(cv2.CAP_PROP_FPS)

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
