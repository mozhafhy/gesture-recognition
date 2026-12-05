from threading import Condition, Event, Thread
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
        self._condition = Condition()
        self._stop_event = Event()
        self._capture_thread: Thread | None = None
        self._latest_frame = None
        self._frame_number = 0
        self._consumed_frame_number = 0
        self._read_failed = False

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
        self._start_capture_thread()

    def _start_capture_thread(self) -> None:
        self._stop_event.clear()
        self._latest_frame = None
        self._frame_number = 0
        self._consumed_frame_number = 0
        self._read_failed = False
        self._capture_thread = Thread(
            target=self._capture_frames,
            name="camera-capture",
            daemon=True,
        )
        self._capture_thread.start()

    def _capture_frames(self) -> None:
        capture = self.capture
        if capture is None:
            return

        while not self._stop_event.is_set():
            try:
                result = capture.read()
                if not isinstance(result, tuple) or len(result) != 2:
                    raise RuntimeError("Camera returned an invalid frame result")
                success, frame = result
            except Exception:
                self._mark_read_failed()
                break

            if not success or frame is None:
                self._mark_read_failed()
                break

            with self._condition:
                self._latest_frame = frame
                self._frame_number += 1
                self._condition.notify_all()

    def _mark_read_failed(self) -> None:
        with self._condition:
            self._read_failed = True
            self._condition.notify_all()

    def read(self) -> tuple[bool, cv2.typing.MatLike | None]:
        capture = self.capture
        if capture is None or not capture.isOpened():
            raise RuntimeError("Camera is not opened")

        if self._capture_thread is None:
            result = capture.read()
            if not isinstance(result, tuple) or len(result) != 2:
                return False, None
            success, frame = result
            if not success or frame is None:
                return False, None
            return True, frame

        with self._condition:
            has_new_frame = self._condition.wait_for(
                lambda: (
                    self._frame_number > self._consumed_frame_number
                    or self._read_failed
                    or self._stop_event.is_set()
                ),
                timeout=1.0,
            )

            if (
                not has_new_frame
                or self._frame_number <= self._consumed_frame_number
            ):
                return False, None

            self._consumed_frame_number = self._frame_number
            return True, self._latest_frame.copy()

    def get_actual_fps(self) -> float:
        if self.capture is None or not self.capture.isOpened():
            raise RuntimeError("Camera is not opened")

        return self.capture.get(cv2.CAP_PROP_FPS)

    def release(self) -> None:
        self._stop_event.set()
        capture = self.capture
        if capture is not None:
            capture.release()
            self.capture = None

        with self._condition:
            self._condition.notify_all()

        if self._capture_thread is not None:
            self._capture_thread.join(timeout=1.0)
            self._capture_thread = None

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()
