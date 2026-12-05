import cv2
import numpy as np

from config import (
    BACKGROUND_HEIGHT,
    BACKGROUND_WIDTH,
    WINDOW_NAME,
)


class CaptureUI:
    def __init__(self) -> None:
        self.window_name = WINDOW_NAME

        cv2.namedWindow(
            self.window_name,
            cv2.WINDOW_NORMAL,
        )

        cv2.resizeWindow(
            self.window_name,
            BACKGROUND_WIDTH,
            BACKGROUND_HEIGHT,
        )

    def get_key(self, delay: int = 30) -> int:
        return cv2.waitKey(delay) & 0xFF

    def show_registration(
        self,
        input_buffer: str,
        gestures: list[str],
    ) -> None:
        canvas = self._create_canvas()

        self._draw_text(
            canvas, "GESTURE REGISTRATION", x=50, y=60, scale=1.0, color=(0, 255, 255)
        )

        self._draw_text(canvas, "Enter gesture name:", x=50, y=130)

        self._draw_text(
            canvas, f"> {input_buffer}_", x=50, y=175, scale=0.8, color=(0, 255, 0)
        )

        self._draw_text(canvas, "Registered gestures:", x=50, y=245)

        for index, gesture in enumerate(gestures):
            self._draw_text(
                canvas, f"{index + 1}. {gesture}", x=70, y=285 + index * 30, scale=0.55
            )

        self._draw_text(
            canvas,
            "ENTER: Register    ESC: Finish",
            x=50,
            y=490,
            scale=0.6,
            color=(200, 200, 200),
        )

        self._show(canvas)

    def show_capture_confirmation(
        self,
        gestures: list[str],
    ) -> None:
        canvas = self._create_canvas()

        self._draw_text(
            canvas, "CAPTURE CONFIGURATION", x=50, y=60, scale=1.0, color=(0, 255, 255)
        )
        self._draw_text(canvas, f"Registered classes: {len(gestures)}", x=50, y=125)

        for index, gesture in enumerate(gestures):
            self._draw_text(
                canvas, f"{index + 1}. {gesture}", x=70, y=175 + index * 35, scale=0.6
            )

        self._draw_text(canvas, "ENTER: Start capture", x=50, y=420, color=(0, 255, 0))
        self._draw_text(canvas, "A: Add another gesture", x=50, y=455)
        self._draw_text(canvas, "ESC: Exit", x=50, y=490)
        self._show(canvas)

    def show_countdown(
        self,
        frame: np.ndarray,
        gesture: str,
        remaining: int,
    ) -> None:
        self._show_camera_status(
            frame,
            [
                f"Gesture: {gesture}",
                "Get ready!",
                f"Starting in: {remaining}",
            ],
            highlight=f"{remaining}",
        )

    
    def show_capture(
        self,
        frame: np.ndarray,
        gesture: str,
        elapsed: float,
        duration: float,
        current_samples: int,
        minimum_samples: int,
        detected: bool,
        overtime: bool,
    ) -> None:
        remaining = max(0.0, duration - elapsed)
        needed = max(0, minimum_samples - current_samples)

        status = (
            "Both hands detected"
            if detected
            else "Waiting for both hands"
        )

        timer = (
            f"Overtime: +{elapsed - duration:.1f}s"
            if overtime
            else f"Capture time: {remaining:.1f}s"
        )

        lines = [
            f"Gesture: {gesture}",
            timer,
            f"Samples: {current_samples}/{minimum_samples}",
            f"Remaining samples: {needed}",
            f"Status: {status}",
            "Move both hands gently to different positions.",
        ]

        if overtime:
            lines.append("OVERTIME - Collecting remaining samples")

        self._show_camera_status(
            frame,
            lines,
            color=(0, 165, 255) if overtime else (0, 255, 0),
        )


    def show_message(
        self,
        title: str,
        lines: list[str],
    ) -> None:
        canvas = self._create_canvas()

        self._draw_text(canvas, title, x=50, y=70, scale=1.0, color=(0, 255, 255))

        for index, line in enumerate(lines):
            self._draw_text(canvas, line, x=50, y=145 + index * 45, scale=0.65)

        self._show(canvas)

    def show_next_gesture(
        self,
        completed: str,
        next_gesture: str,
        samples: int,
    ) -> bool:
        while True:
            self.show_message(
                "GESTURE COMPLETED",
                [
                    f"Completed: {completed}",
                    f"Valid samples: {samples}",
                    f"Next gesture: {next_gesture}",
                    "",
                    "ENTER: Continue",
                    "ESC: Finish capture",
                ],
            )

            key = self.get_key()

            if key in (10, 13):
                return True

            if key == 27:
                return False

    def _show_camera_status(
        self,
        frame: np.ndarray,
        lines: list[str],
        highlight: str | None = None,
        color: tuple[int, int, int] = (0, 255, 0),
    ) -> None:
        output = frame.copy()

        overlay = output.copy()

        cv2.rectangle(
            overlay,
            (0, 0),
            (output.shape[1], 180),
            (0, 0, 0),
            -1,
        )

        cv2.addWeighted(
            overlay,
            0.65,
            output,
            0.35,
            0,
            output,
        )

        for index, line in enumerate(lines):
            self._draw_text(
                output, line, x=20, y=35 + index * 28, scale=0.55, color=color
            )

        if highlight is not None:
            self._draw_text(
                output,
                highlight,
                x=output.shape[1] // 2 - 30,
                y=output.shape[0] // 2,
                scale=2.5,
                color=(0, 255, 255),
            )

        self._show(output)

    def _create_canvas(self) -> np.ndarray:
        return np.zeros(
            (
                BACKGROUND_HEIGHT,
                BACKGROUND_WIDTH,
                3,
            ),
            dtype=np.uint8,
        )

    def _draw_text(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        scale: float = 0.65,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        cv2.putText(
            canvas,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            2,
            cv2.LINE_AA,
        )

    def _show(self, frame: np.ndarray) -> None:
        cv2.imshow(self.window_name, frame)

    def close(self) -> None:
        cv2.destroyAllWindows()
