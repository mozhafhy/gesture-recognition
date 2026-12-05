import re

from collector.capture_ui import CaptureUI


class GestureRegistry:
    MAX_NAME_LENGTH = 40

    def __init__(self) -> None:
        self.gestures: list[str] = []

    def register_gestures(
        self,
        ui: CaptureUI,
    ) -> bool:
        input_buffer = ""

        while True:
            ui.show_registration(input_buffer, self.gestures)

            key = ui.get_key()

            if key == 27:
                return len(self.gestures) > 0

            if key in (10, 13):
                self._register(input_buffer)
                input_buffer = ""
                continue

            if key in (8, 127):
                input_buffer = input_buffer[:-1]
                continue

            character = self._get_character(key)

            if character is not None and len(input_buffer) < self.MAX_NAME_LENGTH:
                input_buffer += character

    def _get_character(self, key: int) -> str | None:
        if 32 <= key <= 126:
            character = chr(key)

            if character.isalnum() or character in (" ", "_", "-"):
                return character

        return None

    def _register(self, raw_name: str) -> None:
        normalized_name = re.sub(r"[\s-]+", "_", raw_name.strip().lower())

        if not normalized_name:
            return

        if len(normalized_name) > self.MAX_NAME_LENGTH:
            return

        if not re.fullmatch(
            r"[a-z0-9_]+",
            normalized_name,
        ):
            return

        if normalized_name in self.gestures:
            return

        self.gestures.append(normalized_name)

    def add_gesture(self, raw_name: str) -> bool:
        previous_count = len(self.gestures)

        self._register(raw_name)

        return len(self.gestures) > previous_count

    def get_gestures(self) -> list[str]:
        return self.gestures.copy()
