from collector.gesture_registry import GestureRegistry


class FakeUI:
    def __init__(self, keys):
        self.keys = iter(keys)
        self.registration_calls = 0

    def show_registration(self, input_buffer, gestures):
        self.registration_calls += 1

    def get_key(self):
        return next(self.keys)


def test_registers_gesture():
    registry = GestureRegistry()

    assert registry.add_gesture("Heart Hands") is True

    assert registry.get_gestures() == ["heart_hands"]


def test_normalizes_hyphen():
    registry = GestureRegistry()

    registry.add_gesture("Thumb-Down")

    assert registry.get_gestures() == ["thumb_down"]


def test_rejects_duplicate_gesture():
    registry = GestureRegistry()

    registry.add_gesture("metal")
    result = registry.add_gesture("METAL")

    assert result is False
    assert registry.get_gestures() == ["metal"]


def test_rejects_empty_name():
    registry = GestureRegistry()

    assert registry.add_gesture("") is False
    assert registry.add_gesture("   ") is False


def test_registers_multiple_gestures():
    registry = GestureRegistry()

    for gesture in (
        "heart_hands",
        "metal_pose",
        "thumb_down",
    ):
        registry.add_gesture(gesture)

    assert registry.get_gestures() == [
        "heart_hands",
        "metal_pose",
        "thumb_down",
    ]


def test_registration_keyboard_input():
    registry = GestureRegistry()

    keys = [
        *map(ord, "Metal Pose"),
        13,
        27,
    ]

    ui = FakeUI(keys)

    result = registry.register_gestures(ui)

    assert result is True
    assert registry.get_gestures() == ["metal_pose"]


def test_registration_returns_false_when_empty():
    registry = GestureRegistry()

    ui = FakeUI([27])

    result = registry.register_gestures(ui)

    assert result is False
    assert registry.get_gestures() == []


def test_backspace_removes_character():
    registry = GestureRegistry()

    keys = [
        *map(ord, "metall"),
        8,
        13,
        27,
    ]

    ui = FakeUI(keys)

    registry.register_gestures(ui)

    assert registry.get_gestures() == ["metal"]


def test_name_length_is_limited():
    registry = GestureRegistry()

    result = registry.add_gesture("a" * 41)

    assert result is False
    assert registry.get_gestures() == []
    

def test_accepts_name_at_maximum_length():
    registry = GestureRegistry()

    result = registry.add_gesture("a" * 40)

    assert result is True
    assert registry.get_gestures() == ["a" * 40]
