from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

RAW_DIR = ROOT_DIR / "raw"
DATASET_PATH = RAW_DIR / "gestures.csv"

MEDIAPIPE_MODEL_PATH = (
    ROOT_DIR / "models" / "mediapipe" / "hand_landmarker.task"
)

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
TARGET_FPS = 30
CAMERA_MIRROR = True

MAX_HANDS = 2

COUNTDOWN_SECONDS = 3
CAPTURE_DURATION_SECONDS = 5
MIN_SAMPLES_PER_CLASS = 150

WINDOW_NAME = "Static Gesture Dataset Collector"

BACKGROUND_WIDTH = 960
BACKGROUND_HEIGHT = 540


RAW_DIR.mkdir(parents=True, exist_ok=True)
