"""Configuration constants for the CV Interactive Puzzle System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
HAND_LANDMARKER_MODEL = MODELS_DIR / "hand_landmarker.task"
CAPTURED_PHOTOS_DIR = BASE_DIR / "captured_photos"

# Window & layout dimensions (compact 1160x700 so it fits all MacBook screens)
WINDOW_NAME = "CV Interactive Puzzle - Kamera & Hand Gesture"
WINDOW_WIDTH = 1160
WINDOW_HEIGHT = 700
TOP_BAR_HEIGHT = 56

# Board & Tray regions (x, y, width, height)
BOARD_RECT = (28, 86, 480, 480)
TRAY_RECT = (536, 86, 596, 492)

# Picture-in-Picture webcam preview placed below TRAY_RECT so it never covers pieces
PIP_WIDTH = 186
PIP_HEIGHT = 96
PIP_POS = (946, 588)

# "SELESAI" button rect on PLAYING screen (x, y, width, height)
FINISH_BUTTON_RECT = (536, 592, 175, 48)

# Difficulty presets: key -> (grid_size, label)
DIFFICULTIES = {
    "1": (3, "Mudah (3x3)"),
    "2": (4, "Sedang (4x4)"),
    "3": (5, "Sulit (5x5)"),
}
DEFAULT_GRID_SIZE = 3

# Interaction & CV parameters
SNAP_TOLERANCE_RATIO = 0.55  # Fraction of piece size allowed for snapping
PINCH_START_THRESHOLD = 44   # Pixel distance to start pinch
PINCH_RELEASE_THRESHOLD = 64 # Pixel distance to release pinch (hysteresis)
CURSOR_SMOOTHING = 0.45      # Exponential smoothing factor (0..1)

# Colors (BGR format for OpenCV)
COLOR_BG = (28, 24, 22)
COLOR_PANEL = (44, 38, 34)
COLOR_PANEL_BORDER = (82, 74, 68)
COLOR_TEXT = (245, 242, 238)
COLOR_TEXT_MUTED = (175, 170, 165)
COLOR_ACCENT = (255, 190, 60)
COLOR_SUCCESS = (110, 220, 120)
COLOR_WARNING = (70, 175, 255)
COLOR_GRAB = (255, 220, 90)
