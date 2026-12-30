"""Hand gesture tracking using MediaPipe HandLandmarker."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import (
    CURSOR_SMOOTHING,
    HAND_LANDMARKER_MODEL,
    PINCH_RELEASE_THRESHOLD,
    PINCH_START_THRESHOLD,
)

# Landmark indices in MediaPipe Hands
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8

# Minimal hand skeleton connections for clean visual feedback
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


@dataclass
class HandState:
    """Processed hand tracking state in target canvas coordinates."""

    detected: bool = False
    cursor_x: int = 0
    cursor_y: int = 0
    is_pinching: bool = False
    pinch_distance: float = 0.0
    landmarks_norm: Optional[list] = None


class HandTracker:
    """Detects hand landmarks and pinch gestures for touchless puzzle control."""

    def __init__(self, model_path: Path = HAND_LANDMARKER_MODEL, enabled: bool = True):
        self.available = False
        self._landmarker = None
        self._is_pinching = False
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None

        if not enabled or not model_path.exists():
            return

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            self._mp = mp
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                num_hands=1,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self.available = True
        except Exception:
            self.available = False
            self._landmarker = None

    def process(self, frame_bgr: np.ndarray, target_width: int, target_height: int) -> HandState:
        """Run hand detection on a BGR frame and map cursor to target canvas size."""
        if not self.available or self._landmarker is None:
            return HandState(detected=False)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            self._is_pinching = False
            return HandState(detected=False)

        landmarks = result.hand_landmarks[0]
        thumb = landmarks[THUMB_TIP_IDX]
        index = landmarks[INDEX_TIP_IDX]

        # Midpoint between thumb and index tip acts as the pointer
        mid_x = ((thumb.x + index.x) * 0.5) * target_width
        mid_y = ((thumb.y + index.y) * 0.5) * target_height

        # Exponential smoothing to reduce cursor jitter
        if self._smooth_x is None or self._smooth_y is None:
            self._smooth_x, self._smooth_y = mid_x, mid_y
        else:
            alpha = CURSOR_SMOOTHING
            self._smooth_x = alpha * mid_x + (1.0 - alpha) * self._smooth_x
            self._smooth_y = alpha * mid_y + (1.0 - alpha) * self._smooth_y

        # Pixel distance in target space for pinch detection with hysteresis
        dx = (thumb.x - index.x) * target_width
        dy = (thumb.y - index.y) * target_height
        pinch_dist = float(np.hypot(dx, dy))

        if not self._is_pinching and pinch_dist < PINCH_START_THRESHOLD:
            self._is_pinching = True
        elif self._is_pinching and pinch_dist > PINCH_RELEASE_THRESHOLD:
            self._is_pinching = False

        cx = int(np.clip(self._smooth_x, 0, target_width - 1))
        cy = int(np.clip(self._smooth_y, 0, target_height - 1))

        return HandState(
            detected=True,
            cursor_x=cx,
            cursor_y=cy,
            is_pinching=self._is_pinching,
            pinch_distance=pinch_dist,
            landmarks_norm=landmarks,
        )

    @staticmethod
    def draw_landmarks_on_pip(pip_frame: np.ndarray, landmarks_norm: list) -> None:
        """Draw compact hand skeleton onto a Picture-in-Picture preview frame."""
        if not landmarks_norm:
            return
        h, w = pip_frame.shape[:2]
        pts: list[Tuple[int, int]] = [
            (int(lm.x * w), int(lm.y * h)) for lm in landmarks_norm
        ]
        for a, b in HAND_CONNECTIONS:
            cv2.line(pip_frame, pts[a], pts[b], (200, 200, 200), 1, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            color = (0, 255, 140) if idx in (THUMB_TIP_IDX, INDEX_TIP_IDX) else (255, 190, 60)
            radius = 4 if idx in (THUMB_TIP_IDX, INDEX_TIP_IDX) else 2
            cv2.circle(pip_frame, pt, radius, color, -1, cv2.LINE_AA)

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

