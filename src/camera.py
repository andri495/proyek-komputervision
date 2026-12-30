"""Webcam capture and photo saving utilities."""

from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np

from .config import CAPTURED_PHOTOS_DIR


class CameraManager:
    """Manages webcam initialization, frame reading, and snapshot saving."""

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self.last_error: str = ""

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def _try_open(self, index: int) -> Optional[cv2.VideoCapture]:
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY] if sys.platform == "darwin" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            # Warm up a few frames so macOS cameras settle exposure & verify readable frames
            ok = False
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
            if ok:
                return cap
            cap.release()
        return None

    def start(self) -> bool:
        """Open the webcam stream (with auto-fallback across indices). Returns True on success."""
        if self.is_open:
            return True

        candidates = [self.camera_index] + [i for i in (0, 1, 2) if i != self.camera_index]
        for idx in candidates:
            cap = self._try_open(idx)
            if cap is not None:
                self._cap = cap
                self.camera_index = idx
                self.last_error = ""
                return True

        self.last_error = (
            "Kamera gagal dibuka. Cek izin Kamera di System Settings > Privacy & Security > Camera."
        )
        return False

    def read_frame(self, mirror: bool = True) -> Optional[np.ndarray]:
        """Read a single BGR frame from the webcam."""
        if not self.is_open:
            return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        if mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def save_photo(self, frame: np.ndarray, output_dir: Path = CAPTURED_PHOTOS_DIR) -> Path:
        """Save a captured frame to disk and return its file path."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = output_dir / f"puzzle_photo_{timestamp}.jpg"
        cv2.imwrite(str(file_path), frame)
        return file_path

    def release(self) -> None:
        """Release webcam resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

