"""Core puzzle slicing, state management, and snap-to-grid engine."""

from dataclasses import dataclass
import random
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import SNAP_TOLERANCE_RATIO

Rect = Tuple[int, int, int, int]  # (x, y, width, height)


@dataclass
class VerificationResult:
    """Result of comparing the assembled puzzle against the original reference image."""

    is_correct: bool
    similarity_percent: float
    matched_pieces: int
    total_pieces: int


@dataclass
class PuzzlePiece:
    """Represents a single interlocking jigsaw puzzle piece."""

    id: int
    row: int
    col: int
    image: np.ndarray       # Padded BGR image (includes tab_size margin on all sides)
    mask: np.ndarray        # Alpha mask (0..255) for jigsaw shape
    contour: np.ndarray     # Outer contour points relative to padded image
    tab_size: int           # Margin in pixels around core cell
    edges: Tuple[int, int, int, int]  # (top, right, bottom, left): 0=flat, +1=tab, -1=blank
    target_x: int           # Top-left x of core cell on board
    target_y: int           # Top-left y of core cell on board
    x: int                  # Current top-left x of core cell
    y: int                  # Current top-left y of core cell
    width: int              # Core cell width
    height: int             # Core cell height
    is_locked: bool = False

    def contains(self, px: int, py: int) -> bool:
        """Return True if point (px, py) lies inside this piece's jigsaw mask."""
        lx = px - (self.x - self.tab_size)
        ly = py - (self.y - self.tab_size)
        mh, mw = self.mask.shape[:2]
        if 0 <= lx < mw and 0 <= ly < mh:
            return bool(self.mask[ly, lx] > 127)
        return False

    def distance_to_target(self) -> float:
        """Euclidean distance between current position and target slot."""
        return float(np.hypot(self.x - self.target_x, self.y - self.target_y))


def _build_jigsaw_mask(
    piece_w: int,
    piece_h: int,
    tab_size: int,
    edges: Tuple[int, int, int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Create an interlocking jigsaw alpha mask and its outer contour."""
    mw = piece_w + 2 * tab_size
    mh = piece_h + 2 * tab_size
    mask = np.zeros((mh, mw), dtype=np.uint8)

    # Core rectangle
    cv2.rectangle(
        mask,
        (tab_size, tab_size),
        (tab_size + piece_w - 1, tab_size + piece_h - 1),
        255,
        -1,
    )

    knob_r = max(6, int(tab_size * 0.56))
    neck_half = max(3, int(knob_r * 0.48))
    knob_offset = int(tab_size * 0.50)

    top, right, bottom, left = edges

    def apply_edge(edge_type: int, side: str) -> None:
        if edge_type == 0:
            return
        val = 255 if edge_type > 0 else 0
        sign = 1 if edge_type > 0 else -1

        if side == "top":
            cx = tab_size + piece_w // 2
            cy = tab_size - sign * knob_offset
            y0, y1 = min(tab_size, cy), max(tab_size, cy)
            cv2.rectangle(mask, (cx - neck_half, y0), (cx + neck_half, y1), val, -1)
            cv2.circle(mask, (cx, cy), knob_r, val, -1, cv2.LINE_AA)
        elif side == "bottom":
            cx = tab_size + piece_w // 2
            by = tab_size + piece_h - 1
            cy = by + sign * knob_offset
            y0, y1 = min(by, cy), max(by, cy)
            cv2.rectangle(mask, (cx - neck_half, y0), (cx + neck_half, y1), val, -1)
            cv2.circle(mask, (cx, cy), knob_r, val, -1, cv2.LINE_AA)
        elif side == "left":
            cy = tab_size + piece_h // 2
            cx = tab_size - sign * knob_offset
            x0, x1 = min(tab_size, cx), max(tab_size, cx)
            cv2.rectangle(mask, (x0, cy - neck_half), (x1, cy + neck_half), val, -1)
            cv2.circle(mask, (cx, cy), knob_r, val, -1, cv2.LINE_AA)
        elif side == "right":
            cy = tab_size + piece_h // 2
            rx = tab_size + piece_w - 1
            cx = rx + sign * knob_offset
            x0, x1 = min(rx, cx), max(rx, cx)
            cv2.rectangle(mask, (x0, cy - neck_half), (x1, cy + neck_half), val, -1)
            cv2.circle(mask, (cx, cy), knob_r, val, -1, cv2.LINE_AA)

    apply_edge(top, "top")
    apply_edge(right, "right")
    apply_edge(bottom, "bottom")
    apply_edge(left, "left")

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else np.empty((0, 1, 2), dtype=np.int32)
    return mask, contour


def center_crop_resize(image: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center-crop image to match target aspect ratio, then resize without distortion."""
    h, w = image.shape[:2]
    target_ratio = target_w / target_h
    src_ratio = w / h

    if src_ratio > target_ratio:
        new_w = int(h * target_ratio)
        x0 = (w - new_w) // 2
        cropped = image[:, x0 : x0 + new_w]
    else:
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        cropped = image[y0 : y0 + new_h, :]

    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)


class PuzzleEngine:
    """Manages puzzle creation, piece interaction, snapping, and completion."""

    def __init__(
        self,
        board_rect: Rect,
        tray_rect: Rect,
        window_size: Tuple[int, int],
    ):
        self.board_rect = board_rect
        self.tray_rect = tray_rect
        self.window_w, self.window_h = window_size

        self.grid_size: int = 3
        self.reference_image: Optional[np.ndarray] = None
        self.pieces: List[PuzzlePiece] = []
        self.grabbed_piece: Optional[PuzzlePiece] = None
        self._grab_offset: Tuple[int, int] = (0, 0)

        self.moves: int = 0
        self.start_time: float = 0.0
        self.end_time: Optional[float] = None
        self.last_snap_time: float = 0.0
        self.last_feedback: str = ""
        self.last_feedback_ok: bool = True
        self.last_feedback_time: float = 0.0
        self.verification: Optional[VerificationResult] = None

    @property
    def total_pieces(self) -> int:
        return len(self.pieces)

    @property
    def locked_count(self) -> int:
        return sum(1 for p in self.pieces if p.is_locked)

    @property
    def tray_matched_count(self) -> int:
        """Count pieces currently arranged in their matching (row, col) cell inside TRAY_RECT."""
        if not self.pieces:
            return 0
        tx, ty, tw, th = self.tray_rect
        cell_w = tw / self.grid_size
        cell_h = th / self.grid_size
        matched = 0
        for p in self.pieces:
            if p.is_locked:
                continue
            cx = p.x + p.width / 2.0
            cy = p.y + p.height / 2.0
            if tx <= cx < tx + tw and ty <= cy < ty + th:
                col = int((cx - tx) // cell_w)
                row = int((cy - ty) // cell_h)
                if row == p.row and col == p.col:
                    matched += 1
        return matched

    @property
    def active_matched_count(self) -> int:
        """Best matched piece count across board (locked) and tray arrangement."""
        return max(self.locked_count, self.tray_matched_count)

    @property
    def is_solved(self) -> bool:
        return bool(self.pieces) and all(p.is_locked for p in self.pieces)

    @property
    def elapsed_seconds(self) -> float:
        if self.start_time <= 0.0:
            return 0.0
        end = self.end_time if self.end_time is not None else time.time()
        return max(0.0, end - self.start_time)

    def create_from_image(
        self,
        source_image: np.ndarray,
        grid_size: int,
        seed: Optional[int] = None,
    ) -> None:
        """Slice source_image into grid_size x grid_size pieces and scatter them."""
        self.grid_size = grid_size
        bx, by, bw, bh = self.board_rect

        # Ensure board dimensions divide evenly by grid_size
        piece_w = bw // grid_size
        piece_h = bh // grid_size
        usable_w = piece_w * grid_size
        usable_h = piece_h * grid_size

        self.reference_image = center_crop_resize(source_image, usable_w, usable_h)
        self.pieces = []
        self.grabbed_piece = None
        self.moves = 0
        self.start_time = time.time()
        self.end_time = None
        self.last_feedback = ""
        self.last_feedback_time = 0.0
        self.verification = None

        rng = random.Random(seed)
        positions = self._generate_scatter_positions(grid_size, piece_w, piece_h, rng)

        tab_size = max(14, int(min(piece_w, piece_h) * 0.22))
        padded_ref = cv2.copyMakeBorder(
            self.reference_image,
            tab_size,
            tab_size,
            tab_size,
            tab_size,
            cv2.BORDER_REFLECT_101,
        )

        # Generate complementary internal edges so adjacent pieces interlock
        h_edges = [
            [rng.choice((-1, 1)) for _ in range(grid_size)]
            for _ in range(grid_size - 1)
        ]
        v_edges = [
            [rng.choice((-1, 1)) for _ in range(grid_size - 1)]
            for _ in range(grid_size)
        ]

        idx = 0
        for r in range(grid_size):
            for c in range(grid_size):
                top = -h_edges[r - 1][c] if r > 0 else 0
                bottom = h_edges[r][c] if r < grid_size - 1 else 0
                left = -v_edges[r][c - 1] if c > 0 else 0
                right = v_edges[r][c] if c < grid_size - 1 else 0
                edges = (top, right, bottom, left)

                y0 = r * piece_h
                x0 = c * piece_w
                tile_img = padded_ref[
                    y0 : y0 + piece_h + 2 * tab_size,
                    x0 : x0 + piece_w + 2 * tab_size,
                ].copy()
                mask, contour = _build_jigsaw_mask(piece_w, piece_h, tab_size, edges)

                sx, sy = positions[idx]
                piece = PuzzlePiece(
                    id=idx,
                    row=r,
                    col=c,
                    image=tile_img,
                    mask=mask,
                    contour=contour,
                    tab_size=tab_size,
                    edges=edges,
                    target_x=bx + x0,
                    target_y=by + y0,
                    x=sx,
                    y=sy,
                    width=piece_w,
                    height=piece_h,
                    is_locked=False,
                )
                self.pieces.append(piece)
                idx += 1

        # Shuffle draw order so top pieces are randomized
        rng.shuffle(self.pieces)

    def _generate_scatter_positions(
        self,
        grid_size: int,
        piece_w: int,
        piece_h: int,
        rng: random.Random,
    ) -> List[Tuple[int, int]]:
        """Place pieces neatly inside grid cells of the tray (no random jitter overlap)."""
        tx, ty, tw, th = self.tray_rect
        max_x = max(tx, tx + tw - piece_w)
        max_y = max(ty, ty + th - piece_h)

        cell_w = tw // grid_size
        cell_h = th // grid_size

        slots: List[Tuple[int, int]] = []
        for r in range(grid_size):
            for c in range(grid_size):
                cx = tx + c * cell_w + (cell_w - piece_w) // 2
                cy = ty + r * cell_h + (cell_h - piece_h) // 2
                px = int(np.clip(cx, tx, max_x))
                py = int(np.clip(cy, ty, max_y))
                slots.append((px, py))

        rng.shuffle(slots)
        return slots

    def pick_piece(self, px: int, py: int) -> Optional[PuzzlePiece]:
        """Pick the topmost unlocked piece under (px, py) and bring it to front."""
        if self.is_solved:
            return None

        for i in range(len(self.pieces) - 1, -1, -1):
            piece = self.pieces[i]
            if not piece.is_locked and piece.contains(px, py):
                # Bring picked piece to the end (topmost z-order)
                self.pieces.append(self.pieces.pop(i))
                self.grabbed_piece = piece
                self._grab_offset = (px - piece.x, py - piece.y)
                return piece
        return None

    def drag_to(self, px: int, py: int) -> bool:
        """Move the grabbed piece to follow (px, py) and auto-snap if aligned with target.

        Returns True if the piece snapped into its correct slot.
        """
        if self.grabbed_piece is None:
            return False

        ox, oy = self._grab_offset
        new_x = int(np.clip(px - ox, 0, self.window_w - self.grabbed_piece.width))
        new_y = int(np.clip(py - oy, 56, self.window_h - self.grabbed_piece.height))
        self.grabbed_piece.x = new_x
        self.grabbed_piece.y = new_y

        return self._try_snap_grabbed()

    def _try_snap_grabbed(self) -> bool:
        """Snap and lock grabbed_piece if within tolerance or its center is inside target slot."""
        piece = self.grabbed_piece
        if piece is None:
            return False

        tolerance = min(piece.width, piece.height) * SNAP_TOLERANCE_RATIO
        cx = piece.x + piece.width // 2
        cy = piece.y + piece.height // 2
        center_in_target = (
            piece.target_x <= cx < piece.target_x + piece.width
            and piece.target_y <= cy < piece.target_y + piece.height
        )
        if piece.distance_to_target() <= tolerance or center_in_target:
            piece.x = piece.target_x
            piece.y = piece.target_y
            piece.is_locked = True
            self.grabbed_piece = None
            self.moves += 1
            self.last_snap_time = time.time()
            self.last_feedback = "BENAR! Kepingan cocok"
            self.last_feedback_ok = True
            self.last_feedback_time = time.time()

            # Keep locked pieces at the bottom of z-order so unlocked ones stay on top
            self.pieces.remove(piece)
            self.pieces.insert(0, piece)

            if self.is_solved:
                if self.end_time is None:
                    self.end_time = time.time()
                self.verification = self.verify_solution()
            return True
        return False

    def release_piece(self) -> bool:
        """Release grabbed piece and snap if close enough to its target slot.

        Returns True if the piece snapped into its correct slot.
        """
        piece = self.grabbed_piece
        if piece is None:
            return False

        if self._try_snap_grabbed():
            return True

        # Check if user dropped the piece inside the board on a WRONG slot
        bx, by, bw, bh = self.board_rect
        cx = piece.x + piece.width // 2
        cy = piece.y + piece.height // 2
        if bx <= cx < bx + bw and by <= cy < by + bh:
            self.last_feedback = "SALAH! Posisi belum sesuai"
            self.last_feedback_ok = False
            self.last_feedback_time = time.time()

        self.grabbed_piece = None
        self.moves += 1
        return False

    def verify_solution(self) -> VerificationResult:
        """Reconstruct assembled board and verify pixel-by-pixel against reference_image."""
        if self.reference_image is None or not self.pieces:
            return VerificationResult(
                is_correct=False,
                similarity_percent=0.0,
                matched_pieces=0,
                total_pieces=len(self.pieces),
            )

        bx, by, _, _ = self.board_rect
        ref_h, ref_w = self.reference_image.shape[:2]
        assembled = np.zeros_like(self.reference_image)

        matched = 0
        for p in self.pieces:
            if p.is_locked and p.x == p.target_x and p.y == p.target_y:
                matched += 1
            rx = p.x - bx
            ry = p.y - by
            if 0 <= rx and rx + p.width <= ref_w and 0 <= ry and ry + p.height <= ref_h:
                ts = p.tab_size
                core_img = p.image[ts : ts + p.height, ts : ts + p.width]
                assembled[ry : ry + p.height, rx : rx + p.width] = core_img

        diff = np.abs(self.reference_image.astype(np.float32) - assembled.astype(np.float32))
        mae = float(np.mean(diff))
        board_similarity = max(0.0, 100.0 * (1.0 - mae / 255.0))
        board_correct = (matched == len(self.pieces)) and (board_similarity >= 99.5)

        # Also support users arranging the grid directly inside TRAY_RECT
        tray_matched = self.tray_matched_count
        if tray_matched > matched:
            tray_similarity = round((tray_matched / len(self.pieces)) * 100.0, 2)
            return VerificationResult(
                is_correct=(tray_matched == len(self.pieces)),
                similarity_percent=tray_similarity,
                matched_pieces=tray_matched,
                total_pieces=len(self.pieces),
            )

        return VerificationResult(
            is_correct=board_correct,
            similarity_percent=round(board_similarity, 2),
            matched_pieces=matched,
            total_pieces=len(self.pieces),
        )

    def finish_and_check(self) -> VerificationResult:
        """Evaluate current board state when user clicks 'SELESAI'."""
        self.verification = self.verify_solution()
        if self.verification.is_correct and self.end_time is None:
            self.end_time = time.time()
        return self.verification

    def restart_same_photo(self, seed: Optional[int] = None) -> None:
        """Restart the puzzle using the already-captured reference photo."""
        if self.reference_image is not None:
            self.create_from_image(self.reference_image.copy(), self.grid_size, seed=seed)

