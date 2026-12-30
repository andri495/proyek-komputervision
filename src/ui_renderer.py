"""OpenCV UI rendering for Camera Capture, Puzzle Gameplay, and Victory states."""

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import (
    BOARD_RECT,
    COLOR_ACCENT,
    COLOR_BG,
    COLOR_GRAB,
    COLOR_PANEL,
    COLOR_PANEL_BORDER,
    COLOR_SUCCESS,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COLOR_WARNING,
    DIFFICULTIES,
    FINISH_BUTTON_RECT,
    PIP_HEIGHT,
    PIP_POS,
    PIP_WIDTH,
    TOP_BAR_HEIGHT,
    TRAY_RECT,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from .hand_tracker import HandState, HandTracker
from .puzzle_engine import PuzzleEngine, center_crop_resize


class UIRenderer:
    """Renders the application canvas across all game states."""

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def _new_canvas(self) -> np.ndarray:
        canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
        canvas[:] = COLOR_BG
        return canvas

    def _draw_top_bar(self, canvas: np.ndarray, title: str, right_text: str = "") -> None:
        cv2.rectangle(canvas, (0, 0), (WINDOW_WIDTH, TOP_BAR_HEIGHT), COLOR_PANEL, -1)
        cv2.line(canvas, (0, TOP_BAR_HEIGHT), (WINDOW_WIDTH, TOP_BAR_HEIGHT), COLOR_PANEL_BORDER, 2)
        cv2.putText(canvas, title, (24, 41), self.font, 0.8, COLOR_TEXT, 2, cv2.LINE_AA)
        if right_text:
            size, _ = cv2.getTextSize(right_text, self.font, 0.6, 1)
            cv2.putText(
                canvas,
                right_text,
                (WINDOW_WIDTH - size[0] - 24, 40),
                self.font,
                0.6,
                COLOR_ACCENT,
                2,
                cv2.LINE_AA,
            )

    def render_camera_mode(
        self,
        frame: Optional[np.ndarray],
        grid_size: int,
        hand_state: HandState,
        hand_enabled: bool,
        countdown_remaining: Optional[float] = None,
    ) -> np.ndarray:
        """Render the live camera capture screen."""
        canvas = self._new_canvas()
        diff_label = next((lbl for g, lbl in DIFFICULTIES.values() if g == grid_size), f"{grid_size}x{grid_size}")
        mode_tag = "Hand Gesture: AKTIF" if hand_enabled else "Mode: Mouse"
        self._draw_top_bar(canvas, "CV PUZZLE INTERAKTIF - AMBIL FOTO", f"{diff_label}  |  {mode_tag}")

        # Camera preview area (centered-left)
        cam_x, cam_y, cam_w, cam_h = 28, 82, 720, 520
        cv2.rectangle(canvas, (cam_x - 2, cam_y - 2), (cam_x + cam_w + 2, cam_y + cam_h + 2), COLOR_PANEL_BORDER, 2)

        if frame is not None:
            resized = center_crop_resize(frame, cam_w, cam_h)
            canvas[cam_y : cam_y + cam_h, cam_x : cam_x + cam_w] = resized
        else:
            cv2.rectangle(canvas, (cam_x, cam_y), (cam_x + cam_w, cam_y + cam_h), (35, 30, 28), -1)
            cv2.putText(
                canvas,
                "Kamera tidak tersedia. Tekan [T] coba lagi atau pakai --image.",
                (cam_x + 40, cam_y + cam_h // 2),
                self.font,
                0.6,
                COLOR_WARNING,
                2,
                cv2.LINE_AA,
            )

        # Square crop guide overlay inside camera preview
        sq_size = min(cam_w, cam_h) - 40
        sq_x = cam_x + (cam_w - sq_size) // 2
        sq_y = cam_y + (cam_h - sq_size) // 2
        cv2.rectangle(canvas, (sq_x, sq_y), (sq_x + sq_size, sq_y + sq_size), COLOR_ACCENT, 2)

        # Countdown overlay if active
        if countdown_remaining is not None and countdown_remaining > 0:
            num_text = str(int(np.ceil(countdown_remaining)))
            cv2.circle(canvas, (cam_x + cam_w // 2, cam_y + cam_h // 2), 68, (20, 20, 20), -1)
            cv2.circle(canvas, (cam_x + cam_w // 2, cam_y + cam_h // 2), 68, COLOR_ACCENT, 3)
            cv2.putText(
                canvas,
                num_text,
                (cam_x + cam_w // 2 - 22, cam_y + cam_h // 2 + 24),
                self.font,
                2.2,
                COLOR_TEXT,
                4,
                cv2.LINE_AA,
            )

        # Right control panel
        panel_x, panel_y, panel_w, panel_h = 772, 82, 360, 520
        cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), COLOR_PANEL, -1)
        cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), COLOR_PANEL_BORDER, 2)

        lines = [
            ("KONTROL KAMERA", COLOR_ACCENT, 0.72, 2),
            ("", COLOR_TEXT, 0.5, 1),
            ("[SPACE]  Foto Timer 3 Detik", COLOR_TEXT, 0.58, 1),
            ("[C]      Ambil Foto Langsung", COLOR_TEXT, 0.58, 1),
            ("", COLOR_TEXT, 0.5, 1),
            ("TINGKAT KESULITAN", COLOR_ACCENT, 0.7, 2),
            ("[1]  Mudah  (3 x 3)", COLOR_SUCCESS if grid_size == 3 else COLOR_TEXT_MUTED, 0.58, 2 if grid_size == 3 else 1),
            ("[2]  Sedang (4 x 4)", COLOR_SUCCESS if grid_size == 4 else COLOR_TEXT_MUTED, 0.58, 2 if grid_size == 4 else 1),
            ("[3]  Sulit  (5 x 5)", COLOR_SUCCESS if grid_size == 5 else COLOR_TEXT_MUTED, 0.58, 2 if grid_size == 5 else 1),
            ("", COLOR_TEXT, 0.5, 1),
            ("KONTROL PUZZLE", COLOR_ACCENT, 0.7, 2),
            ("- Mouse: Klik & Seret kepingan", COLOR_TEXT_MUTED, 0.52, 1),
            ("- Hand Gesture: Cubit (Pinch)", COLOR_TEXT_MUTED, 0.52, 1),
            ("  ibu jari + telunjuk", COLOR_TEXT_MUTED, 0.52, 1),
            ("", COLOR_TEXT, 0.5, 1),
            ("[Q / ESC] Keluar", COLOR_WARNING, 0.56, 1),
        ]

        y_cursor = panel_y + 42
        for text, color, scale, thickness in lines:
            if text:
                cv2.putText(canvas, text, (panel_x + 22, y_cursor), self.font, scale, color, thickness, cv2.LINE_AA)
            y_cursor += 31

        # Draw hand cursor preview if detected
        if hand_state.detected:
            self._draw_hand_cursor(canvas, hand_state)

        return canvas

    def render_playing_mode(
        self,
        engine: PuzzleEngine,
        hand_state: HandState,
        pip_frame: Optional[np.ndarray],
        show_ghost: bool,
        show_numbers: bool = True,
        hover_piece_id: Optional[int] = None,
    ) -> np.ndarray:
        """Render the interactive puzzle board, piece tray, HUD, and PiP webcam."""
        canvas = self._new_canvas()
        elapsed = int(engine.elapsed_seconds)
        mins, secs = divmod(elapsed, 60)
        stats = (
            f"Cocok: {engine.active_matched_count}/{engine.total_pieces}  |  "
            f"Gerakan: {engine.moves}  |  Waktu: {mins:02d}:{secs:02d}"
        )
        self._draw_top_bar(canvas, "CV PUZZLE INTERAKTIF - SUSUN PUZZLE", stats)

        bx, by, bw, bh = BOARD_RECT
        tx, ty, tw, th = TRAY_RECT

        # Section headers above Board and Tray
        cv2.putText(
            canvas,
            "PAPAN PUZZLE (ARAHKAN KEPINGAN KE SINI)",
            (bx, by - 10),
            self.font,
            0.55,
            COLOR_ACCENT,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "AREA KEPINGAN (AMBIL DARI SINI)",
            (tx, ty - 10),
            self.font,
            0.55,
            COLOR_TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        # Draw Board background
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), COLOR_PANEL, -1)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), COLOR_ACCENT, 2)

        # Optional semi-transparent ghost reference image on the board
        if show_ghost and engine.reference_image is not None:
            ref = engine.reference_image
            rh, rw = ref.shape[:2]
            roi = canvas[by : by + rh, bx : bx + rw]
            blended = cv2.addWeighted(roi, 0.68, ref, 0.32, 0)
            canvas[by : by + rh, bx : bx + rw] = blended

        # Draw crisp grid box lines (garis kotak-kotak) on the Board
        grid = engine.grid_size
        pw = bw // grid
        ph = bh // grid
        for r in range(grid + 1):
            y_line = by + r * ph
            cv2.line(canvas, (bx, y_line), (bx + grid * pw, y_line), (130, 125, 115), 1)
        for c in range(grid + 1):
            x_line = bx + c * pw
            cv2.line(canvas, (x_line, by), (x_line, by + grid * ph), (130, 125, 115), 1)

        if show_numbers:
            for r in range(grid):
                for c in range(grid):
                    num = r * grid + c + 1
                    cv2.putText(
                        canvas,
                        str(num),
                        (bx + c * pw + 8, by + r * ph + 24),
                        self.font,
                        0.55,
                        (180, 175, 165),
                        1,
                        cv2.LINE_AA,
                    )

        # Draw jigsaw slot outlines on the board so interlocking shapes are visible
        for piece in engine.pieces:
            if piece.contour.size > 0:
                slot_pts = piece.contour + np.array([piece.target_x - piece.tab_size, piece.target_y - piece.tab_size])
                cv2.polylines(canvas, [slot_pts], True, (75, 70, 65), 1, cv2.LINE_AA)

        # Highlight target jigsaw slot when a piece is grabbed so user sees exact destination
        if engine.grabbed_piece is not None:
            gp = engine.grabbed_piece
            if gp.contour.size > 0:
                target_pts = gp.contour + np.array([gp.target_x - gp.tab_size, gp.target_y - gp.tab_size])
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [target_pts], COLOR_SUCCESS)
                cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
                cv2.polylines(canvas, [target_pts], True, COLOR_SUCCESS, 3, cv2.LINE_AA)

        # Draw Piece Tray with grid box lines (garis kotak-kotak)
        cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (36, 32, 29), -1)
        cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), COLOR_PANEL_BORDER, 2)
        t_cw = tw // grid
        t_ch = th // grid
        for r in range(1, grid):
            y_line = ty + r * t_ch
            cv2.line(canvas, (tx, y_line), (tx + tw, y_line), (70, 65, 60), 1)
        for c in range(1, grid):
            x_line = tx + c * t_cw
            cv2.line(canvas, (x_line, ty), (x_line, ty + th), (70, 65, 60), 1)

        # Draw jigsaw puzzle pieces in z-order using alpha mask
        snap_flash = (time.time() - engine.last_snap_time) < 0.35
        for piece in engine.pieces:
            px = piece.x - piece.tab_size
            py = piece.y - piece.tab_size
            mh, mw = piece.mask.shape[:2]

            # Clip to canvas bounds safely
            x0, y0 = max(0, px), max(0, py)
            x1, y1 = min(WINDOW_WIDTH, px + mw), min(WINDOW_HEIGHT, py + mh)
            if x1 <= x0 or y1 <= y0:
                continue

            sx0, sy0 = x0 - px, y0 - py
            sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)

            roi = canvas[y0:y1, x0:x1]
            src = piece.image[sy0:sy1, sx0:sx1]
            m = piece.mask[sy0:sy1, sx0:sx1] > 127
            roi[m] = src[m]

            if piece.contour.size > 0:
                pts = piece.contour + np.array([px, py])
                if piece is engine.grabbed_piece:
                    cv2.polylines(canvas, [pts], True, COLOR_GRAB, 3, cv2.LINE_AA)
                elif piece.is_locked:
                    border_col = COLOR_SUCCESS if snap_flash else (65, 130, 75)
                    cv2.polylines(canvas, [pts], True, border_col, 2, cv2.LINE_AA)
                elif piece.id == hover_piece_id:
                    cv2.polylines(canvas, [pts], True, COLOR_ACCENT, 2, cv2.LINE_AA)
                else:
                    cv2.polylines(canvas, [pts], True, (130, 125, 120), 1, cv2.LINE_AA)

            if show_numbers and not piece.is_locked:
                nx = piece.x + 8
                ny = piece.y + 22
                if 0 <= nx < WINDOW_WIDTH - 24 and 0 <= ny < WINDOW_HEIGHT - 10:
                    cv2.rectangle(canvas, (nx - 4, ny - 16), (nx + 22, ny + 5), (25, 22, 20), -1)
                    cv2.putText(
                        canvas,
                        str(piece.id + 1),
                        (nx, ny),
                        self.font,
                        0.5,
                        COLOR_ACCENT,
                        2,
                        cv2.LINE_AA,
                    )

        # "SELESAI" (Finish & Check) button below TRAY_RECT
        fx, fy, fw, fh = FINISH_BUTTON_RECT
        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (50, 140, 70), -1)
        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), COLOR_SUCCESS, 2)
        cv2.putText(canvas, "SELESAI [S]", (fx + 22, fy + 31), self.font, 0.62, COLOR_TEXT, 2, cv2.LINE_AA)

        # Live Benar/Salah feedback banner beside SELESAI button (left of PiP)
        if engine.last_feedback and (time.time() - engine.last_feedback_time) < 1.6:
            fb_color = COLOR_SUCCESS if engine.last_feedback_ok else (80, 80, 245)
            bx_fb = fx + fw + 12
            cv2.rectangle(canvas, (bx_fb, fy), (932, fy + fh), COLOR_PANEL, -1)
            cv2.rectangle(canvas, (bx_fb, fy), (932, fy + fh), fb_color, 2)
            cv2.putText(canvas, engine.last_feedback, (bx_fb + 10, fy + 30), self.font, 0.48, fb_color, 2, cv2.LINE_AA)

        # Footer hints
        footer_text = "[S] Selesai & Cek   [H] Nomor   [G] Bayangan   [R] Acak Ulang   [N] Foto Baru   [Q] Keluar"
        cv2.putText(canvas, footer_text, (28, WINDOW_HEIGHT - 16), self.font, 0.5, COLOR_TEXT_MUTED, 1, cv2.LINE_AA)

        # Picture-in-Picture webcam feed placed below TRAY_RECT so it never overlaps pieces
        if pip_frame is not None:
            pip = cv2.resize(pip_frame, (PIP_WIDTH, PIP_HEIGHT), interpolation=cv2.INTER_AREA)
            if hand_state.detected and hand_state.landmarks_norm:
                HandTracker.draw_landmarks_on_pip(pip, hand_state.landmarks_norm)

            px0, py0 = PIP_POS
            canvas[py0 : py0 + PIP_HEIGHT, px0 : px0 + PIP_WIDTH] = pip
            cv2.rectangle(canvas, (px0, py0), (px0 + PIP_WIDTH, py0 + PIP_HEIGHT), COLOR_ACCENT, 2)
            cv2.putText(canvas, "Kamera", (px0 + 6, py0 + 18), self.font, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)

        # Draw virtual hand cursor on top of everything
        if hand_state.detected:
            self._draw_hand_cursor(canvas, hand_state)

        return canvas

    def render_solved_mode(self, engine: PuzzleEngine) -> np.ndarray:
        """Render the puzzle completion / victory screen."""
        canvas = self._new_canvas()
        elapsed = int(engine.elapsed_seconds)
        mins, secs = divmod(elapsed, 60)
        self._draw_top_bar(canvas, "PUZZLE SELESAI!", f"Waktu: {mins:02d}:{secs:02d}  |  Gerakan: {engine.moves}")

        bx, by, bw, bh = BOARD_RECT
        if engine.reference_image is not None:
            rh, rw = engine.reference_image.shape[:2]
            canvas[by : by + rh, bx : bx + rw] = engine.reference_image
            cv2.rectangle(canvas, (bx, by), (bx + rw, by + rh), COLOR_SUCCESS, 4)

        # Victory / Verification card on the right
        tx, ty, tw, th = TRAY_RECT
        ver = engine.verification or engine.verify_solution()
        status_color = COLOR_SUCCESS if ver.is_correct else (80, 80, 245)
        status_text = (
            f"SUDAH COCOK ({ver.similarity_percent:.1f}%)"
            if ver.is_correct
            else f"BELUM COCOK ({ver.similarity_percent:.1f}%)"
        )

        cv2.rectangle(canvas, (tx, ty + 30), (tx + tw, ty + 465), COLOR_PANEL, -1)
        cv2.rectangle(canvas, (tx, ty + 30), (tx + tw, ty + 465), status_color, 2)

        headline = "HASIL: SUDAH COCOK!" if ver.is_correct else "HASIL: BELUM COCOK"
        cv2.putText(canvas, headline, (tx + 36, ty + 92), self.font, 1.0, status_color, 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Status Sistem     : {status_text}",
            (tx + 36, ty + 142),
            self.font,
            0.6,
            status_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Kepingan Cocok    : {ver.matched_pieces} / {ver.total_pieces}",
            (tx + 36, ty + 182),
            self.font,
            0.6,
            COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(canvas, f"Total Waktu       : {mins:02d}:{secs:02d}", (tx + 36, ty + 222), self.font, 0.6, COLOR_ACCENT, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Total Gerakan     : {engine.moves}", (tx + 36, ty + 260), self.font, 0.6, COLOR_ACCENT, 2, cv2.LINE_AA)

        next_y = ty + 315
        if not ver.is_correct:
            cv2.putText(canvas, "[L] Lanjut Susun Puzzle Ini", (tx + 36, next_y), self.font, 0.58, COLOR_SUCCESS, 2, cv2.LINE_AA)
            next_y += 35
        cv2.putText(canvas, "[R] Main Lagi (Foto Sama)", (tx + 36, next_y), self.font, 0.58, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, "[N] Ambil Foto Baru", (tx + 36, next_y + 35), self.font, 0.58, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(canvas, "[Q / ESC] Keluar", (tx + 36, next_y + 70), self.font, 0.56, COLOR_WARNING, 1, cv2.LINE_AA)

        return canvas

    @staticmethod
    def _draw_hand_cursor(canvas: np.ndarray, hand_state: HandState) -> None:
        cx, cy = hand_state.cursor_x, hand_state.cursor_y
        if hand_state.is_pinching:
            cv2.circle(canvas, (cx, cy), 14, COLOR_SUCCESS, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 18, COLOR_TEXT, 2, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (cx, cy), 14, COLOR_GRAB, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 4, COLOR_GRAB, -1, cv2.LINE_AA)

