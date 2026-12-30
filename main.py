"""Entry point for the Camera-Based Interactive Computer Vision Puzzle System."""

import argparse
from enum import Enum, auto
import time
from typing import Optional

import cv2
import numpy as np

from src.camera import CameraManager
from src.config import (
    BOARD_RECT,
    DEFAULT_GRID_SIZE,
    DIFFICULTIES,
    FINISH_BUTTON_RECT,
    TRAY_RECT,
    WINDOW_HEIGHT,
    WINDOW_NAME,
    WINDOW_WIDTH,
)
from src.hand_tracker import HandState, HandTracker
from src.puzzle_engine import PuzzleEngine
from src.ui_renderer import UIRenderer


class AppState(Enum):
    CAMERA_CAPTURE = auto()
    PLAYING = auto()
    SOLVED = auto()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sistem Puzzle Interaktif Berbasis Kamera & Computer Vision"
    )
    parser.add_argument("--camera", type=int, default=0, help="Indeks kamera/webcam (default: 0)")
    parser.add_argument(
        "--no-hand",
        action="store_true",
        help="Nonaktifkan kontrol hand gesture (hanya gunakan mouse)",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Opsional: path gambar lokal untuk langsung bermain tanpa kamera",
    )
    parser.add_argument(
        "--grid",
        type=int,
        choices=[3, 4, 5],
        default=DEFAULT_GRID_SIZE,
        help="Ukuran grid puzzle awal (3, 4, atau 5)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    camera = CameraManager(camera_index=args.camera)
    camera_ok = camera.start()

    hand_tracker = HandTracker(enabled=not args.no_hand)
    engine = PuzzleEngine(BOARD_RECT, TRAY_RECT, (WINDOW_WIDTH, WINDOW_HEIGHT))
    renderer = UIRenderer()

    grid_size: int = args.grid
    show_ghost: bool = True
    show_numbers: bool = True
    state = AppState.CAMERA_CAPTURE
    countdown_end: Optional[float] = None

    # Pointer tracking state (mouse + hand gesture)
    mouse_down = False
    mouse_pos = (0, 0)
    prev_hand_pinch = False

    # If user passed --image, load it directly into PLAYING mode
    if args.image:
        loaded = cv2.imread(args.image)
        if loaded is not None:
            engine.create_from_image(loaded, grid_size)
            state = AppState.PLAYING
        else:
            print(f"[PERINGATAN] Gagal membaca gambar: {args.image}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

    def _in_finish_button(x: int, y: int) -> bool:
        fx, fy, fw, fh = FINISH_BUTTON_RECT
        return fx <= x < fx + fw and fy <= y < fy + fh

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal mouse_down, mouse_pos, state
        mouse_pos = (x, y)
        if state != AppState.PLAYING:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if _in_finish_button(x, y):
                engine.finish_and_check()
                state = AppState.SOLVED
                return
            mouse_down = True
            engine.pick_piece(x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if mouse_down and engine.grabbed_piece is not None:
                engine.drag_to(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if mouse_down:
                mouse_down = False
                engine.release_piece()

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    def capture_and_start(frame_to_use: np.ndarray) -> None:
        nonlocal state, countdown_end, prev_hand_pinch, mouse_down
        saved_path = camera.save_photo(frame_to_use)
        print(f"[INFO] Foto disimpan ke: {saved_path}")
        engine.create_from_image(frame_to_use, grid_size)
        countdown_end = None
        prev_hand_pinch = False
        mouse_down = False
        state = AppState.PLAYING

    try:
        last_frame: Optional[np.ndarray] = None
        while True:
            raw_frame = camera.read_frame(mirror=True) if camera_ok else None
            if raw_frame is not None:
                last_frame = raw_frame
            frame = raw_frame if raw_frame is not None else last_frame

            hand_state = (
                hand_tracker.process(frame, WINDOW_WIDTH, WINDOW_HEIGHT)
                if frame is not None and hand_tracker.available
                else HandState(detected=False)
            )

            if state == AppState.CAMERA_CAPTURE:
                remaining = None
                if countdown_end is not None:
                    remaining = countdown_end - time.time()
                    if remaining <= 0 and frame is not None:
                        capture_and_start(frame)
                        continue

                canvas = renderer.render_camera_mode(
                    frame=frame,
                    grid_size=grid_size,
                    hand_state=hand_state,
                    hand_enabled=hand_tracker.available,
                    countdown_remaining=remaining,
                )

            elif state == AppState.PLAYING:
                # Hand gesture pinch drag-and-drop (active when mouse is not dragging)
                if not mouse_down and hand_state.detected:
                    if hand_state.is_pinching and not prev_hand_pinch:
                        if _in_finish_button(hand_state.cursor_x, hand_state.cursor_y):
                            engine.finish_and_check()
                            prev_hand_pinch = True
                            state = AppState.SOLVED
                            continue
                        engine.pick_piece(hand_state.cursor_x, hand_state.cursor_y)
                    elif hand_state.is_pinching and engine.grabbed_piece is not None:
                        engine.drag_to(hand_state.cursor_x, hand_state.cursor_y)
                    elif not hand_state.is_pinching and prev_hand_pinch:
                        engine.release_piece()
                    prev_hand_pinch = hand_state.is_pinching
                elif not hand_state.detected and prev_hand_pinch and not mouse_down:
                    engine.release_piece()
                    prev_hand_pinch = False

                if engine.is_solved:
                    state = AppState.SOLVED
                    continue

                # Highlight piece under active pointer
                px, py = (
                    (hand_state.cursor_x, hand_state.cursor_y)
                    if hand_state.detected
                    else mouse_pos
                )
                hover_id = None
                for p in reversed(engine.pieces):
                    if not p.is_locked and p.contains(px, py):
                        hover_id = p.id
                        break

                canvas = renderer.render_playing_mode(
                    engine=engine,
                    hand_state=hand_state,
                    pip_frame=frame,
                    show_ghost=show_ghost,
                    show_numbers=show_numbers,
                    hover_piece_id=hover_id,
                )

            else:  # AppState.SOLVED
                canvas = renderer.render_solved_mode(engine)

            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(16) & 0xFF

            if key in (ord("q"), 27):  # q or ESC
                break

            if state == AppState.CAMERA_CAPTURE:
                if chr(key) in DIFFICULTIES:
                    grid_size = DIFFICULTIES[chr(key)][0]
                elif key == ord("t") and not camera_ok:
                    camera_ok = camera.start()
                elif key == ord(" ") and frame is not None and countdown_end is None:
                    countdown_end = time.time() + 3.0
                elif key == ord("c") and frame is not None:
                    capture_and_start(frame)

            elif state == AppState.PLAYING:
                if key in (ord("s"), 13):  # 's' or Enter
                    engine.finish_and_check()
                    state = AppState.SOLVED
                elif key == ord("h"):
                    show_numbers = not show_numbers
                elif key == ord("g"):
                    show_ghost = not show_ghost
                elif key == ord("r"):
                    engine.restart_same_photo()
                elif key == ord("n"):
                    state = AppState.CAMERA_CAPTURE

            elif state == AppState.SOLVED:
                if key == ord("l") and not engine.is_solved:
                    state = AppState.PLAYING
                elif key == ord("r"):
                    engine.restart_same_photo()
                    state = AppState.PLAYING
                elif key == ord("n"):
                    state = AppState.CAMERA_CAPTURE

    finally:
        camera.release()
        hand_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

