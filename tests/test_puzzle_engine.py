"""Automated unit tests for PuzzleEngine, HandTracker fallback, and UIRenderer."""

from pathlib import Path
import numpy as np

from src.config import BOARD_RECT, TRAY_RECT, WINDOW_HEIGHT, WINDOW_WIDTH
from src.hand_tracker import HandState, HandTracker
from src.puzzle_engine import PuzzleEngine, center_crop_resize
from src.ui_renderer import UIRenderer


def _make_sample_image(width: int = 1280, height: int = 720) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = 90
    img[:, :, 1] = 160
    img[:, :, 2] = 210
    return img


def test_center_crop_resize_landscape_and_portrait() -> None:
    landscape = _make_sample_image(1280, 720)
    cropped_l = center_crop_resize(landscape, 600, 600)
    assert cropped_l.shape == (600, 600, 3)

    portrait = _make_sample_image(720, 1280)
    cropped_p = center_crop_resize(portrait, 600, 600)
    assert cropped_p.shape == (600, 600, 3)


def test_puzzle_creation_and_scatter_bounds() -> None:
    engine = PuzzleEngine(BOARD_RECT, TRAY_RECT, (WINDOW_WIDTH, WINDOW_HEIGHT))
    img = _make_sample_image()
    engine.create_from_image(img, grid_size=4, seed=42)

    assert engine.total_pieces == 16
    assert engine.locked_count == 0
    assert not engine.is_solved

    tx, ty, tw, th = TRAY_RECT
    for piece in engine.pieces:
        assert piece.width == BOARD_RECT[2] // 4
        assert piece.height == BOARD_RECT[3] // 4
        assert tx <= piece.x <= tx + tw - piece.width
        assert ty <= piece.y <= ty + th - piece.height


def test_pick_drag_and_snap_completion() -> None:
    engine = PuzzleEngine(BOARD_RECT, TRAY_RECT, (WINDOW_WIDTH, WINDOW_HEIGHT))
    img = _make_sample_image()
    engine.create_from_image(img, grid_size=3, seed=7)

    # Pick first piece at its center and move it slightly -> should not snap yet
    piece = engine.pieces[-1]
    cx, cy = piece.x + piece.width // 2, piece.y + piece.height // 2
    picked = engine.pick_piece(cx, cy)
    assert picked is piece
    assert engine.drag_to(cx + 25, cy + 25) is False
    snapped = engine.release_piece()
    assert snapped is False
    assert not piece.is_locked
    assert engine.moves == 1

    # Verify complementary jigsaw edges between adjacent pieces
    by_rc = {(p.row, p.col): p for p in engine.pieces}
    assert by_rc[(0, 0)].edges[1] == -by_rc[(0, 1)].edges[3]
    assert by_rc[(0, 0)].edges[2] == -by_rc[(1, 0)].edges[0]

    # Dragging each piece near its target slot should auto-snap immediately
    for _ in range(engine.total_pieces):
        unlocked = [p for p in engine.pieces if not p.is_locked]
        top_piece = unlocked[-1]
        px = top_piece.x + top_piece.width // 2
        py = top_piece.y + top_piece.height // 2
        picked = engine.pick_piece(px, py)
        assert picked is top_piece
        tx = picked.target_x + picked.width // 2 + 10
        ty = picked.target_y + picked.height // 2 + 10
        assert engine.drag_to(tx, ty) is True
        assert picked.is_locked

    assert engine.is_solved
    assert engine.locked_count == 9
    assert engine.end_time is not None
    assert engine.verification is not None
    assert engine.verification.is_correct is True
    assert engine.verification.similarity_percent == 100.0
    assert engine.verification.matched_pieces == 9


def test_verify_solution_when_incomplete_is_false() -> None:
    engine = PuzzleEngine(BOARD_RECT, TRAY_RECT, (WINDOW_WIDTH, WINDOW_HEIGHT))
    engine.create_from_image(_make_sample_image(), grid_size=3, seed=3)
    res = engine.finish_and_check()
    assert res.is_correct is False
    assert res.matched_pieces < 9
    assert engine.verification is res


def test_tray_arrangement_also_verifies_correct() -> None:
    engine = PuzzleEngine(BOARD_RECT, TRAY_RECT, (WINDOW_WIDTH, WINDOW_HEIGHT))
    engine.create_from_image(_make_sample_image(), grid_size=3, seed=3)
    tx, ty, tw, th = TRAY_RECT
    cell_w = tw // 3
    cell_h = th // 3
    for p in engine.pieces:
        p.x = tx + p.col * cell_w + (cell_w - p.width) // 2
        p.y = ty + p.row * cell_h + (cell_h - p.height) // 2

    assert engine.tray_matched_count == 9
    assert engine.active_matched_count == 9
    res = engine.finish_and_check()
    assert res.is_correct is True
    assert res.matched_pieces == 9
    assert res.similarity_percent == 100.0


def test_hand_tracker_disabled_and_missing_model() -> None:
    tracker_off = HandTracker(enabled=False)
    assert not tracker_off.available
    state = tracker_off.process(_make_sample_image(), WINDOW_WIDTH, WINDOW_HEIGHT)
    assert not state.detected

    tracker_missing = HandTracker(model_path=Path("/nonexistent/model.task"), enabled=True)
    assert not tracker_missing.available


def test_ui_renderer_outputs_valid_frames() -> None:
    renderer = UIRenderer()
    engine = PuzzleEngine(BOARD_RECT, TRAY_RECT, (WINDOW_WIDTH, WINDOW_HEIGHT))
    sample = _make_sample_image()
    engine.create_from_image(sample, grid_size=3, seed=1)

    cam_canvas = renderer.render_camera_mode(
        frame=sample,
        grid_size=3,
        hand_state=HandState(detected=True, cursor_x=400, cursor_y=300, is_pinching=True),
        hand_enabled=True,
        countdown_remaining=2.4,
    )
    assert cam_canvas.shape == (WINDOW_HEIGHT, WINDOW_WIDTH, 3)

    play_canvas = renderer.render_playing_mode(
        engine=engine,
        hand_state=HandState(detected=False),
        pip_frame=sample,
        show_ghost=True,
    )
    assert play_canvas.shape == (WINDOW_HEIGHT, WINDOW_WIDTH, 3)

    solved_canvas = renderer.render_solved_mode(engine)
    assert solved_canvas.shape == (WINDOW_HEIGHT, WINDOW_WIDTH, 3)
