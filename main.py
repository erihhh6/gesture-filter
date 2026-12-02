"""gesture-filter: frame a region with your fingers and apply a live effect inside it.

Hold up both hands; the thumb and index fingertips are the 4 corners of the frame.
Gestures: OK sign = next effect, hold a fist = lock / unlock the frame.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

from effects import EFFECTS, apply_in_quad
from gestures import GestureDetector
from invisibility import CAPTURE_DELAY, PLATE
from tracker import FINGER_TIPS, HandTracker, QuadTracker

WINDOW = "gesture fx"
HUD_COLOR = (0, 255, 0)
WHITE = (255, 255, 255)
LOCK_COLOR = (0, 200, 255)  # amber (BGR)
MIN_SIZE, MAX_SIZE, SIZE_STEP = 4, 48, 2
FEATHER_PX = 18
FLASH_TIME = 0.9
REWIND_ON_GESTURE = 0.25  # s - undo the frame distortion from fingers curling into a gesture
SCREENSHOT_DIR = Path(__file__).resolve().parent / "screenshots"
# keys 1..9 then 0 pick effects 1..10
EFFECT_KEYS = {ord(str((i + 1) % 10)): i for i in range(min(len(EFFECTS), 10))}
EFFECT_NAMES = [name for name, _ in EFFECTS]
INVISIBLE_IDX, CLOAK_IDX = EFFECT_NAMES.index("invisible"), EFFECT_NAMES.index("cloak")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-mirror", action="store_true", help="don't mirror the image")
    p.add_argument("--size", type=int, default=16, help="initial pixel / ascii cell size")
    p.add_argument("--confidence", type=float, default=0.4,
                   help="hand detection confidence 0-1 (lower = finds hands easier, more false positives)")
    return p.parse_args()


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # DirectShow opens much faster on Windows
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # needed for 720p @ 30fps on most webcams
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Try --camera 1")
    return cap


def draw_quad(frame: np.ndarray, quad: np.ndarray, locked: bool) -> None:
    color = LOCK_COLOR if locked else WHITE
    pts = np.round(quad).astype(np.int32)
    cv2.polylines(frame, [pts], True, color, 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)
    cx, cy = np.round(quad.mean(axis=0)).astype(int)
    if locked:
        draw_text(frame, "LOCKED", (int(cx) - 30, int(cy) + 5), LOCK_COLOR)
    else:
        arm = 12
        cv2.line(frame, (cx - arm, cy), (cx + arm, cy), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - arm), (cx, cy + arm), color, 1, cv2.LINE_AA)


def draw_fingertips(frame: np.ndarray, hands: list[np.ndarray]) -> None:
    for hand in hands:
        for i in FINGER_TIPS:
            x, y = np.round(hand[i]).astype(int)
            cv2.circle(frame, (int(x), int(y)), 4, HUD_COLOR, 1, cv2.LINE_AA)


def draw_progress_ring(frame: np.ndarray, at: np.ndarray, progress: float) -> None:
    c = tuple(int(v) for v in np.round(at))
    cv2.circle(frame, c, 34, (60, 60, 60), 3, cv2.LINE_AA)
    cv2.ellipse(frame, c, (34, 34), -90, 0, 360 * progress, LOCK_COLOR, 4, cv2.LINE_AA)


def draw_text(frame: np.ndarray, text: str, org: tuple[int, int], color=HUD_COLOR, scale: float = 0.55,
              thick: int = 1) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    # darkened backdrop so the text is readable on any background
    x0, y0 = max(0, x - 4), max(0, y - th - 6)
    x1, y1 = min(frame.shape[1], x + tw + 4), min(frame.shape[0], y + base + 2)
    region = frame[y0:y1, x0:x1]
    region[:] = (region * 0.35).astype(np.uint8)
    cv2.putText(frame, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def draw_centered(frame: np.ndarray, text: str, y: int, color=WHITE) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
    draw_text(frame, text, ((frame.shape[1] - tw) // 2, y), color, 1.1, 2)


def draw_detector_view(frame: np.ndarray, view: np.ndarray, boosted: bool) -> None:
    """Picture-in-picture of what MediaPipe sees (after the low-light boost)."""
    h, w = frame.shape[:2]
    pw = w // 4
    ph = round(view.shape[0] * pw / view.shape[1])
    pip = cv2.resize(view, (pw, ph), interpolation=cv2.INTER_AREA)
    x0, y0 = w - pw - 10, h - ph - 10
    frame[y0:y0 + ph, x0:x0 + pw] = pip
    cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), HUD_COLOR, 1)
    draw_text(frame, "detector view" + (" (boosted)" if boosted else ""), (x0 + 4, y0 + 18))


def main() -> None:
    args = parse_args()
    cap = open_camera(args.camera, args.width, args.height)
    mirror = not args.no_mirror
    effect_idx = 0
    size = int(np.clip(args.size, MIN_SIZE, MAX_SIZE))
    show_tips = True
    feather = True
    debug_view = False
    fps = 0.0
    prev_t = time.monotonic()
    flash_text, flash_until = "", 0.0
    was_busy = False

    def flash(text: str) -> None:
        nonlocal flash_text, flash_until
        flash_text, flash_until = text, time.monotonic() + FLASH_TIME

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    quad_tracker = QuadTracker()
    gestures = GestureDetector()

    with HandTracker(num_hands=2, min_confidence=args.confidence) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped returning frames.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else fps * 0.9 + (1.0 / dt) * 0.1

            hands = tracker.detect(frame)

            # --- background plate (fed the clean frame, before anything is drawn on it) ---
            plate_status = PLATE.feed(frame, now)
            if plate_status == "done":
                flash("background captured")

            # --- gestures ---
            ev = gestures.update(hands, now)
            if ev.busy and not was_busy:
                quad_tracker.rewind(now, REWIND_ON_GESTURE)
            was_busy = ev.busy
            if ev.next_effect:
                effect_idx = (effect_idx + 1) % len(EFFECTS)
                flash(EFFECTS[effect_idx][0])
            if ev.toggle_lock:
                flash("locked" if quad_tracker.toggle_lock() else "unlocked")

            quad = quad_tracker.update(hands, now, freeze=ev.busy)

            # --- draw ---
            name, effect = EFFECTS[effect_idx]
            if quad is not None:
                apply_in_quad(frame, quad, effect, size, FEATHER_PX if feather else 0)
                draw_quad(frame, quad, quad_tracker.locked)
            if show_tips:
                draw_fingertips(frame, hands)
            if ev.fist_at is not None and 0 < ev.fist_progress < 1:
                draw_progress_ring(frame, ev.fist_at, ev.fist_progress)
            if debug_view and tracker.last_input is not None:
                draw_detector_view(frame, tracker.last_input, tracker.boost.active)

            h, w = frame.shape[:2]
            boost = tracker.boost
            boost_state = "on" if boost.active else ("idle" if boost.enabled else "off")
            draw_text(
                frame,
                f"{name} | {fps:.0f} fps | {w}x{h} | size {size} | light {boost.brightness:.0f} "
                f"boost {boost_state} | gestures {'on' if gestures.enabled else 'off'}",
                (10, 22),
            )
            draw_text(
                frame,
                "1-9,0 / n,b effect | i invisible | c background | [ ] size | l lock | f soft edge | "
                "e boost | g gestures | d detector | s snap | q quit",
                (10, 46), scale=0.45,
            )
            if PLATE.capturing and plate_status:
                if plate_status.isdigit():
                    draw_centered(frame, "step out of the shot", h // 2 - 70)
                    draw_centered(frame, plate_status, h // 2, LOCK_COLOR)
                else:
                    draw_centered(frame, plate_status, h // 2, LOCK_COLOR)
            elif effect_idx in (INVISIBLE_IDX, CLOAK_IDX) and PLATE.image is None:
                draw_text(frame, f"no background yet: press c, step out of the shot ({CAPTURE_DELAY:.0f}s)",
                          (10, h - 40), LOCK_COLOR)
            if quad is None:
                draw_text(frame, "frame it: both hands, thumbs + index fingers = 4 corners", (10, h - 14), WHITE)
            if now < flash_until:
                draw_centered(frame, flash_text, 100)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key in EFFECT_KEYS:
                effect_idx = EFFECT_KEYS[key]
            elif key == ord("n"):
                effect_idx = (effect_idx + 1) % len(EFFECTS)
            elif key == ord("b"):
                effect_idx = (effect_idx - 1) % len(EFFECTS)
            elif key == ord("]"):
                size = min(MAX_SIZE, size + SIZE_STEP)
            elif key == ord("["):
                size = max(MIN_SIZE, size - SIZE_STEP)
            elif key == ord("l"):
                flash("locked" if quad_tracker.toggle_lock() else "unlocked")
            elif key == ord("f"):
                feather = not feather
                flash(f"soft edge {'on' if feather else 'off'}")
            elif key == ord("e"):
                boost.enabled = not boost.enabled
                flash(f"low-light boost {'on' if boost.enabled else 'off'}")
            elif key == ord("g"):
                gestures.enabled = not gestures.enabled
                flash(f"gestures {'on' if gestures.enabled else 'off'}")
            elif key == ord("d"):
                debug_view = not debug_view
            elif key == ord("i"):
                # jump to invisible; pressing again switches between invisible and cloak
                effect_idx = CLOAK_IDX if effect_idx == INVISIBLE_IDX else INVISIBLE_IDX
                flash(EFFECT_NAMES[effect_idx])
            elif key == ord("c"):
                PLATE.start_capture(now)
            elif key == ord("m"):
                mirror = not mirror
                PLATE.flip()  # keep the background plate lined up with the image
            elif key == ord("t"):
                show_tips = not show_tips
            elif key == ord("s"):
                SCREENSHOT_DIR.mkdir(exist_ok=True)
                path = SCREENSHOT_DIR / f"gesture-{time.strftime('%Y%m%d-%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
                flash("saved")

            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
