"""One-hand gestures read from MediaPipe landmarks.

- OK sign (thumb + index tips touching, middle finger straight) -> next effect
- fist held for FIST_HOLD seconds                               -> lock / unlock the frame
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST = 0
THUMB_TIP, INDEX_TIP = 4, 8
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17
MIDDLE_PIP, MIDDLE_TIP = 10, 12
# (tip, pip) for the four long fingers
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))

PINCH_ON = 0.30       # thumb-index distance / hand size below which it's a pinch
PINCH_OFF = 0.50      # ...and above which it's released (hysteresis, avoids double triggers)
PINCH_FRAMES = 3      # consecutive frames needed to count as a pinch
PINCH_COOLDOWN = 0.6  # seconds between two effect switches
FIST_HOLD = 0.5       # seconds a fist must be held to toggle the lock
FIST_REARM = 0.3      # seconds without a fist before another toggle is possible


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def hand_size(hand: np.ndarray) -> float:
    # max of palm length and knuckle width: stays stable when the hand turns
    return max(_dist(hand[WRIST], hand[MIDDLE_MCP]), _dist(hand[INDEX_MCP], hand[PINKY_MCP]), 1.0)


def _folded(hand: np.ndarray, tip: int, pip: int) -> bool:
    return _dist(hand[tip], hand[WRIST]) < _dist(hand[pip], hand[WRIST])


def is_fist(hand: np.ndarray) -> bool:
    return all(_folded(hand, tip, pip) for tip, pip in FINGERS)


def pinch_ratio(hand: np.ndarray) -> float:
    return _dist(hand[THUMB_TIP], hand[INDEX_TIP]) / hand_size(hand)


def is_ok_sign(hand: np.ndarray, threshold: float = PINCH_ON) -> bool:
    # middle finger must be straight, so curling into a fist doesn't count as a pinch
    return pinch_ratio(hand) < threshold and not _folded(hand, MIDDLE_TIP, MIDDLE_PIP)


@dataclass
class GestureEvents:
    next_effect: bool = False
    toggle_lock: bool = False
    busy: bool = False                     # a hand is mid-gesture -> don't move the frame
    fist_progress: float = 0.0             # 0..1 while a fist is being held
    fist_at: np.ndarray | None = None      # where to draw the progress ring


class GestureDetector:
    def __init__(self):
        self.enabled = True
        self._pinch_frames = 0
        self._pinch_armed = True
        self._last_pinch = -1e9
        self._fist_start: float | None = None
        self._fist_armed = True
        self._no_fist_since = 0.0

    def update(self, hands: list[np.ndarray], now: float) -> GestureEvents:
        ev = GestureEvents()
        if not self.enabled:
            return ev

        fists = [h for h in hands if is_fist(h)]
        others = [h for h in hands if not is_fist(h)]

        # --- fist: hold to toggle lock ---
        if fists:
            if self._fist_start is None:
                self._fist_start = now
            held = now - self._fist_start
            ev.fist_at = fists[0][MIDDLE_MCP]
            if self._fist_armed:
                ev.fist_progress = min(1.0, held / FIST_HOLD)
                if held >= FIST_HOLD:
                    ev.toggle_lock = True
                    self._fist_armed = False
        else:
            if self._fist_start is not None:
                self._no_fist_since = now
            self._fist_start = None
            if now - self._no_fist_since >= FIST_REARM:
                self._fist_armed = True

        # --- OK sign / pinch: next effect ---
        if any(is_ok_sign(h) for h in others):
            self._pinch_frames += 1
        else:
            self._pinch_frames = 0
        if all(pinch_ratio(h) > PINCH_OFF for h in others):
            self._pinch_armed = True
        if (
            self._pinch_armed
            and self._pinch_frames >= PINCH_FRAMES
            and now - self._last_pinch >= PINCH_COOLDOWN
        ):
            ev.next_effect = True
            self._pinch_armed = False
            self._last_pinch = now

        ev.busy = bool(fists) or any(is_ok_sign(h, PINCH_OFF) for h in others)
        return ev
