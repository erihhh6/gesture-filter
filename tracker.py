"""Hand tracking (MediaPipe HandLandmarker) and the 4-corner "frame" built from two hands."""
from __future__ import annotations

import itertools
import math
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

THUMB_TIP = 4
INDEX_TIP = 8
FINGER_TIPS = (THUMB_TIP, INDEX_TIP)

# MediaPipe only needs a small image; detecting on a downscaled copy is much faster.
DETECT_MAX_WIDTH = 640


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Download the hand landmark model on first run."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand model to {path} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


class LowLightBoost:
    """Brightens + adds local contrast to dark frames so the hand detector can see them.

    Only applied to the copy fed to MediaPipe; the displayed image is untouched.
    Does nothing when the scene is already bright enough.
    """

    def __init__(self, dark_threshold: float = 110.0, target: float = 0.45):
        self.dark_threshold = dark_threshold  # mean luma (0-255) below which we boost
        self.target = target                  # mean brightness (0-1) we aim for
        self.enabled = True
        self.brightness = 0.0                 # last measured mean luma, for the HUD
        self.active = False                   # whether the last frame was boosted
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._ramp = np.arange(256, dtype=np.float32) / 255.0

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        self.brightness = float(l.mean())
        self.active = self.enabled and self.brightness < self.dark_threshold
        if not self.active:
            return img_bgr

        # gamma that moves the current mean brightness to `target`
        mean = max(self.brightness, 1.0) / 255.0
        gamma = float(np.clip(math.log(self.target) / math.log(mean), 0.3, 1.0))
        lut = np.clip(self._ramp**gamma * 255.0, 0, 255).astype(np.uint8)
        l = self._clahe.apply(cv2.LUT(l, lut))
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


class HandTracker:
    """Returns, for each detected hand, its 21 landmarks in pixel coordinates (shape 21x2)."""

    def __init__(self, num_hands: int = 2, min_confidence: float = 0.4):
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1
        self.boost = LowLightBoost()
        self.last_input: np.ndarray | None = None  # what the detector actually saw (BGR), for debug view

    def detect(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        if w > DETECT_MAX_WIDTH:
            scale = DETECT_MAX_WIDTH / w
            small = cv2.resize(frame_bgr, (DETECT_MAX_WIDTH, round(h * scale)), interpolation=cv2.INTER_AREA)
        small = self.boost(small)
        self.last_input = small

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing timestamps (ms).
        ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)

        # Landmarks are normalized [0..1], so they map straight back to the full-size frame.
        return [
            np.array([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)
            for landmarks in result.hand_landmarks
        ]

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def order_by_angle(pts: np.ndarray) -> np.ndarray:
    """Sort points around their centroid so they always form a simple (non self-crossing) polygon."""
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return pts[np.argsort(angles)]


def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class QuadTracker:
    """Builds a quad from both hands' thumb + index tips, with jitter smoothing and a short hold.

    - smoothing adapts to speed: slow movement -> heavy smoothing (no jitter),
      fast movement -> follows almost instantly (no lag).
    - when a hand drops out for a moment, the last quad is kept for `hold_time` seconds.
    - `freeze=True` keeps the quad where it is (used while a gesture is being made).
    - when `locked`, the quad stays put forever, even with no hands in view.
    """

    def __init__(self, hold_time: float = 0.3, min_area: float = 1500.0):
        self.hold_time = hold_time
        self.min_area = min_area
        self.locked = False
        self._quad: np.ndarray | None = None
        self._last_seen = 0.0
        self._history: deque[tuple[float, np.ndarray]] = deque(maxlen=60)

    def update(self, hands: list[np.ndarray], now: float, freeze: bool = False) -> np.ndarray | None:
        if self.locked:
            pass
        elif freeze and self._quad is not None:
            self._last_seen = now
        elif len(hands) >= 2:
            pts = np.array([hand[i] for hand in hands[:2] for i in FINGER_TIPS], dtype=np.float32)
            if self._quad is None:
                self._quad = pts
            else:
                pts = self._match(self._quad, pts)
                dist = np.linalg.norm(pts - self._quad, axis=1, keepdims=True)
                alpha = np.clip(dist / 40.0, 0.2, 1.0)
                self._quad = self._quad + alpha * (pts - self._quad)
            self._last_seen = now
            self._history.append((now, self._quad.copy()))
        elif self._quad is not None and now - self._last_seen > self.hold_time:
            self._quad = None

        if self._quad is None:
            return None
        quad = order_by_angle(self._quad)
        return quad if polygon_area(quad) >= self.min_area else None

    def rewind(self, now: float, seconds: float) -> None:
        """Go back to the quad from `seconds` ago - undoes the distortion of fingers curling into a gesture."""
        if self.locked:
            return
        for t, quad in reversed(self._history):
            if now - t >= seconds:
                self._quad = quad.copy()
                return

    def toggle_lock(self) -> bool:
        """Lock / unlock. Returns the new state (can't lock when there is no quad)."""
        self.locked = not self.locked and self._quad is not None
        return self.locked

    @staticmethod
    def _match(prev: np.ndarray, new: np.ndarray) -> np.ndarray:
        """Reorder `new` so each point lines up with its nearest point in `prev` (hands can swap order)."""
        best = min(
            itertools.permutations(range(len(new))),
            key=lambda p: float(np.sum(np.linalg.norm(prev - new[list(p)], axis=1))),
        )
        return new[list(best)]
