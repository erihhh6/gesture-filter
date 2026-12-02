"""Invisibility effects based on a "clean plate": a photo of the empty background.

Press `c`, step out of the shot, and after a countdown a few frames are averaged into the plate.
Inside the hand frame the live image is then replaced by the same patch of the plate, so
whatever is in the frame disappears. Works as long as the camera doesn't move.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

CAPTURE_DELAY = 4.0   # seconds to step out of the shot
CAPTURE_FRAMES = 15   # frames averaged into the plate (less sensor noise)


class BackgroundPlate:
    def __init__(self):
        self.image: np.ndarray | None = None
        self.capture_at: float | None = None
        self._acc: np.ndarray | None = None
        self._n = 0
        self._gain = np.ones(3, dtype=np.float32)

    @property
    def capturing(self) -> bool:
        return self.capture_at is not None

    def start_capture(self, now: float, delay: float = CAPTURE_DELAY) -> None:
        self.capture_at = now + delay
        self._acc, self._n = None, 0

    def feed(self, frame: np.ndarray, now: float) -> str | None:
        """Call with every clean camera frame. Returns a status text while capturing, "done" when finished."""
        if self.capture_at is None:
            return None
        if now < self.capture_at:
            return str(int(np.ceil(self.capture_at - now)))
        if self._acc is None or self._acc.shape != frame.shape:
            self._acc, self._n = np.zeros(frame.shape, np.float32), 0
        self._acc += frame
        self._n += 1
        if self._n < CAPTURE_FRAMES:
            return "capturing..."
        self.image = np.round(self._acc / self._n).astype(np.uint8)
        self._gain[:] = 1.0
        self.capture_at, self._acc = None, None
        return "done"

    def flip(self) -> None:
        if self.image is not None:
            self.image = cv2.flip(self.image, 1)

    def patch(self, roi: np.ndarray, rect: tuple[int, int, int, int], mask: np.ndarray,
              frame_shape: tuple[int, ...]) -> np.ndarray | None:
        """The plate cut to `rect`, colour-matched to the live image around the quad."""
        if self.image is None or self.image.shape != frame_shape:
            return None
        x0, y0, x1, y1 = rect
        plate = self.image[y0:y1, x0:x1]

        # Webcams keep re-adjusting exposure / white balance, so the plate drifts from the live
        # image. Compare the pixels just *outside* the quad and scale the plate to match.
        # The median of per-pixel ratios ignores the parts covered by you / your hands.
        step = 4
        outside = mask[::step, ::step] < 128
        if outside.sum() > 200:
            live = roi[::step, ::step][outside].astype(np.float32)
            bg = plate[::step, ::step][outside].astype(np.float32)
            g = np.clip(np.median((live + 8) / (bg + 8), axis=0), 0.6, 1.6)
            self._gain = 0.8 * self._gain + 0.2 * g  # smoothed so it doesn't flicker
        if np.allclose(self._gain, 1.0, atol=0.01):
            return plate
        return cv2.transform(plate, np.diag(self._gain).astype(np.float32))


PLATE = BackgroundPlate()


def invisible(roi, size, rect, mask, frame_shape):
    """Whatever is inside the frame is replaced by the empty background."""
    patch = PLATE.patch(roi, rect, mask, frame_shape)
    return roi if patch is None else patch


def cloak(roi, size, rect, mask, frame_shape):
    """Predator-style cloak: the background, bent by the edges of whatever is in front of it."""
    patch = PLATE.patch(roi, rect, mask, frame_shape)
    if patch is None:
        return roi
    h, w = roi.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # refraction: shift background pixels along the live image's edges, plus a slow ripple
    limit = size * 0.6
    k = size / 600.0
    t = time.monotonic()
    row = np.arange(h, dtype=np.float32)[:, None]
    col = np.arange(w, dtype=np.float32)[None, :]
    # ripple only depends on y (for dx) / x (for dy): compute 1-D, let numpy broadcast
    map_x = cv2.min(cv2.max(gx * k, -limit), limit) + (col + 1.5 * np.sin(row / 14.0 + t * 5.0))
    map_y = cv2.min(cv2.max(gy * k, -limit), limit) + (row + 1.5 * np.sin(col / 14.0 + t * 4.0))
    out = cv2.remap(patch, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # faint glint on the outline so you can just make out the silhouette
    glint = cv2.min(cv2.magnitude(gx, gy) * 0.15, 90.0)
    return cv2.add(out, cv2.merge([glint, glint, glint]), dtype=cv2.CV_8U)


# apply_in_quad passes rect / mask / frame_shape to effects with this flag
invisible.needs_context = True
cloak.needs_context = True
