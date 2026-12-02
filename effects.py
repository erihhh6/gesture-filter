"""Image effects applied inside the hand quad.

Every effect has the signature `fn(roi_bgr, size) -> image_same_shape`.
`size` is the cell / strength parameter controlled with [ and ].
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from invisibility import cloak, invisible

ASCII_CHARS = " .:-=+*#%@"


def _pad_to_multiple(img: np.ndarray, cell: int) -> np.ndarray:
    h, w = img.shape[:2]
    ph, pw = (-h) % cell, (-w) % cell
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    return img


def pixelate(roi: np.ndarray, size: int) -> np.ndarray:
    h, w = roi.shape[:2]
    padded = _pad_to_multiple(roi, size)
    ph, pw = padded.shape[:2]
    small = cv2.resize(padded, (pw // size, ph // size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (pw, ph), interpolation=cv2.INTER_NEAREST)[:h, :w]


def blur(roi: np.ndarray, size: int) -> np.ndarray:
    # Blur a downscaled copy and scale back up: looks the same as a huge kernel, ~10x cheaper.
    h, w = roi.shape[:2]
    factor = max(1, size // 4)
    small = cv2.resize(roi, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    k = (size * 4 // factor) | 1
    small = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=32)
def _glyph_atlas(cell: int) -> np.ndarray:
    """One cell x cell grayscale image per character, shape (n_chars, cell, cell)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (bw, bh), _ = cv2.getTextSize("@", font, 1.0, 1)
    scale = min(cell * 0.9 / bw, cell * 0.8 / bh)
    atlas = np.zeros((len(ASCII_CHARS), cell, cell), dtype=np.uint8)
    for i, ch in enumerate(ASCII_CHARS):
        (tw, th), _ = cv2.getTextSize(ch, font, scale, 1)
        org = ((cell - tw) // 2, (cell + th) // 2)
        cv2.putText(atlas[i], ch, org, font, scale, 255, 1, cv2.LINE_AA)
    return atlas


def ascii_art(roi: np.ndarray, size: int) -> np.ndarray:
    cell = max(size, 6)
    h, w = roi.shape[:2]
    padded = _pad_to_multiple(roi, cell)
    ph, pw = padded.shape[:2]
    rows, cols = ph // cell, pw // cell

    small = cv2.resize(padded, (cols, rows), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    idx = (gray.astype(np.uint16) * len(ASCII_CHARS)) >> 8

    glyphs = _glyph_atlas(cell)[idx]                       # (rows, cols, cell, cell)
    mask = glyphs.transpose(0, 2, 1, 3).reshape(ph, pw)    # tile glyphs into one image

    color = cv2.convertScaleAbs(small, alpha=1.5, beta=30)  # brighten so characters stay readable
    color = cv2.resize(color, (pw, ph), interpolation=cv2.INTER_NEAREST)
    out = (color.astype(np.uint16) * mask[..., None] // 255).astype(np.uint8)
    return out[:h, :w]


def grayscale(roi: np.ndarray, size: int) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def invert(roi: np.ndarray, size: int) -> np.ndarray:
    return cv2.bitwise_not(roi)


def thermal(roi: np.ndarray, size: int) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def _shift_channels(img: np.ndarray, shift: int) -> np.ndarray:
    """Red to the right, blue to the left (chromatic aberration)."""
    out = img.copy()
    out[..., 2] = np.roll(img[..., 2], shift, axis=1)
    out[..., 0] = np.roll(img[..., 0], -shift, axis=1)
    return out


_rng = np.random.default_rng()


def glitch(roi: np.ndarray, size: int) -> np.ndarray:
    h = roi.shape[0]
    shift = max(2, size // 2)
    out = _shift_channels(roi, shift)
    # a few random horizontal slices torn sideways - different every frame
    for _ in range(int(_rng.integers(2, 7))):
        y = int(_rng.integers(0, h))
        band = int(_rng.integers(2, max(3, h // 10)))
        dx = int(_rng.integers(-3 * shift, 3 * shift + 1))
        out[y:y + band] = np.roll(out[y:y + band], dx, axis=1)
    return out


def edges(roi: np.ndarray, size: int) -> np.ndarray:
    """Neon outlines on black, coloured with the original image."""
    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    median = float(np.median(gray))  # thresholds adapt to the scene brightness
    lines = cv2.Canny(gray, int(max(20, 0.66 * median)), int(min(255, max(60, 1.33 * median))))
    thickness = 1 + size // 12
    if thickness > 1:
        lines = cv2.dilate(lines, np.ones((thickness, thickness), np.uint8))
    color = cv2.convertScaleAbs(roi, alpha=1.5, beta=80)
    neon = cv2.bitwise_and(color, color, mask=lines)
    return cv2.add(neon, cv2.GaussianBlur(neon, (0, 0), 3))  # glow


# rows repeat every 4 pixels: 2 bright, 1 dimmer, 1 dark (apply_in_quad keeps ROIs aligned to 4)
_SCANLINE = np.array([256, 256, 190, 100], dtype=np.uint16)


def crt(roi: np.ndarray, size: int) -> np.ndarray:
    h = roi.shape[0]
    out = _shift_channels(roi, max(1, size // 6))
    out = cv2.convertScaleAbs(out, alpha=1.25, beta=12)
    scan = np.resize(_SCANLINE, h)[:, None, None]
    return ((out.astype(np.uint16) * scan) >> 8).astype(np.uint8)


def mirror(roi: np.ndarray, size: int) -> np.ndarray:
    """Left half reflected onto the right half."""
    w = roi.shape[1]
    half = w // 2
    out = roi.copy()
    out[:, w - half:] = roi[:, :half][:, ::-1]
    return out


EFFECTS = [
    ("pixelate", pixelate),
    ("blur", blur),
    ("ascii", ascii_art),
    ("b&w", grayscale),
    ("invert", invert),
    ("thermal", thermal),
    ("glitch", glitch),
    ("edges", edges),
    ("crt", crt),
    ("mirror", mirror),
    ("invisible", invisible),
    ("cloak", cloak),
]


def apply_in_quad(frame: np.ndarray, quad: np.ndarray, effect, size: int, feather: int = 0) -> None:
    """Apply `effect` to `frame` in place, only inside the polygon `quad`.

    `feather` > 0 fades the effect out over roughly that many pixels at the border.
    """
    h, w = frame.shape[:2]
    pad = max(size * 2, feather * 2)
    # Snap the working region to a global grid so pixel/ascii cells and CRT scanlines
    # don't "swim" as the quad moves.
    grid = math.lcm(size, 4)
    x0 = max(0, int(quad[:, 0].min() - pad) // grid * grid)
    y0 = max(0, int(quad[:, 1].min() - pad) // grid * grid)
    x1 = min(w, -(-int(quad[:, 0].max() + pad) // grid) * grid)
    y1 = min(h, -(-int(quad[:, 1].max() + pad) // grid) * grid)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return

    roi = frame[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad - (x0, y0)).astype(np.int32), 255, cv2.LINE_AA)

    if getattr(effect, "needs_context", False):
        filtered = effect(roi, size, (x0, y0, x1, y1), mask, frame.shape)
    else:
        filtered = effect(roi, size)

    if feather > 0:
        alpha = cv2.GaussianBlur(mask, (0, 0), feather / 2).astype(np.float32) * (1.0 / 255.0)
        roi[:] = cv2.blendLinear(filtered, roi, alpha, 1.0 - alpha)
    else:
        np.copyto(roi, filtered, where=mask[..., None] > 127)
