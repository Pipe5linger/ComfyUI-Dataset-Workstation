"""Pure-PIL, zero-GPU image quality metrics for Curation Studio & ZIT Culling Gate.

Computes:
1. Bokeh-safe tiled 90th-percentile Laplacian sharpness (avoids penalizing shallow-DOF portraits).
2. Gaussian-residual noise RMS (flags excessive grain/noise).
3. Grayscale uniformity std (catches flat/blank/corrupt frames).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from PIL import Image, ImageChops, ImageFilter, ImageStat

ANALYSIS_MAX_SIDE = 1024
TILE_GRID = 8
TILE_MIN_SIDE = 32
TILE_PERCENTILE = 0.90
NOISE_SIGMA = 1.1

LAPLACIAN_KERNEL = (0, 1, 0, 1, -4, 1, 0, 1, 0)
_LAPLACIAN_NEG = tuple(-c for c in LAPLACIAN_KERNEL)
_LAP_SCALE = 4


def prepare_grayscale(img: Image.Image, max_side: int = ANALYSIS_MAX_SIDE) -> Image.Image:
    """Convert image to grayscale ('L') and LANCZOS-downscale long side to max_side."""
    gray = img.convert("L")
    w, h = gray.size
    long_side = max(w, h)
    if long_side > max_side and long_side > 0:
        ratio = max_side / float(long_side)
        gray = gray.resize(
            (max(1, round(w * ratio)), max(1, round(h * ratio))),
            Image.Resampling.LANCZOS,
        )
    return gray


def _hist_moments(hist: Sequence[int]) -> Tuple[float, float]:
    """Return (mean, mean_of_squares) from a 256-bin PIL histogram."""
    n = sum(hist)
    if not n:
        return 0.0, 0.0
    m1 = sum(val * count for val, count in enumerate(hist)) / float(n)
    m2 = sum(val * val * count for val, count in enumerate(hist)) / float(n)
    return m1, m2


def _tile_boxes(box: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
    """Split box into an adaptive grid up to TILE_GRID x TILE_GRID, respecting TILE_MIN_SIDE."""
    x0, y0, x1, y1 = box
    cols = max(1, min(TILE_GRID, (x1 - x0) // TILE_MIN_SIDE))
    rows = max(1, min(TILE_GRID, (y1 - y0) // TILE_MIN_SIDE))
    xs = [x0 + round(i * (x1 - x0) / cols) for i in range(cols + 1)]
    ys = [y0 + round(j * (y1 - y0) / rows) for j in range(rows + 1)]
    return [
        (xs[i], ys[j], xs[i + 1], ys[j + 1])
        for j in range(rows)
        for i in range(cols)
    ]


def _laplacian_var_from_halves(
    pos: Image.Image, neg: Image.Image, box: Tuple[int, int, int, int]
) -> float:
    """Recover exact signed Laplacian variance over box from clamped pos/neg half-convolutions."""
    p1, p2 = _hist_moments(pos.crop(box).histogram())
    n1, n2 = _hist_moments(neg.crop(box).histogram())
    mean = _LAP_SCALE * (p1 - n1)
    return max(0.0, (_LAP_SCALE * _LAP_SCALE) * (p2 + n2) - mean * mean)


def _percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile for q in (0, 1]."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return float(ordered[idx])


def compute_image_quality(img: Image.Image) -> Dict[str, object]:
    """Compute tiled sharpness p90, Gaussian-residual noise RMS, uniformity std, and flags."""
    gray = prepare_grayscale(img)
    w, h = gray.size
    if w < 3 or h < 3:
        uniformity = float(ImageStat.Stat(gray).stddev[0])
        flags = ["flat_frame"] if uniformity < 12.0 else []
        return {
            "tiled_sharpness_p90": 0.0,
            "noise_rms": 0.0,
            "uniformity_std": round(uniformity, 3),
            "flags": flags + ["soft_focus"],
        }

    interior = (1, 1, w - 1, h - 1)
    pos = gray.filter(ImageFilter.Kernel((3, 3), LAPLACIAN_KERNEL, scale=_LAP_SCALE))
    neg = gray.filter(ImageFilter.Kernel((3, 3), _LAPLACIAN_NEG, scale=_LAP_SCALE))
    tile_vars = [_laplacian_var_from_halves(pos, neg, box) for box in _tile_boxes(interior)]
    blur_score = _percentile(tile_vars, TILE_PERCENTILE)

    blurred = gray.filter(ImageFilter.GaussianBlur(radius=NOISE_SIGMA))
    _d1, d2 = _hist_moments(ImageChops.difference(gray, blurred).histogram())
    noise_rms = math.sqrt(max(0.0, d2))

    uniformity = float(ImageStat.Stat(gray).stddev[0])

    flags: List[str] = []
    if uniformity < 12.0:
        flags.append("flat_frame")
    if noise_rms > 14.0:
        flags.append("high_noise")
    if blur_score < 85.0:
        flags.append("soft_focus")

    return {
        "tiled_sharpness_p90": round(blur_score, 2),
        "noise_rms": round(noise_rms, 3),
        "uniformity_std": round(uniformity, 3),
        "flags": flags,
    }
