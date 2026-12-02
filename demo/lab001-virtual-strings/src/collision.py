"""Segment geometry for LAB-001.

All points are 2-D ``numpy`` arrays in *world units* (screen pixels / screen
width, y pre-scaled by the aspect ratio), so plain Euclidean distance is the
physically consistent metric and no per-axis normalisation is ever needed.

The crossing test is the only thing that can raise a pluck, and it is
deliberately strict:

* the motion segment must genuinely cross the string segment (0 < t <= 1 along
  the motion, 0 <= u <= 1 along the string),
* a degenerate motion segment (no movement, or a zero-length frame) never hits,
* a motion that only touches a string's *extension line* never hits, because
  ``u`` must lie inside the segment.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def segment_intersection(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> tuple[float, float] | None:
    """Return ``(t, u)`` if motion ``a0->a1`` crosses string ``b0->b1``.

    ``t`` is the position along the motion (0..1], ``u`` the position along the
    string (0..1). Returns ``None`` for parallel, collinear-overlapping or
    non-overlapping segments.
    """
    a0 = np.asarray(a0, dtype=float)
    a1 = np.asarray(a1, dtype=float)
    b0 = np.asarray(b0, dtype=float)
    b1 = np.asarray(b1, dtype=float)

    r = a1 - a0
    s = b1 - b0
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < EPS:  # parallel (or degenerate) -> no crossing
        return None

    qp = b0 - a0
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom

    if not (0.0 < t <= 1.0 + 1e-9):
        return None
    if not (-1e-9 <= u <= 1.0 + 1e-9):
        return None
    return float(t), float(u)


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Distance from ``p`` to segment ``a-b`` plus the projection parameter."""
    p = np.asarray(p, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ab = b - a
    denom = float(ab @ ab)
    if denom < EPS:
        return distance(p, a), 0.0
    u = float((p - a) @ ab / denom)
    uc = min(1.0, max(0.0, u))
    closest = a + uc * ab
    return distance(p, closest), uc


def unit_normal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unit normal of segment ``a-b`` (perpendicular, rotated +90°)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    n = np.array([-d[1], d[0]], dtype=float)
    norm = float(np.linalg.norm(n))
    if norm < EPS:
        return np.zeros(2, dtype=float)
    return n / norm


def normal_speed(velocity: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Absolute velocity component perpendicular to string ``a-b``."""
    n = unit_normal(a, b)
    if not n.any():
        return 0.0
    return abs(float(np.asarray(velocity, dtype=float) @ n))


def map_range(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` into 0..1 across ``lo``..``hi`` (hi may equal lo)."""
    if hi <= lo:
        return 1.0 if value >= hi else 0.0
    return float(min(1.0, max(0.0, (value - lo) / (hi - lo))))
