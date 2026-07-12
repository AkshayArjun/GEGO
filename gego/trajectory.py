"""Deterministic trajectory generator: sparse waypoints -> smooth dense path.

Gemma emits a few strategic control points; this module fits a centripetal
Catmull-Rom spline through them and arc-length-resamples it into the evenly-spaced
waypoint chain the STT controller consumes.  Keeping this in code (not the LLM)
means the geometry is always correct -- the model only has to pick *where*, not do
the arithmetic.

Centripetal Catmull-Rom (alpha=0.5) is used because it interpolates every control
point, derives its own tangents, and -- unlike uniform Catmull-Rom -- does not
produce cusps or self-intersections when the control points are unevenly spaced.

ROS-independent (pure Python) so it can be unit-tested offline.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

Point = Sequence[float]


def _dedup(points: List[List[float]], eps: float = 1e-3) -> List[List[float]]:
    out: List[List[float]] = []
    for p in points:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
            out.append([float(p[0]), float(p[1])])
    return out


def _catmull_rom_segment(p0, p1, p2, p3, n: int, alpha: float = 0.5):
    """Sample the centripetal Catmull-Rom segment between p1 and p2 (n samples)."""
    def tj(ti, a, b):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        return ti + max(d, 1e-6) ** alpha

    t0 = 0.0
    t1 = tj(t0, p0, p1)
    t2 = tj(t1, p1, p2)
    t3 = tj(t2, p2, p3)
    pts = []
    for i in range(n):
        t = t1 + (t2 - t1) * (i / n)
        # nested linear interpolations (Barry-Goldman form)
        a1 = _lerp(p0, p1, (t - t0) / (t1 - t0))
        a2 = _lerp(p1, p2, (t - t1) / (t2 - t1))
        a3 = _lerp(p2, p3, (t - t2) / (t3 - t2))
        b1 = _lerp(a1, a2, (t - t0) / (t2 - t0))
        b2 = _lerp(a2, a3, (t - t1) / (t3 - t1))
        pts.append(_lerp(b1, b2, (t - t1) / (t2 - t1)))
    return pts


def _lerp(a, b, s):
    return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s]


def _resample(dense: List[List[float]], spacing: float) -> List[List[float]]:
    """Arc-length resample a dense polyline to (approximately) even `spacing`."""
    if len(dense) < 2:
        return dense
    out = [dense[0]]
    acc = 0.0
    for a, b in zip(dense[:-1], dense[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        acc += seg
        if acc >= spacing:
            out.append([b[0], b[1]])
            acc = 0.0
    if out[-1] != dense[-1]:
        out.append(dense[-1])
    return out


def generate(control_points: List[List[float]], spacing: float = 0.4,
             start_heading: Optional[float] = None,
             samples_per_seg: int = 20) -> List[List[float]]:
    """Sparse control points -> smooth, arc-length-even trajectory.

    control_points: ordered [x, y] list; the FIRST point should be the robot's
        current position (the path starts there).
    start_heading: if given, the path leaves the first point along this heading
        (radians) instead of aiming straight at the second point -- avoids an
        initial sideways jerk on a diff-drive base.
    """
    pts = _dedup([[float(p[0]), float(p[1])] for p in control_points
                  if isinstance(p, (list, tuple)) and len(p) >= 2])
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        return _resample(_line(pts[0], pts[1], samples_per_seg), spacing)

    # phantom endpoints so the first/last real segments are defined
    if start_heading is not None:
        d0 = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        p_start = [pts[0][0] - math.cos(start_heading) * d0,
                   pts[0][1] - math.sin(start_heading) * d0]
    else:
        p_start = [2 * pts[0][0] - pts[1][0], 2 * pts[0][1] - pts[1][1]]
    p_end = [2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1]]
    padded = [p_start] + pts + [p_end]

    dense: List[List[float]] = []
    for i in range(1, len(padded) - 2):
        dense.extend(_catmull_rom_segment(padded[i - 1], padded[i],
                                          padded[i + 1], padded[i + 2], samples_per_seg))
    dense.append(pts[-1])
    return _resample(dense, spacing)


def _line(a, b, n):
    return [_lerp(a, b, i / n) for i in range(n + 1)]
