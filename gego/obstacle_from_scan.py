"""Turn a 2D LaserScan into time-varying obstacle balls in the odom frame.

Egocentric sensing: the lidar returns are in the robot's base frame; we transform
each hit into the odom frame using the current odom pose, cluster nearby hits, and
wrap each cluster in a ball (centre + radius + safety margin).  Successive frames
are matched to estimate a coarse obstacle velocity (o_dot) for the STT.

Kept ROS-independent (numpy only) so it can be unit-tested; the ROS node feeds it
raw range arrays.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .core import ObstacleBall


def scan_to_points(ranges, angle_min: float, angle_increment: float,
                   range_min: float, range_max: float,
                   robot_x: float, robot_y: float, robot_theta: float) -> np.ndarray:
    """Return an (N, 2) array of valid lidar hits in the odom frame."""
    pts = []
    for i, r in enumerate(ranges):
        if r is None or math.isnan(r) or math.isinf(r):
            continue
        if r < range_min or r > range_max:
            continue
        a = angle_min + i * angle_increment
        # point in base frame
        bx = r * math.cos(a)
        by = r * math.sin(a)
        # rotate + translate into odom frame
        ox = robot_x + bx * math.cos(robot_theta) - by * math.sin(robot_theta)
        oy = robot_y + bx * math.sin(robot_theta) + by * math.cos(robot_theta)
        pts.append((ox, oy))
    return np.array(pts, dtype=float) if pts else np.empty((0, 2))


def cluster_points(points: np.ndarray, cluster_tol: float = 0.25,
                   min_pts: int = 2) -> List[np.ndarray]:
    """Greedy Euclidean clustering (sequential, adequate for a single scan ring).

    Points from a single-ring lidar arrive angle-ordered, so a sequential
    distance-gap split is both cheap and effective.
    """
    if len(points) == 0:
        return []
    clusters: List[List[np.ndarray]] = [[points[0]]]
    for p in points[1:]:
        if np.linalg.norm(p - clusters[-1][-1]) <= cluster_tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [np.array(c) for c in clusters if len(c) >= min_pts]


def clusters_to_balls(clusters: List[np.ndarray], margin: float = 0.05,
                      min_radius: float = 0.05) -> List[ObstacleBall]:
    balls = []
    for c in clusters:
        centre = c.mean(axis=0)
        # radius = furthest member from the centroid, plus a safety margin
        radius = float(np.max(np.linalg.norm(c - centre, axis=1))) if len(c) > 1 else 0.0
        radius = max(radius, min_radius) + margin
        balls.append(ObstacleBall(x=float(centre[0]), y=float(centre[1]), radius=radius))
    return balls


class ObstacleTracker:
    """Builds obstacle balls each frame and estimates their velocity via nearest-match.

    Obstacles are represented as SMALL fixed-radius balls placed at the actual lidar
    hit points (the obstacle *surface*), NOT one big centroid ball per cluster.  A big
    centroid ball would swallow the robot (robot inside its radius) and produce runaway
    repulsion from every direction -- which traps the robot in a walled world.  Small
    surface balls let far walls not engage at all and let the tube slide along near ones.

    The raw scan is grid-downsampled (one ball per `grid`-metre cell) and truncated to
    the `max_balls` nearest, to keep the STT avoidance sum cheap and well-conditioned.
    """

    def __init__(self, point_radius: float = 0.10, grid: float = 0.22,
                 max_balls: int = 24, max_range_of_interest: float = 2.0):
        self.point_radius = point_radius
        self.grid = grid
        self.max_balls = max_balls
        self.max_roi = max_range_of_interest

    def update(self, ranges, angle_min, angle_increment, range_min, range_max,
               robot_x, robot_y, robot_theta, stamp: float) -> List[ObstacleBall]:
        pts = scan_to_points(ranges, angle_min, angle_increment, range_min, range_max,
                             robot_x, robot_y, robot_theta)
        if not len(pts):
            return []
        rp = np.array([robot_x, robot_y])
        d = np.linalg.norm(pts - rp, axis=1)
        pts = pts[d <= self.max_roi]
        if not len(pts):
            return []
        # grid-downsample: keep one point per cell (dedupe dense wall returns)
        keys = np.floor(pts / self.grid).astype(int)
        seen = {}
        for p, k in zip(pts, map(tuple, keys)):
            if k not in seen:
                seen[k] = p
        cand = np.array(list(seen.values()))
        # keep the nearest max_balls
        dd = np.linalg.norm(cand - rp, axis=1)
        if len(cand) > self.max_balls:
            cand = cand[np.argsort(dd)[:self.max_balls]]
        return [ObstacleBall(x=float(p[0]), y=float(p[1]), radius=self.point_radius)
                for p in cand]
