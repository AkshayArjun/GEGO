"""GEGO world model -- the robot's grounded belief about its surroundings.

The brain (Gemma) is bad at metric geometry, so we take geometry away from it:
this deterministic layer fuses the sensors by ROLE and hands Gemma a grounded,
structured scene instead of raw pixels/scans.

    odometry     -> where the robot is                 (pose)
    lidar        -> distance to obstacles / free space  (AUTHORITATIVE geometry)
    camera       -> what objects are (shape/label)      (semantics only)
    depth camera -> object positions / features         (Phase 2)

Gemma then only decides *what/where-ish* (a named direction or a target object);
`goal_from_direction` turns that + the lidar into an actual, reachable goal point.
So the LLM never emits coordinates -- which is exactly where it kept failing.

ROS-independent so it can be unit-tested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# bearing of each named direction in the robot frame (0 = front/+x, +left)
DIR_BEARING = {
    'front': 0.0, 'front-left': math.pi / 4, 'left': math.pi / 2,
    'back-left': 3 * math.pi / 4, 'back': math.pi, 'back-right': -3 * math.pi / 4,
    'right': -math.pi / 2, 'front-right': -math.pi / 4,
}


@dataclass
class TrackedObject:
    label: str
    x: float
    y: float
    last_seen: float
    in_view: bool = True


class WorldModel:
    def __init__(self, stop_margin: float = 0.35, default_reach: float = 2.0):
        self.stop_margin = stop_margin      # stop this far short of the thing in a direction
        self.default_reach = default_reach  # how far to go when a direction reads "clear"
        self.pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.free: Dict[str, object] = {}   # {direction: dist(m) or 'clear'}
        self.n_obstacles: int = 0
        self.objects: List[TrackedObject] = []

    # --------------------------------------------------------------- updates
    def set_pose(self, x, y, th):
        self.pose = (float(x), float(y), float(th))

    def set_free(self, sectors: Dict[str, object]):
        self.free = dict(sectors)

    def set_obstacle_count(self, n):
        self.n_obstacles = int(n)

    def note_object(self, label: str, x: float, y: float, t: float,
                    match_dist: float = 0.6):
        """Add/refresh a tracked object (Phase 2 fills positions from depth)."""
        for o in self.objects:
            if o.label == label and math.hypot(o.x - x, o.y - y) < match_dist:
                o.x, o.y, o.last_seen, o.in_view = x, y, t, True
                return
        self.objects.append(TrackedObject(label, x, y, t))

    # --------------------------------------------------------------- queries
    def _dist(self, direction: str) -> float:
        d = self.free.get(direction, 'clear')
        return math.inf if d == 'clear' else float(d)

    def blocked_dirs(self, thresh: float = 0.8) -> List[str]:
        return [k for k in DIR_BEARING if self._dist(k) < thresh]

    def open_dirs(self, thresh: float = 1.0) -> List[str]:
        return [k for k in DIR_BEARING if self._dist(k) >= thresh]

    def most_open_direction(self) -> Optional[str]:
        best, best_d = None, -1.0
        for k in DIR_BEARING:
            d = self._dist(k)
            if d > best_d:
                best_d, best = d, k
        return best

    def goal_from_direction(self, direction: str,
                            want_distance: Optional[float] = None) -> Optional[List[float]]:
        """Turn a named direction into an odom-frame goal point, grounded by lidar.

        Distance = how far is actually clear in that direction (minus a stop margin),
        capped by any requested distance. Returns None for an unknown direction.
        """
        direction = (direction or '').strip().lower()
        if direction not in DIR_BEARING:
            return None
        x, y, th = self.pose
        bearing = th + DIR_BEARING[direction]
        clear = self._dist(direction)
        if math.isinf(clear):
            reach = want_distance if want_distance else self.default_reach
        else:
            reach = max(0.3, clear - self.stop_margin)
            if want_distance:
                reach = min(reach, want_distance)
        return [x + reach * math.cos(bearing), y + reach * math.sin(bearing)]

    def object_position(self, label: str) -> Optional[List[float]]:
        label = (label or '').strip().lower()
        best = None
        for o in self.objects:
            if label and (label in o.label.lower() or o.label.lower() in label):
                best = o
        return [best.x, best.y] if best else None

    # --------------------------------------------------------------- render
    def describe(self) -> str:
        """Grounded scene facts for the brain (lidar authoritative for geometry)."""
        x, y, th = self.pose
        deg = int(round(math.degrees(th)) % 360)
        free_txt = ', '.join(f'{k} {("clear" if math.isinf(self._dist(k)) else round(self._dist(k),1))}'
                             for k in DIR_BEARING)
        blocked = self.blocked_dirs()
        lines = [
            f"Robot at ({x:.2f}, {y:.2f}), heading {deg} deg.",
            f"LIDAR distances by direction (metres, AUTHORITATIVE for geometry -- trust these "
            f"over the image for what is solid/open): {free_txt}.",
            f"Blocked (<0.8 m, do NOT route here): {blocked or 'none'}. "
            f"Obstacles nearby: {self.n_obstacles}.",
        ]
        if self.objects:
            objs = '; '.join(f'{o.label} at ({o.x:.1f},{o.y:.1f})'
                             f'{"" if o.in_view else " [not in view]"}' for o in self.objects)
            lines.append(f"Known objects: {objs}.")
        return '\n'.join(lines)
