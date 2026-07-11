"""Heuristic fallback planner -- lets GEGO run with NO LLM at all.

Turns simple natural-language commands into odom-frame waypoints geometrically, so
the full pipeline (GUI -> orchestrator -> STT -> sim) works without any model.  Used
directly (planner='mock') or as the automatic fallback when the VLM is unavailable
or crashes (planner='auto').  ROS-independent so it can be unit-tested.

The STT layer still does all the fine obstacle avoidance, so this planner only needs
to produce a sensible *strategic* goal -- it does not need to be smart about geometry.
"""
from __future__ import annotations

import math
import re
from typing import List, Tuple


def _forward_point(pose, dist) -> List[float]:
    x, y, th = pose
    return [x + dist * math.cos(th), y + dist * math.sin(th)]


def _turned_point(pose, dist, rel_angle) -> List[float]:
    x, y, th = pose
    a = th + rel_angle
    return [x + dist * math.cos(a), y + dist * math.sin(a)]


def plan(command: str, pose: Tuple[float, float, float],
         replan: bool = False) -> Tuple[List[List[float]], str, bool]:
    """Return (waypoints, operator_feedback, is_halt).

    pose = (x, y, theta) in the odom frame.  Recognises a few command patterns and
    otherwise defaults to a modest move forward.  On `replan` (STT reported STUCK)
    it inserts a lateral side-step so the tube can route around the blockage.
    """
    cmd = command.lower()

    # explicit halt
    if re.search(r'\b(stop|halt|freeze|stay)\b', cmd):
        return [], 'Halting.', True

    # "go to X Y" / "target X Y" -> absolute coordinate
    m = re.search(r'(?:go to|target|goto)\s*\(?\s*(-?[0-9.]+)[ ,]+(-?[0-9.]+)', cmd)
    if m:
        tx, ty = float(m.group(1)), float(m.group(2))
        return [[tx, ty]], f'Routing to ({tx:.1f}, {ty:.1f}).', False

    # distance, if any (default 1.5 m)
    dm = re.search(r'(-?[0-9.]+)\s*(?:m|meter|metre|metres|meters)?', cmd)
    dist = float(dm.group(1)) if dm else 1.5
    dist = max(0.3, min(dist, 10.0))

    if re.search(r'\b(back|behind|reverse)\b', cmd):
        wp = _turned_point(pose, dist, math.pi)
        fb = f'Moving back {dist:.1f} m.'
    elif re.search(r'\bleft\b', cmd):
        wp = _turned_point(pose, dist, math.pi / 2)
        fb = f'Moving left {dist:.1f} m.'
    elif re.search(r'\bright\b', cmd):
        wp = _turned_point(pose, dist, -math.pi / 2)
        fb = f'Moving right {dist:.1f} m.'
    else:
        wp = _forward_point(pose, dist)
        fb = f'Moving forward {dist:.1f} m.'

    if replan:
        # side-step then continue, to help the tube get around the blockage
        side = _turned_point(pose, 0.8, math.pi / 2)
        return [side, wp], 'Replanning: stepping aside to get around the blockage.', False

    return [wp], fb, False
