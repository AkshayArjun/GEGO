"""Real-time Spatiotemporal Tube (STT) controller -- pure math, ROS-independent.

Implements the framework of Das, Upadhyay & Jagtap, "Real-Time Spatiotemporal
Tubes for Dynamic Unsafe Sets" (arXiv:2512.06151, 2025):

  * A spherical tube Gamma(t) = B(sigma(t), rho(t)) is adapted online.
  * sigma(t)  -- tube center, integrated from eq. (6): a prescribed-time pull
                 toward the target plus a reactive bend around nearby obstacles.
  * rho(t)    -- tube radius, given in closed form by eq. (15) (the solution of
                 the radius ODE eq. (8)): shrinks near obstacles, grows when clear.
  * control   -- Stage-1 model-free law eq. (16) keeps the robot output inside the
                 tube; its output is a desired 2D velocity vector u.

The robot output is treated as its (x, y) position in the odom frame (holonomic
in output space, matching the paper's mobile-robot case study). For a real
differential-drive base, `map_to_diff_drive` converts u -> (v, omega).

Everything here is numpy-only so it can be unit-tested offline (reproduce the
paper's mobile-robot case) without ROS.
"""
from __future__ import annotations

import math
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from .core import ObstacleBall, STTParams, DiffDriveLimits, STTDebug


def _wrap(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


class STTController:
    """Stateful STT controller for a single target (waypoint leg).

    Lifecycle:
        ctrl = STTController(params, limits)
        ctrl.reset(start_xy=[x, y], target_xy=[gx, gy], t_c=8.0)
        # each control tick:
        v, omega, dbg = ctrl.step(robot_xy, robot_theta, obstacles, dt)
        # advance to next waypoint (keeps sigma continuous):
        ctrl.set_target([gx2, gy2], t_c=6.0)
    """

    def __init__(self, params: Optional[STTParams] = None,
                 limits: Optional[DiffDriveLimits] = None):
        self.p = params or STTParams()
        self.lim = limits or DiffDriveLimits()
        self.sigma = np.zeros(2)      # tube center
        self.eta = np.zeros(2)        # current target
        self.t_c = 1.0                # prescribed time for the current leg
        self.t = 0.0                  # elapsed time on the current leg
        self.rho = self.p.rho_max
        self.v_prev = 0.0             # last (v, omega) for the slew-rate limiter
        self.w_prev = 0.0

    # ------------------------------------------------------------------ setup
    def reset(self, start_xy, target_xy, t_c: float):
        """Start a fresh tube: sigma begins at the robot's current position."""
        self.sigma = np.asarray(start_xy, dtype=float).copy()
        self.eta = np.asarray(target_xy, dtype=float).copy()
        self.t_c = max(float(t_c), 1e-3)
        self.t = 0.0
        self.rho = self.p.rho_max
        self.v_prev = 0.0
        self.w_prev = 0.0

    def set_target(self, target_xy, t_c: float):
        """Advance to a new target while keeping sigma (tube center) continuous."""
        self.eta = np.asarray(target_xy, dtype=float).copy()
        self.t_c = max(float(t_c), 1e-3)
        self.t = 0.0

    # --------------------------- Stage 0: center dynamics (eq. 6, ported from C++)
    def _center_dynamics(self, sigma: np.ndarray, obstacles: List[ObstacleBall]):
        """sigma_dot = prescribed-time attraction + obstacle repulsion. Returns
        (sigma_dot, n_active). Mirrors CartesianSTTController::centerDynamics_."""
        p = self.p
        # attraction; graceful past t_c (bounded proportional instead of blow-up)
        if self.t >= self.t_c:
            attraction = p.k1 * (self.eta - sigma)
        else:
            denom = max(self.t_c - self.t, 1e-3)
            attraction = p.k1 * (self.t_c / denom) * (self.eta - sigma)

        repulsion = np.zeros(2)
        n_active = 0
        for obs in obstacles:
            diff = sigma - np.array([obs.x, obs.y])
            dist = float(np.linalg.norm(diff))
            dts = dist - obs.radius                       # distance to obstacle surface
            if dts <= p.rho_max and dist > 1e-6:
                theta = 1.0 / max(dts, 1e-6) - 1.0 / p.rho_max
                if theta > 0.0:
                    n_active += 1
                    clearance = max(dist - (obs.radius + p.rho_min), 1e-6)
                    m = diff / (clearance ** 3)           # normal, points away from obstacle
                    tang = np.array([m[1], -m[0]])        # m x zhat (consistent handedness)
                    nt = float(np.linalg.norm(tang))
                    if nt > 1e-6:
                        tang = tang / nt
                    repulsion += theta * (p.k2 * m + p.k3 * tang)
        return attraction + repulsion, n_active

    # --------------------------- Stage 0b: closed-form radius (eq. 15)
    def _radius(self, obstacles: List[ObstacleBall]) -> float:
        p = self.p
        s = math.exp(-p.nu * p.rho_max)
        for obs in obstacles:
            d_hat = float(np.linalg.norm(self.sigma - np.array([obs.x, obs.y]))) - obs.radius
            s += math.exp(-p.nu * d_hat)
        rho = -(1.0 / p.nu) * math.log(s)
        return float(min(max(rho, p.rho_min), p.rho_max))

    # --------------------------- Stage 1: velocity reference (eq. 16)
    def _velocity_ref(self, x1: np.ndarray):
        """r2 = -kappa1 * eps1 * (x1 - sigma) -- the desired velocity (points toward
        the tube center). For a velocity-controlled diff-drive this IS the control
        (Option 2: no Stage-2 acceleration layer)."""
        err = x1 - self.sigma
        e1 = float(np.linalg.norm(err)) / max(self.rho, 1e-6)
        e1c = min(e1, self.p.e1_clamp)                    # guard the log barrier
        eps1 = math.log((1.0 + e1c) / (1.0 - e1c))
        return -self.p.kappa1 * eps1 * err, e1

    # ------------------------------------------------------------------- step
    def step(self, robot_xy, robot_theta: float,
             obstacles: List[ObstacleBall], dt: float
             ) -> Tuple[float, float, STTDebug]:
        """Advance one control tick; returns (v, omega, debug)."""
        p = np.asarray(robot_xy, dtype=float)

        # 1) integrate the tube center (sub-stepped, speed-capped) + radius.
        # sigma_speed_max keeps the center trackable by the speed-limited base.
        n = max(1, self.p.substeps)
        h = dt / n
        n_active = 0
        for _ in range(n):
            sd, n_active = self._center_dynamics(self.sigma, obstacles)
            sp = float(np.linalg.norm(sd))
            if sp > self.p.sigma_speed_max:
                sd = sd * (self.p.sigma_speed_max / sp)
            self.sigma = self.sigma + sd * h
            self.t += h
        self.rho = self._radius(obstacles)

        # 2) Stage-1 velocity reference = desired 2D velocity vector
        u, e1 = self._velocity_ref(p)

        # 3) map to (v, omega), then slew-rate limit for smooth cmd_vel
        v_ref, w_ref = self.map_to_diff_drive(u, robot_theta)
        v = self._slew(self.v_prev, v_ref, self.lim.a_v * dt, 0.0, self.lim.v_max)
        w = self._slew(self.w_prev, w_ref, self.lim.a_w * dt, -self.lim.w_max, self.lim.w_max)
        self.v_prev, self.w_prev = v, w

        dbg = STTDebug(
            sigma=[float(self.sigma[0]), float(self.sigma[1])], rho=self.rho, e1=e1,
            u=[float(u[0]), float(u[1])], v=v, omega=w,
            dist_to_target=float(np.linalg.norm(self.eta - p)), active_obstacles=n_active)
        return v, w, dbg

    @staticmethod
    def _slew(prev, target, max_step, lo, hi):
        step = max(-max_step, min(max_step, target - prev))
        return max(lo, min(hi, prev + step))

    # --------------------------------------------------------- diff-drive map
    def map_to_diff_drive(self, u, robot_theta: float) -> Tuple[float, float]:
        """Desired 2D velocity vector -> (v, omega). Standard unicycle steering:
        omega = k*heading_error, v = |u|*cos(alpha) (smooth, 0 at +/-90 deg)."""
        u = np.asarray(u, dtype=float)
        speed = float(np.linalg.norm(u))
        if speed < 1e-6:
            return 0.0, 0.0
        alpha = _wrap(math.atan2(u[1], u[0]) - robot_theta)
        omega = max(-self.lim.w_max, min(self.lim.w_max, self.lim.k_omega * alpha))
        v = max(0.0, min(self.lim.v_max, speed * math.cos(alpha)))
        return v, omega


class StuckMonitor:
    """Detects a genuine PHYSICAL stall so the brain can replan.

    STUCK = the robot has physically travelled less than `min_progress` metres over
    the last `window_s` seconds. This does NOT fire when the robot is detouring
    *around* an obstacle (it is still moving, just not straight at the goal) -- only
    when it is actually going nowhere (blocked, pinned, or in a tight limit cycle).
    """

    def __init__(self, window_s: float = 5.0, min_progress: float = 0.10):
        self.window_s = window_s
        self.min_progress = min_progress
        self._buf = deque()          # (elapsed_t, x, y)
        self._t = 0.0

    def reset(self):
        self._buf.clear()
        self._t = 0.0

    def update(self, robot_xy, dt: float) -> bool:
        self._t += dt
        x, y = float(robot_xy[0]), float(robot_xy[1])
        self._buf.append((self._t, x, y))
        while self._buf and self._t - self._buf[0][0] > self.window_s:
            self._buf.popleft()
        # need a full window of history before judging
        if not self._buf or (self._t - self._buf[0][0]) < self.window_s * 0.9:
            return False
        x0, y0 = self._buf[0][1], self._buf[0][2]
        return math.hypot(x - x0, y - y0) < self.min_progress
