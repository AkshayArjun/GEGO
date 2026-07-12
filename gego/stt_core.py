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

    # ------------------------------------------------------------------ setup
    def reset(self, start_xy, target_xy, t_c: float):
        """Start a fresh tube: sigma begins at the robot's current position."""
        self.sigma = np.asarray(start_xy, dtype=float).copy()
        self.eta = np.asarray(target_xy, dtype=float).copy()
        self.t_c = max(float(t_c), 1e-3)
        self.t = 0.0
        self.rho = self.p.rho_max

    def set_target(self, target_xy, t_c: float):
        """Advance to a new target while keeping sigma (tube center) continuous."""
        self.eta = np.asarray(target_xy, dtype=float).copy()
        self.t_c = max(float(t_c), 1e-3)
        self.t = 0.0

    # --------------------------------------------------------------- dynamics
    def _obstacle_terms(self, sigma: np.ndarray, obstacles: List[ObstacleBall]):
        """Return (sum of avoidance vectors for sigma_dot, list of d_hat_j, n_active).

        d_hat_j = ||sigma - o_j|| - rho_o_j is the (signed) distance from the tube
        center to the surface of obstacle j.  theta_j (eq. 7) switches avoidance on
        when the center comes within the sensing radius rho_max.
        """
        avoid = np.zeros(2)
        d_hats: List[float] = []
        n_active = 0
        rho_max = self.p.rho_max
        for obs in obstacles:
            o = np.array([obs.x, obs.y])
            diff = sigma - o
            dist = float(np.linalg.norm(diff))
            d_hat = dist - obs.radius
            d_hats.append(d_hat)
            # theta_j: engaged only inside the sensing band, guard against contact
            if d_hat <= rho_max and dist > 1e-6:
                d_hat_safe = max(d_hat, 1e-3)
                theta = (1.0 / d_hat_safe) - (1.0 / rho_max)
                if theta <= 0.0:
                    continue
                n_active += 1
                # normal vector m_j (points away from obstacle center)
                denom = (dist - (obs.radius + self.p.rho_pad)) ** 3
                denom = math.copysign(max(abs(denom), 1e-6), denom if denom != 0 else 1.0)
                m_j = diff / denom
                # tangential vector v_j: orthogonal to m_j, oriented toward target
                perp = np.array([-diff[1], diff[0]])
                nperp = np.linalg.norm(perp)
                if nperp > 1e-9:
                    perp = perp / nperp
                    if np.dot(perp, self.eta - sigma) < 0.0:
                        perp = -perp
                v_j = perp
                avoid += (self.p.k2 * m_j + self.p.k3 * v_j) * theta
        return avoid, d_hats, n_active

    def _radius(self, d_hats: List[float]) -> float:
        """Closed-form tube radius, eq. (15) = solution of the radius ODE eq. (8)."""
        nu, rho_max, rho_min = self.p.nu, self.p.rho_max, self.p.rho_min
        if d_hats:
            # smooth-min distance to obstacles, eq. (9)
            d = -(1.0 / nu) * math.log(sum(math.exp(-nu * dh) for dh in d_hats))
        else:
            d = rho_max  # no obstacles -> tube grows to its max
        rho = -(1.0 / nu) * math.log(math.exp(-nu * rho_max) + math.exp(-nu * d))
        return float(min(max(rho, rho_min), rho_max))

    def _sigma_dot(self, sigma: np.ndarray, avoid: np.ndarray) -> np.ndarray:
        """Tube-center dynamics, eq. (6).

        The prescribed-time factor t_c/(t_c - t) grows without bound as t -> t_c,
        which would yank sigma straight to the target and overpower the obstacle
        term.  We cap it at `temporal_cap` so avoidance stays effective near t_c
        (we trade a strict prescribed-time guarantee for reliable safety).
        """
        tau = max(self.t_c - self.t, 1e-3)
        temporal = min(self.t_c / tau, self.p.temporal_cap)
        pull = self.p.k1 * temporal * (self.eta - sigma)
        sigma_dot = pull + avoid
        # pace the tube center at a speed the (speed-limited) robot can track, so it
        # stays inside the tube where the safety guarantee holds.
        speed = float(np.linalg.norm(sigma_dot))
        if speed > self.p.sigma_speed_max:
            sigma_dot = sigma_dot * (self.p.sigma_speed_max / speed)
        return sigma_dot

    # ------------------------------------------------------------------- step
    def step(self, robot_xy, robot_theta: float,
             obstacles: List[ObstacleBall], dt: float
             ) -> Tuple[float, float, STTDebug]:
        """Advance one control tick; returns (v, omega, debug)."""
        p = np.asarray(robot_xy, dtype=float)

        # 1) adapt the tube center (integrate eq. 6) and radius (eq. 15).
        # The center ODE is stiff near obstacles (avoidance term blows up), so we
        # sub-step it and keep the last sigma_dot for the controller feedforward.
        n = max(1, self.p.substeps)
        h = dt / n
        avoid, d_hats, n_active = self._obstacle_terms(self.sigma, obstacles)
        sigma_dot = self._sigma_dot(self.sigma, avoid)
        for _ in range(n):
            avoid, d_hats, n_active = self._obstacle_terms(self.sigma, obstacles)
            sigma_dot = self._sigma_dot(self.sigma, avoid)
            self.sigma = self.sigma + sigma_dot * h
            self.t += h
        self.rho = self._radius(d_hats)

        # 2) Stage-1 control law (eq. 16): keep the robot inside the tube
        err = p - self.sigma
        e1 = float(np.linalg.norm(err) / max(self.rho, 1e-6))
        e1_c = min(e1, self.p.e1_clamp)            # guard/soften the log barrier
        eps1 = math.log((1.0 + e1_c) / (1.0 - e1_c))
        # feedback pulls robot toward center; feedforward tracks the moving center
        u = self.p.feedforward * sigma_dot - self.p.kappa1 * eps1 * err

        # 3) map desired velocity vector u -> diff-drive (v, omega)
        v, omega = self.map_to_diff_drive(u, robot_theta)

        dbg = STTDebug(
            sigma=[float(self.sigma[0]), float(self.sigma[1])],
            rho=self.rho, e1=e1,
            u=[float(u[0]), float(u[1])], v=v, omega=omega,
            dist_to_target=float(np.linalg.norm(self.eta - p)),
            active_obstacles=n_active,
        )
        return v, omega, dbg

    # --------------------------------------------------------- diff-drive map
    def map_to_diff_drive(self, u, robot_theta: float) -> Tuple[float, float]:
        """Convert a desired 2D velocity vector into (v, omega) for a diff-drive base.

        Not part of the paper (its robot is holonomic).  We align heading to u and
        gate forward speed by the heading error so the robot turns in place before
        driving, keeping the body's lag behind the tube center small.
        """
        u = np.asarray(u, dtype=float)
        speed = float(np.linalg.norm(u))
        if speed < 1e-6:
            return 0.0, 0.0
        desired_heading = math.atan2(u[1], u[0])
        alpha = _wrap(desired_heading - robot_theta)

        # Standard unicycle steering of a desired velocity vector u:
        #   omega = k * heading_error   (turn toward u)
        #   v     = |u| * cos(alpha)    (project u onto the heading)
        # cos() smoothly reduces forward speed as the heading error grows and reaches
        # 0 at +/-90 deg (pure rotation) -- no discontinuity, so motion stays smooth.
        omega = max(-self.lim.w_max, min(self.lim.w_max, self.lim.k_omega * alpha))
        v = speed * math.cos(alpha)
        v = max(0.0, min(self.lim.v_max, v))        # forward-only; never reverse into the tube
        return v, omega


class StuckMonitor:
    """Detects lack of progress toward the target so the brain can replan.

    Emits STUCK if the best distance-to-target has not improved by `eps` metres
    within `window_s` seconds.
    """

    def __init__(self, window_s: float = 4.0, eps: float = 0.05):
        self.window_s = window_s
        self.eps = eps
        self._best = math.inf
        self._since_improve = 0.0

    def reset(self):
        self._best = math.inf
        self._since_improve = 0.0

    def update(self, dist_to_target: float, dt: float) -> bool:
        if dist_to_target < self._best - self.eps:
            self._best = dist_to_target
            self._since_improve = 0.0
        else:
            self._since_improve += dt
        return self._since_improve >= self.window_s
