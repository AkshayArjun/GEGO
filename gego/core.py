"""GEGO v2 core data types (ROS-independent)."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ObstacleBall:
    """A time-varying spherical unsafe set U^(j)(t) = B(o(t), rho)."""
    x: float
    y: float
    radius: float          # rho_o^(j): physical extent of the obstacle
    vx: float = 0.0        # estimated velocity of the obstacle center (odom frame)
    vy: float = 0.0


@dataclass
class STTParams:
    """Parameters for the real-time Spatiotemporal Tube (Das et al., 2025, Table 1)."""
    # Conservative gains: STT is happy to move the robot slowly.  The key stability
    # rule is sigma_speed_max << v_max so the tube center never outruns the robot
    # (if it does, the robot leaves the tube and the log-barrier slams it back).
    k1: float = 0.5            # prescribed-time convergence gain (gentle pull)
    k2: float = 8.0            # obstacle-avoidance gain (normal component m_j)
    k3: float = 8.0            # obstacle-avoidance gain (tangential component v_j)
    rho_min: float = 0.18     # min tube radius -- keep >= robot footprint radius
    rho_max: float = 0.9      # max tube radius == obstacle sensing radius
    nu: float = 8.0           # smooth-min sharpness for radius dynamics
    kappa1: float = 0.7       # controller gain (Stage-1 control law, eq 16)
    rho_pad: float = 0.18     # padding inside m_j denominator (paper uses rho_min)
    feedforward: float = 0.5  # how much of sigma_dot to feed forward to the robot
    substeps: int = 20        # sub-integration steps for the (stiff) tube ODE per tick
    temporal_cap: float = 5.0  # cap on the t_c/(t_c-t) factor so the pull can't -> inf
                               # (keeps obstacle avoidance able to bend the tube near t_c)
    sigma_speed_max: float = 0.10  # cap on ||sigma_dot|| -- keep well below robot v_max
    e1_clamp: float = 0.9     # ceiling on the tube-error before the log-barrier; lower
                               # = softer max control effort (less "slam" near the wall)


@dataclass
class DiffDriveLimits:
    """TurtleBot3 Waffle limits and the STT-vector -> (v, omega) mapping gains."""
    v_max: float = 0.22       # m/s
    w_max: float = 2.84       # rad/s
    k_omega: float = 1.2      # heading-error -> omega gain (gentle, avoids wobble)
    turn_in_place_deg: float = 45.0  # above this heading error, drive v is gated toward 0


@dataclass
class STTDebug:
    """Per-tick diagnostics for logging / RViz."""
    sigma: List[float] = field(default_factory=lambda: [0.0, 0.0])
    rho: float = 0.0
    e1: float = 0.0
    u: List[float] = field(default_factory=lambda: [0.0, 0.0])
    v: float = 0.0
    omega: float = 0.0
    dist_to_target: float = 0.0
    active_obstacles: int = 0
