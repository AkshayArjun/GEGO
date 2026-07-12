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
    """Parameters for the real-time Spatiotemporal Tube (Das et al., 2025).

    Ported from the SE(3) drone STT controller (cartesian_stt_controller), specialised
    to a diff-drive base: we use ONLY Stage-1 (the velocity reference) since a diff-drive
    is velocity-controlled (first-order), and pace the tube center at `sigma_speed_max`
    so it never outruns a ~0.22 m/s robot. Gains retuned down from the drone values.
    """
    k1: float = 1.5            # target-attraction gain (Stage-0 center)
    k2: float = 1.0            # obstacle normal-repulsion gain (m term)
    k3: float = 1.0            # obstacle tangential gain (m x z term)
    rho_min: float = 0.18     # min tube radius / clearance -- keep >= robot footprint
    rho_max: float = 0.9      # max tube radius == obstacle sensing radius
    nu: float = 8.0           # smooth-min sharpness for radius dynamics (eq 15)
    kappa1: float = 2.0       # Stage-1 velocity-reference gain (eq 16)
    substeps: int = 20        # sub-integration steps for the (stiff) center ODE per tick
    sigma_speed_max: float = 0.12  # cap on ||sigma_dot|| -- keep < robot v_max so the tube
                                   # center stays trackable by the speed-limited base
    e1_clamp: float = 0.9     # ceiling on tube-error before the log-barrier (softer effort)
    # unused legacy fields kept so ROS param wiring stays valid (harmless)
    rho_pad: float = 0.18
    feedforward: float = 0.0
    temporal_cap: float = 5.0


@dataclass
class DiffDriveLimits:
    """TurtleBot3 Waffle limits and the STT-vector -> (v, omega) mapping + slew gains."""
    v_max: float = 0.22       # m/s
    w_max: float = 2.84       # rad/s
    k_omega: float = 1.5      # heading-error -> omega gain
    a_v: float = 0.4          # max linear accel (m/s^2) for the cmd_vel slew limiter
    a_w: float = 2.5          # max angular accel (rad/s^2) for the slew limiter
    turn_in_place_deg: float = 45.0  # (legacy, unused after the smooth cos-mapping)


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
