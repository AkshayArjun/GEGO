from dataclasses import dataclass
from typing import List

@dataclass
class RobotProfile:
    name: str
    robot_type: str
    action_space: List[str]
    control_rate_hz: int
    description: str

@dataclass
class State:
    x: float
    y: float
    theta: float

@dataclass
class MacroAction:
    v: float
    omega: float
    duration: float  # In seconds

@dataclass
class Obstacle:
    x: float
    y: float
    radius: float
