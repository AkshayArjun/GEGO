import math
import copy
from core import State, MacroAction, Obstacle, RobotProfile
from typing import List
import logging

logger = logging.getLogger(__name__)

class CBFFilter:
    """
    Mathematical Safety Layer using Control Barrier Functions.
    Feed-forwards macro-actions at the specified Hz to ensure the entire trajectory is safe.
    """
    def __init__(self, profile: RobotProfile, obstacles: List[Obstacle]):
        self.profile = profile
        self.obstacles = obstacles
        self.safety_margin = 0.15 
        self.dt = 1.0 / profile.control_rate_hz 

    def _kinematic_forward(self, state: State, v: float, omega: float) -> State:
        # Unicycle model integration
        new_theta = state.theta + (omega * self.dt)
        new_x = state.x + (v * math.cos(state.theta) * self.dt)
        new_y = state.y + (v * math.sin(state.theta) * self.dt)
        return State(new_x, new_y, new_theta)

    def validate_and_repair(self, current_state: State, planned_actions: List[MacroAction]) -> List[MacroAction]:
        safe_actions = []
        state = copy.deepcopy(current_state)
        
        for macro in planned_actions:
            v, omega = macro.v, macro.omega
            safe_duration = 0.0
            ticks = int(macro.duration * self.profile.control_rate_hz)
            
            collision_detected = False
            
            for _ in range(ticks):
                next_state = self._kinematic_forward(state, v, omega)
                
                # Check CBF violation
                for obs in self.obstacles:
                    dist = math.dist([next_state.x, next_state.y], [obs.x, obs.y])
                    if dist < (obs.radius + self.safety_margin):
                        collision_detected = True
                        break
                        
                if collision_detected:
                    logger.warning(f"[CBF] Predicted collision at x:{round(next_state.x, 2)}, y:{round(next_state.y, 2)}! Truncating Macro Action.")
                    # Repair: For differential drive, we zero velocity if a collision is imminent.
                    # We append the safe portion of the action we've simulated so far.
                    if safe_duration > 0:
                        safe_actions.append(MacroAction(v, omega, safe_duration))
                    # And insert a braking action for the remaining duration
                    safe_actions.append(MacroAction(0.0, omega, macro.duration - safe_duration))
                    # Update state to reflect braking
                    state = self._kinematic_forward(state, 0.0, omega)
                    break 
                else:
                    safe_duration += self.dt
                    state = next_state
                    
            if not collision_detected:
                safe_actions.append(macro)
                
        return safe_actions
