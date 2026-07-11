import math
import copy

class Bouncer:
    def __init__(self, robot_profile, obstacles=None):
        self.robot_profile = robot_profile
        self.obstacles = obstacles if obstacles else []
        self.safety_margin = 0.15 # Extra padding around obstacles
        self.dt = 0.5 # Time horizon simulated for each action chunk (seconds)

    def update_obstacles(self, new_obstacles):
        self.obstacles = new_obstacles

    def _kinematic_forward(self, state, action):
        """ 
        Feed-forward unicycle model for a differential drive robot.
        state = [x, y, theta]
        action = [v, omega]
        """
        x, y, theta = state
        v, omega = action
        
        # Simple Euler integration
        new_theta = theta + (omega * self.dt)
        new_x = x + (v * math.cos(theta) * self.dt)
        new_y = y + (v * math.sin(theta) * self.dt)
        
        return [new_x, new_y, new_theta]

    def validate_and_repair(self, current_state, planned_actions):
        if not planned_actions:
            return []
            
        if self.robot_profile.get("type") != "differential_drive":
            print(f"[WARN] Bouncer kinematic model for {self.robot_profile.get('type')} is not implemented yet. Passing through.")
            return planned_actions

        safe_actions = []
        
        # Deep copy to avoid mutating the originals
        state = copy.deepcopy(current_state)
        actions = copy.deepcopy(planned_actions)
        
        for action in actions:
            # Ensure action has exactly two elements [v, omega]
            if len(action) < 2:
                continue
                
            v = float(action[0])
            omega = float(action[1])
            
            # 1. Predict the future state if we execute this action chunk
            next_state = self._kinematic_forward(state, [v, omega])
            
            # 2. Check if this future state violates any obstacle's Control Barrier Function (CBF)
            for obs in self.obstacles:
                # Euclidean distance from predicted position to obstacle center
                dist = math.dist([next_state[0], next_state[1]], [obs["x"], obs["y"]])
                required_safe_dist = obs["radius"] + self.safety_margin
                
                # The CBF Check: h(x) >= 0 (Distance must be greater than safe radius)
                if dist < required_safe_dist:
                    print(f"[CBF WARN] Predicted collision at x:{round(next_state[0],2)}, y:{round(next_state[1],2)}! Applying braking constraint.")
                    
                    # 3. The Repair: For a differential drive, the safest immediate CBF fallback 
                    # is to zero the linear velocity (brake) to prevent forward collision.
                    # A more advanced QP solver would smoothly adjust v and omega.
                    v = 0.0
                    omega = 0.0 
                    break # Already unsafe, no need to check other obstacles
            
            safe_action = [v, omega]
            safe_actions.append(safe_action)
            
            # 4. Advance the simulation state using the *safe* action for the next loop iteration
            state = self._kinematic_forward(state, safe_action)
            
        return safe_actions
