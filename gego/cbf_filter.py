import math
import copy

class Bouncer:
    def __init__(self, obstacles=None):
        # obstacles should be a list of dicts: [{"x": 2.0, "y": 0.0, "radius": 0.5}]
        self.obstacles = obstacles if obstacles else []
        self.safety_margin = 0.1 # Extra padding around obstacles

    def update_obstacles(self, new_obstacles):
        self.obstacles = new_obstacles

    def validate_and_repair(self, planned_waypoints):
        if not planned_waypoints:
            return []

        safe_waypoints = []
        
        # Deep copy to avoid mutating the original LLM output directly if we need it later
        waypoints = copy.deepcopy(planned_waypoints)
        
        for wp in waypoints:
            safe_wp = wp
            
            for obs in self.obstacles:
                # Calculate distance between waypoint and obstacle center
                dist = math.dist(safe_wp, [obs["x"], obs["y"]])
                required_safe_dist = obs["radius"] + self.safety_margin
                
                # The CBF Check: h(x) >= 0 (Distance must be greater than safe radius)
                if dist < required_safe_dist:
                    print(f"[CBF WARN] Unsafe waypoint detected at {wp}. Repairing...")
                    
                    # The Repair: Push the point radially outward to the safe boundary
                    # Calculate angle from obstacle to the unsafe point
                    angle = math.atan2(safe_wp[1] - obs["y"], safe_wp[0] - obs["x"])
                    
                    # Calculate new safe coordinates
                    safe_wp[0] = obs["x"] + (required_safe_dist * math.cos(angle))
                    safe_wp[1] = obs["y"] + (required_safe_dist * math.sin(angle))
                    
                    # Round to 3 decimal places for clean ROS consumption
                    safe_wp[0] = round(safe_wp[0], 3)
                    safe_wp[1] = round(safe_wp[1], 3)
                    
            safe_waypoints.append(safe_wp)
            
        return safe_waypoints

if __name__ == "__main__":
    # Test the Bouncer
    my_obstacles = [{"x": 2.0, "y": 0.0, "radius": 0.5}]
    safety_filter = Bouncer(obstacles=my_obstacles)
    
    # A flawed LLM trajectory that drives straight through the obstacle
    dangerous_plan = [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]
    
    print(f"Dangerous Plan: {dangerous_plan}")
    safe_plan = safety_filter.validate_and_repair(dangerous_plan)
    print(f"Safe Plan:      {safe_plan}")
