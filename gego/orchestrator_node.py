import requests
import json
import logging
from core import RobotProfile, State, MacroAction, Obstacle
from typing import List

logger = logging.getLogger(__name__)

class LLMPlanner:
    def __init__(self, profile: RobotProfile):
        self.url = "http://localhost:11434/api/generate"
        self.model = "gemma2:2b"
        self.profile = profile
        
        self.system_prompt = f"""
        You are a precise robotic controller for a {profile.name} ({profile.robot_type}).
        Control Rate: {profile.control_rate_hz} Hz.
        Action Space: {profile.action_space} + [duration_in_seconds]. {profile.description}
        
        You MUST output ONLY a valid JSON array of MACRO ACTIONS. 
        Each macro action is an array: [v, omega, duration].
        Example: [[0.2, 0.0, 5.0], [0.0, 0.5, 2.0]] (Drive forward 0.2m/s for 5s, then turn at 0.5rad/s for 2s).
        Plan at least 10 seconds into the future.
        Do not output markdown or text.
        """

    def generate_plan(self, user_command: str, current_state: State, obstacles: List[Obstacle]) -> List[MacroAction]:
        obs_str = [{"x": o.x, "y": o.y, "r": o.radius} for o in obstacles]
        prompt = f"Command: {user_command}\nState [x, y, theta]: [{current_state.x}, {current_state.y}, {current_state.theta}]\nObstacles: {obs_str}"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": self.system_prompt,
            "stream": False,
            "format": "json" 
        }
        
        macro_actions = []
        try:
            response = requests.post(self.url, json=payload)
            if response.status_code == 200:
                parsed = json.loads(response.json()['response'])
                
                # Unpack LLM dictionary wrapping if it exists
                if isinstance(parsed, dict):
                    for val in parsed.values():
                        if isinstance(val, list):
                            parsed = val
                            break
                            
                for action in parsed:
                    if len(action) >= 3:
                        macro_actions.append(MacroAction(v=float(action[0]), omega=float(action[1]), duration=float(action[2])))
        except Exception as e:
            logger.error(f"LLM Generation failed: {e}")
            
        return macro_actions
