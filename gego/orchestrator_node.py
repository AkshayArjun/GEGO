import requests
import json
import logging
import os
import re
from core import RobotProfile, State, MacroAction, Obstacle
from typing import List, Optional

try:
    import google.generativeai as genai
except ImportError:
    genai = None

logger = logging.getLogger(__name__)

class LocalPlanner:
    def __init__(self, profile: RobotProfile):
        self.url = "http://localhost:11434/api/generate"
        self.model = "gemma2:2b"
        self.profile = profile
        self.system_prompt = self._build_prompt()

    def _build_prompt(self):
        return f"""
        You are a precise robotic controller for a {self.profile.name} ({self.profile.robot_type}).
        Control Rate: {self.profile.control_rate_hz} Hz.
        Action Space: {self.profile.action_space} + [duration_in_seconds]. {self.profile.description}
        
        You MUST output ONLY a valid JSON array of MACRO ACTIONS. 
        Each macro action is an array: [v, omega, duration].
        Example: [[0.2, 0.0, 5.0], [0.0, 0.5, 2.0]]
        Plan at least 10 seconds into the future. Do not output markdown or text.
        """

    def generate_plan(self, user_command: str, current_state: State, obstacles: List[Obstacle], audio_path: Optional[str] = None) -> List[MacroAction]:
        # The offline local model doesn't process audio natively.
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
                if isinstance(parsed, dict):
                    for val in parsed.values():
                        if isinstance(val, list):
                            parsed = val
                            break
                for action in parsed:
                    if len(action) >= 3:
                        macro_actions.append(MacroAction(v=float(action[0]), omega=float(action[1]), duration=float(action[2])))
        except Exception as e:
            logger.error(f"Local LLM Generation failed: {e}")
            
        return macro_actions


class CloudMultimodalPlanner:
    def __init__(self, profile: RobotProfile, api_key: str = None):
        self.profile = profile
        
        if api_key:
            genai.configure(api_key=api_key)
        elif "GEMINI_API_KEY" in os.environ:
            genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        else:
            logger.warning("No GEMINI_API_KEY provided. Cloud planner will fail without authentication.")
        
        # Using Gemini 1.5 Flash as the underlying engine for Gemma 4 Multimodal capabilities
        self.model = genai.GenerativeModel(
            "gemma-4-26b-a4b-it",
            system_instruction=self._build_prompt()
        )

    def _build_prompt(self):
        return f"""
        You are a precise robotic controller for a {self.profile.name} ({self.profile.robot_type}).
        Control Rate: {self.profile.control_rate_hz} Hz.
        Action Space: {self.profile.action_space} + [duration_in_seconds]. {self.profile.description}
        
        You MUST output ONLY a valid JSON array of MACRO ACTIONS. 
        Each macro action is an array: [v, omega, duration].
        Example: [[0.2, 0.0, 5.0], [0.0, 0.5, 2.0]]
        Plan at least 10 seconds into the future. Do not output markdown or text.
        """

    def generate_plan(self, user_command: str, current_state: State, obstacles: List[Obstacle], audio_path: Optional[str] = None) -> List[MacroAction]:
        obs_str = [{"x": o.x, "y": o.y, "r": o.radius} for o in obstacles]
        prompt = f"Command: {user_command}\nState [x, y, theta]: [{current_state.x}, {current_state.y}, {current_state.theta}]\nObstacles: {obs_str}"
        
        contents = [prompt]
        
        # Multimodal Integration: Attach audio directly to the prompt!
        if audio_path and genai:
            try:
                logger.info(f"🎤 Uploading audio file: {audio_path}")
                audio_file = genai.upload_file(path=audio_path)
                contents.append(audio_file)
            except Exception as e:
                logger.error(f"Failed to upload audio: {e}")

        macro_actions = []
        try:
            # Force JSON structured output for safety
            response = self.model.generate_content(
                contents,
                generation_config={"response_mime_type": "application/json"}
            )
            raw_text = response.text.strip()
            
            # Extract JSON array ignoring CoT text using regex (find the last 2D array)
            matches = re.findall(r'\[\s*\[.*?\]\s*\]', raw_text, re.DOTALL)
            if matches:
                raw_text = matches[-1]
            
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                for val in parsed.values():
                    if isinstance(val, list):
                        parsed = val
                        break
            for action in parsed:
                if len(action) >= 3:
                    macro_actions.append(MacroAction(v=float(action[0]), omega=float(action[1]), duration=float(action[2])))
        except Exception as e:
            logger.error(f"Cloud LLM Generation failed: {e}. Raw Response: {getattr(response, 'text', 'No response text')}")
            
        return macro_actions
