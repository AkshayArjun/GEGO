import requests
import json

class Thinker:
    def __init__(self, robot_profile):
        self.url = "http://localhost:11434/api/generate"
        self.model = "gemma2:2b"
        self.robot_profile = robot_profile
        
        self.system_prompt = f"""
        You are a precise robotic controller. You are controlling a {robot_profile['name']} ({robot_profile['type']}).
        The action space is: {robot_profile['action_space']}. {robot_profile['description']}
        
        You will receive a user command, current state [x, y, theta], and obstacle coordinates.
        You MUST output ONLY a valid JSON array of action chunks. Each chunk is an array of values mapping to the action space.
        Example output for a differential drive: [[0.5, 0.0], [0.5, 0.1], [0.0, 0.5]]
        Do not output any markdown, conversational text, or explanations.
        """

    def generate_plan(self, user_command, current_state, obstacles):
        prompt = f"Command: {user_command}\nCurrent State [x, y, theta (radians)]: {current_state}\nObstacles: {obstacles}"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": self.system_prompt,
            "stream": False,
            "format": "json" 
        }
        
        try:
            response = requests.post(self.url, json=payload)
            if response.status_code == 200:
                raw_text = response.json()['response']
                parsed = json.loads(raw_text) 
                # Handle case where LLM wraps the array in an object (e.g., {"actions": [...]})
                if isinstance(parsed, dict):
                    # Try to find the list values
                    for val in parsed.values():
                        if isinstance(val, list):
                            return val
                    return [] # Fallback if no list is found
                return parsed
            else:
                print(f"Error from Ollama: {response.status_code}")
                return []
        except Exception as e:
            print(f"Failed to connect to Ollama. Is it running? Error: {e}")
            return []
