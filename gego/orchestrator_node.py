import requests
import json

class Thinker:
    def __init__(self):
        self.url = "http://localhost:11434/api/generate"
        self.model = "gemma2:2b"
        
        self.system_prompt = """
        You are a precise robotic trajectory planner. 
        You will receive a user command and obstacle coordinates.
        You MUST output ONLY a valid JSON array of [x, y] floats representing waypoints.
        Do not output any markdown, conversational text, or explanations.
        Example output: [[1.0, 0.0], [2.0, 0.5], [3.0, 0.0]]
        """

    def generate_plan(self, user_command):
        payload = {
            "model": self.model,
            "prompt": user_command,
            "system": self.system_prompt,
            "stream": False,
            "format": "json" 
        }
        
        try:
            response = requests.post(self.url, json=payload)
            if response.status_code == 200:
                raw_text = response.json()['response']
                parsed = json.loads(raw_text) 
                # Handle case where LLM wraps the array in an object (e.g., {"waypoints": [...]})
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

if __name__ == "__main__":
    brain = Thinker()
    command = "The robot is at [0,0]. Move to [5,0]. There is an obstacle at [2,0]."
    print("Thinking...")
    plan = brain.generate_plan(command)
    print(f"Final Waypoints: {plan}")
