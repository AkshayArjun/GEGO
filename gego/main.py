from orchestrator_node import Thinker
from cbf_filter import Bouncer
import time

def run_pipeline(user_command, current_obstacles):
    print("="*50)
    print("🤖 GEGO: Local Brain Pipeline Initialization")
    print("="*50)
    
    # 1. Initialize modules
    print("[1/3] Initializing LLM Orchestrator and CBF Safety Filter...")
    brain = Thinker()
    safety_filter = Bouncer(obstacles=current_obstacles)
    
    print(f"\n🗣️  User Command: '{user_command}'")
    print(f"📦 Known Obstacles: {current_obstacles}\n")

    # 2. Get the raw plan from Gemma
    print("[2/3] Calling Local Gemma Model (Ollama)...")
    start_time = time.time()
    raw_waypoints = brain.generate_plan(user_command)
    end_time = time.time()
    
    if not raw_waypoints:
        print("❌ LLM Failed to return a valid plan. Check Ollama status.")
        return []
        
    print(f"✅ Raw LLM Plan generated in {round(end_time - start_time, 2)}s:")
    print(f"   -> {raw_waypoints}\n")

    # 3. Pass the plan through the safety filter
    print("[3/3] Feed-forwarding trajectory through CBF Safety Filter...")
    safe_waypoints = safety_filter.validate_and_repair(raw_waypoints)
    
    print("\n🏁 FINAL SAFE TRAJECTORY FOR ROBOT EXECUTION:")
    print(f"   -> {safe_waypoints}")
    print("="*50)
    
    return safe_waypoints

if __name__ == "__main__":
    # Simulate a robot environment with a single obstacle
    my_obstacles = [{"x": 2.0, "y": 0.0, "radius": 0.5}]
    command = "Generate a trajectory from [0.0, 0.0] to [4.0, 0.0]. The obstacle is at x=2.0, y=0.0."
    
    run_pipeline(command, my_obstacles)
