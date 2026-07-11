from orchestrator_node import Thinker
from cbf_filter import Bouncer
import time

def run_pipeline(scenario_name, user_command, current_obstacles):
    print(f"\n{'='*60}")
    print(f"🚀 E2E SCENARIO: {scenario_name}")
    print(f"{'='*60}")
    
    brain = Thinker()
    safety_filter = Bouncer(obstacles=current_obstacles)
    
    print(f"🗣️  Prompt: '{user_command}'")
    print(f"📦 Obstacles: {current_obstacles}\n")

    start_time = time.time()
    raw_waypoints = brain.generate_plan(user_command)
    end_time = time.time()
    
    if not raw_waypoints:
        print("❌ LLM Failed to return a valid plan.")
        return False
        
    print(f"🧠 [Gemma-2B] Raw Plan ({round(end_time - start_time, 2)}s): {raw_waypoints}")

    safe_waypoints = safety_filter.validate_and_repair(raw_waypoints)
    
    # Check if a repair actually happened
    repaired = raw_waypoints != safe_waypoints
    if repaired:
        print(f"🛡️  [CBF Filter] Unsafe path detected! Mathematical repair applied.")
    else:
        print(f"🛡️  [CBF Filter] Path verified as safe. No repairs needed.")
        
    print(f"🏁 FINAL SAFE TRAJECTORY: {safe_waypoints}\n")
    return True

if __name__ == "__main__":
    print("Starting GEGO End-to-End Test Suite...\n")
    
    # Scenario 1: Clear Path
    run_pipeline(
        scenario_name="Clear Path (No Obstruction)",
        user_command="Generate a trajectory from [0.0, 0.0] to [2.0, 2.0]. There are no obstacles in the way. Output 3 waypoints.",
        current_obstacles=[{"x": 10.0, "y": 10.0, "radius": 0.5}] # Obstacle far away
    )
    
    time.sleep(1) # Give Ollama a second to breathe
    
    # Scenario 2: Direct Collision
    run_pipeline(
        scenario_name="Direct Collision Avoidance",
        user_command="Generate a straight line trajectory from [0.0, 0.0] to [5.0, 0.0]. The obstacle is exactly at x=2.5, y=0.0. Output waypoints every 1 meter.",
        current_obstacles=[{"x": 2.5, "y": 0.0, "radius": 0.5}]
    )
    
    time.sleep(1)
    
    # Scenario 3: Complex Multi-Waypoint
    run_pipeline(
        scenario_name="Complex Trajectory with Close Pass",
        user_command="Move from [0.0, 0.0] to [3.0, 3.0] by going through [0.0, 3.0] first. Watch out for the box at [0.0, 2.5].",
        current_obstacles=[{"x": 0.0, "y": 2.5, "radius": 0.5}]
    )
    
    print("\n✅ E2E Test Suite Complete!")
