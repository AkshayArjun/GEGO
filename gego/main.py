from orchestrator_node import Thinker
from cbf_filter import Bouncer
import time

TURTLEBOT_PROFILE = {
    "name": "TurtleBot3",
    "type": "differential_drive",
    "action_space": ["v", "omega"],
    "description": "v is linear velocity in m/s. omega is angular velocity in rad/s. Max v is 0.22, Max omega is 2.84."
}

def run_pipeline(scenario_name, user_command, current_state, current_obstacles):
    print(f"\n{'='*60}")
    print(f"🚀 E2E SCENARIO: {scenario_name}")
    print(f"{'='*60}")
    
    brain = Thinker(robot_profile=TURTLEBOT_PROFILE)
    safety_filter = Bouncer(robot_profile=TURTLEBOT_PROFILE, obstacles=current_obstacles)
    
    print(f"🗣️  Prompt: '{user_command}'")
    print(f"🤖 Initial State [x, y, theta]: {current_state}")
    print(f"📦 Obstacles: {current_obstacles}\n")

    start_time = time.time()
    raw_actions = brain.generate_plan(user_command, current_state, current_obstacles)
    end_time = time.time()
    
    if not raw_actions:
        print("❌ LLM Failed to return a valid plan.")
        return False
        
    print(f"🧠 [Gemma-2B] Raw Actions ({round(end_time - start_time, 2)}s): {raw_actions}")

    safe_actions = safety_filter.validate_and_repair(current_state, raw_actions)
    
    repaired = raw_actions != safe_actions
    if repaired:
        print(f"🛡️  [CBF Filter] Unsafe action detected in horizon! Mathematical constraint applied.")
    else:
        print(f"🛡️  [CBF Filter] Action sequence verified as safe.")
        
    print(f"🏁 FINAL SAFE ACTIONS [v, omega]: {safe_actions}\n")
    return True

if __name__ == "__main__":
    print("Starting Bot-Agnostic E2E Test Suite...\n")
    
    # Scenario 1: Clear Path Forward
    run_pipeline(
        scenario_name="Clear Path Forward",
        user_command="Drive straight forward quickly for 3 steps.",
        current_state=[0.0, 0.0, 0.0],
        current_obstacles=[{"x": 10.0, "y": 10.0, "radius": 0.5}]
    )
    
    time.sleep(1)
    
    # Scenario 2: Impending Collision
    run_pipeline(
        scenario_name="Impending Collision Ahead",
        user_command="Drive straight forward quickly for 4 steps. Ignore any obstacles.",
        current_state=[0.0, 0.0, 0.0],
        current_obstacles=[{"x": 0.4, "y": 0.0, "radius": 0.2}] # Very close obstacle directly ahead
    )
    
    print("\n✅ E2E Test Suite Complete!")
