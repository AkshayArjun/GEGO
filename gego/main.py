import time
import threading
import logging
from core import RobotProfile, State, Obstacle
from orchestrator_node import LLMPlanner
from cbf_filter import CBFFilter
from buffer import TrajectoryBuffer

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

TURTLEBOT = RobotProfile(
    name="TurtleBot3",
    robot_type="differential_drive",
    action_space=["v", "omega"],
    control_rate_hz=10,
    description="Max v is 0.22 m/s, Max omega is 2.84 rad/s."
)

class GEGOPipeline:
    def __init__(self, command: str, initial_state: State, obstacles: list):
        self.command = command
        self.state = initial_state
        self.obstacles = obstacles
        
        self.planner = LLMPlanner(TURTLEBOT)
        self.cbf = CBFFilter(TURTLEBOT, obstacles)
        self.buffer = TrajectoryBuffer(TURTLEBOT.control_rate_hz)
        
        self.is_planning = False
        self.running = True

    def _async_plan(self):
        self.is_planning = True
        logging.info("🧠 [Brain] Replanning triggered (Buffer < 5s)...")
        
        # 1. LLM Generation
        raw_macros = self.planner.generate_plan(self.command, self.state, self.obstacles)
        
        if raw_macros:
            # 2. CBF Safety Verification
            safe_macros = self.cbf.validate_and_repair(self.state, raw_macros)
            
            # 3. Add to Unrolling Buffer
            self.buffer.add_macro_actions(safe_macros)
            logging.info(f"✅ [Buffer] Added new safe actions. Buffer is now {self.buffer.remaining_seconds()}s long.")
        else:
            logging.error("❌ [Brain] Failed to generate plan.")
            
        self.is_planning = False

    def run_control_loop(self):
        logging.info("🚀 Starting GEGO 10Hz Control Loop...")
        
        # Initial Plan
        self._async_plan()
        
        tick = 0
        while self.running and tick < 100: # Run for 10 simulated seconds (100 ticks)
            # Check if we need to replenish the buffer (Receding Horizon Control)
            if self.buffer.remaining_seconds() < 5.0 and not self.is_planning:
                threading.Thread(target=self._async_plan).start()
                
            # Pop the next 10Hz motor command
            v, omega = self.buffer.pop_next_command()
            
            # Update physical state (Simulating the robot actually moving)
            # In real life, ROS Odometry provides this.
            self.state = self.cbf._kinematic_forward(self.state, v, omega)
            
            if tick % 10 == 0: # Print every 1 simulated second
                logging.info(f"[Tick {tick:03d}] Robot at x:{self.state.x:.2f}, y:{self.state.y:.2f} | Executing v:{v:.2f}, w:{omega:.2f} | Buffer: {self.buffer.remaining_seconds():.1f}s")
                
            time.sleep(1.0 / TURTLEBOT.control_rate_hz) # 10Hz strict loop
            tick += 1
            
        logging.info("🏁 Control Loop Finished.")

if __name__ == "__main__":
    initial_state = State(0.0, 0.0, 0.0)
    obstacles = [Obstacle(3.0, 0.0, 0.5)] # Obstacle 3 meters dead ahead
    
    pipeline = GEGOPipeline("Drive straight forward at 0.2 m/s.", initial_state, obstacles)
    pipeline.run_control_loop()
