import time
import threading
import logging
import os
from core import RobotProfile, State, Obstacle
from orchestrator_node import LocalPlanner, CloudMultimodalPlanner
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
    def __init__(self, command: str, initial_state: State, obstacles: list, audio_path: str = None):
        self.command = command
        self.audio_path = audio_path
        self.state = initial_state
        self.obstacles = obstacles
        
        # Dual-Layer Architecture: Toggle between Cloud Voice and Offline Text
        self.use_cloud = os.environ.get("USE_CLOUD", "true").lower() == "true"
        if self.use_cloud:
            logging.info("☁️  Initializing Cloud Multimodal Planner (Voice Enabled)")
            self.planner = CloudMultimodalPlanner(TURTLEBOT)
        else:
            logging.info("🖥️  Initializing Local Offline Planner (Ollama Mode)")
            self.planner = LocalPlanner(TURTLEBOT)
            
        self.cbf = CBFFilter(TURTLEBOT, obstacles)
        self.buffer = TrajectoryBuffer(TURTLEBOT.control_rate_hz)
        
        self.is_planning = False
        self.running = True

    def _async_plan(self):
        self.is_planning = True
        logging.info("🧠 [Brain] Replanning triggered (Buffer < 5s)...")
        
        raw_macros = self.planner.generate_plan(self.command, self.state, self.obstacles, self.audio_path)
        
        if raw_macros:
            safe_macros = self.cbf.validate_and_repair(self.state, raw_macros)
            self.buffer.add_macro_actions(safe_macros)
            logging.info(f"✅ [Buffer] Added new safe actions. Buffer is now {self.buffer.remaining_seconds()}s long.")
        else:
            logging.error("❌ [Brain] Failed to generate plan. (Check API Keys if using cloud)")
            
        self.is_planning = False

    def run_control_loop(self):
        logging.info("🚀 Starting GEGO 10Hz Control Loop...")
        self._async_plan()
        
        tick = 0
        while self.running and tick < 100:
            if self.buffer.remaining_seconds() < 5.0 and not self.is_planning:
                threading.Thread(target=self._async_plan).start()
                
            v, omega = self.buffer.pop_next_command()
            self.state = self.cbf._kinematic_forward(self.state, v, omega)
            
            if tick % 10 == 0:
                logging.info(f"[Tick {tick:03d}] Robot at x:{self.state.x:.2f}, y:{self.state.y:.2f} | Executing v:{v:.2f}, w:{omega:.2f} | Buffer: {self.buffer.remaining_seconds():.1f}s")
                
            time.sleep(1.0 / TURTLEBOT.control_rate_hz)
            tick += 1
            
        logging.info("🏁 Control Loop Finished.")

if __name__ == "__main__":
    initial_state = State(0.0, 0.0, 0.0)
    obstacles = [Obstacle(3.0, 0.0, 0.5)]
    
    # You can set export USE_CLOUD=false in your terminal to fall back to the offline model
    
    pipeline = GEGOPipeline(
        command="Drive straight forward at 0.2 m/s.", 
        initial_state=initial_state, 
        obstacles=obstacles,
        audio_path=None # Replace with "command.mp3" to test native voice input
    )
    pipeline.run_control_loop()
