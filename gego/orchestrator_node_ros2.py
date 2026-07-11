import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray, Pose
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Float32MultiArray
from rclpy.qos import qos_profile_sensor_data

import json
import requests
import threading
import os
import re

class GEGOOrchestrator(Node):
    def __init__(self):
        super().__init__('gego_orchestrator')
        
        self.api_key = os.environ.get("GEMINI_API_KEY")
        self.control_mode = os.environ.get("CONTROL_MODE", "POSITION").upper()
        
        if self.api_key:
            self.get_logger().info("🔑 GEMINI_API_KEY detected. Using Google Gemini Cloud API (Online Mode).")
            self.mode = "GEMINI_CLOUD"
        else:
            self.get_logger().warn("⚠️ No GEMINI_API_KEY detected. Falling back to Mock Planner (Offline Demo Mode).")
            self.mode = "MOCK"
            
        self.get_logger().info(f"⚙️ Operating in {self.control_mode} control mode.")
            
        # State
        self.robot_state = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self.latest_cbf_status = "CLEAR"
        self.latest_cbf_message = ""
        self.obstacle_state = None
        self.is_planning = False
        
        # ROS 2 Interfaces
        if self.control_mode == "POSITION":
            self.cmd_pub = self.create_publisher(PoseArray, 'gego/target_waypoints', 10)
        else:
            self.cmd_pub = self.create_publisher(Float32MultiArray, 'gego/action_chunks', 10)
        
        self.odom_sub = self.create_subscription(
            Odometry, 'odom', self.odom_callback, qos_profile_sensor_data
        )
        
        self.cbf_status_sub = self.create_subscription(
            String, 'gego/cbf_status', self.cbf_status_callback, 10
        )
        
        self.voice_sub = self.create_subscription(
            String, 'gego/voice_command', self.voice_callback, 10
        )
        
        self.input_thread = threading.Thread(target=self.terminal_input_loop, daemon=True)
        self.input_thread.start()
        
        self.get_logger().info("🧠 GEGO Orchestrator Online. Waiting for commands.")

    def voice_callback(self, msg):
        self.get_logger().info(f"🎤 Voice/GUI Command received: {msg.data}")
        self.trigger_replan(msg.data)

    def odom_callback(self, msg):
        self.robot_state["x"] = msg.pose.pose.position.x
        self.robot_state["y"] = msg.pose.pose.position.y
        self.robot_state["yaw"] = 0.0 

    def cbf_status_callback(self, msg):
        try:
            data = json.loads(msg.data)
            self.latest_cbf_status = data.get("status", "UNKNOWN")
            self.latest_cbf_message = data.get("message", "")
            
            if self.latest_cbf_status == "HARD_HALT":
                self.obstacle_state = data.get("obstacle_state")
                self.get_logger().warn(f"🛑 CBF HARD HALT: {self.latest_cbf_message}")
                self.trigger_replan("Safety filter triggered a hard halt. Obstacle detected.")
            elif self.latest_cbf_status == "SUCCESS":
                self.get_logger().info("✅ Goal Reached / Trajectory Complete.")
                
        except json.JSONDecodeError:
            self.get_logger().error("Failed to parse CBF status JSON.")

    def terminal_input_loop(self):
        while rclpy.ok():
            try:
                command = input("\n[GEGO Operator] Enter command: ")
                if command.strip():
                    self.trigger_replan(command)
            except EOFError:
                break

    def trigger_replan(self, command):
        if self.is_planning:
            self.get_logger().warn("Already planning. Ignoring new request.")
            return
            
        self.is_planning = True
        self.get_logger().info("Thinking...")
        threading.Thread(target=self.generate_trajectory, args=(command,)).start()

    def generate_trajectory(self, command):
        if self.mode == "MOCK":
            self.run_mock_planner(command)
        else:
            self.call_gemini_api(command)

    def run_mock_planner(self, command):
        self.get_logger().info("🎲 Running Mock Planner...")
        waypoints = []
        action_chunks = []
        feedback = "Executing mock command."
        
        cmd = command.lower()
        curr_x = self.robot_state["x"]
        curr_y = self.robot_state["y"]
        
        forward_match = re.search(r'(?:forward|straight|move|go)\s+([0-9.]+)', cmd)
        goto_match = re.search(r'(?:go to|target)\s+([0-9.-]+)\s+([0-9.-]+)', cmd)
        evasive_match = "safety filter" in cmd or "obstacle" in cmd or "halt" in cmd
        
        if evasive_match:
            feedback = "Obstacle detected ahead! Re-routing..."
            waypoints = [[curr_x, curr_y + 0.8], [curr_x + 1.2, curr_y + 0.8], [curr_x + 1.5, curr_y]]
            action_chunks = [[0.0, 0.4, 2.0], [0.2, 0.0, 5.0], [0.0, -0.4, 2.0], [0.2, 0.0, 3.0]]
        elif goto_match:
            target_x = float(goto_match.group(1))
            target_y = float(goto_match.group(2))
            feedback = f"Routing directly to coordinates [{target_x}, {target_y}]."
            for i in range(1, 5):
                ratio = i / 4.0
                waypoints.append([curr_x + (target_x - curr_x) * ratio, curr_y + (target_y - curr_y) * ratio])
            action_chunks = [[0.2, 0.0, 10.0]] # Mock approx
        elif forward_match:
            dist = float(forward_match.group(1))
            feedback = f"Driving forward {dist} meters."
            for i in range(1, 5):
                ratio = i / 4.0
                waypoints.append([curr_x + dist * ratio, curr_y])
            action_chunks = [[0.2, 0.0, dist/0.2]]
        else:
            feedback = "Defaulting to drive forward 1.5 meters."
            waypoints = [[curr_x + 1.5 * ratio, curr_y] for ratio in [0.25, 0.5, 0.75, 1.0]]
            action_chunks = [[0.2, 0.0, 1.5/0.2]]
                
        self.get_logger().info(f"🤖 [Mock Feedback]: {feedback}")
        
        if self.control_mode == "POSITION" and waypoints:
            self.publish_waypoints(waypoints)
        elif self.control_mode == "VELOCITY" and action_chunks:
            self.publish_action_chunks(action_chunks)
            
        self.is_planning = False

    def call_gemini_api(self, command):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemma-4-26b-a4b-it:generateContent?key={self.api_key}"
        
        if self.control_mode == "POSITION":
            output_format = """
          "trajectory_waypoints": [
            [x1, y1],
            [x2, y2]
          ],"""
            example_output = """
          "trajectory_waypoints": [[0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]],"""
        else:
            output_format = """
          "action_chunks": [
            [v1, omega1, duration1_sec],
            [v2, omega2, duration2_sec]
          ],"""
            example_output = """
          "action_chunks": [[0.2, 0.0, 5.0], [0.0, 0.5, 2.0]],"""
          
        system_prompt = f"""
        You are the Core Cognitive Orchestrator for a ROS2-controlled mobile base.
        Your role is to translate human intents into actionable, safe trajectories.
        
        CRITICAL INSTRUCTION: You MUST output ONLY a valid JSON object. No markdown, no bullet points, no reasoning trace. Do not output a reasoning_trace field.
        Start your response with {{ and end with }}.
        
        Schema Template:
        {{
          "status": "PLANNING | HALTED", {output_format}
          "operator_feedback": "Natural language feedback for the human."
        }}
        
        Example Output:
        {{
          "status": "PLANNING", {example_output}
          "operator_feedback": "Moving forward 2 meters."
        }}
        """
        
        prompt = f"""
        System instructions: {system_prompt}
        
        User Command/Event: {command}
        Robot State: {json.dumps(self.robot_state)}
        CBF Status: {self.latest_cbf_status}
        Obstacle State: {json.dumps(self.obstacle_state)}
        """
        
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}
        }
        
        try:
            headers = {'Content-Type': 'application/json'}
            response = requests.post(url, json=payload, headers=headers)
            
            if response.status_code == 200:
                result = response.json()
                text_response = result['candidates'][0]['content']['parts'][0]['text']
                
                # Robust JSON Extraction: Find the last JSON block that contains 'status'
                blocks = []
                depth = 0
                start = -1
                for i, char in enumerate(text_response):
                    if char == '{':
                        if depth == 0:
                            start = i
                        depth += 1
                    elif char == '}':
                        depth -= 1
                        if depth == 0 and start != -1:
                            blocks.append(text_response[start:i+1])
                
                extracted_json = None
                for block in reversed(blocks):
                    if '"status"' in block:
                        extracted_json = block
                        break
                
                if extracted_json is None:
                    raise ValueError("No complete JSON object with 'status' key found in the model's response.")
                
                self.get_logger().info(f"Parsed JSON String: {extracted_json}")
                
                parsed = json.loads(extracted_json)
                self.get_logger().info(f"🤖 [Gemini Feedback]: {parsed.get('operator_feedback', '')}")
                
                if parsed.get("status") == "PLANNING":
                    if self.control_mode == "POSITION":
                        waypoints = parsed.get("trajectory_waypoints", [])
                        if waypoints:
                            self.publish_waypoints(waypoints)
                    elif self.control_mode == "VELOCITY":
                        chunks = parsed.get("action_chunks", [])
                        if chunks:
                            self.publish_action_chunks(chunks)
            else:
                self.get_logger().error(f"Gemini API Error: {response.status_code} - {response.text}")
                
        except Exception as e:
            self.get_logger().error(f"Gemini API Call failed: {e}")
            
        finally:
            self.is_planning = False
            self.obstacle_state = None

    def publish_waypoints(self, waypoints_list):
        msg = PoseArray()
        msg.header.frame_id = "odom"
        msg.header.stamp = self.get_clock().now().to_msg()
        for wp in waypoints_list:
            if len(wp) >= 2:
                pose = Pose()
                pose.position.x = float(wp[0])
                pose.position.y = float(wp[1])
                msg.poses.append(pose)
        self.cmd_pub.publish(msg)
        self.get_logger().info(f"🚀 Dispatched {len(msg.poses)} position waypoints.")

    def publish_action_chunks(self, chunks):
        msg = Float32MultiArray()
        flat_data = []
        for chunk in chunks:
            if len(chunk) >= 3:
                flat_data.extend([float(chunk[0]), float(chunk[1]), float(chunk[2])])
        msg.data = flat_data
        self.cmd_pub.publish(msg)
        self.get_logger().info(f"🚀 Dispatched {len(chunks)} velocity action chunks.")

def main(args=None):
    rclpy.init(args=args)
    node = GEGOOrchestrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
