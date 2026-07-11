# GEGO: Bot-Agnostic Safe Autonomous Middleware

**Google DeepMind Bangalore Hackathon 2026**

GEGO is a bot-agnostic middleware that enables non-experts to safely drive any ROS2 robot via natural language. It runs a multimodal Sense-Think-Filter-Act loop using a **local Gemma orchestrator** and a mathematically rigorous **Control Barrier Function (CBF)** safety layer. 

Crucially, the entire core loop is designed to run **100% offline** on edge hardware, ensuring privacy, zero-latency safety, and resilience in low-connectivity environments.

---

## 🏗️ Architecture

1.  **The Brain (Gemma):** A local LLM takes in the user's natural language command, the robot's specific physical profile (action space), and the environment state. It generates time-coated "Macro Actions" (e.g., `[v=0.2, omega=0.0, duration=5.0]`).
2.  **The Bouncer (CBF Filter):** A feed-forward kinematic simulation. Before any action is sent to the motors, the CBF plays the action forward in a physics simulation. If the proposed path intersects with a known obstacle, it intercepts the command and applies an emergency braking constraint.
3.  **The Buffer (RHC):** Safe macro-actions are unrolled into a high-frequency (e.g., 10Hz) queue. As the robot blindly executes this queue, an asynchronous thread polls Gemma for the *next* plan before the buffer runs out, ensuring perfectly smooth continuous movement despite LLM latency.
4.  **The Bus (AgenticROS):** The safe motor commands are published to the ROS2 DDS bus for execution on the physical robot or Gazebo simulation.

---

## 💻 System Requirements

To recreate these results on a new machine, ensure you meet the following requirements:

### Hardware
*   **OS:** macOS (Apple Silicon M1/M2/M3 recommended for local MLX inference) OR Ubuntu 22.04 (for native ROS2 integration).
*   **RAM:** 8GB minimum (16GB+ recommended for running Ollama + Gazebo concurrently).
*   **Storage:** ~5GB free space for LLM weights and ROS packages.

### Software
*   **Python:** `3.10` or higher.
*   **Ollama:** For local LLM inference without internet.
*   **ROS2:** `Humble` (if running the full execution stack and Gazebo).

---

## 🛠️ Installation & Setup

### 1. Install Ollama & The Brain
Download and install [Ollama](https://ollama.com/), then pull the required Gemma model:
```bash
# Start the Ollama background service
ollama serve 

# Download the lightweight Gemma 2 (2B) model (or gemma4:e4b if available)
ollama run gemma2:2b
```
*(Once the model is downloaded, type `/bye` to exit the chat prompt. The model is now on your disk).*

### 2. Setup the GEGO Environment
Clone this repository and set up the Python virtual environment for the orchestrator:
```bash
git clone https://github.com/AkshayArjun/GEGO.git
cd GEGO

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install the required HTTP library for local API calls
pip install requests
```

---

## 🚀 Running the Offline Pipeline (E2E Test)

You do not need ROS2 or Gazebo installed to verify the Brain and Safety logic. We have provided a comprehensive End-to-End (E2E) test harness that simulates a 10Hz control loop and verifies the mathematical CBF repair.

**Ensure Ollama is running (`ollama serve`), then execute:**
```bash
cd GEGO
source venv/bin/activate
python gego/main.py
```

### Expected Output
You will see three scenarios run automatically:
1.  **Clear Path:** Gemma plans a path, CBF verifies it as safe, and the RHC buffer unrolls it smoothly at 10Hz.
2.  **Impending Collision:** Gemma recklessly commands the robot to drive into an obstacle. The CBF filter detects the collision in its forward simulation and mathematically forces the velocity to `0.0` (braking).
3.  **Asynchronous Replanning:** The 10Hz output logs will show the robot continuing to move smoothly while the system triggers a background `[Brain] Replanning` call before the buffer starves.

---

## 🔌 ROS2 Integration (For Execution)
To bridge this Python pipeline to a real robot (or Gazebo):
1.  Instantiate the `GEGOPipeline` inside your ROS2 Node (`rclpy.node.Node`).
2.  Inside your ROS2 timer callback (e.g., ticking at 10Hz), call `pipeline.buffer.pop_next_command()`.
3.  Pack the returned `(v, omega)` tuple into a `geometry_msgs/msg/Twist` and publish it to `/cmd_vel`.