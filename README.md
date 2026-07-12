<!-- mascot: a cartoon GECKO in Gemma/Gemini/Google colours (blue→purple→pink gradient
     skin, cheeky grin, one hand waving). GeGo = "GemmaGO", and it sounds like "gecko". -->

<p align="center">
  <img src="media/banner.jpg" alt="GEGO — GemmaGO: talk to your robot, it stays safe" width="100%">
</p>

<p align="center"><b>GemmaGO 🦎 — small brain. big impact. zero bumps.</b><br>
<i>(yes, it's pronounced like "gecko" — that's the mascot)</i></p>

---

## What is GEGO?

GEGO is a **plug-and-play brain-pack for robots** 🦎 — like a gecko, it clips onto *any* ROS 2
robot and, once attached, that robot inherits **voice control** and **formal safety** with no
per-robot tuning. A **non-expert can then drive it just by talking to it** — in English, Hindi,
or whatever they speak — and it stays safe while doing it. The robotics expertise is built in.

It runs a full **sense → think → act** loop **on-device and offline**:

- a **local multimodal LLM (Gemma)** is the *mind* — it sees, converses, and decides **what** to do,
- a **formal safety controller (Spatiotemporal Tubes)** is the *nervous system* — it decides **how**
  to move and **guarantees** the robot avoids obstacles.

The guiding principle is **"the LLM never touches geometry."** A 4-billion-parameter model is great at
language and lousy at metric math — so everything metric (obstacle distances, goal positions, the
motion itself) is computed by deterministic code, and Gemma only does what it's good at: understand,
talk, and choose.

<p align="center">
  <img src="media/gego_run.png" alt="GEGO driving TurtleBot3 toward a cone, tracked by the Spatiotemporal Tube controller" width="90%">
</p>

<p align="center">
  <video src="media/gego_cone_final.mp4" controls width="90%">
    Your viewer doesn't render inline video — watch it directly:
    <a href="media/gego_cone_final.mp4">media/gego_cone_final.mp4</a>
  </video>
</p>
<p align="center"><i>🎥 GEGO finds and drives to the cone on a typed command, live in Gazebo — <a href="media/gego_cone_final.mp4">watch the clip</a>.
(this demo is text-mode by choice; voice in/out works the same way — see 🔊 <a href="#features">Features</a>.)</i></p>

---

## How it works (the big picture)

```
            ┌──────────────────────────────────────────────────────────────┐
   voice /  │  🗣️  OPERATOR   "go to the cone",  "what do you see?"          │
   text ───▶│      (browser GUI over rosbridge, or offline Whisper mic)     │
            └───────────────────────────────┬──────────────────────────────┘
                                            │ /gego/user_command
                                            ▼
   ╔══════════════════════════════════════════════════════════════════════════╗
   ║  🧠  GEMMA ORCHESTRATOR  — the mind (local Gemma via Ollama)              ║
   ║                                                                          ║
   ║   ┌── WORLD MODEL ──────────┐  grounded belief, built by CODE:           ║
   ║   │ pose  ← odometry        │   lidar = geometry (authoritative)         ║
   ║   │ free/obstacles ← lidar  │   camera = what objects are (shape)        ║
   ║   │ objects ← camera+lidar  │   → Gemma reads FACTS, never raw pixels    ║
   ║   └─────────────────────────┘                                            ║
   ║   ┌── KNOWLEDGE BIBLE ──┐  ┌── CONVERSATION MEMORY ──┐                    ║
   ║   │ sensors/motion/     │  │ rolling recent turns    │                   ║
   ║   │ planning/strategies │  │ (task continuity)       │                   ║
   ║   └─────────────────────┘  └─────────────────────────┘                   ║
   ║                                                                          ║
   ║   intents:  CHAT · PLAN · SEARCH · ASK · REMEMBER · HALT                 ║
   ║   PLAN output = a DIRECTION (not coordinates) → code makes the goal      ║
   ╚═══════════════════════════════════╤══════════════════════════════════════╝
                │ /gego/operator_feedback (speech)   │ /gego/trajectory + /gego/target
                ▼ (spoken via Piper / browser TTS)   ▼
   ╔══════════════════════════════════════════════════════════════════════════╗
   ║  🦿  STT CONTROLLER  — the nervous system (real-time Spatiotemporal Tube) ║
   ║   Catmull-Rom spline through the goals · tube reach-avoid control law ·   ║
   ║   diff-drive (v,ω) mapping · slew-limited, smooth · motion-based STUCK    ║
   ╚═══════════════════════════════════╤══════════════════════════════════════╝
                                        │ /cmd_vel
                                        ▼
   ╔══════════════════════════════════════════════════════════════════════════╗
   ║  🤖  ROBOT / GAZEBO   (TurtleBot3 Waffle)                                 ║
   ║      publishes: /odom · /scan (lidar) · /camera/image_raw                 ║
   ╚═══════════════════════════════════╤══════════════════════════════════════╝
                    /odom /scan /camera │  (sensors flow back up to the mind)
                                        └──────────────▶ WORLD MODEL
```

**The loop:** you speak → the world model grounds the scene from the sensors → Gemma decides an
intent and (if moving) a *direction* → code turns that into a lidar-grounded goal point → the STT
controller drives there, provably avoiding obstacles → Gemma talks back. If it gets genuinely stuck
or can't identify a target, it **asks you**.

---

## Features

- 🧠 **On-device brain** — Gemma runs locally via [Ollama](https://ollama.com); no cloud, no API keys.
- 🛡️ **Formal safety** — motion is governed by a **Spatiotemporal Tube** controller with reach-avoid
  guarantees, not by trusting the LLM.
- 🗺️ **World model** — a deterministic, grounded belief of the surroundings (lidar = geometry,
  camera = semantics). The LLM reasons over *facts*, so it can't hallucinate a wall.
- 🧭 **Geometry-free LLM** — Gemma outputs a *direction / target*, never coordinates; a spline
  generator + the controller do all the metric work.
- 💬 **Conversational** — ask "what do you see?", give multi-step tasks, correct it mid-task; it
  remembers the recent conversation and can **look around** for things it can't see.
- 🌍 **Multilingual** — understands any language in; replies (and speaks) in a language you choose
  (English / हिन्दी …). Input is language-agnostic.
- 🔊 **Fully-offline voice** (optional) — [Whisper](https://github.com/SYSTRAN/faster-whisper) ears +
  [Piper](https://github.com/rhasspy/piper) voice, no internet.
- 📖 **Editable knowledge base** — a "bible" of markdown files the brain reads, plus a `REMEMBER`
  action for session-scoped facts.
- 🖥️ **Mission-control GUI** — a mobile-first web dashboard (camera feed, tactical radar,
  conversation, telemetry, HALT, language toggle).
- 🎲 **Model-agnostic + a no-LLM fallback** — swap the brain model with one flag; a heuristic planner
  keeps the robot drivable even with no model at all.

---

## Package layout

```
gego/
├── gego/
│   ├── gemma_orchestrator_node.py   # 🧠 the mind: perception→intent→goal, converse, memory
│   ├── world_model.py               # grounded belief (pose/lidar/objects) + goal-from-direction
│   ├── context_builder.py           # knowledge bible loader + rolling conversation memory
│   ├── stt_controller_node.py       # 🦿 the nervous system: STT reflex loop → /cmd_vel
│   ├── stt_core.py                  # Spatiotemporal-Tube control math (ported, diff-drive)
│   ├── trajectory.py               # centripetal Catmull-Rom spline through the goals
│   ├── obstacle_from_scan.py       # lidar scan → obstacle balls (odom frame)
│   ├── mock_planner.py             # heuristic no-LLM fallback planner
│   ├── asr_node.py                 # offline speech-to-text (Whisper)
│   └── tts_node.py                 # offline text-to-speech (Piper)
├── knowledge/                      # the "bible": knowledge/sensors/motion/planning/strategies .md
├── gui/                            # mission-control web dashboard (index.html) + Stitch prompt
├── launch/
│   ├── gego.launch.py              # one-command launch (brain + controller + GUI + voice)
│   └── web.launch.py               # rosbridge + camera stream + GUI page server
├── Modelfile                       # bakes the system prompt into a `gego-brain` Ollama model
└── DESIGN_v2.md                    # architecture design notes
```

---

## Installation

### Requirements
- **Ubuntu 22.04** + **ROS 2 Humble**
- **TurtleBot3** simulation packages (`turtlebot3`, `turtlebot3_simulations`) + Gazebo
- **[Ollama](https://ollama.com)** for the local model
- Python 3.10, a machine with ~4 GB VRAM or a decent CPU (Gemma runs partly on CPU on small GPUs)

### 1. The brain (Ollama + a model)
```bash
# install ollama, then pull a multimodal model
ollama pull gemma3:4b            # default brain (text + vision)
# optional: bake the system prompt + low temperature into a derived model
cd ~/gego_ws/src/gego && ollama create gego-brain -f Modelfile
```

### 2. ROS 2 deps
```bash
sudo apt install ros-humble-rosbridge-suite ros-humble-web-video-server
python3 -m pip install "numpy<2" requests            # numpy<2 for cv_bridge on Humble
```

### 3. Optional: offline voice
```bash
sudo apt install libportaudio2
python3 -m pip install faster-whisper piper-tts sounddevice
# a Piper voice (both files), e.g. English:
mkdir -p ~/piper_voices && cd ~/piper_voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json
# (Hindi voice: .../hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx[.json])
```

### 4. Build
```bash
cd ~/gego_ws
colcon build --packages-select gego
source install/setup.bash
```

---

## Running it

**Terminal 1 — the robot (Gazebo):**
```bash
export TURTLEBOT3_MODEL=waffle
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
```

**Terminal 2 — GEGO (brain + controller + web GUI, all in one):**
```bash
ros2 launch gego gego.launch.py
```

Then open **http://localhost:8000** and talk to it. That's it.

### Handy launch options
| Arg | Default | What it does |
|-----|---------|--------------|
| `lang:=en\|hi` | `en` | reply language + matching offline voice |
| `gui:=true\|false` | `true` | web dashboard stack (rosbridge + camera + page) |
| `voice:=true\|false` | `false` | offline Whisper mic + Piper speaker |
| `model:=` | `gemma3:4b` | Ollama brain model (`gego-brain`, `qwen2.5-vl:3b`, …) |
| `planner:=auto\|gemma\|mock` | `auto` | brain vs. no-LLM heuristic |

```bash
# fully offline, Hindi voice loop:
ros2 launch gego gego.launch.py lang:=hi voice:=true \
  voice_model:=~/piper_voices/hi_IN-pratham-medium.onnx
# headless, no LLM (test the safety controller alone):
ros2 launch gego gego.launch.py gui:=false planner:=mock
```

### Try saying / typing
- *"what do you see?"* — grounded scene description (from lidar + camera).
- *"go to the cylinder"* / *"go left"* — it plans a direction and drives there, safely.
- *"look around for a cone"* — it rotates and scans until it finds one, or asks you.
- *"remember the exit is behind me"* — session memory.
- *"stop"* — immediate HALT.

---

## How the "no geometry in the LLM" idea plays out

| Job | Who does it |
|---|---|
| Understand the command, converse, choose intent | **Gemma** (language) |
| Recognise *what* objects are (shape) | **Gemma** (camera) |
| *Where* things are / how far / free space | **Lidar** → world model (authoritative) |
| Turn a chosen direction into a goal **point** | **Code** (`world_model.goal_from_direction`) |
| Smooth path through goals | **Code** (Catmull-Rom spline) |
| Actually move + avoid obstacles safely | **STT controller** (reach-avoid tubes) |

This split is what lets a small local model drive a real robot reliably.

---

## References & credits

- **Spatiotemporal Tubes** — R. Das, S. Upadhyay, P. Jagtap, *"Real-Time Spatiotemporal Tubes for
  Dynamic Unsafe Sets"*, arXiv:2512.06151 (2025). The safety-controller framework.
- **`geom_dstt` / STT-for-diff-drive** — the real-time STT control pipeline our controller is ported
  from (current research work; repo to be made public — the reference will be linked here once it is).
- **Gemma** — Google DeepMind's open multimodal model, run locally via **[Ollama](https://ollama.com)**.
- **Whisper** ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)) and
  **[Piper](https://github.com/rhasspy/piper)** — offline speech in / out.
- **ROS 2 Humble**, **TurtleBot3**, **Gazebo**, **rosbridge_suite**, **web_video_server**.

Built for the **Google DeepMind Bangalore Hackathon 2026**, and refined since.

---

<p align="center"><i>🦎 GeGo — sticks to any robot, dodges every wall.</i></p>
