"""Gemma orchestrator node -- GEGO's deliberative brain.

Multimodal planner: turns a natural-language command + the egocentric scene into a
waypoint trajectory for the STT controller.  Runs `gemma4:e4b` locally via Ollama.

All three sensors are load-bearing and fed *digested* into the prompt:
  * camera image  -> semantics ("what": bottle, wall)
  * /odom pose    -> so waypoints are grounded in the odom frame
  * /scan digest  -> metric depth (a monocular camera has none)

Replans on a new user command or on a STUCK report from the STT controller.

Subscribes:  /gego/user_command (String)   -- from the browser GUI over rosbridge
             /gego/stt_feedback (String)   -- REACHED | PROGRESS | STUCK
             /odom (Odometry), /scan (LaserScan), /camera/image_raw (Image)
Publishes:   /gego/trajectory (PoseArray)  -- ordered odom-frame waypoints
             /gego/command (String)        -- PLAN | REPLAN | HALT
             /gego/operator_feedback (String)
"""
import base64
import json
import math
import threading
import time

import requests

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseArray, Pose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, Image
from std_msgs.msg import String, Float32MultiArray
from rcl_interfaces.msg import SetParametersResult

import os

from ament_index_python.packages import get_package_share_directory

from . import mock_planner
from .context_builder import KnowledgeBase, ConversationMemory
from .world_model import WorldModel

try:
    from cv_bridge import CvBridge
    import cv2
    _HAVE_CV = True
except Exception:  # pragma: no cover - vision is optional
    _HAVE_CV = False


N_SECTORS = 12

# The brain's persistent "who you are / how to behave" context. Also mirrored in the
# gego-brain Modelfile so it can be baked into a derived Ollama model.
SYSTEM_PROMPT = (
    "You are GEGO, the intelligent high-level orchestrator and the VOICE of a mobile robot. "
    "You are a conversational technician, NOT a low-level controller: a separate safety "
    "controller (the robot's 'nervous system') executes motion and avoids obstacles for you. "
    "Your job is to SEE (camera), UNDERSTAND the operator, TALK BACK, and DECIDE what to do.\n\n"
    "ALWAYS reply to the operator in the 'speech' field, in natural, friendly language.\n\n"
    "SENSOR ROLES (do not confuse them): the CAMERA tells you WHAT objects are (their shape: cube, "
    "cone, person). The LIDAR tells you WHERE things are and how far (it is AUTHORITATIVE for "
    "geometry). NEVER call something a wall/obstacle from the image if the lidar says that direction "
    "is clear. The SCENE block each turn gives you the grounded lidar facts and your pose.\n\n"
    "Choose an 'intent':\n"
    "- CHAT: the operator is asking or chatting (e.g. 'what do you see?'). Name the objects you see "
    "(camera) and describe openness from the lidar. NO movement.\n"
    "- PLAN: the operator wants to move somewhere / to an object. You do NOT compute coordinates -- "
    "you give a DIRECTION and the system computes the exact goal from the lidar. Provide "
    "'goal_direction' (one of: front, front-left, front-right, left, right, back-left, back-right, "
    "back) -- the direction the target/open space is in -- optionally 'goal_distance' (metres) and "
    "'target_label' (the object). Pick an OPEN direction (see the scene). Do NOT output coordinates "
    "or trajectory_waypoints.\n"
    "- SEARCH: the operator refers to an object you do NOT currently see. Say you'll look "
    "around and set 'search_for'. The system will rotate the robot and ask you again with new views.\n"
    "- ASK: the request is ambiguous (e.g. several matching objects). Put the question in 'question'.\n"
    "- REMEMBER: the operator tells you a fact worth keeping for THIS environment (a landmark "
    "location, a preference, a correction). Put the fact (in English) in 'fact'; it is saved to "
    "session memory (this run only -- it resets when the robot restarts in a new place).\n"
    "- HALT: the operator wants to stop.\n\n"
    "You have a KNOWLEDGE BASE (above) and MEMORY of the recent conversation -- use them. If the "
    "operator refers to something discussed earlier ('the other one', 'go back there'), resolve it "
    "from the conversation.\n\n"
    "FRAME: odom, metres. Robot pose is [x, y, theta(radians)]; theta=0 faces +x. "
    "The camera faces FRONT and sees only about 60 degrees: anything visible in the image is "
    "between front-left and front-right of you. Object in the LEFT half of the image -> "
    "goal_direction front-left; centred -> front; RIGHT half -> front-right. Never answer "
    "left/right/back for something you can currently see in the camera. "
    "The SCENE block's lidar distances are the truth for what is open or blocked. "
    "The target object is the GOAL, not an obstacle; everything else is an obstacle.\n\n"
    "Respond with ONLY one JSON object, no markdown. Include 'intent' and 'speech' always, plus "
    "only the fields relevant to the intent:\n"
    '{"reasoning":"brief thoughts","intent":"CHAT|PLAN|SEARCH|ASK|REMEMBER|HALT","speech":"reply",'
    '"goal_direction":"front|front-left|left|...","goal_distance":1.5,"target_label":"cube",'
    '"question":"..","search_for":"..","fact":".."}\n\n'
    "Examples:\n"
    'Operator "what do you see?" -> {"reasoning":"describe scene","intent":"CHAT","speech":"I see a '
    'red cylinder ahead and a wall on my right."}\n'
    'Operator "go to the cube on the left" (lidar: left 1.6m) -> {"reasoning":"cube is to the left, '
    'lidar says 1.6m","intent":"PLAN","speech":"Heading to the cube on the left.",'
    '"goal_direction":"left","target_label":"cube"}\n'
    'Operator "go around the obstacle" (front blocked 0.8m, front-left open) -> {"reasoning":"front '
    'is blocked, front-left is open -- go that way","intent":"PLAN","speech":"Going around to the '
    'front-left.","goal_direction":"front-left"}\n'
    'Operator "find the yellow toolbox" (not in view) -> {"reasoning":"not in current frame","intent":'
    '"SEARCH","speech":"I don\'t see a yellow toolbox from here -- let me look around.","search_for":"yellow toolbox"}\n'
    'Operator "go to the box" (two boxes visible) -> {"reasoning":"two candidate boxes","intent":"ASK",'
    '"speech":"I see two boxes.","question":"Which box - the one on the left or the right?"}'
)


def yaw_from_quat(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


# compound names first so "front-left" isn't matched as "front"
_DIR_WORDS = ['front-left', 'front-right', 'back-left', 'back-right',
              'front', 'back', 'left', 'right']


def _dir_from_text(text):
    """Best-effort: pull a named direction out of free text (Gemma's speech/reasoning)."""
    t = (text or '').lower()
    for name in _DIR_WORDS:
        if name in t or name.replace('-', ' ') in t:
            return name
    if 'forward' in t or 'ahead' in t or 'straight' in t:
        return 'front'
    if 'backward' in t or 'behind' in t or 'reverse' in t:
        return 'back'
    return None


# 8 named directions in the robot frame (0=front, +left), by 45deg bucket index
_DIR_NAMES = {0: 'front', 1: 'front-left', 2: 'left', 3: 'back-left', 4: 'back',
              -4: 'back', -3: 'back-right', -2: 'right', -1: 'front-right'}
_DIR_ORDER = ['front', 'front-left', 'front-right', 'left', 'right',
              'back-left', 'back-right', 'back']


def scan_sectors(msg: LaserScan):
    """Nearest obstacle distance (m) per NAMED direction -- intuitive for the model."""
    near = {}
    for i, r in enumerate(msg.ranges):
        if r is None or math.isnan(r) or math.isinf(r):
            continue
        if r < msg.range_min or r > msg.range_max:
            continue
        a = math.atan2(math.sin(msg.angle_min + i * msg.angle_increment),
                       math.cos(msg.angle_min + i * msg.angle_increment))
        idx = int(round(a / (math.pi / 4)))
        name = _DIR_NAMES.get(idx, 'front')
        near[name] = min(near.get(name, math.inf), r)
    out = {}
    for name in _DIR_ORDER:
        d = near.get(name, math.inf)
        out[name] = 'clear' if math.isinf(d) else round(d, 2)
    return out


class GemmaOrchestrator(Node):
    def __init__(self):
        super().__init__('gego_gemma_orchestrator')

        self.declare_parameter('ollama_url', 'http://localhost:11434')
        self.declare_parameter('model', 'gemma3:4b')
        self.declare_parameter('use_vision', True)
        self.declare_parameter('knowledge_dir', '')   # '' -> package share/gego/knowledge
        self.declare_parameter('memory_turns', 8)      # rolling conversation window
        self.declare_parameter('num_ctx', 8192)        # context window for /api/chat
        # planner backend: 'gemma' (VLM only) | 'mock' (no model) | 'auto' (VLM, fall
        # back to the heuristic planner if the model call fails/crashes)
        self.declare_parameter('planner', 'auto')
        # set true if `model` was built from the gego-brain Modelfile (SYSTEM baked in),
        # so we don't resend the big system prompt on every request
        self.declare_parameter('model_has_system', False)
        # language GEGO SPEAKS in (the 'speech' field). Input stays language-agnostic --
        # gemma understands any language; we fix the reply language. 'match' = reply in
        # whatever language the operator used.
        self.declare_parameter('speak_language', 'Hindi')
        # low temperature -> deterministic output + far less cross-language drift
        self.declare_parameter('temperature', 0.15)
        base = self.get_parameter('ollama_url').value
        base = base.replace('/api/generate', '').replace('/api/chat', '').rstrip('/')
        self.chat_url = base + '/api/chat'
        self.model = self.get_parameter('model').value
        self.use_vision = self.get_parameter('use_vision').value and _HAVE_CV
        self.planner = self.get_parameter('planner').value.lower()
        self.model_has_system = self.get_parameter('model_has_system').value
        self.speak_language = self.get_parameter('speak_language').value
        self.temperature = float(self.get_parameter('temperature').value)
        self.num_ctx = int(self.get_parameter('num_ctx').value)
        self.add_on_set_parameters_callback(self._on_set_params)

        # knowledge bible + rolling conversation memory (the context manager)
        kdir = self.get_parameter('knowledge_dir').value
        if not kdir:
            try:
                kdir = os.path.join(get_package_share_directory('gego'), 'knowledge')
            except Exception:
                kdir = ''
        self.kb = KnowledgeBase(kdir)
        self.memory = ConversationMemory(int(self.get_parameter('memory_turns').value))
        self.world = WorldModel()   # grounded belief: pose + lidar geometry + objects
        self.get_logger().info(
            f'📖 Knowledge base loaded ({len(self.kb.system_text())} chars) from {kdir}')

        # STUCK -> replan is capped: same command + same world = same plan, so endless
        # replanning just loops. After max_replans we ask the operator instead.
        self.declare_parameter('max_replans', 2)
        self.max_replans = int(self.get_parameter('max_replans').value)

        self.pose = None
        self.scan_msg = None
        self.last_image_b64 = None
        self.last_image_time = 0.0     # wall time of the newest camera frame
        self.last_command = None
        self.replans = 0               # STUCK-replans used on the current command
        self.planning = False
        self.awaiting_answer = False   # True while a clarifying question is pending
        self.searching = False         # True during an active look-around scan
        self.search_for = ''
        self.search_deg = 0
        self.bridge = CvBridge() if self.use_vision else None

        self.traj_pub = self.create_publisher(PoseArray, 'gego/trajectory', 10)
        self.cmd_pub = self.create_publisher(String, 'gego/command', 10)
        self.op_pub = self.create_publisher(String, 'gego/operator_feedback', 10)
        self.target_pub = self.create_publisher(Float32MultiArray, 'gego/target', 10)

        self.create_subscription(String, 'gego/user_command', self.on_user_command, 10)
        self.create_subscription(String, 'gego/stt_feedback', self.on_stt_feedback, 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        if self.use_vision:
            self.create_subscription(Image, 'camera/image_raw', self.on_image,
                                     qos_profile_sensor_data)

        self.get_logger().info(
            f'🧠 GEGO orchestrator online (planner={self.planner}, model={self.model}, '
            f'vision={"on" if self.use_vision else "off"}).')

    # ------------------------------------------------------------- callbacks
    def _on_set_params(self, params):
        """Live-update speak_language / temperature (e.g. from the GUI language toggle)."""
        for p in params:
            if p.name == 'speak_language':
                self.speak_language = str(p.value)
                self.get_logger().info(f'🌐 speak_language -> {self.speak_language}')
            elif p.name == 'temperature':
                self.temperature = float(p.value)
        return SetParametersResult(successful=True)

    def on_odom(self, msg):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_scan(self, msg):
        self.scan_msg = msg

    def on_image(self, msg):
        try:
            cv = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            ok, buf = cv2.imencode('.jpg', cv)
            if ok:
                self.last_image_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')
                self.last_image_time = time.time()
        except Exception as e:  # pragma: no cover
            self.get_logger().warn(f'image encode failed: {e}')

    def on_user_command(self, msg):
        self.cancel_search()  # a new instruction overrides any look-around in progress
        self.replans = 0      # fresh command -> fresh replan budget
        if self.awaiting_answer and self.last_command:
            # operator is answering a pending clarification question
            self.awaiting_answer = False
            combined = f'{self.last_command}\n[OPERATOR CLARIFICATION] {msg.data}'
            self.last_command = combined
            self.speak(f'Got it: "{msg.data}". Planning.')
            self.trigger_plan(combined, replan=False)
            return
        self.last_command = msg.data
        self.speak(f'Planning: "{msg.data}"')
        self.trigger_plan(msg.data, replan=False)

    def on_stt_feedback(self, msg):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        status = data.get('status')
        if status == 'SCAN_STEP' and self.searching:
            # a scan step finished; re-look with the fresh view
            self.search_deg += int(data.get('step_deg', 60))
            if not self.planning:
                self.planning = True
                threading.Thread(target=self._search_step_worker, daemon=True).start()
        elif status == 'STUCK' and self.last_command:
            self.replans += 1
            if self.replans > self.max_replans:
                # replanning the same command from the same spot keeps producing the
                # same plan -- escalate to the operator instead of looping forever
                self.memory.add('assistant',
                                '[event] stuck repeatedly, asked operator for guidance')
                self.awaiting_answer = True
                self.speak(f'❓ I keep getting blocked trying to "{self.last_command}". '
                           f'Which way should I go instead, or should I stop?')
                return
            self.speak('Robot is stuck; replanning around the blockage.')
            self.memory.add('assistant', '[event] got stuck, replanning')
            ctx = (f'The STT controller reports STUCK (blocked, {data.get("active_obstacles",0)} '
                   f'obstacles nearby). Re-plan a new route for the original command.')
            self.trigger_plan(f'{self.last_command}\n[REPLAN] {ctx}', replan=True)
        elif status == 'REACHED':
            self.replans = 0
            # close the loop in the model's memory too -- otherwise Gemma never learns
            # the task ended and later turns act as if it is still mid-task
            self.memory.add('assistant', '[event] goal reached, task complete')
            self.speak('Target reached.')

    # --------------------------------------------------------------- planning
    def trigger_plan(self, command, replan: bool):
        if self.planning:
            self.get_logger().warn('Already planning; ignoring.')
            return
        if self.pose is None:
            self.speak('Waiting for odometry before planning.')
            return
        self.planning = True
        threading.Thread(target=self._plan_worker, args=(command, replan),
                         daemon=True).start()

    def build_system(self):
        """System message = behaviour spec + the knowledge bible (cached by Ollama)."""
        parts = []
        if not self.model_has_system:      # else SYSTEM_PROMPT is baked into the model
            parts.append(SYSTEM_PROMPT)
        kb = self.kb.system_text()
        if kb:
            parts.append(kb)
        return '\n\n'.join(parts)

    def build_user(self, command):
        """User message = grounded world-model scene (deterministic) + the command."""
        x, y, th = self.pose
        depth = scan_sectors(self.scan_msg) if self.scan_msg is not None else {}
        # update the grounded world model from the sensors (lidar = geometry)
        self.world.set_pose(x, y, th)
        if isinstance(depth, dict):
            self.world.set_free(depth)
            self.world.set_obstacle_count(sum(1 for d in depth.values() if d != 'clear'))
        scene = self.world.describe()

        if str(self.speak_language).lower() == 'match':
            lang_rule = ("Write 'speech' in the SAME language the operator used. Keep "
                         "'reasoning' and all other JSON in English.")
        else:
            lang_rule = (f"Write 'speech' ENTIRELY in {self.speak_language} (native script). "
                         f"Use ONLY {self.speak_language} there -- do NOT mix in English, "
                         f"Russian, or any other language. Keep 'reasoning' and other JSON in "
                         f"English. The operator may speak any language; understand it.")
        self.get_logger().info(
            f'📤 open={self.world.open_dirs()} blocked={self.world.blocked_dirs() or "none"}')
        return f"{lang_rule}\n\nSCENE (grounded):\n{scene}\n\nOperator: {command}"

    def _plan_worker(self, command, replan):
        try:
            if self.planner == 'mock':
                self._handle_intent(self._mock_parsed(command, replan), replan)
                return
            try:
                parsed = self._gemma_plan(command)
            except Exception as e:
                if self.planner == 'gemma':
                    self.speak('Planner call failed.')
                    self.get_logger().error(f'gemma plan failed: {e}')
                    return
                self.get_logger().warn(f'VLM unavailable ({e}); using mock planner.')
                self._handle_intent(self._mock_parsed(command, replan), replan)
                return
            self._handle_intent(parsed, replan)
        except Exception as e:
            self.get_logger().error(f'plan worker failed: {e}')
        finally:
            self.planning = False

    def _mock_parsed(self, command, replan):
        """Wrap the heuristic planner output in the intent schema (motion only)."""
        wps, fb, halt = mock_planner.plan(command, self.pose, replan)
        return {'intent': 'HALT' if halt else 'PLAN', 'speech': fb,
                'trajectory_waypoints': wps}

    def _handle_intent(self, parsed, replan):
        """Dispatch a parsed agent response by intent. Always speaks back."""
        # Default to CHAT (talk, don't move) when intent is absent -- move only if the
        # model actually produced waypoints. Motion must never be the accidental default.
        default = 'PLAN' if parsed.get('trajectory_waypoints') else 'CHAT'
        intent = (parsed.get('intent') or parsed.get('status') or default).upper()
        if intent in ('PLANNING', 'REPLANNING'):
            intent = 'PLAN'
        if intent == 'HALTED':
            intent = 'HALT'
        speech = parsed.get('speech') or parsed.get('operator_feedback') or ''
        self.get_logger().info(f'🧩 intent={intent} speech="{speech[:60]}"')

        if intent == 'CHAT':
            self.speak(speech or 'Okay.')
        elif intent == 'REMEMBER':
            fact = parsed.get('fact') or ''
            ok = self.kb.remember(fact) if fact else False
            self.speak(speech or ('Noted, I will remember that.' if ok else 'Nothing to remember.'))
        elif intent == 'ASK':
            q = parsed.get('question') or speech or 'Could you clarify?'
            self.awaiting_answer = True
            self.speak('❓ ' + q)
        elif intent == 'HALT':
            self.cmd_pub.publish(String(data='HALT'))
            self.speak(speech or 'Stopping.')
        elif intent == 'SEARCH':
            self.start_search(parsed.get('search_for') or 'the object', speech)
        else:  # PLAN
            if speech:
                self.speak(speech)
            self._plan_to_goal(parsed, replan)

    @staticmethod
    def _clean_waypoints(wps):
        """Keep only well-formed numeric [x, y] pairs (models sometimes emit null/garbage)."""
        out = []
        for wp in wps or []:
            if isinstance(wp, (list, tuple)) and len(wp) >= 2:
                try:
                    out.append([float(wp[0]), float(wp[1])])
                except (TypeError, ValueError):
                    continue
        return out

    def _valid_target(self, target):
        """A usable goal region, or None (reject placeholder 'none'/zero targets)."""
        if not isinstance(target, dict) or not all(k in target for k in ('x', 'y')):
            return None
        label = str(target.get('label', '')).strip().lower()
        if label in ('none', 'null', ''):
            return None
        try:
            x, y, r = float(target['x']), float(target['y']), float(target.get('radius', 0.3))
        except (TypeError, ValueError):
            return None
        if r <= 0:
            return None
        return (x, y, max(r, 0.1))

    def _plan_to_goal(self, parsed, replan):
        """Turn Gemma's semantic goal (a named direction, or a known object label) into
        a lidar-grounded goal POINT. The LLM never emits coordinates; the world model
        computes them. STT + the spline handle the actual obstacle-avoiding path."""
        goal, label, is_object = None, None, False
        d = parsed.get('goal_direction')
        if d:
            goal = self.world.goal_from_direction(d, parsed.get('goal_distance'))
        if goal is None:                    # try a known/tracked object by label
            label = parsed.get('target_label') or (
                parsed.get('target', {}).get('label') if isinstance(parsed.get('target'), dict) else None)
            if label:
                goal = self.world.object_position(label)
                is_object = goal is not None
        if goal is None:                    # legacy: cleaned explicit waypoints, if any
            wps = self._clean_waypoints(parsed.get('trajectory_waypoints', []))
            if wps:
                self.target_pub.publish(Float32MultiArray(data=[]))
                self.cmd_pub.publish(String(data='REPLAN' if replan else 'PLAN'))
                self.publish_trajectory(wps)
                return
            # PLAN with no explicit direction: honour a direction mentioned in the
            # speech/reasoning, else just head toward the most-open direction. Never
            # stall the whole task asking "which way?" when the intent was clearly to move.
            d = _dir_from_text(f"{parsed.get('speech','')} {parsed.get('reasoning','')}") \
                or self.world.most_open_direction()
            if d:
                goal = self.world.goal_from_direction(d)
                self.get_logger().info(f'PLAN had no goal_direction; using {d}')
        if goal is None:
            self.speak("Which direction should I head -- front, left, right?")
            self.awaiting_answer = True
            return
        # Only a KNOWN-OBJECT goal gets a target region (obstacle balls near it are
        # excluded from the unsafe set so the robot can approach the object). A
        # direction goal is just open space: excluding obstacles around it would let
        # the robot drive into whatever the goal happens to sit near (e.g. a wall).
        if is_object:
            self.target_pub.publish(Float32MultiArray(data=[goal[0], goal[1], 0.3]))
        else:
            self.target_pub.publish(Float32MultiArray(data=[]))
        self.cmd_pub.publish(String(data='REPLAN' if replan else 'PLAN'))
        self.publish_trajectory([goal])
        self.get_logger().info(
            f"🎯 goal via {d or label} -> ({goal[0]:.2f}, {goal[1]:.2f})")

    # ---------------------------------------------------------- active search
    def start_search(self, thing, speech):
        """Begin a step-scan: rotate, stop, re-look, until found or a full turn done."""
        self.searching = True
        self.search_for = thing
        self.search_deg = 0
        self.speak(speech or f'Let me look around for {thing}.')
        self.cmd_pub.publish(String(data='SCAN'))   # STT rotates one step, then reports

    def cancel_search(self):
        if self.searching:
            self.searching = False
            self.cmd_pub.publish(String(data='HALT'))

    def _search_step_worker(self):
        """After each scan step, wait for a fresh settled frame, then re-look."""
        try:
            # SCAN_STEP arrives the instant rotation stops; the newest stored image was
            # captured mid-rotation. Settle, then require a frame newer than the stop.
            stopped = time.time()
            time.sleep(0.4)
            while self.last_image_time <= stopped and time.time() - stopped < 2.0:
                time.sleep(0.1)
            parsed = self._gemma_plan(
                f"SEARCH CHECK. You are scanning for: {self.search_for}. Look at the camera "
                f"image. If you CAN see it, reply intent PLAN with 'target_label' and "
                f"'goal_direction' (front-left if it is in the left half of the image, front "
                f"if centred, front-right if in the right half). If you can NOT see it, "
                f"reply intent SEARCH.", remember=False)
            intent = (parsed.get('intent') or 'SEARCH').upper()
            # Found = the model committed to PLAN at all, or produced any goal field.
            # (The old gate demanded PLAN *and* a goal_direction -- gemma3:4b often says
            # CHAT "yes I see it!" or PLAN without a direction, and the robot kept
            # rotating past an object that was dead ahead in the frame.)
            found = intent == 'PLAN' or bool(parsed.get('goal_direction')) \
                or bool(parsed.get('trajectory_waypoints'))
            if found:
                self.searching = False
                if not (parsed.get('goal_direction') or parsed.get('trajectory_waypoints')):
                    # it can see the object NOW, so it is inside the camera's front cone
                    parsed['goal_direction'] = _dir_from_text(
                        f"{parsed.get('speech', '')} {parsed.get('reasoning', '')}") or 'front'
                self.speak(parsed.get('speech') or f'Found the {self.search_for}!')
                self._plan_to_goal(parsed, False)
            elif self.search_deg >= 360:
                self.searching = False
                self.cmd_pub.publish(String(data='HALT'))
                self.awaiting_answer = True
                self.speak(f"I looked all the way around but couldn't find {self.search_for}. "
                           f"Could you guide me toward it?")
            else:
                self.cmd_pub.publish(String(data='SCAN'))   # next step
        except Exception as e:
            self.searching = False
            self.get_logger().error(f'search step failed: {e}')
            self.speak('I had trouble looking around; could you guide me?')
        finally:
            self.planning = False

    def _gemma_plan(self, command, remember=True):
        """Call the local VLM via Ollama /api/chat with memory; returns the parsed dict.

        Messages = [system(behaviour+bible)] + [recent conversation turns] + [current
        state]. On success the turn is appended to the rolling conversation memory
        (unless remember=False, e.g. for intermediate scan-step queries).
        """
        user = self.build_user(command)
        messages = [{'role': 'system', 'content': self.build_system()}]
        messages += self.memory.messages()
        cur = {'role': 'user', 'content': user}
        has_img = bool(self.use_vision and self.last_image_b64)
        if has_img:
            cur['images'] = [self.last_image_b64]
        messages.append(cur)

        payload = {
            'model': self.model,
            'messages': messages,
            'stream': False,
            'format': 'json',
            'options': {'temperature': self.temperature, 'num_ctx': self.num_ctx},
        }
        resp = requests.post(self.chat_url, json=payload, timeout=120)
        if resp.status_code != 200:
            raise RuntimeError(f'Ollama {resp.status_code}: {resp.text[:200]}')
        raw = resp.json().get('message', {}).get('content', '')
        self.get_logger().info(f'📥 vision={"yes" if has_img else "NO"} | raw={raw[:300]}')
        parsed = self._extract_json(raw)
        if parsed is None:
            raise RuntimeError('no usable JSON plan in model response')
        if remember:
            # Store only a COMPACT action tag, NOT the scene description. Feeding the
            # verbose "I see a cube..." speech back into history makes the model parrot
            # its old perception instead of looking at the current frame. Perception must
            # come fresh from the SCENE block + image every turn; memory is for task
            # continuity (what was asked / what I did), not for what the world looks like.
            self.memory.add('user', command)
            act = (parsed.get('intent') or 'CHAT')
            if parsed.get('goal_direction'):
                act += f" -> {parsed['goal_direction']}"
            if parsed.get('target_label'):
                act += f" (target: {parsed['target_label']})"
            self.memory.add('assistant', act)
        return parsed

    @staticmethod
    def _extract_json(text):
        """Robustly pull the last complete {...} block containing a plan or a question."""
        blocks, depth, start = [], 0, -1
        for i, ch in enumerate(text):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0 and start != -1:
                    blocks.append(text[start:i + 1])
        for b in reversed(blocks):
            if any(k in b for k in ('intent', 'trajectory_waypoints', 'status',
                                    'question', 'speech', 'search_for')):
                try:
                    return json.loads(b)
                except json.JSONDecodeError:
                    continue
        return None

    def publish_trajectory(self, wps):
        msg = PoseArray()
        msg.header.frame_id = 'odom'
        msg.header.stamp = self.get_clock().now().to_msg()
        for wp in wps:
            if len(wp) >= 2:
                pose = Pose()
                pose.position.x = float(wp[0])
                pose.position.y = float(wp[1])
                msg.poses.append(pose)
        self.traj_pub.publish(msg)
        self.get_logger().info(f'🚀 Dispatched {len(msg.poses)} waypoints to STT.')

    def speak(self, text):
        self.op_pub.publish(String(data=text))
        self.get_logger().info(f'🗣️  {text}')


def main(args=None):
    rclpy.init(args=args)
    node = GemmaOrchestrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
