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

import requests

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseArray, Pose
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan, Image
from std_msgs.msg import String, Float32MultiArray
from rcl_interfaces.msg import SetParametersResult

from . import mock_planner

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
    "Choose an 'intent':\n"
    "- CHAT: the operator is asking or chatting (e.g. 'what do you see?', 'where are you?'). "
    "Describe the scene from the camera or answer them. NO movement.\n"
    "- PLAN: the operator wants to go somewhere or to an object you CAN currently see. Give "
    "'trajectory_waypoints' -- 3 to 4 control points (odom frame) -- and, for an object, a "
    "'target' region. A spline is fitted through your points and a safety controller avoids fine "
    "obstacles, so give the STRATEGIC route: to pass an obstacle, add ONE intermediate point "
    "offset toward the side that has FREE space (a larger sector depth).\n"
    "- SEARCH: the operator refers to an object you do NOT currently see. Say you'll look "
    "around and set 'search_for'. The system will rotate the robot and ask you again with new views.\n"
    "- ASK: the request is ambiguous (e.g. several matching objects). Put the question in 'question'.\n"
    "- HALT: the operator wants to stop.\n\n"
    "FRAME: odom, metres. Robot pose is [x, y, theta(radians)]. Heading theta=0 faces +x. "
    "A point 1 m ahead of pose [2,0,0] is [3,0]; 1 m to its left is [2,1]. "
    "Lidar 'sector depth' is the nearest obstacle distance (m) per heading (0deg=front, +left). "
    "NEVER place a waypoint farther than the sector depth in that direction -- that is a wall. "
    "The target object is the GOAL, not an obstacle; everything else is an obstacle. "
    "Keep waypoints sparse (3-4). trajectory_waypoints MUST be REAL numbers you compute from the "
    "pose, the object's bearing, and depth -- NEVER null, empty, or placeholders. If you truly "
    "cannot compute a route, use intent ASK instead of a null plan.\n\n"
    "Respond with ONLY one JSON object, no markdown. Include 'intent' and 'speech' always, plus "
    "only the fields relevant to the intent:\n"
    '{"reasoning":"brief thoughts","intent":"CHAT|PLAN|SEARCH|ASK|HALT","speech":"reply to operator",'
    '"trajectory_waypoints":[[x,y]],"target":{"label":"..","x":0,"y":0,"radius":0.3},'
    '"question":"..","search_for":".."}\n\n'
    "Examples:\n"
    'Operator "what do you see?" -> {"reasoning":"describe scene","intent":"CHAT","speech":"I see a '
    'red cylinder ahead and a wall on my right."}\n'
    'Operator "go to the trash can" (visible front-left, +30deg depth 1.6) -> {"reasoning":"trash '
    'can front-left ~1.5m","intent":"PLAN","speech":"Heading to the trash can.",'
    '"trajectory_waypoints":[[2.3,0.6],[2.9,1.1]],"target":{"label":"trash can","x":3.0,"y":1.2,"radius":0.3}}\n'
    'Operator "go around the obstacle using the space on my left" (pose [1,0,0]; front +0deg depth '
    '0.8 = obstacle ahead; left +90deg depth 2.2 = open) -> {"reasoning":"obstacle ~0.8m ahead, left '
    'is open; route out to the left, forward past it, then back in","intent":"PLAN","speech":"Going '
    'around it to the left.","trajectory_waypoints":[[1.4,0.7],[2.2,0.9],[3.0,0.3]]}\n'
    'Operator "find the yellow toolbox" (not in view) -> {"reasoning":"not in current frame","intent":'
    '"SEARCH","speech":"I don\'t see a yellow toolbox from here -- let me look around.","search_for":"yellow toolbox"}\n'
    'Operator "go to the box" (two boxes visible) -> {"reasoning":"two candidate boxes","intent":"ASK",'
    '"speech":"I see two boxes.","question":"Which box - the one on the left or the right?"}'
)


def yaw_from_quat(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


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

        self.declare_parameter('ollama_url', 'http://localhost:11434/api/generate')
        self.declare_parameter('model', 'gemma3:4b')
        self.declare_parameter('use_vision', True)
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
        self.ollama_url = self.get_parameter('ollama_url').value
        self.model = self.get_parameter('model').value
        self.use_vision = self.get_parameter('use_vision').value and _HAVE_CV
        self.planner = self.get_parameter('planner').value.lower()
        self.model_has_system = self.get_parameter('model_has_system').value
        self.speak_language = self.get_parameter('speak_language').value
        self.temperature = float(self.get_parameter('temperature').value)
        self.add_on_set_parameters_callback(self._on_set_params)

        self.pose = None
        self.scan_msg = None
        self.last_image_b64 = None
        self.last_command = None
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
        except Exception as e:  # pragma: no cover
            self.get_logger().warn(f'image encode failed: {e}')

    def on_user_command(self, msg):
        self.cancel_search()  # a new instruction overrides any look-around in progress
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
            self.speak('Robot is stuck; replanning around the blockage.')
            ctx = (f'The STT controller reports STUCK (blocked, {data.get("active_obstacles",0)} '
                   f'obstacles nearby). Re-plan a new route for the original command.')
            self.trigger_plan(f'{self.last_command}\n[REPLAN] {ctx}', replan=True)
        elif status == 'REACHED':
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

    def build_prompt(self, command):
        x, y, th = self.pose
        depth = scan_sectors(self.scan_msg) if self.scan_msg is not None else 'unavailable'
        # The operator may speak ANY language (English/Hindi/Indic/mixed) -- understand it.
        # Keep reasoning and all JSON keys/values in English EXCEPT 'speech'.
        if str(self.speak_language).lower() == 'match':
            lang_rule = ("Write the 'speech' field in the SAME language the operator used. "
                         "Keep 'reasoning' and all other JSON in English.")
        else:
            lang_rule = (f"Write the 'speech' field ENTIRELY in {self.speak_language} using its "
                         f"native script. Use ONLY {self.speak_language} there -- do NOT mix in "
                         f"words from English, Russian, or any other language. Keep 'reasoning' "
                         f"and all other JSON fields in English. The operator may speak any "
                         f"language; understand it regardless.")
        # explicit blocked / open call-out so the model doesn't route into a wall
        blocked, openest, open_d = [], None, -1.0
        if isinstance(depth, dict):
            for name, d in depth.items():
                dist = 99.0 if d == 'clear' else float(d)
                if dist < 0.8:
                    blocked.append(name)
                if dist > open_d:
                    open_d, openest = dist, name
        obstacle_line = (
            f"Obstacle distance (m) per direction: {json.dumps(depth)}. "
            f"BLOCKED (do NOT route here): {blocked or 'none'}. "
            f"Most open direction: {openest}. Steer the route through open space.")
        context = (
            f"{lang_rule}\n"
            f"Operator: {command}\n"
            f"Robot pose [x, y, theta_rad]: [{x:.2f}, {y:.2f}, {th:.2f}]\n"
            f"{obstacle_line}")
        # crosscheck log: exactly what the model receives (minus the image)
        self.get_logger().info(
            f'📤 pose=[{x:.2f},{y:.2f},{th:.2f}] blocked={blocked or "none"} open={openest} '
            f'depth={json.dumps(depth)}')
        # If the model has the system prompt baked in (gego-brain Modelfile), don't resend it.
        head = '' if self.model_has_system else (SYSTEM_PROMPT + "\n\n")
        return head + context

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
            self._publish_plan(parsed.get('trajectory_waypoints', []),
                               parsed.get('target'), replan)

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

    def _publish_plan(self, wps, target, replan):
        """Send trajectory + goal region (goal excluded from obstacles downstream)."""
        wps = self._clean_waypoints(wps)
        if not wps:
            # model chose PLAN but gave no usable coordinates -> don't move, ask for help
            self.speak("I couldn't work out a safe path for that. Could you guide me a bit?")
            self.awaiting_answer = True
            return
        tgt = self._valid_target(target)
        if tgt:
            self.target_pub.publish(Float32MultiArray(data=list(tgt)))
            self.get_logger().info(f"🎯 Target '{target.get('label','?')}' "
                                   f"at ({tgt[0]:.2f},{tgt[1]:.2f}) r={tgt[2]:.2f}")
        else:
            self.target_pub.publish(Float32MultiArray(data=[]))
        self.cmd_pub.publish(String(data='REPLAN' if replan else 'PLAN'))
        self.publish_trajectory(wps)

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
        """After each scan step, re-query the model with the fresh view."""
        try:
            parsed = self._gemma_plan(
                f"You are scanning for: {self.search_for}. If you can SEE it now, PLAN a route "
                f"to it with a target. If not, reply intent SEARCH.")
            intent = (parsed.get('intent') or 'SEARCH').upper()
            if intent == 'PLAN' and parsed.get('trajectory_waypoints'):
                self.searching = False
                self.speak(parsed.get('speech') or f'Found the {self.search_for}!')
                self._publish_plan(parsed['trajectory_waypoints'], parsed.get('target'), False)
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

    def _gemma_plan(self, command):
        """Call the local VLM via Ollama; returns the parsed plan dict or raises."""
        payload = {
            'model': self.model,
            'prompt': self.build_prompt(command),
            'stream': False,
            'format': 'json',
            'options': {'temperature': self.temperature},
        }
        has_img = bool(self.use_vision and self.last_image_b64)
        if has_img:
            payload['images'] = [self.last_image_b64]

        resp = requests.post(self.ollama_url, json=payload, timeout=90)
        if resp.status_code != 200:
            raise RuntimeError(f'Ollama {resp.status_code}: {resp.text[:200]}')
        raw = resp.json().get('response', '')
        self.get_logger().info(f'📥 vision={"yes" if has_img else "NO"} | raw={raw[:300]}')
        parsed = self._extract_json(raw)
        if parsed is None:
            raise RuntimeError('no usable JSON plan in model response')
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
        rclpy.shutdown()


if __name__ == '__main__':
    main()
