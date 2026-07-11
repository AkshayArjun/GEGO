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

from . import mock_planner

try:
    from cv_bridge import CvBridge
    import cv2
    _HAVE_CV = True
except Exception:  # pragma: no cover - vision is optional
    _HAVE_CV = False


N_SECTORS = 12


def yaw_from_quat(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def scan_sectors(msg: LaserScan, n=N_SECTORS):
    """Nearest obstacle distance per angular sector, as a compact dict for the prompt."""
    sectors = [math.inf] * n
    for i, r in enumerate(msg.ranges):
        if r is None or math.isnan(r) or math.isinf(r):
            continue
        if r < msg.range_min or r > msg.range_max:
            continue
        a = msg.angle_min + i * msg.angle_increment          # -pi..pi
        idx = int((a + math.pi) / (2 * math.pi) * n) % n
        sectors[idx] = min(sectors[idx], r)
    # label sectors by heading (0 = front, +left)
    out = {}
    for k in range(n):
        centre = -math.pi + (k + 0.5) * (2 * math.pi / n)
        deg = int(round(math.degrees(centre)))
        out[f'{deg:+d}deg'] = ('clear' if math.isinf(sectors[k])
                               else round(sectors[k], 2))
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
        self.ollama_url = self.get_parameter('ollama_url').value
        self.model = self.get_parameter('model').value
        self.use_vision = self.get_parameter('use_vision').value and _HAVE_CV
        self.planner = self.get_parameter('planner').value.lower()

        self.pose = None
        self.scan_msg = None
        self.last_image_b64 = None
        self.last_command = None
        self.planning = False
        self.awaiting_answer = False   # True while a clarifying question is pending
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
        if status == 'STUCK' and self.last_command:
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
        system = (
            "You are GEGO's high-level orchestrator for a differential-drive robot (NOT a "
            "low-level controller). You see the robot's camera image and reason about the task.\n"
            "The command may name a TARGET object to go to (e.g. 'the green box'). That target is "
            "the GOAL, not an obstacle -- everything else is an obstacle the robot must avoid. A "
            "downstream STT controller handles fine obstacle avoidance, so keep waypoints sparse.\n"
            "Estimate the target's position in the ODOM frame from your pose, the object's bearing "
            "in the image, and the lidar sector depth (0deg=front, +left; values are metres).\n"
            "HUMAN-IN-THE-LOOP: if the command is ambiguous -- e.g. you see MULTIPLE objects "
            "matching the target ('which green box?'), or you cannot identify it -- DO NOT guess. "
            "Return status 'ASK' with a natural-language 'question' for the operator.\n"
            "Respond with ONLY valid JSON, no markdown, one of:\n"
            '{"status":"PLANNING","trajectory_waypoints":[[x,y],...],'
            '"target":{"label":"green box","x":X,"y":Y,"radius":R},'
            '"operator_feedback":"short message"}\n'
            'OR, if ambiguous/unclear:\n'
            '{"status":"ASK","question":"Which green box - the one on the left or right?",'
            '"operator_feedback":"short message"}\n'
            "Omit 'target' if the command is just a motion (e.g. 'go forward 2').")
        context = (
            f"Command: {command}\n"
            f"Robot pose [x, y, theta_rad]: [{x:.2f}, {y:.2f}, {th:.2f}]\n"
            f"Lidar depth by sector (m): {json.dumps(depth)}")
        return system + "\n\n" + context

    def _plan_worker(self, command, replan):
        try:
            if self.planner == 'mock':
                wps, fb, halt = mock_planner.plan(command, self.pose, replan)
                self._dispatch(wps, fb, halt, None, None, replan)
                return
            try:
                parsed = self._gemma_plan(command)
            except Exception as e:
                if self.planner == 'gemma':
                    self.speak('Planner call failed.')
                    self.get_logger().error(f'gemma plan failed: {e}')
                    return
                # 'auto': degrade gracefully to the heuristic planner
                self.get_logger().warn(f'VLM unavailable ({e}); using mock planner.')
                wps, fb, halt = mock_planner.plan(command, self.pose, replan)
                self._dispatch(wps, fb, halt, None, None, replan)
                return

            status = (parsed.get('status') or 'PLANNING').upper()
            fb = parsed.get('operator_feedback', '')

            if status == 'ASK':
                # human-in-the-loop: pose a question and wait for the operator's answer
                q = parsed.get('question') or fb or 'Could you clarify the target?'
                self.awaiting_answer = True
                self.speak('❓ ' + q)
                return
            if status == 'HALTED':
                self.cmd_pub.publish(String(data='HALT'))
                if fb:
                    self.speak(fb)
                return

            wps = parsed.get('trajectory_waypoints', [])
            self._dispatch(wps, fb, False, parsed.get('target'), None, replan)
        except Exception as e:
            self.get_logger().error(f'plan worker failed: {e}')
        finally:
            self.planning = False

    def _dispatch(self, wps, fb, halt, target, _unused, replan):
        """Publish feedback + (trajectory, target region) or a HALT."""
        if fb:
            self.speak(fb)
        if halt:
            self.cmd_pub.publish(String(data='HALT'))
            return
        if not wps:
            return
        # publish the goal region so the STT controller excludes it from obstacles
        if target and all(k in target for k in ('x', 'y')):
            r = float(target.get('radius', 0.3))
            self.target_pub.publish(Float32MultiArray(
                data=[float(target['x']), float(target['y']), max(r, 0.1)]))
            self.get_logger().info(f"🎯 Target '{target.get('label','?')}' "
                                   f"at ({target['x']:.2f},{target['y']:.2f}) r={r:.2f}")
        else:
            self.target_pub.publish(Float32MultiArray(data=[]))  # clear any old target
        self.cmd_pub.publish(String(data='REPLAN' if replan else 'PLAN'))
        self.publish_trajectory(wps)

    def _gemma_plan(self, command):
        """Call the local VLM via Ollama; returns the parsed plan dict or raises."""
        payload = {
            'model': self.model,
            'prompt': self.build_prompt(command),
            'stream': False,
            'format': 'json',
        }
        if self.use_vision and self.last_image_b64:
            payload['images'] = [self.last_image_b64]

        resp = requests.post(self.ollama_url, json=payload, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f'Ollama {resp.status_code}: {resp.text[:200]}')
        parsed = self._extract_json(resp.json().get('response', ''))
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
            if 'trajectory_waypoints' in b or '"status"' in b or 'question' in b:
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
