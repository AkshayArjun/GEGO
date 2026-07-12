"""STT controller node -- GEGO's reactive "nervous system".

Consumes Gemma's waypoint trajectory and drives the robot through each waypoint with
the real-time Spatiotemporal Tube controller, reactively avoiding obstacles sensed
from the lidar.  Publishes /cmd_vel and reports progress/stuck back to the brain.

Subscribes:  /gego/trajectory (PoseArray)   -- ordered odom-frame waypoints
             /gego/command    (String)      -- PLAN | REPLAN | HALT
             /odom            (Odometry)     -- self pose
             /scan            (LaserScan)    -- lidar -> obstacle balls
Publishes:   /cmd_vel         (Twist)
             /gego/stt_feedback (String/JSON) -- {status, wp_index, ...}
"""
import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseArray, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Float32MultiArray
from rcl_interfaces.msg import SetParametersResult

from .core import STTParams, DiffDriveLimits
from .stt_core import STTController, StuckMonitor
from .obstacle_from_scan import ObstacleTracker
from . import trajectory


def yaw_from_quat(q) -> float:
    """Yaw (Z) from a geometry_msgs Quaternion."""
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


class STTControllerNode(Node):
    def __init__(self):
        super().__init__('gego_stt_controller')

        # --- tunables (declare as ROS params so they can be set from launch) ---
        self.declare_parameter('control_hz', 20.0)
        self.declare_parameter('reach_tol', 0.15)      # m to consider a waypoint reached
        # The FINAL goal gets a looser tolerance: the brain places goals stop_margin
        # (0.35 m) short of whatever lies in that direction, and residual obstacle
        # repulsion parks the robot ~0.2-0.4 m out. Demanding reach_tol there means the
        # robot arrives but never registers REACHED -> false STUCK -> replan loop.
        self.declare_parameter('goal_tol', 0.35)
        # If STUCK fires while the final goal is within this distance, that IS arrival
        # (we're pinned by repulsion from whatever the goal sits near) -> report REACHED.
        self.declare_parameter('stuck_near_goal', 0.6)
        self.declare_parameter('nominal_speed', 0.15)  # m/s used to budget t_c per leg
        self.control_hz = self.get_parameter('control_hz').value
        self.reach_tol = self.get_parameter('reach_tol').value
        self.goal_tol = self.get_parameter('goal_tol').value
        self.stuck_near_goal = self.get_parameter('stuck_near_goal').value
        self.nominal_speed = self.get_parameter('nominal_speed').value

        # Tunable STT gains, exposed as ROS params so they can be set at launch
        # (-p k1:=0.4) or live (ros2 param set /gego_stt_controller kappa1 0.5) without
        # a rebuild. Defaults come from STTParams / DiffDriveLimits.
        self.params = STTParams()
        self.limits = DiffDriveLimits()
        self._gain_params = ['k1', 'k2', 'k3', 'kappa1', 'sigma_speed_max',
                             'feedforward', 'rho_min', 'rho_max', 'e1_clamp']
        for name in self._gain_params:
            self.declare_parameter(name, float(getattr(self.params, name)))
            setattr(self.params, name, float(self.get_parameter(name).value))
        self.declare_parameter('k_omega', float(self.limits.k_omega))
        self.limits.k_omega = float(self.get_parameter('k_omega').value)
        self.add_on_set_parameters_callback(self._on_set_params)

        self.declare_parameter('waypoint_spacing', 0.4)  # densify trajectory to this spacing (m)
        self.waypoint_spacing = self.get_parameter('waypoint_spacing').value

        self.ctrl = STTController(self.params, self.limits)
        self.stuck = StuckMonitor(window_s=5.0, min_progress=0.10)
        self.tracker = ObstacleTracker(max_range_of_interest=2.0)

        # --- state ---
        self.pose = None                # (x, y, theta)
        self.obstacles = []
        self.target_region = None       # (x, y, radius) to EXCLUDE from obstacles
        self.waypoints = []             # list of [x, y]
        self.wp_index = 0
        self.active = False
        self.halted = False
        # look-around scan state
        self.scanning = False
        self.scan_acc = 0.0             # radians rotated this step
        self.scan_prev_yaw = 0.0
        # 45 deg (not 60): camera FOV is ~60 deg, so steps must overlap or objects on
        # the seam are half-visible in both frames and the VLM misses them
        self.declare_parameter('scan_step_deg', 45.0)   # degrees per scan step
        self.declare_parameter('scan_omega', 0.5)       # rad/s rotate speed while scanning
        self.scan_step_deg = self.get_parameter('scan_step_deg').value
        self.scan_omega = self.get_parameter('scan_omega').value

        # --- interfaces ---
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.fb_pub = self.create_publisher(String, 'gego/stt_feedback', 10)
        self.create_subscription(PoseArray, 'gego/trajectory', self.on_trajectory, 10)
        self.create_subscription(String, 'gego/command', self.on_command, 10)
        self.create_subscription(Float32MultiArray, 'gego/target', self.on_target, 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)

        self.dt = 1.0 / self.control_hz
        self.create_timer(self.dt, self.control_tick)
        self.get_logger().info('🌀 GEGO STT controller online.')

    def _on_set_params(self, params):
        """Live-update STT gains when set via `ros2 param set`."""
        for p in params:
            if p.name in self._gain_params:
                setattr(self.params, p.name, float(p.value))
            elif p.name == 'k_omega':
                self.limits.k_omega = float(p.value)
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------- callbacks
    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_scan(self, msg: LaserScan):
        if self.pose is None:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.obstacles = self.tracker.update(
            list(msg.ranges), msg.angle_min, msg.angle_increment,
            msg.range_min, msg.range_max,
            self.pose[0], self.pose[1], self.pose[2], stamp)

    def on_command(self, msg: String):
        cmd = msg.data.strip().upper()
        if cmd == 'HALT':
            self.halted = True
            self.active = False
            self.scanning = False
            self.target_region = None   # stale exclusion zone must not outlive the task
            self.stop_robot()
            self.get_logger().warn('🛑 HALT received.')
        elif cmd in ('PLAN', 'REPLAN'):
            self.halted = False       # a fresh trajectory will re-arm us
            self.scanning = False     # cancel any look-around
        elif cmd == 'SCAN':
            # look-around primitive: rotate in place by one step, then report SCAN_STEP
            if self.pose is None:
                return
            self.active = False
            self.halted = False
            self.scanning = True
            self.scan_acc = 0.0
            self.scan_prev_yaw = self.pose[2]
            self.get_logger().info('🔄 Scan step: rotating to look around.')

    def on_target(self, msg: Float32MultiArray):
        d = list(msg.data)
        # [x, y, radius] marks the GOAL object -> exclude it from the unsafe set so the
        # robot approaches it instead of avoiding it. Empty list clears the target.
        self.target_region = (d[0], d[1], d[2]) if len(d) >= 3 else None
        if self.target_region:
            self.get_logger().info(
                f'🎯 Goal region set at ({d[0]:.2f},{d[1]:.2f}) r={d[2]:.2f} '
                f'(excluded from obstacles).')

    def on_trajectory(self, msg: PoseArray):
        raw = [[pose.position.x, pose.position.y] for pose in msg.poses]
        if not raw:
            return
        if self.pose is None:
            self.get_logger().warn('Trajectory received but no odom yet; ignoring.')
            return
        control = [[self.pose[0], self.pose[1]]] + raw
        wps = trajectory.generate(control, spacing=self.waypoint_spacing,
                                  start_heading=self.pose[2])
        if len(wps) < 1:
            self.get_logger().warn('Trajectory produced no usable waypoints; ignoring.')
            return
        self.waypoints = wps
        self.wp_index = 0
        self.halted = False
        self.scanning = False
        self.active = True
        start = [self.pose[0], self.pose[1]]
        self.ctrl.reset(start, wps[0], self.leg_time(start, wps[0]))
        self.stuck.reset()
        self.get_logger().info(
            f'🧭 New trajectory: {len(raw)} control pts -> {len(wps)} spline waypoint(s).')

    # --------------------------------------------------------------- helpers
    def densify(self, pts, spacing):
        """Insert intermediate waypoints so consecutive legs are <= `spacing` apart.

        Gives the STT short, easy legs (smoother, less likely to stall) and satisfies
        the 'more trajectory points' need regardless of how sparse the planner was.
        Drops the leading start point so the first target is genuinely ahead.
        """
        if spacing <= 0 or len(pts) < 2:
            return pts[1:] if len(pts) > 1 else pts
        out = []
        for a, b in zip(pts[:-1], pts[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(math.ceil(d / spacing)))
            for i in range(1, n + 1):
                t = i / n
                out.append([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
        return out

    def leg_time(self, a, b) -> float:
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        return max(dist / max(self.nominal_speed, 1e-3), 4.0)

    def _active_obstacles(self):
        """Obstacles minus any that fall inside the goal region (so we approach it)."""
        if not self.target_region:
            return self.obstacles
        tx, ty, tr = self.target_region
        keep = []
        for o in self.obstacles:
            if math.hypot(o.x - tx, o.y - ty) <= tr + o.radius:
                continue  # this ball is (part of) the goal object -> not an obstacle
            keep.append(o)
        return keep

    def _scan_tick(self):
        """Rotate in place by one scan step, then stop and report SCAN_STEP."""
        yaw = self.pose[2]
        self.scan_acc += abs(math.atan2(math.sin(yaw - self.scan_prev_yaw),
                                        math.cos(yaw - self.scan_prev_yaw)))
        self.scan_prev_yaw = yaw
        if self.scan_acc >= math.radians(self.scan_step_deg):
            self.scanning = False
            self.stop_robot()
            self.publish_feedback('SCAN_STEP', step_deg=int(self.scan_step_deg))
            return
        tw = Twist()
        tw.angular.z = float(self.scan_omega)
        self.cmd_pub.publish(tw)

    def stop_robot(self):
        self.cmd_pub.publish(Twist())

    def publish_feedback(self, status: str, **kw):
        payload = {'status': status, 'wp_index': self.wp_index,
                   'n_waypoints': len(self.waypoints)}
        payload.update(kw)
        self.fb_pub.publish(String(data=json.dumps(payload)))

    # ------------------------------------------------------------ control loop
    def control_tick(self):
        if self.scanning and self.pose is not None:
            self._scan_tick()
            return
        if not self.active or self.halted or self.pose is None or not self.waypoints:
            return

        x, y, th = self.pose
        target = self.waypoints[self.wp_index]
        is_final = self.wp_index + 1 >= len(self.waypoints)

        # reached the current waypoint? (final goal gets the looser tolerance)
        tol = self.goal_tol if is_final else self.reach_tol
        if math.hypot(target[0] - x, target[1] - y) < tol:
            if not is_final:
                self.wp_index += 1
                nxt = self.waypoints[self.wp_index]
                self.ctrl.set_target(nxt, self.leg_time([x, y], nxt))
                self.stuck.reset()
                self.publish_feedback('PROGRESS', reached_wp=self.wp_index - 1)
            else:
                self.active = False
                self.stop_robot()
                self.target_region = None   # goal consumed; don't leak the exclusion zone
                self.publish_feedback('REACHED')
                self.get_logger().info('✅ Trajectory complete.')
            return

        v, omega, dbg = self.ctrl.step([x, y], th, self._active_obstacles(), self.dt)

        tw = Twist()
        tw.linear.x = float(v)
        tw.angular.z = float(omega)
        self.cmd_pub.publish(tw)

        if self.stuck.update([x, y], self.dt):
            self.active = False
            self.stop_robot()
            gx, gy = self.waypoints[-1]
            if math.hypot(gx - x, gy - y) < self.stuck_near_goal:
                # pinned by repulsion from whatever the goal sits near, but effectively
                # there -- that is arrival, not a replan case
                self.target_region = None
                self.publish_feedback('REACHED', note='close_enough')
                self.get_logger().info('✅ Stopped just short of the goal -- close enough.')
            else:
                self.publish_feedback('STUCK', dist_to_target=round(dbg.dist_to_target, 3),
                                      active_obstacles=dbg.active_obstacles)
                self.get_logger().warn('⚠️ STUCK -- requesting replan from brain.')


def main(args=None):
    rclpy.init(args=args)
    node = STTControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                node.stop_robot()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
