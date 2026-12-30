"""
ROS 2 node: uneven terrain supervisor for the Lite3, on top of the korea_gt stack.

Data flow (everything on the left already runs in korea_gt):
    /odom              (lite3_launcher: FAST-LIO + odom_relay)  ─┐
    /elevation_mapper/elevation_map  (lite3_elevation_mapper)   ─┼─> pipeline ─> /cmd_vel
    /imu/data          (course bridge)                          ─┤          └─> /simple_cmd
    /cmd_vel_nav       (your planner, or a test publisher)      ─┘

In FLAT the planner command passes straight through. The node takes over to
square up to the terrain and move onto the best lane 0.35 m before it, stops
and switches to H-Step, walks straight over (heading and lane held; the
planner may steer after the middle only if crossing.planner_after_mid), and
switches back once the rear feet are past the zone and the body is level. With no planner command
for node.idle_release_s it publishes nothing at all, so lite3_climb's
climb_routine / descend_routine can drive the robot.

Gait and mode codes go out like lite3_climb sends them: QoS reliable +
transient local (the course bridge drops anything else), each code
gait.send_times times. On ABORTED, and on Ctrl+C while this node is driving,
it sends manual mode (lite3_manual's code): in auto mode the handheld remote
does not stop the robot.

Safety defaults: node.dry_run=true (commands go to ~/cmd_vel_preview, codes
are only logged). Use node.step_mode=true for the first real runs.
"""

import json
import math
import time

from geometry_msgs.msg import Point, Twist
from grid_map_msgs.msg import GridMap
from lite3_climb.climb_routine import HSTEP_CODE
from lite3_climb.climb_test import MANUAL_CODE, SIMPLE_QOS, tilt_from_imu
from lite3_step_detector.node import msg_to_grid
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker, MarkerArray

from .common import (Cmd, FOOT_FLAT, FOOT_NAMES, FOOT_OBSTACLE, FOOT_ROUGH, FOOT_UNEVEN,
                     FOOT_UNKNOWN, GAIT_RUGGED, State, TerrainClass)
from .geometry import make_transform, quat_to_rot
from .map_input import snapshot_from_gridmap
from .params import parse_code, validate_params
from .pipeline import TickResult, UnevenTerrainPipeline
from .ros_params import declare_and_load

try:
    from transfer_interfaces.msg import MotionSimpleCMD
except ImportError:            # dry-run and tests work without the Lite3 messages
    MotionSimpleCMD = None

RUG_GENERAL_CODE = 0x21010401   # official list: RUG general, the default rugged gait

_GRID_VALUE = {TerrainClass.UNKNOWN: -1, TerrainClass.FLAT: 0,
               TerrainClass.UNEVEN: 60, TerrainClass.OBSTACLE: 100}
# One letter per foot status for the RViz label ('uneven' and 'unknown' both start with u).
_FOOT_LETTER = {FOOT_FLAT: 'F', FOOT_UNEVEN: 'U', FOOT_ROUGH: 'R', FOOT_OBSTACLE: 'O',
                FOOT_UNKNOWN: '?'}


class UnevenTerrainNode(Node):

    def __init__(self):
        super().__init__('uneven_terrain_node')
        self.p = declare_and_load(self)
        self._startup_checks()

        self.pipe = UnevenTerrainPipeline(self.p)
        self.odom_frame = None
        self._map_frame_warned = False
        self._first_map = True
        self._last_debug_pub = -math.inf
        self._last_result = None
        self._last_pub_t = -math.inf
        self._prev_state = State.FLAT
        self._code_queue = []          # (due time, code, label)
        self._gait_codes = {'flat': parse_code(self.p.gait.flat_code),
                            'rugged': parse_code(self.p.gait.rugged_code)}

        t = self.p.topics
        self.create_subscription(Odometry, t.odom, self._on_odom, qos_profile_sensor_data)
        self.create_subscription(GridMap, t.elevation_map, self._on_map, 1)
        self.create_subscription(Imu, t.imu, self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Twist, t.cmd_in, self._on_cmd_in, QoSProfile(depth=10))

        if self.p.node.dry_run:
            self.cmd_pub = self.create_publisher(Twist, '~/cmd_vel_preview', 10)
        else:
            self.cmd_pub = self.create_publisher(Twist, t.cmd_out, 10)
        self.gait_pub = (self.create_publisher(MotionSimpleCMD, t.gait_cmd, SIMPLE_QOS)
                         if (MotionSimpleCMD is not None and not self.p.node.dry_run) else None)
        self.gait_preview_pub = self.create_publisher(String, '~/gait_preview', 10)
        self.state_pub = self.create_publisher(String, '~/state', 10)
        self.debug_pub = self.create_publisher(String, '~/debug', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '~/class_map', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '~/markers', 1)

        self.create_service(Trigger, '~/continue', self._srv_continue)
        self.create_service(Trigger, '~/reset', self._srv_reset)
        # The software stop on the terrain (a planner's zero speed is ignored there):
        #   ros2 service call /uneven_terrain_node/halt std_srvs/srv/Trigger
        self.create_service(Trigger, '~/halt', self._srv_halt)
        self.create_service(Trigger, '~/status', self._srv_status)
        self.create_service(SetBool, '~/enable', self._srv_enable)
        self.create_service(SetBool, '~/keep_rugged', self._srv_keep_rugged)

        self.timer = self.create_timer(1.0 / self.p.node.rate_hz, self._on_timer)
        self.reminder = self.create_timer(10.0, self._remind)
        self.get_logger().info(f'[READY] waiting for {t.odom} and {t.elevation_map} '
                               '(korea_gt_bringup stack.launch.py starts both).')

    # ---------------------------------------------------------------- startup
    def _startup_checks(self):
        log = self.get_logger()
        p = self.p
        log.info('[CHECK] ===== uneven terrain supervisor start-up (korea_gt) =====')
        log.info(f'[CHECK] dry_run={p.node.dry_run} step_mode={p.node.step_mode} '
                 f'enabled={p.node.enabled} rate={p.node.rate_hz} Hz')
        log.info(f'[CHECK] topics: odom={p.topics.odom} map={p.topics.elevation_map} '
                 f'imu={p.topics.imu} cmd_in={p.topics.cmd_in} cmd_out={p.topics.cmd_out} '
                 f'gait={p.topics.gait_cmd}')
        log.info(f'[CHECK] gait codes: flat={p.gait.flat_code} rugged={p.gait.rugged_code}, '
                 f'each sent {p.gait.send_times}x {p.gait.send_gap} s apart (lite3_climb QoS)')
        try:
            if parse_code(p.gait.rugged_code) not in (RUG_GENERAL_CODE, HSTEP_CODE):
                log.warn(f'[CHECK][WARN] rugged_code is neither RUG general '
                         f'({RUG_GENERAL_CODE:#010x}) nor H-Step ({HSTEP_CODE:#010x}), the two '
                         'rugged gaits tried on Robot 3')
        except ValueError:
            pass
        errors, warnings = validate_params(p)
        for w in warnings:
            log.warn(f'[CHECK][WARN] {w}')
        if not p.node.dry_run and MotionSimpleCMD is None:
            errors.append('transfer_interfaces is not importable: source '
                          '~/lite3_ws/install/setup.bash, or run with dry_run:=true')
        if errors:
            for e in errors:
                log.error(f'[CHECK][FAIL] {e}')
            raise SystemExit('uneven_terrain_node: parameter check failed (see log)')
        if p.node.dry_run:
            log.warn('[CHECK] DRY RUN: velocity goes to ~/cmd_vel_preview and gait codes '
                     'are only logged. Nothing is sent to the robot.')
        else:
            log.warn('[CHECK] LIVE: keep `lite3_manual` typed in a spare terminal. In auto '
                     'mode the handheld remote does not stop the robot.')
        if p.node.step_mode:
            log.warn('[CHECK] STEP MODE: the robot holds still before every transition. '
                     'Run: ros2 service call /uneven_terrain_node/continue '
                     'std_srvs/srv/Trigger')
        log.info('[CHECK] start-up checks passed')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # -------------------------------------------------------------- callbacks
    def _on_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        try:
            rot = quat_to_rot(q.x, q.y, q.z, q.w)
        except ValueError:
            self.get_logger().warn('[ODOM] zero quaternion, message ignored',
                                   throttle_duration_sec=2.0)
            return
        pos = msg.pose.pose.position
        frame = msg.header.frame_id or self.p.node.odom_frame_fallback
        if self.odom_frame is None:
            self.odom_frame = frame
            self.get_logger().info(f'[ODOM] first message: frame "{frame}", child '
                                   f'"{msg.child_frame_id}", position ({pos.x:+.3f}, '
                                   f'{pos.y:+.3f}, {pos.z:+.3f})')
            if msg.child_frame_id and msg.child_frame_id != 'base_link':
                self.get_logger().warn(
                    f'[ODOM][WARN] child frame is "{msg.child_frame_id}", not base_link: this '
                    "node expects lite3_launcher's /odom (odom_relay), not FAST-LIO's own "
                    'lidar-frame odometry')
        elif frame != self.odom_frame:
            self.get_logger().warn(f'[ODOM] frame changed {self.odom_frame} -> {frame}',
                                   throttle_duration_sec=5.0)
        self.pipe.update_base_pose(self._now(), make_transform(rot, [pos.x, pos.y, pos.z]))

    def _on_map(self, msg: GridMap):
        try:
            snap = snapshot_from_gridmap(msg, msg_to_grid)
        except (ValueError, IndexError) as e:
            self.get_logger().error(f'[MAP] cannot read the GridMap ({e})',
                                    throttle_duration_sec=5.0)
            return
        if self._first_map:
            self._first_map = False
            self.get_logger().info(f'[MAP] first elevation map: {snap.n}x{snap.n} cells of '
                                   f'{snap.res:.3f} m in "{msg.header.frame_id}", layers '
                                   f'{list(msg.layers)}')
            if 'step' not in msg.layers:
                self.get_logger().warn("[MAP] no 'step' layer: computing it with the mapper's "
                                       'own code (ElevationGrid.step_height)')
        if (self.odom_frame and msg.header.frame_id != self.odom_frame
                and not self._map_frame_warned):
            self._map_frame_warned = True
            self.get_logger().error(f'[MAP] map frame "{msg.header.frame_id}" differs from the '
                                    f'odometry frame "{self.odom_frame}": positions would not '
                                    'match. Use /odom from lite3_launcher.')
        self.pipe.set_map(self._now(), snap)

    def _on_imu(self, msg: Imu):
        pitch_up, roll, _ = tilt_from_imu(msg)     # lite3_climb's reader (deg, nose up +)
        w = msg.angular_velocity
        self.pipe.add_imu(self._now(), math.radians(roll), math.radians(-pitch_up),
                          w.x, w.y, w.z)

    def _on_cmd_in(self, msg: Twist):
        self.pipe.set_planner_cmd(self._now(),
                                  Cmd(msg.linear.x, msg.linear.y, msg.angular.z))

    # ------------------------------------------------------------------- tick
    def _on_timer(self):
        now = self._now()
        res: TickResult = self.pipe.tick(now)
        self._last_result = res
        log = self.get_logger()

        for e in res.events:
            if '[WARN]' in e or 'ABORTED' in e:
                log.warn(e)
            else:
                log.info(e)
        if res.data_issues and res.state != State.FLAT and res.cmd.is_zero():
            log.warn(f'[DATA] holding still: {"; ".join(res.data_issues)}',
                     throttle_duration_sec=2.0)
        elif res.data_issues and res.state != State.FLAT:
            log.warn(f'[DATA] on (the roller dash): {"; ".join(res.data_issues)}',
                     throttle_duration_sec=2.0)
        elif res.data_issues:
            log.warn(f'[DATA] {"; ".join(res.data_issues)}', throttle_duration_sec=5.0)
        if res.awaiting_confirm:
            log.warn(f'[STEP MODE] waiting for ~/continue: {res.pending}',
                     throttle_duration_sec=3.0)
        if res.state == State.ABORTED:
            log.error(f'[ABORTED] {self.pipe.sm.abort_reason}. Robot held still. Fix the '
                      'cause, then call ~/reset.', throttle_duration_sec=5.0)
            if self._prev_state != State.ABORTED:
                self._send_manual('aborted')
        self._prev_state = res.state

        if res.gait_request:
            self._queue_gait(res.gait_request, now)
        self._flush_codes(now)
        if res.publish_cmd:
            self.cmd_pub.publish(_twist(res.cmd))
            self._last_pub_t = now

        self.state_pub.publish(String(data=res.state.value))
        # Debug output must never take the control loop down with it.
        try:
            if self.p.node.log_every_tick:
                log.debug(json.dumps(res.debug, default=str))
            if now - self._last_debug_pub >= 1.0 / self.p.node.debug_rate_hz:
                self._last_debug_pub = now
                self.debug_pub.publish(String(data=json.dumps(res.debug, default=str)))
                self._publish_grid()
                self._publish_markers(res)
        except Exception as e:  # noqa: B902 - keep commanding the robot whatever happens
            log.error(f'[DEBUG] debug publishing failed ({type(e).__name__}: {e}); control '
                      'loop continues', throttle_duration_sec=10.0)

    # ----------------------------------------------------- gait / mode codes
    def _queue_gait(self, which: str, now: float):
        code = self._gait_codes[which]
        text = f'{which} gait code {code:#010x} on {self.p.topics.gait_cmd}'
        self.gait_preview_pub.publish(String(data=text))
        if self.p.node.dry_run:
            self.get_logger().warn(f'[DRY-RUN] would send {text} {self.p.gait.send_times}x')
            return
        if which == GAIT_RUGGED and code == 0:
            self.get_logger().error('[GAIT] rugged code is 0x0; not sent')
            return
        if self.gait_pub.get_subscription_count() == 0:
            self.get_logger().error(f'[GAIT] nobody subscribes to {self.p.topics.gait_cmd}: '
                                    'is the course bridge up? Sending anyway.')
        self._code_queue = [c for c in self._code_queue if c[2] == 'manual']
        for k in range(self.p.gait.send_times):
            self._code_queue.append((now + k * self.p.gait.send_gap, code, which))
        self.get_logger().info(f'[GAIT] sending {text}, {self.p.gait.send_times}x '
                               f'{self.p.gait.send_gap} s apart')

    def queue_code(self, code: int, label: str, now: float):
        """Send one /simple_cmd code send_times times (lite3_tiles: Enter / Exit AI)."""
        text = f'{label} code {code:#010x} on {self.p.topics.gait_cmd}'
        self.gait_preview_pub.publish(String(data=text))
        if self.p.node.dry_run:
            self.get_logger().warn(f'[DRY-RUN] would send {text} {self.p.gait.send_times}x')
            return
        self._code_queue = [c for c in self._code_queue if c[2] == 'manual']
        for k in range(self.p.gait.send_times):
            self._code_queue.append((now + k * self.p.gait.send_gap, code, label))
        self.get_logger().info(f'[GAIT] sending {text}, {self.p.gait.send_times}x '
                               f'{self.p.gait.send_gap} s apart')

    def _send_manual(self, why: str):
        if self.p.node.dry_run or not self.p.safety.manual_on_abort or self.gait_pub is None:
            return
        now = self._now()
        self._code_queue = [(now + 0.1 * k, MANUAL_CODE, 'manual') for k in range(3)]
        self.get_logger().warn(f'[MANUAL] {why}: sending manual mode (like lite3_manual). '
                               'Run lite3_auto again before the next run.')

    def _flush_codes(self, now: float):
        if self.gait_pub is None:
            self._code_queue = []
            return
        due = [c for c in self._code_queue if c[0] <= now]
        self._code_queue = [c for c in self._code_queue if c[0] > now]
        for _, code, label in due:
            msg = MotionSimpleCMD()
            msg.cmd_code = int(code)
            msg.size = int(self.p.gait.cmd_size) if label != 'manual' else 0
            msg.type = int(self.p.gait.cmd_type) if label != 'manual' else 0
            self.gait_pub.publish(msg)

    def _remind(self):
        res = self._last_result
        state = res.state.value if res else 'starting'
        if self.p.node.dry_run:
            self.get_logger().info(f'[DRY-RUN] state={state}; preview on '
                                   '~/cmd_vel_preview and ~/gait_preview')

    # --------------------------------------------------------------- services
    def _srv_continue(self, request, response):
        msg = self.pipe.sm.confirm()
        self.get_logger().info(f'[STEP MODE] {msg}')
        response.success = 'nothing pending' not in msg
        response.message = msg
        return response

    def _srv_reset(self, request, response):
        msg = self.pipe.sm.reset(self._now())
        self.pipe.reset_odometry_filter()
        self.pipe.reset_memory()      # a restarted stack starts a new odom frame
        self.get_logger().warn(f'[RESET] {msg}')
        response.success, response.message = True, msg
        return response

    def _srv_halt(self, request, response):
        msg = self.pipe.sm.halt(self._now(), '~/halt service')
        self.get_logger().warn(f'[HALT] {msg}')
        response.success, response.message = True, msg
        return response

    def _srv_status(self, request, response):
        res = self._last_result
        response.success = res is not None
        response.message = json.dumps(res.debug, default=str) if res else 'no tick yet'
        return response

    def _srv_enable(self, request, response):
        self.pipe.enabled = bool(request.data)
        state = self.pipe.sm.state
        msg = f'enabled={self.pipe.enabled} (state {state.value})'
        if not request.data and state not in (State.FLAT, State.RUGGED_HOLD):
            msg += ' WARNING: disabled while not in FLAT; gait may still be rugged'
        self.get_logger().warn(f'[ENABLE] {msg}')
        response.success, response.message = True, msg
        return response

    def _srv_keep_rugged(self, request, response):
        self.pipe.sm.keep_rugged = bool(request.data)
        msg = f'keep_rugged={self.pipe.sm.keep_rugged} (state {self.pipe.sm.state.value})'
        self.get_logger().info(f'[KEEP_RUGGED] {msg}')
        response.success, response.message = True, msg
        return response

    def tick(self):
        """One control tick, for a host that drives this node's timing (lite3_tiles)."""
        self._on_timer()

    # ------------------------------------------------------------------ debug
    def _publish_grid(self):
        a = self.pipe.analysis
        if a is None or self.pipe.map is None or not self.odom_frame:
            return
        g = self.pipe.map.geometry
        grid = OccupancyGrid()
        grid.header.frame_id = self.odom_frame
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.resolution = float(g.resolution)
        grid.info.width = grid.info.height = int(g.n)
        grid.info.origin.position.x = float(g.origin_x)
        grid.info.origin.position.y = float(g.origin_y)
        grid.info.origin.position.z = float(a.ground_ref)
        grid.info.origin.orientation.w = 1.0
        vals = np.zeros(a.classes.shape, dtype=np.int8)
        for cls, v in _GRID_VALUE.items():
            vals[a.classes == cls] = v
        grid.data = vals.T.ravel().tolist()      # OccupancyGrid is row-major in y
        self.grid_pub.publish(grid)

    def _publish_markers(self, res: TickResult):
        if not self.odom_frame:
            return
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()

        def marker(mid, mtype, color):
            m = Marker()
            m.header.frame_id = self.odom_frame
            m.header.stamp = stamp
            m.ns = 'uneven_terrain'
            m.id = mid
            m.type = mtype
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            m.color = ColorRGBA(r=float(color[0]), g=float(color[1]), b=float(color[2]),
                                a=float(color[3]))     # ints fail rclpy's type check
            return m

        z = self.pipe.ground_ref or 0.0
        plan = res.plan
        if plan is not None:
            m = marker(0, Marker.ARROW, (0.1, 0.4, 1.0, 1.0))
            m.pose.position.x, m.pose.position.y = plan.staging_xy
            m.pose.position.z = z + 0.05
            m.pose.orientation.z = math.sin(plan.heading / 2.0)
            m.pose.orientation.w = math.cos(plan.heading / 2.0)
            m.scale.x, m.scale.y, m.scale.z = 0.35, 0.04, 0.04
            arr.markers.append(m)
            m = marker(1, Marker.SPHERE, (1.0, 0.6, 0.0, 1.0))
            m.pose.position.x, m.pose.position.y = plan.entry_xy
            m.pose.position.z = z + 0.05
            m.scale.x = m.scale.y = m.scale.z = 0.06
            arr.markers.append(m)
        else:
            for mid in (0, 1):
                m = marker(mid, Marker.SPHERE, (0, 0, 0, 0))
                m.action = Marker.DELETE
                arr.markers.append(m)

        if res.feet_xy is not None:
            for i, (xy, st) in enumerate(zip(res.feet_xy, res.feet_status)):
                color = {FOOT_FLAT: (0.1, 0.9, 0.1, 1.0),
                         FOOT_UNEVEN: (1.0, 0.1, 0.1, 1.0),
                         FOOT_ROUGH: (1.0, 0.5, 0.0, 1.0)}.get(st, (0.6, 0.6, 0.6, 1.0))
                m = marker(10 + i, Marker.SPHERE, color)
                m.pose.position.x, m.pose.position.y = float(xy[0]), float(xy[1])
                m.pose.position.z = z + 0.02
                m.scale.x = m.scale.y = m.scale.z = 0.05
                arr.markers.append(m)
            m = marker(20, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0))
            c = res.feet_xy.mean(axis=0)
            m.pose.position.x, m.pose.position.y = float(c[0]), float(c[1])
            m.pose.position.z = z + 0.7
            m.scale.z = 0.08
            pend = ' (WAITING ~/continue)' if res.awaiting_confirm else ''
            feet = ' '.join(f'{n}:{_FOOT_LETTER.get(s, "?")}'
                            for n, s in zip(FOOT_NAMES, res.feet_status))
            m.text = f'{res.state.value}{pend}\n{feet}'
            arr.markers.append(m)

        cor = res.corridor
        m = marker(30, Marker.LINE_STRIP, (1.0, 1.0, 0.0, 0.8))
        m.scale.x = 0.01
        if cor is not None:
            d = np.array(cor.direction)
            pv = np.array([-d[1], d[0]])
            s0 = np.array(cor.start_xy)
            corners = [s0 + pv * cor.half_width, s0 + d * cor.length + pv * cor.half_width,
                       s0 + d * cor.length - pv * cor.half_width, s0 - pv * cor.half_width,
                       s0 + pv * cor.half_width]
            m.points = [Point(x=float(c[0]), y=float(c[1]), z=z + 0.03) for c in corners]
        else:
            m.action = Marker.DELETE
        arr.markers.append(m)

        line = self.pipe.sm.crossing_line()      # lane held while crossing
        m = marker(40, Marker.LINE_STRIP, (0.0, 1.0, 1.0, 0.9))
        m.scale.x = 0.015
        if line is not None:
            (ox, oy), h = line
            m.points = [Point(x=float(ox + s * math.cos(h)), y=float(oy + s * math.sin(h)),
                              z=z + 0.04) for s in (-0.6, 1.8)]
        else:
            m.action = Marker.DELETE
        arr.markers.append(m)
        self.marker_pub.publish(arr)

    # --------------------------------------------------------------- shutdown
    def driving(self) -> bool:
        """Tell whether this node has been commanding the robot (so it must stop it)."""
        state = self.pipe.sm.state
        return (state != State.FLAT
                or self._now() - self._last_pub_t <= self.p.node.idle_release_s + 0.5)

    def stop_robot(self, manual: bool):
        """Zero speed (and manual mode) before exiting. Best effort."""
        try:
            self.cmd_pub.publish(Twist())
            if manual and self.gait_pub is not None:
                self.gait_pub.publish(MotionSimpleCMD(cmd_code=MANUAL_CODE, size=0, type=0))
        except Exception:  # noqa: B902 - best effort during shutdown
            pass


def _twist(cmd: Cmd) -> Twist:
    t = Twist()
    t.linear.x, t.linear.y, t.angular.z = float(cmd.vx), float(cmd.vy), float(cmd.wz)
    return t


def main(args=None):
    # Handle Ctrl+C ourselves. With rclpy's default handler the context is already
    # shut down when the finally-block runs, so the zero command silently fails.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = UnevenTerrainNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except SystemExit as e:
        if node is None:
            print(f'[uneven_terrain_node] {e}')
    finally:
        if node is not None:
            if node.driving():
                manual = (node.p.safety.manual_on_abort and not node.p.node.dry_run
                          and node.pipe.sm.state != State.FLAT)
                for _ in range(3):
                    node.stop_robot(manual)
                    time.sleep(0.1)
                print('[uneven_terrain_node] [SHUTDOWN] sent zero velocity'
                      + (' and manual mode' if manual else ''), flush=True)
            else:
                print('[uneven_terrain_node] [SHUTDOWN] idle: nothing sent', flush=True)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
