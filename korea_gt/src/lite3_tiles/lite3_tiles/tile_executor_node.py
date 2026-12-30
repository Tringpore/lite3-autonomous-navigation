"""
tile_executor: the tile executor as a ROS 2 node (Humble and Jazzy).

  ros2 run lite3_tiles tile_executor --ros-args -p use_terrain_node:=true
  ros2 run lite3_tiles tile_executor --ros-args -p in_process:=true --params-file \
      $(ros2 pkg prefix lite3_uneven_terrain)/share/lite3_uneven_terrain/config/uneven_terrain.yaml

in_process (the robot default since 8 Nov, tiles.launch.py): the terrain teammate's
uneven_terrain_node runs inside this process, and one control loop drives both. Every tick:
read the terrain node's state and class map directly, step the executor, hand the speed
request, ~/enable and keep_rugged straight to the terrain node, tick it. No topics or service
calls in between (no lost or late messages, no retries), and the same order as the
simulators. The terrain node keeps its own topics and services (~/continue, ~/reset, ~/state,
~/class_map, ~/debug), so the lab commands are unchanged; it publishes /cmd_vel and the gait
codes as before. Without in_process the two nodes talk over the topics below.

In (all optional except /odom and /imu/data):
  /odom                                nav_msgs/Odometry    pose (odom frame = the grid's frame)
  /imu/data                            sensor_msgs/Imu      heading (orientation) + body rates
  /uneven_terrain_node/class_map       nav_msgs/OccupancyGrid  -> tile map
  /uneven_terrain_node/state           std_msgs/String      the terrain node's state
  /uneven_terrain_node/debug           std_msgs/String      JSON: wall_ahead, sm.planner_steering
  /uneven_terrain_node/enable          std_srvs/SetBool     (client) active only for CROSS steps
                                                            and mid-crossing; pass-through else
  /uneven_terrain_node/keep_rugged     std_srvs/SetBool     (client) rugged gait between modules
  /curtain_detector/check              std_srvs/Trigger     (client, optional) one camera check for
                                                            curtains; JSON answer, see curtains.py
  ~/command                            std_msgs/String      "goal I J" | "explore" |
                                                            "explore exit" (stop once out of
                                                            the maze) | "stop" |
                                                            (a repeat within 2 s is ignored) |
                                                            "regrid" (tile grid = pose now) |
                                                            "photo ID S" (stand still S s at
                                                            the next step boundary, flat tiles
                                                            only: photo.py; not in cmd_id);
                                                            cmd_id in ~/status counts them
Out:
  /cmd_vel_nav                         geometry_msgs/Twist  speed requests (the terrain node's
                                                            planner input), only while active
  ~/status                             std_msgs/String      JSON, 2 Hz and on every change
                                                            (ready / not_ready: would a goal
                                                            or explore be taken now;
                                                            photo_id / photo_state /
                                                            photo_tile: the photo stop)
  /tiles                               std_msgs/String      JSON tile map, 1 Hz
  /tiles/markers                       visualization_msgs/MarkerArray  (RViz, odom frame)
  /elevation_mapper/clear              geometry_msgs/PointStamped  forget a disc of the height
                                                            map (z = radius): after a curtain
Services: ~/stop (std_srvs/Trigger): zero speed now, then idle.

The tile grid is set at the first pose after start-up (the robot standing on the first tile,
facing along the tiles), or by "regrid". Then it is moved onto the walls the class map sees
(grid_fit, grid_snap:=true): in the first 3 s, and between steps when odometry has drifted,
so the start pose need not be exactly on the tile centre or square. The start tile is a room
(start_room:=true, default): its left, right and back edges are fixed virtual walls, the only
way out is ahead; start_room:=false closes only the edge behind (close_behind, see the
README). Heading = IMU yaw + an offset fixed when the grid is set (FAST-LIO's odometry
jumped while the feet slipped in ladder_6; the IMU heading did not). The tile map is not
updated while the sensors can't be trusted (curtains.MapFreeze: through a curtain, on
stairs, body tilted or rocking).

Safety: while active, if /odom or /imu/data is older than data_timeout (0.5 s), it sends zero
speed and waits (status HOLD). "stop" or ~/stop: zero speed, idle. The real stop is still
Enter on the typed `lite3_manual`: on the terrain the terrain node walks without a planner.
"""

from collections import deque
import json
import math
import time
from typing import Optional

from geometry_msgs.msg import Point, PointStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger
from visualization_msgs.msg import Marker, MarkerArray

try:                                   # the stairs (lite3_climb's /climb_stairs) are optional
    from lite3_interfaces.action import ClimbStairs
    from lite3_interfaces.msg import StairsStatus
    from rclpy.action import ActionClient
except ImportError:                    # lite3_interfaces not built: no stairs
    ClimbStairs = StairsStatus = ActionClient = None

from .arc import ArcParams
from .curtains import MapFreeze
from .executor import ExecObs, ExecParams, odom_jump_limit, SideParams
from .grid_fit import GridSnap
from .mission import (EXPLORED, feet_on_terrain, hand_tile, Mission, resume_flat,
                      resume_pose, resume_terrain, terrain_idle, terrain_push)
from .photo import photo_kind, PhotoStop
from .rooms import RoomFinder, RoomParams
from .routines import FAILED, RUNNING
from .tiles import ClassGrid, DIRS, edge_key, EdgeInfo, stairs_tile, stairs_view, TileGrid, TileMap

KIND_RGBA = {'flat': (0.2, 0.8, 0.2, 0.35), 'uneven': (1.0, 0.55, 0.0, 0.45),
             'blocked': (0.9, 0.1, 0.1, 0.45), 'unknown': (0.6, 0.6, 0.6, 0.15)}
EDGE_RGBA = {'wall': (0.9, 0.0, 0.0, 1.0), 'open': (0.0, 0.7, 0.0, 1.0)}
ROLLER_RGBA = (0.9, 0.3, 1.0, 1.0)     # a roller tile's label and pipe line (roller_detect)


def roller_line(grid, tile, axis, at: float, length: float = 0.8):
    """
    Return the two ends (map xy) of a roller's pipe on a tile, or None.

    `axis` the tile axis the pipe runs along ('u' / 'v', module_kind's slots), `at` its
    position across the tile, 0-1 along the other axis (0.5 the centre line).
    """
    if axis not in ('u', 'v'):
        return None
    off = (float(at) - 0.5) * grid.size
    half = 0.5 * length
    if axis == 'u':        # along u, at v = off
        pts = np.array([[-half, off], [half, off]])
    else:                  # along v, at u = off
        pts = np.array([[off, -half], [off, half]])
    return [tuple(map(float, grid.to_world(tile, q))) for q in pts]


def yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def roll_pitch_deg(q) -> tuple:
    """(roll, pitch) in degrees from a quaternion."""
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    return math.degrees(roll), math.degrees(pitch)


class RemoteBool:
    """A SetBool service of the terrain node kept equal to a wanted value (async, retried)."""

    def __init__(self, node: Node, srv: str, on: str, off: str):
        self.node, self.on, self.off = node, on, off
        self.cli = node.create_client(SetBool, srv)
        self.state = None             # last value the terrain node confirmed
        self.call = None              # (wanted, future) in flight
        self.last_try = -math.inf

    def sync(self, want: bool, now: float):
        if self.call is not None:
            wanted, fut = self.call
            if not fut.done():
                return
            self.call = None
            res = fut.result()
            if res is not None and res.success:
                self.state = wanted
                self.node.get_logger().info(self.on if wanted else self.off)
        if want == self.state:
            return
        if now - self.last_try < 0.5 or not self.cli.service_is_ready():
            return
        self.last_try = now
        self.call = (want, self.cli.call_async(SetBool.Request(data=want)))


def depth_refusal(last_t: Optional[float], now: float, max_age: float = 2.0) -> Optional[str]:
    """
    Say why a mission must not start with the depth camera silent, or None if it may.

    21 Nov V42: the depth relay read nothing all run ('no camera_info yet: nothing from the
    camera in the source domain'); the lidar does not see the floor just ahead, so the ladder
    in front of the start tile stayed unseen and the first step walked onto it in the flat gait
    (pitch +35.5 deg, abort). last_t: the time of the last depth camera_info (None: never).
    """
    if last_t is None:
        return 'no depth camera image yet'
    if now - last_t > max_age:
        return f'the depth camera silent for {now - last_t:.0f} s'
    return None


def parse_edges(text: str) -> tuple:
    """Parse 'i,j:i,j;i,j:i,j' into ((tile, tile), ...); 'none' or '' -> ()."""
    out = []
    text = text.strip()
    if text.lower() in ('', 'none', 'off', 'false'):
        return ()
    for part in text.split(';'):
        a, b = part.split(':')
        ta = tuple(int(v) for v in a.split(','))
        tb = tuple(int(v) for v in b.split(','))
        if len(ta) != 2 or len(tb) != 2 or abs(ta[0] - tb[0]) + abs(ta[1] - tb[1]) != 1:
            raise ValueError(f'curtain_last: {part!r} is not two neighbouring tiles i,j:i,j')
        out.append((ta, tb))
    return tuple(out)


def clear_radius(why: str, clear_r: float, jump_clear_r: float) -> float:
    """Radius of the height-map clear after a freeze: wider after an odometry height jump."""
    return jump_clear_r if 'height jump' in (why or '') else clear_r


def forget_kinds_near(modules, grid, xy, r: float, keep=()) -> list:
    """
    Drop the identifier's votes for tiles within r of xy (not those stood on); the dropped.

    keep: tiles the robot stood on level (Mission.level_tiles), kept too: their 'flat' is the
    floor under the feet, not the map's cells (21 Nov V50: course 3's low tile before the
    stairs must stay flat for the stairs look from it through the clears after the jumps).
    """
    if modules is None or grid is None:
        return []
    votes = modules.votes
    out = []
    for t in sorted(set(votes.hist) | set(votes.kinds)):
        if t in votes.frozen or t in keep:
            continue                          # stood on: the map under the feet is not live
        c = grid.centre(t)
        if math.hypot(float(c[0]) - xy[0], float(c[1]) - xy[1]) <= r:
            votes.drop(t)
            out.append(t)
    return out


def class_grid_of(pipe) -> ClassGrid:
    """Return the terrain pipeline's class map (as its ~/class_map), without a topic."""
    from lite3_uneven_terrain.common import TerrainClass
    value = {TerrainClass.UNKNOWN: -1, TerrainClass.FLAT: 0, TerrainClass.UNEVEN: 60,
             TerrainClass.OBSTACLE: 100}
    a, g = pipe.analysis, pipe.map.geometry
    vals = np.full(a.classes.shape, -1, dtype=int)
    for c, v in value.items():
        vals[a.classes == c] = v
    return ClassGrid(vals.T, (g.origin_x, g.origin_y), g.resolution)


def to_class_grid(msg: OccupancyGrid) -> ClassGrid:
    info = msg.info
    data = np.asarray(msg.data, dtype=int).reshape(info.height, info.width)
    return ClassGrid(data, (info.origin.position.x, info.origin.position.y), info.resolution)


class TileExecutorNode(Node):
    def __init__(self, **kwargs):
        super().__init__('tile_executor', **kwargs)
        p = self.declare_parameter
        self.use_terrain = p('use_terrain_node', True).value
        self.in_process = p('in_process', False).value    # see the module doc
        self.side_cross = bool(p('side_cross', True).value)  # ExecParams.side_cross
        self.side_into = float(p('side_into', 0.25).value)    # SideParams.into (m)
        self.side_min_gap = float(p('side_min_gap', 0.0).value)  # SideParams.min_gap (m)
        # Module kinds from the height map (module_kind.py: ladder / blocks / ramps, and which
        # way a ladder's slots run), logged as [KIND] and shown on /tiles/markers. With it on,
        # side_cross goes sideways only onto an identified ladder met as one of side_cases
        # ('C': across its slots, as course 2; 'D': along them); off: any module, as before.
        self.ladder_detect = bool(p('ladder_detect', True).value)
        self.side_cases = str(p('side_cases', 'CD').value).upper()
        # The arc (19 Nov, the user; arc.py ArcCross): an identified ladder (either slot case)
        # with a 90 deg turn after it, in one curve from the flat tile instead of SideCross.
        # Off by default (not yet run on the robot); needs ladder_detect and in_process.
        self.ladder_arc = bool(p('ladder_arc', True).value)   # on by default (20 Nov)
        # 22 Nov F16, the user: always sideways onto and off a ladder (instead of the arc and
        # the head-on crossing)
        self.ladder_side_always = bool(p('ladder_side_always', True).value)
        # 22 Nov, the user: the sidestep's speed (m/s; 0: terrain_speed x SideParams 0.10)
        self.side_speed = float(p('side_speed', 0.25).value)
        # 21 Nov (the user): the arc from a module before the ladder too (course 2's slopes);
        # on by default since 21 Nov (the user: always the arc)
        self.arc_from_module = bool(p('arc_from_module', True).value)
        # 20 Nov V14-V17 (course 2): never turn on an identified ladder's slats (SideOff), and
        # SideCross from a module tile (off: tilted 30 deg in the simulator). executor.py.
        self.ladder_step_off = bool(p('ladder_step_off', True).value)
        # 22 Nov, the user: the ladder look before a ladder (sides, far edge), and a ladder turn
        # with a possible room beside it on the higher tile, no arc (ExecParams)
        self.ladder_peek = bool(p('ladder_peek', True).value)
        self.ladder_peek_s = float(p('ladder_peek_s', 2.5).value)
        self.ladder_turn_by_level = bool(p('ladder_turn_by_level', True).value)
        self.side_from_module = bool(p('side_from_module', False).value)
        # 21 Nov, the low floor 13 cm below the start tile: the terrain node's relevel on a tile
        # identified as flat (level_hint) and the CROSS stops on a low flat goal (executor.py).
        self.low_floor = bool(p('low_floor', True).value)
        from .arc import MAX_SPEED
        d = ArcParams()
        # m/s: at most arc.MAX_SPEED (0.25, the fastest this stack has driven the robot)
        self.arc_speed = min(MAX_SPEED, max(0.05, float(p('arc_speed', d.speed).value)))
        self.arc_radius = float(p('arc_radius', d.radius).value)    # m, the quarter circle
        self.arc_offset = float(p('arc_offset', d.offset).value)    # m to the turn side first
        self.arc_gait = str(p('arc_gait', d.gait).value).lower()    # 'rugged' or 'flat'
        # through a doorway into the ladder: the line-up within its mapped gap (21 Nov)
        self.arc_door_lineup = bool(p('arc_door_lineup', d.door_lineup).value)
        if self.arc_gait not in ('rugged', 'flat'):
            self.get_logger().error(f'arc_gait "{self.arc_gait}": rugged or flat; rugged')
            self.arc_gait = 'rugged'
        # 22 Nov, the roller (docs/PLAN_roller.md): module_kind's roller test (kind 'roller',
        # needs ladder_detect) and how a roller tile is crossed (ExecParams.roller_strategy:
        # forward / side_in / side_off). Off by default: no 'roller' verdicts, as before.
        self.roller_detect = bool(p('roller_detect', True).value)
        self.roller_strategy = str(p('roller_strategy', 'forward').value).strip().lower()
        # The terrain node's crossing speed over a roller (ExecParams.roller_speed; 22 Nov R6b)
        self.roller_speed = float(p('roller_speed', 0.45).value)
        self.roller_speed_all = bool(p('roller_speed_all_modules', False).value)
        self.roller_overrun = float(p('roller_overrun', 0.45).value)   # (22 Nov R6c)
        self.roller_dash = bool(p('roller_dash', True).value)          # (22 Nov, after R6e)
        self.roller_dash_gap = float(p('roller_dash_gap', 0.10).value)
        self.roller_dash_pause = float(p('roller_dash_pause', 1.0).value)
        self.cross_speed_base = None     # the node's (straight_speed, max_vx) outside a roller
        from .executor import ROLLER_STRATEGIES
        if self.roller_strategy not in ROLLER_STRATEGIES:
            self.get_logger().error(f'roller_strategy "{self.roller_strategy}": one of '
                                    f'{", ".join(ROLLER_STRATEGIES)}; forward')
            self.roller_strategy = 'forward'
        if self.roller_detect and not self.ladder_detect:
            self.get_logger().warn('roller_detect needs ladder_detect:=true (the module '
                                   'identifier): no roller in this run')
        elif self.roller_detect:
            self.get_logger().info(f'roller_detect: a roller tile is identified (kind roller), '
                                   f'no turn on it, crossed {self.roller_strategy}')
        self.modules = None
        self.held_start = None           # (goal, mode, exit_mode) waiting for the floor height
        self.mods_new = False         # a new height map for the module kinds (every map)
        # The start is a room (organisers, 16 Nov): fixed virtual walls left, right and behind
        # tile (0, 0). start_room:=false close_behind:=true: only the one behind, as before.
        self.start_room = bool(p('start_room', True).value)
        # One factor for the speeds on uneven terrain (terrain_speed.py; 1.0 = as before).
        from . import terrain_speed
        self.terrain_speed = terrain_speed.clamp(p('terrain_speed', 1.0).value)
        # Lab knobs from the 18 Nov timing review; the defaults are the values used so far.
        # (module_turn_phases 1 by default since 21 Nov, the user: every module, the slopes
        # too; it was 2, and 1 in the lab runs since V16 with the --launch knob)
        self.module_turn_phases = max(1, int(p('module_turn_phases', 1).value))
        # lite3_course's scene_node takes the photo 0.7 s into the hold (19 Nov: 0.25 s was too
        # soon for the robot to settle): never shorter than 1.0 s.
        self.room_photo_s = max(1.0, float(p('room_photo_s', 1.0).value))
        self.room_door_look_s = max(0.0, float(p('room_door_look_s', 3.0).value))
        # 20 Nov (the user): T / Y junctions (Mission): look both ways before choosing; in
        # 'explore exit', finish the inside of the course (the arena) before leaving.
        self.junction_look = bool(p('junction_look', True).value)
        self.finish_inside = bool(p('finish_inside', True).value)
        # 21 Nov: stairs found, both ends seen another way: climbed once before the end.
        self.climb_found_stairs = bool(p('climb_found_stairs', True).value)
        # 21 Nov, the user: room photos from a ladder way in, unless switched off.
        self.room_photos_on_ladder = bool(p('room_photos_on_ladder', True).value)
        # 22 Nov review, the time budget: after this many s of the mission no more exploring;
        # the room photos in reach, then the way out (Mission._deadline). 0: off.
        self.deadline_s = max(0.0, float(p('deadline_s', 0.0).value))
        self.side_gait_s = max(2.0, float(p('side_gait_s', 2.0).value))    # 20 Nov bags (was 3.0)
        self.side_settle_max = max(1.0, float(p('side_settle_max', 1.2).value))
        # The exit curtain by hand until the detector is in: 'i,j:i,j' (the two tiles either
        # side, start-tile coordinates), several joined by ';'. 'none': off.
        self.curtain_last = parse_edges(str(p('curtain_last', 'none').value))
        # The stairs in the manufacturer's AI gait (17 Nov, the course team: only from 1 cell
        # before to 1 cell after the stairs; Enter AI 0x21010528 / Exit AI 0x2101052B).
        # Off until the robot's AI mode is unlocked and tried on flat floor; needs in_process.
        self.stairs_ai = bool(p('stairs_ai', False).value)
        # The start room never holds a survivor or a QR (organisers, 16 Nov): the tree's photo
        # of the start tile is skipped at once (F4 took it: 2.5 s for a view of the ladder).
        self.start_photo = bool(p('start_photo', False).value)
        # The first step of a run waits this long (s) for the tree's photo of the start tile
        # (17 Nov F2 / F3: asked 0.05 s after the first step had started). 0: no wait (with
        # start_photo off there is nothing to wait for).
        self.start_photo_wait = float(p('start_photo_wait', 0.0).value)
        self.start_wait_until = None
        self.ai_active = False        # Enter AI sent and not yet left: Exit AI before stopping
        self.close_behind = p('close_behind', True).value
        # 22 Nov F27: the start at the arena's edge: the tiles beside it walled behind too
        self.close_behind_row = bool(p('close_behind_row', True).value)
        # Rooms (rooms.py: three walls, one way in, inside the arena), logged as [ROOM], shown
        # on /tiles/markers and in ~/status; exploring photographs each from its way in
        # (room_looks, /scene/trigger). arena: the course in tiles, either way round ('3x5';
        # '' for no limit).
        self.rooms_on = bool(p('rooms', True).value)
        self.room_looks = bool(p('room_looks', True).value)
        arena = str(p('arena', '3x5').value).lower().replace(' ', '')
        try:
            self.arena = tuple(int(v) for v in arena.split('x')) if arena else (0, 0)
        except ValueError:
            self.get_logger().error(f'arena "{arena}": expected e.g. 3x5; no limit')
            self.arena = (0, 0)
        self.rooms = None
        self.cell_m = float(p('cell_m', 1.02).value)   # the organisers' cell-centre spacing
        self.trigger_pub = self.create_publisher(String, '/scene/trigger', 10)
        self.rate = p('rate_hz', 20.0).value
        self.data_timeout = p('data_timeout', 0.5).value
        self.blocked_dist = p('blocked_distance', 0.45).value    # wall_stop_distance + 0.05
        self.map_period = p('map_period', 0.5).value
        self.cmd_topic = p('cmd_topic', '/cmd_vel_nav').value
        node = p('terrain_node', '/uneven_terrain_node').value
        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.status_pub = self.create_publisher(String, '~/status', 10)
        self.tiles_pub = self.create_publisher(String, '/tiles', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/tiles/markers', 1)
        # What the robot is deciding (decision_viz: goal, plan, step now, rooms) and the tile
        # cost map, for RViz (21 Nov, the user)
        from nav_msgs.msg import OccupancyGrid
        self.decision_pub = self.create_publisher(MarkerArray, '/tiles/decision', 1)
        self.cost_pub = self.create_publisher(OccupancyGrid, '/tiles/cost', 1)
        self.create_subscription(Odometry, p('odom_topic', '/odom').value, self._on_odom,
                                 qos_profile_sensor_data)
        self.create_subscription(Imu, p('imu_topic', '/imu/data').value, self._on_imu,
                                 qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, node + '/class_map', self._on_class_map, 1)
        self.create_subscription(String, node + '/state', self._on_state, 10)
        self.create_subscription(String, node + '/debug', self._on_debug, 10)
        self.create_subscription(String, '~/command', self._on_command, 10)
        # 21 Nov V42: no mission with the depth camera silent (the near field is blind).
        self.require_depth = bool(p('require_depth', True).value)
        self.depth_t = None
        depth_info = p('depth_info_topic', '/camera/depth_relay/camera_info').value
        if self.require_depth and depth_info:
            self.create_subscription(CameraInfo, depth_info, self._on_depth_info,
                                     qos_profile_sensor_data)
        self.create_service(Trigger, '~/stop', self._srv_stop)
        # The terrain node's ~/enable: active only for CROSS steps and mid-crossing, pass-
        # through otherwise (Executor.terrain_wanted); active again when no mission runs.
        self.enable = RemoteBool(self, node + '/enable', 'terrain node active',
                                 'terrain node pass-through')
        self.keep = RemoteBool(self, node + '/keep_rugged', 'terrain node: keep the rugged gait',
                               'terrain node: flat gait after the zone')
        self.tn = None                # the terrain node object (in_process), see attach_terrain
        self.tn_analysis = None       # its last class map handed to the tile map
        self.tn_blocked = False
        self.timer = self.create_timer(1.0 / self.rate, self._tick)
        self.create_timer(1.0, self._publish_tiles)

        self.pose = None              # (x, y, odom yaw), time
        self.pose_z = None            # odometry height (MapFreeze: height jumps, 17 Nov C2)
        self.pose_t = None
        self.imu_yaw = None
        self.imu_t = None
        self.rates = (0.0, 0.0, 0.0)
        self.yaw_offset = None        # map yaw = imu yaw + offset
        self.node_state = None
        self.node_state_t = None
        self.wall_ahead = None
        self.steering = False
        self.cls = None
        self.cls_new = False
        self.next_map = 0.0
        self.tm: Optional[TileMap] = None
        self.snap: Optional[GridSnap] = None      # grid onto the walls (grid_fit)
        self.snap_on = p('grid_snap', True).value
        self.snap_logged = 0
        self.freeze = MapFreeze()     # no tile map updates while the sensors can't be trusted
        # The clear after an odometry height jump: everything drawn during the jump is too high
        # or low, not only beside the body (17 Nov C6: the curtain's 0.9 m left the floor tile
        # (0, 1) > 1 m away with false height layers, read 'stairs' / 'blocks' ~250 times). The
        # elevation map is 6 m across: 3 m clears all of it. The identifier's votes there go too.
        self.jump_clear_r = float(p('jump_clear_r', 3.0).value)
        self.clear_pub = self.create_publisher(PointStamped, '/elevation_mapper/clear', 10)
        self._setup_odom_watchdog(p)
        self.tilt_deg = 0.0
        self.roll_deg = self.pitch_deg = None     # |roll|, |pitch| (Cross's push)
        self.step_down = None                     # (t, m to the nearest step down ahead)
        self.step_up = None                       # (t, m, height): the first step up ahead
        self.step_wall = None                     # (t, m): the nearest wall ahead (F31)
        self.curtain_cli = self.create_client(
            Trigger, p('curtain_service', '/curtain_detector/check').value)
        self.reset_cli = self.create_client(Trigger, node + '/reset')   # separate process
        # Stairs: the step detector's view (/stairs_status, from climb_action_server) marks
        # stairs tiles; a CLIMB step sends /climb_stairs and waits for its result.
        self.stairs_tiles = int(p('stairs_tiles', 1).value)
        self.stairs_min_step = float(p('stairs_min_step', 0.08).value)   # m, see _on_stairs
        self.stairs_min_risers = int(p('stairs_min_risers', 3).value)    # the course's stairs: 3
        # (time, risers in a row, first riser m, its height, hidden) from the step detector
        self.risers = (None, 0, None, None, False)
        self.clear_riser = None        # m to the first riser not hidden (_on_detection)
        self.stairs_seen = None        # (time, m to the first riser, hidden) while stairs ahead
        self.centres = deque(maxlen=40)  # (time, m left): the stairs' middle, read square on
        self.stairs_votes = {}         # stairs tile -> times seen in a row
        self.climb_cli = None
        self.climb_gh = None           # the running goal's handle
        self.climb_sent = False
        self.climb_refused = None      # a request answered here without sending it
        self.climb_stage = ''
        if p('stairs', True).value and ClimbStairs is not None:
            self.climb_cli = ActionClient(self, ClimbStairs, p('climb_action', '/climb_stairs')
                                          .value)
            self.create_subscription(StairsStatus, p('stairs_status', '/stairs_status').value,
                                     self._on_stairs, 10)
            self.create_subscription(String, p('step_detection', '/step_detector/detection')
                                     .value, self._on_detection, 10)
        elif ClimbStairs is None:
            self.get_logger().warn('lite3_interfaces not found: no stairs (CLIMB) in this run')
        self.curtain_on = p('curtain_checks', True).value
        self.curtain_call = None      # future in flight
        self.ex: Optional[Mission] = None
        self.mode = 'IDLE'            # IDLE | GOAL | EXPLORE
        self.status = 'IDLE'
        self.last_status = None
        self.logged = 0
        self.last_cmd = ('', 0.0)     # (text, time): repeats within 2 s are ignored
        # Stopped (a mission before, none now): the tiles the robot is on, in order (driven by
        # hand at a penalty); the next command resumes from where it is (Mission resume=).
        self.idle_path = []
        self.idle_anchor = None       # (x, y, yaw, said) at the stop: moved away = by hand
        self.cmd_id = 0               # counts accepted commands; in ~/status, so a caller can
        #                               tell its own result from an older one
        self.photo = PhotoStop()      # "photo ID S": a still robot for the camera (photo.py)
        self.get_logger().info(f'tile_executor: waiting for /odom and /imu/data; commands on '
                               f'{self.get_name()}/command ("goal I J", "explore", "stop", '
                               f'"regrid"); speed requests on {self.cmd_topic}')

    def attach_terrain(self, tn):
        """Drive the terrain node `tn` (same process) from this node's control loop."""
        self.tn = tn
        tn.timer.cancel()                       # ticked from _tick, after the executor
        rate = float(tn.p.node.rate_hz)
        if abs(rate - self.rate) > 1e-6:
            self.timer.cancel()
            self.rate = rate
            self.timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(f'terrain node in this process: one control loop at '
                               f'{rate:.0f} Hz (tile executor, then the terrain node)')
        from . import terrain_speed
        for line in terrain_speed.apply_terrain(tn.p, self.terrain_speed):
            self.get_logger().warn(f'terrain_speed x{self.terrain_speed:.2f}: {line}')

    # ------------------------------------------------------------------ inputs
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_depth_info(self, _msg):
        self.depth_t = self._now()

    def _on_odom(self, msg: Odometry):
        q = msg.pose.pose.orientation
        self.pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(q))
        self.pose_z = float(msg.pose.pose.position.z)   # for MapFreeze's height-jump check
        r_, p_ = roll_pitch_deg(q)
        self.odom_rp = (r_, p_)                         # (the watchdog's level check, R6w)
        self.pose_t = self._now()
        if self.tm is None and self.imu_yaw is not None:
            self._regrid()

    def _on_detection(self, msg: String):
        """Count the risers in a row ahead (the same view /stairs_status is made from)."""
        try:
            det = json.loads(msg.data)
            edges = det.get('edges') or []
        except (ValueError, AttributeError):
            return
        now = self._now()
        self.risers = (now,) + tuple(stairs_view(edges))
        self.clear_riser = next((float(e['distance']) for e in edges
                                 if e.get('kind') == 'up' and not e.get('via_gap')
                                 and e.get('distance') is not None), None)
        downs = [float(e['distance']) for e in edges
                 if e.get('kind') == 'down' and e.get('distance') is not None]
        self.step_down = (now, min(downs) if downs else None)
        # 22 Nov F21: a step up (a high flat tile the map took for floor) ahead: (t, m, height).
        # The first up edge, hidden at the feet too (its distance: where the unseen part
        # starts); not on stairs (two risers or more in a row: the CLIMB's business).
        ups = [(float(e['distance']), float(e['height'])) for e in edges
               if e.get('kind') == 'up' and e.get('distance') is not None
               and e.get('height') is not None]
        self.step_up = (now, ups[0][0], ups[0][1]) if ups and self.risers[1] < 2 else None
        # 22 Nov F31: a wall the step detector sees ahead (the map just cleared on the landing)
        walls = sorted((float(e['distance']), bool(e.get('via_gap'))) for e in edges
                       if e.get('kind') == 'wall' and e.get('distance') is not None)
        self.step_wall = (now, walls[0][0], walls[0][1]) if walls else None   # (t, m, hidden)
        for e in edges:                 # steps ahead: a real step down / up is no z jump
            h, d = e.get('height'), e.get('distance')
            if e.get('kind') in ('up', 'down') and h is not None and d is not None \
                    and d <= 1.0:
                self.freeze.note_step(now, abs(h) if e['kind'] == 'up' else -abs(h))
        # The stairs' middle (side frames), only read square on with a believable width (as
        # lite3_climb's own centring: within 3 deg, 0.7-1.2 m wide).
        ce, w, sq = det.get('stairs_centre'), det.get('stairs_width'), det.get('yaw_to_square_deg')
        if ce is not None and w is not None and sq is not None and 0.7 <= w <= 1.2 \
                and abs(sq) <= 3.0:
            self.centres.append((now, float(ce)))

    def _on_stairs(self, msg):
        """Mark the tile with the first riser as stairs, climbed in the robot's heading."""
        now = self._now()
        d, h = float(msg.distance), float(msg.step_height)
        # stairs_ahead is only true 0.6-2.0 m from the first riser (where the climb starts
        # from); from the tile right before the stairs the riser is ~0.5 m away. Mark them
        # from any plausible riser 0.3-2.0 m ahead. The course's risers are 10-15 cm; a first
        # edge of 4-5 cm is the ladder's side rail (13 Nov L1: course 2's ladder read as
        # stairs, up 4.5 cm at 0.64 m then down 11 cm), so stairs start at stairs_min_step.
        # And only with all the risers in view: a ladder or a module's edge shows one.
        rt, nr, vd, vh, hidden = self.risers
        hidden = hidden and rt is not None and now - rt <= 1.0 and nr >= self.stairs_min_risers
        if hidden:
            # The first riser is in the camera's blind spot (from the tile right before the
            # stairs, 14 Nov L4i): /stairs_status gives its placeholder distance (0.25 m) and a
            # height merged with the unseen floor. Use the estimate from the clear risers.
            d, h = vd, vh
        if (d != d or h != h or not 0.3 <= d <= 2.0
                or not self.stairs_min_step <= h <= 0.16):
            self.stairs_seen = None
            self.stairs_votes = {}
            return
        self.stairs_seen = (now, d, hidden)
        if rt is None or now - rt > 1.0 or nr < self.stairs_min_risers:
            self.stairs_votes = {}             # three views in a row, each with the risers
            return
        if self.tm is None or self.pose is None or (self.ex is not None and self.ex.climbing):
            return
        found = stairs_tile(self.tm.grid, self.pose, d, float(msg.turn_deg))
        if found is None and hidden and self.clear_riser is not None:
            # 19 Nov V2: from 0.26 m behind the centre of the tile before the stairs, the
            # hidden riser's estimate (one spacing before the first clear one, 0.48 m) put the
            # point past it in the robot's own tile: no vote in the whole centre view (bag
            # replay; V1, from the centre: marked). The stairs never start in the robot's own
            # tile: the tile past the first clear riser then (V2 replayed: marked in 0.2 s).
            found = stairs_tile(self.tm.grid, self.pose, self.clear_riser, float(msg.turn_deg))
        if found is None:
            return
        tile, heading = found
        if tile in self.tm.stairs:
            # Marked already: seen from the other side (crossed either way along their axis,
            # the reverse heading recorded once confirmed, three views in a row as below).
            ways = getattr(self.tm, 'stairs_ways', {}).get(tile, {self.tm.stairs[tile]})
            if heading % 4 in ways or self.tm.stairs[tile] % 2 != heading % 2:
                return
            n = self.stairs_votes.get(tile, 0) + 1
            self.stairs_votes = {tile: n}
            if n >= 3 and self.tm.stairs_seen_from(tile, heading):
                self.get_logger().info(f'[MAP] stairs: tile {tile} seen from the other side, '
                                       f'facing {DIRS[heading][2]} (crossed either way)')
            return
        if self.tm.stairs_next_to(tile, heading):
            # The same stairs from a step closer or further (3-4 Nov bags: full_pre5 backed
            # off on the approach and marked the next tile as well).
            return
        n = self.stairs_votes.get(tile, 0) + 1
        self.stairs_votes = {tile: n}
        if n < 3:                           # three views in a row, like WaitForStairs
            return
        new = self.tm.set_stairs(tile, heading, self.stairs_tiles)
        if new:
            self.get_logger().info(f'[MAP] stairs: tile(s) {new}, climbed facing '
                                   f'{DIRS[heading][2]} (first riser {d:.2f} m ahead)')

    def _climb(self, now: float):
        """Send /climb_stairs when the CLIMB step asks; the answers go back to it."""
        req = self.ex.climb_request
        if req is None or self.climb_sent or self.climb_cli is None or req is self.climb_refused:
            return
        if not self.climb_cli.server_is_ready():
            self.get_logger().warn('/climb_stairs not up (climb_action_server)',
                                   throttle_duration_sec=2.0)
            return
        goal = ClimbStairs.Goal()
        goal.descend, goal.align = bool(req['descend']), bool(req['align'])
        goal.dry_run = bool(req['dry_run']) or bool(self.tn is not None
                                                    and self.tn.p.node.dry_run)
        goal.label = str(req['label'])
        goal.step_speed = float(req.get('step_speed') or 0.0)   # 0 = the action's default
        goal.top_speed = float(req.get('top_speed') or 0.0)
        if req.get('wall_behind'):
            if not hasattr(goal, 'wall_behind'):
                # An older lite3_interfaces: that climb would walk back into the wall.
                self.get_logger().error('/climb_stairs: this lite3_interfaces has no '
                                        'wall_behind (build the one in ~/ws_tiles): not sent')
                self.climb_refused = req          # this request only; the next one is new
                self.ex.climb_result('REFUSED', 'lite3_interfaces without wall_behind')
                return
            goal.wall_behind = True
            goal.standoff_min = float(req.get('standoff_min') or 0.0)
        self.climb_sent, self.climb_stage = True, ''
        self.climb_for = self.ex                  # (an answer after a new command: not its own)
        self.climb_cli.send_goal_async(goal, feedback_callback=self._climb_feedback) \
            .add_done_callback(self._climb_accepted)
        self.get_logger().info('/climb_stairs: goal sent (climb' +
                               (' and descend' if goal.descend else '') +
                               (', wall behind)' if req.get('wall_behind') else ')'))

    def _climb_accepted(self, fut):
        gh = fut.result()
        mine = self.ex is not None and self.ex is getattr(self, 'climb_for', self.ex)
        if gh is None or not gh.accepted:
            self.climb_sent = False
            if mine:
                self.ex.climb_result('REFUSED', 'goal rejected')
            return
        self.climb_gh = gh
        if mine:
            self.ex.climb_accepted()
        gh.get_result_async().add_done_callback(self._climb_done)

    def _climb_feedback(self, msg):
        f = msg.feedback
        stage = f'{f.phase} {f.stage}'
        if stage != self.climb_stage:
            self.climb_stage = stage
            self.get_logger().info(f'/climb_stairs: {stage}, pitch {f.pitch:+.0f} deg')

    def _climb_done(self, fut):
        r = fut.result().result
        self.climb_gh, self.climb_sent = None, False
        self.get_logger().info(f'/climb_stairs: {r.outcome} (climb {r.climb or "-"}, descent '
                               f'{r.descent or "-"}) {r.reason}')
        if self.ex is not None and self.ex is not getattr(self, 'climb_for', self.ex):
            self.get_logger().warn('/climb_stairs: the answer is for the stopped mission: '
                                   'not passed on')
        elif self.ex is not None:
            land = getattr(self.ex.routine, 'landing', None)
            if self.watchdog is not None and r.outcome == 'CROSSED' and land is not None \
                    and self.tm is not None:
                note = self.watchdog.carried_to(self.tm.grid.centre(land),
                                                f'/climb_stairs crossed to {land} while '
                                                'FAST-LIO was lost')
                if note:
                    self.get_logger().warn(note)
            self.ex.climb_result(r.outcome, r.reason)

    def _on_imu(self, msg: Imu):
        q = msg.orientation
        if not (q.w == 0.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0):
            self.imu_yaw = yaw_of(q)
        if not (q.w == 0.0 and q.x == 0.0 and q.y == 0.0 and q.z == 0.0):
            roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z), 1.0 - 2.0 * (q.x * q.x + q.y * q.y))
            pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
            self.roll_deg, self.pitch_deg = abs(math.degrees(roll)), abs(math.degrees(pitch))
            self.imu_rp = (math.degrees(roll), math.degrees(pitch))
            self.tilt_deg = max(self.roll_deg, self.pitch_deg)
        w = msg.angular_velocity                                      # rad/s on Robot 3
        self.rates = (abs(math.degrees(w.x)), abs(math.degrees(w.y)), abs(math.degrees(w.z)))
        self.imu_t = self._now()

    def _on_class_map(self, msg: OccupancyGrid):
        try:
            self.cls = to_class_grid(msg)
            self.cls_new = True
        except ValueError as e:
            self.get_logger().error(f'class map unreadable ({e})', throttle_duration_sec=5.0)

    def _on_state(self, msg: String):
        self.node_state = msg.data
        self.node_state_t = self._now()

    def _on_debug(self, msg: String):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        self.wall_ahead = d.get('wall_ahead')
        sm = d.get('sm') or {}
        self.steering = bool(sm.get('planner_steering', False))

    def _on_command(self, msg: String):
        words = msg.data.strip().split()
        if not words:
            return
        text, now = ' '.join(words).lower(), self._now()
        if text == self.last_cmd[0] and now - self.last_cmd[1] < 2.0:
            return                    # the same command repeated (sent 3x so one gets through)
        self.last_cmd = (text, now)
        cmd = words[0].lower()
        if cmd in ('goal', 'explore', 'stop'):
            self.cmd_id += 1
        if cmd == 'goal' and len(words) == 3:
            try:
                self._start((int(words[1]), int(words[2])), 'GOAL')
            except ValueError:
                self.get_logger().error(f'bad goal "{msg.data}": goal I J (integers)')
        elif cmd == 'explore':
            # 'explore exit': stop once out of the maze (open floor, no walls round the robot)
            exit_mode = len(words) > 1 and words[1].lower() == 'exit'
            self._start(None, 'EXPLORE', exit_mode=exit_mode)
        elif cmd == 'stop':
            self.held_start = None
            self._stop('stop command')
        elif cmd == 'regrid':
            self._regrid()
        elif cmd == 'photo' and len(words) == 3:
            try:
                pid, s = int(words[1]), float(words[2])
            except ValueError:
                self.get_logger().error(f'bad photo "{msg.data}": photo ID SECONDS')
                return
            if self.mode == 'IDLE':
                self.get_logger().warn('photo: no mission running, nothing to hold')
            elif self.photo.request(pid, s, now):
                here = (tuple(self.tm.grid.tile_of(self.pose[:2]))
                        if self.tm is not None and self.pose is not None else None)
                if not self.start_photo and here == (0, 0):
                    self.photo.state, self.photo.tile = 'skipped', (0, 0)
                    self.photo.why = 'the start room: no survivor or QR there'
                    self.get_logger().info(f'photo {pid}: skipped ({self.photo.why})')
                    return
                self.get_logger().info(f'photo {pid}: stand still {self.photo.s:.1f} s at '
                                       'the next step boundary on a flat tile')
        else:
            self.get_logger().error(f'unknown command "{msg.data}"')

    def _srv_stop(self, request, response):
        self.held_start = None             # (a held goal must not start after a stop)
        self._stop('~/stop service')
        response.success, response.message = True, 'stopped'
        return response

    # ------------------------------------------------------------------ control
    def _regrid(self):
        if self.pose is None or self.imu_yaw is None:
            self.get_logger().warn('regrid: no pose or IMU yet')
            return
        x, y, yaw = self.pose
        self.tm = TileMap(TileGrid(x, y, yaw))
        if self.ladder_detect:
            from .module_kind import KindParams, ModuleMap
            self.modules = ModuleMap(KindParams(roller_detect=self.roller_detect))
        self.rooms = RoomFinder(RoomParams(arena=self.arena)) if self.rooms_on else None
        row = max(self.arena) - 1 if self.close_behind_row and max(self.arena) > 0 else 0
        closed = self.tm.close_start(self.start_room, self.close_behind, edge_row=row)
        if closed:
            self.get_logger().info(
                f'start virtual walls ({"start_room" if self.start_room else "close_behind"}):'
                f' closed {", ".join(f"{a}-{b}" for a, b in closed)}')
        self.yaw_offset = yaw - self.imu_yaw
        self.ex = None
        self.idle_path = []
        self.idle_anchor = None
        self.snap = GridSnap(self._now()) if self.snap_on else None
        self.snap_logged = 0
        self.get_logger().info(f'tile grid set: tile (0, 0) at ({x:+.3f}, {y:+.3f}), heading '
                               f'{math.degrees(yaw):+.1f} deg; IMU offset '
                               f'{math.degrees(self.yaw_offset):+.1f} deg')

    def _here(self):
        g = self.tm.grid
        tile = g.tile_of(self.pose[:2])
        rel = math.degrees(self._yaw() - g.yaw)
        heading = int(round(rel / 90.0)) % 4
        return tile, heading

    def _yaw(self) -> float:
        return math.atan2(math.sin(self.imu_yaw + self.yaw_offset),
                          math.cos(self.imu_yaw + self.yaw_offset))

    def _start(self, goal, mode, exit_mode: bool = False):
        if self.tm is None:
            self.get_logger().error('no tile grid yet (no /odom or /imu/data)')
            return
        why = depth_refusal(self.depth_t, self._now()) if self.require_depth else None
        if why is not None:
            self.get_logger().error(
                f'{mode.lower()} refused: {why} (/camera/depth_relay/camera_info): the floor just '
                'ahead is blind without it (V42: walked onto the ladder in the flat gait). Check '
                'the depth_relay line in T1 (in > 0 Hz), restart the run, then send it again '
                '(require_depth:=false to go without)')
            return
        if self.tn is not None and not getattr(self.tn.pipe, '_ground_from_map', True):
            # Until then the class map is relative to a guessed floor (base z - nominal
            # height, 5-6 cm off on 11-12 Nov): flat tiles can read uneven (12 Nov T10).
            # Facing a module the floor may never be seen well enough (12 Nov T6: only a
            # ladder top in view): 15 s after the first map, go on with the guess.
            first = self._first_map_t()   # (grid snap off: the node's own, 22 Nov review)
            if first is None or self._now() - first < 15.0:
                # 22 Nov R6k: refused, and the tree's three sends all came within the 15 s: the
                # run never started. Held now; started once the floor is known, or 15 s after
                # the first map with the base-height guess (_held_start).
                if self.held_start is None:
                    self.get_logger().warn(f'{mode.lower()} held: the terrain node has no floor '
                                           'height from the map yet ([GROUND] in the log); it '
                                           'starts once it has, or 15 s after the first map '
                                           'with the base-height guess')
                self.held_start = (goal, mode, exit_mode)
                return
            self.get_logger().warn('no floor height from the map after 15 s: going on with '
                                   'the base-height guess (flat floor may read uneven)')
        first = self.ex is None              # the first command since the grid was set
        # 22 Nov: where the robot is now. After a stop it may have been driven by hand (teleop
        # at a penalty): the stopped mission's tile is not where it stands (before, a new
        # command started from there and planned from the wrong tile). A command while a
        # mission runs (a lab redirect) goes on from that mission's tile, as before; so does one
        # while the odometry is bad (where it says the robot is may be wrong).
        prev = self.ex
        running = prev is not None and self.mode != 'IDLE'
        of = getattr(self.tn.pipe, 'odom_filter', None) if self.tn is not None else None
        odom_bad = bool(of is not None and of.bad)
        if prev is not None and (running or odom_bad):
            tile, heading = prev.tile, prev.heading
            if odom_bad and not running:
                self.get_logger().warn(f'RESUME: the odometry is bad now: from {tile}, where '
                                       'the stopped mission was')
        else:
            tile, heading = self._here()
        # (21 Nov review: on whenever curtain_checks is, the service asked per check: one
        # started after the mission is used, one that is down costs nothing, _curtain_check)
        curtains = self.curtain_on
        if self.curtain_on and not self.curtain_cli.service_is_ready():
            self.get_logger().error('NO CURTAIN DETECTOR (/curtain_detector/check is not up): '
                                    'curtains read as walls until it is (start curtain_service '
                                    'with the model file)')
        if self.stairs_ai:
            self.get_logger().info('stairs: in the AI gait (Enter AI on the tile before them, '
                                   'Exit AI on the tile after)' if self.tn is not None else
                                   'stairs_ai needs in_process:=true: stairs with /climb_stairs')
        from . import terrain_speed
        if self.terrain_speed != 1.0 and self.tn is None:
            self.get_logger().warn('terrain_speed needs in_process:=true for the terrain '
                                   "node's speeds; only the executor's are scaled")
        ep = ExecParams(curtain_checks=curtains,
                        stairs_looks=self.climb_cli is not None,
                        side_cross=self.side_cross,
                        room_looks=self.room_looks and self.rooms is not None,
                        stairs_ai=self.stairs_ai and self.tn is not None,
                        curtain_last=self.curtain_last,
                        side=SideParams(into=self.side_into,
                                        min_gap=self.side_min_gap,
                                        cases=(self.side_cases if self.ladder_detect else '')),
                        ladder_arc=(self.ladder_arc and self.ladder_detect
                                    and self.tn is not None),
                        arc_from_module=self.arc_from_module,
                        ladder_side_always=self.ladder_side_always and self.ladder_detect,
                        ladder_step_off=self.ladder_step_off and self.ladder_detect,
                        ladder_peek=self.ladder_peek and self.ladder_detect,
                        ladder_peek_s=self.ladder_peek_s,
                        ladder_turn_by_level=self.ladder_turn_by_level and self.ladder_detect,
                        side_from_module=self.side_from_module and self.ladder_detect,
                        level_hint=self.low_floor and self.ladder_detect and self.tn is not None,
                        stop_on_low_goal=self.low_floor and self.ladder_detect,
                        arc=ArcParams(speed=self.arc_speed, radius=self.arc_radius,
                                      offset=self.arc_offset, gait=self.arc_gait,
                                      door_lineup=self.arc_door_lineup),
                        junction_look=self.junction_look, finish_inside=self.finish_inside,
                        climb_found_stairs=self.climb_found_stairs,
                        room_photos_on_ladder=self.room_photos_on_ladder,
                        roller_strategy=self.roller_strategy,
                        roller_speed=self.roller_speed,
                        roller_speed_all_modules=self.roller_speed_all,
                        roller_overrun=self.roller_overrun,
                        roller_dash=self.roller_dash, roller_dash_gap=self.roller_dash_gap,
                        roller_dash_pause=self.roller_dash_pause,
                        arena=tuple(self.arena), deadline_s=self.deadline_s)
        if mode == 'EXPLORE':
            self.get_logger().info(
                f'junction_look {"on" if ep.junction_look else "off"}, finish_inside '
                f'{"on" if ep.finish_inside else "off"}, climb_found_stairs '
                f'{"on" if ep.climb_found_stairs else "off"}, room_photos_on_ladder '
                f'{"on" if ep.room_photos_on_ladder else "off"} '
                f'(arena {ep.arena[0]}x{ep.arena[1]})'
                + (f', deadline {ep.deadline_s:.0f} s' if ep.deadline_s > 0 else ''))
        if self.ladder_arc and not ep.ladder_arc:
            self.get_logger().warn('ladder_arc needs ladder_detect:=true and in_process:=true '
                                   '(one_process): no arc in this run')
        elif ep.ladder_arc:
            self.get_logger().info(f'ladder_arc: over an identified ladder and round the turn '
                                   f'after it in one curve, {self.arc_speed:.2f} m/s, radius '
                                   f'{self.arc_radius:.2f} m, {100 * self.arc_offset:.0f} cm '
                                   f'to the turn side first, {self.arc_gait} gait'
                                   f'{" (within a doorway gap)" if self.arc_door_lineup else ""}'
                                   + ('; from a module too (arc_from_module)'
                                      if self.arc_from_module else ''))
        if ep.ladder_step_off:
            self.get_logger().info('ladder_step_off: on an identified ladder with a 90 deg turn '
                                   'next, sideways off it instead of turning on the slats'
                                   + ('; SideCross from a module tile too'
                                      if ep.side_from_module else ''))
        ep = self._lab_knobs(ep)
        hand = [] if running or odom_bad else list(self.idle_path)
        by_hand = bool(self.idle_anchor is not None and self.idle_anchor[3])
        if prev is not None and not running:
            self._resume_prep(tile, heading, prev, by_hand)
        # (late answers for the stopped mission are not this one's: 22 Nov audit)
        self.curtain_call = None
        self.idle_anchor = None
        ep2 = terrain_speed.apply_exec(ep, self.terrain_speed)
        if self.side_speed > 0.0:
            # 22 Nov, the user: the sidestep (onto / off a ladder) at side_speed m/s, not
            # terrain_speed x 0.10
            from dataclasses import replace as dc_replace
            ep2 = dc_replace(ep2, side=dc_replace(ep2.side, speed=self.side_speed))
        self.ex = Mission(self.tm, tile, heading, goal if mode == 'GOAL' else None, ep2,
                          use_terrain_node=self.use_terrain,
                          exit_mode=exit_mode, resume=prev, teleop_path=hand, now=self._now())
        self.idle_path = []
        self.logged = 0
        for line in self.ex.log:
            self.get_logger().info(line)
        self.logged = len(self.ex.log)
        if self.ex.status == EXPLORED:
            self.get_logger().info('explore: nothing left to explore')
            self.mode, self.status = 'IDLE', EXPLORED
            return
        self.mode, self.status = mode, 'RUNNING'
        if first and self.start_photo_wait > 0.0:
            self.start_wait_until = self._now() + self.start_photo_wait
        if self.terrain_speed != 1.0:
            self.get_logger().warn(f'terrain_speed x{self.terrain_speed:.2f}: '
                                   f'{terrain_speed.describe_exec(self.ex.p)}')
        if exit_mode:
            self.get_logger().info('EXPLORE (exit): stops once out of the maze')
        self.get_logger().info(f'{mode}: from {tile} facing {DIRS[heading][2]} to '
                               f'{self.ex.goal}')

    def _driven_by_hand(self) -> bool:
        """
        Tell whether the robot moved away from where it stopped (0.15 m / 15 deg): by hand.

        The pose where it stands still after a mission is the anchor (taken again for the first
        1.5 s: it may still be slowing down, 0.6 m/s in the AI gait); a new command clears it.
        Once moved, by hand until that command (said once in the log).
        """
        x, y, yaw = self.pose[0], self.pose[1], self._yaw()
        now = self._now()
        if self.idle_anchor is None or (not self.idle_anchor[3]
                                        and now - self.idle_anchor[4] < 1.5):
            t0 = self.idle_anchor[4] if self.idle_anchor is not None else now
            self.idle_anchor = (x, y, yaw, False, t0)
            return False
        x0, y0, yaw0, said, t0 = self.idle_anchor
        if said:
            return True
        turned = abs(math.degrees(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))))
        if math.hypot(x - x0, y - y0) < 0.15 and turned < 15.0:
            return False
        self.idle_anchor = (x0, y0, yaw0, True, t0)
        self.get_logger().warn('stopped and moving: driven by hand; the terrain node passes '
                               'through until the next command (it resumes from where the '
                               'robot is then, the map kept)')
        return True

    def _resume_prep(self, tile, heading, prev, by_hand: bool):
        """
        Resume the run after a stop (Mission resume=): say where, set the gait.

        The map, rooms and module kinds are the node's and stay; the stopped mission's memory
        is taken over by the new one. The terrain node is put right for where the robot stands
        now (resume_terrain: FLAT and the flat gait on the floor, RUGGED_HOLD and the rugged
        gait elsewhere, if driven by hand; an ABORTED one reset). Floor: the tile, and no foot on
        or near module terrain (feet_on_terrain: stopped part-way onto a module).
        """
        now = self._now()
        _, _, off, err = resume_pose(self.tm.grid, self.pose[:2], self._yaw())
        moved = tile != prev.tile or heading != prev.heading
        self.get_logger().warn(
            f'RESUME: on {tile} facing {DIRS[heading][2]}'
            + (f' (stopped on {prev.tile} facing {DIRS[prev.heading][2]}: moved by hand)'
               if moved else ' (where it stopped)')
            + f', {100 * off:.0f} cm from the centre, {err:+.0f} deg off square; the map and '
              'the run so far kept')
        if off > 0.30 or abs(err) > 25.0:
            self.get_logger().warn('RESUME: far off the tile centre or square: it re-centres '
                                   'on the first walk / turn (better: near the centre, square)')
        if self.tn is None:
            return
        feet = feet_on_terrain(self.tn.pipe)
        flat = resume_flat(self.tm, tile) and not feet
        note, gait = resume_terrain(self.tn.pipe.sm, flat, now, by_hand)
        if note:
            self.get_logger().warn(note)
        from lite3_uneven_terrain.common import GAIT_FLAT, GAIT_RUGGED
        if gait == 'flat':
            self.tn._queue_gait(GAIT_FLAT, now)
            self.get_logger().info('RESUME: on the floor, the flat gait code sent')
        elif gait == 'rugged':
            self.tn._queue_gait(GAIT_RUGGED, now)
            self.tm.resume_rugged = tile          # (the next executor keeps it: review, 22 Nov)
        if not flat:
            self.get_logger().warn(f'RESUME: {tile} is not floor'
                                   + (' under the feet (a foot on or by a module)' if feet else
                                      ' on the map (a module or a low tile)')
                                   + ': better resumed on a flat tile, the feet off modules')
        if tile in self.tm.stairs or (self.tm.module(tile) or ('',))[0] in ('ladder', 'roller'):
            where = 'STAIRS' if tile in self.tm.stairs else (
                self.tm.module(tile) or ('',))[0].upper()
            self.get_logger().error(f'RESUME: ON THE {where} {tile}: stop and drive it off by '
                                    'hand onto a flat tile')

    def _roller_speed(self, speed):
        """Set the terrain node's crossing for a roller (speed m/s), or back (None)."""
        from .executor import roller_crossing
        c = self.tn.pipe.p.crossing
        if self.cross_speed_base is None:
            self.cross_speed_base = (c.straight_speed, c.max_vx)
        line = roller_crossing(c, self.cross_speed_base, speed, self.tn.pipe.p.safety.max_vx,
                               self.ex.p, float(getattr(self.ex, 'cross_speed_scale', 1.0)),
                               dash=not bool(getattr(self.ex, 'roller_no_dash', False)))
        if line:
            self.get_logger().info(line)

    def _lab_knobs(self, ep):
        """Return ExecParams with the timing-review knobs (module_turn_phases, ...) applied."""
        from dataclasses import replace
        steps = replace(ep.steps, turn_uneven=replace(ep.steps.turn_uneven,
                                                      phases=self.module_turn_phases))
        side = replace(ep.side, gait_s=self.side_gait_s, settle_max=self.side_settle_max)
        # (the arc's still after the rugged gait code: the same lab knob as SideCross's)
        out = replace(ep, steps=steps, side=side, room_photo_s=self.room_photo_s,
                      room_door_look_s=self.room_door_look_s,
                      arc=replace(ep.arc, gait_s=self.side_gait_s))
        if (self.module_turn_phases, self.room_photo_s, self.side_gait_s,
                self.side_settle_max) != (1, 1.0, 2.0, 1.2):
            self.get_logger().warn(f'lab knobs: module turns in {self.module_turn_phases} '
                                   f'phase(s), room photo hold {self.room_photo_s:.1f} s, '
                                   f'SIDE gait wait {self.side_gait_s:.1f} s, settle at most '
                                   f'{self.side_settle_max:.1f} s')
        return out

    def _send(self, cmd, now: float):
        """Speed request to the terrain node: direct (in_process) or on /cmd_vel_nav."""
        if self.tn is not None:
            from lite3_uneven_terrain.common import Cmd as NodeCmd
            self.tn.pipe.set_planner_cmd(now, NodeCmd(float(cmd.vx), float(cmd.vy),
                                                      float(cmd.wz)))
            return
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(cmd.vx), float(cmd.vy), float(cmd.wz)
        self.cmd_pub.publish(t)

    def _pull_terrain(self, now: float):
        """In process: the terrain node's state, flags and class map, read directly."""
        pipe = self.tn.pipe
        sm = pipe.sm
        self.node_state, self.node_state_t = sm.state.value, now
        # as the simulators do: the flags only mean something while crossing
        self.tn_blocked = bool(self.node_state in ('CROSSING', 'EXIT_CONFIRM')
                               and getattr(sm, 'wall_blocked', False))
        self.steering = bool(getattr(sm, 'steer_after_block', False))
        a = pipe.analysis
        if a is not None and a is not self.tn_analysis and pipe.map is not None:
            self.tn_analysis = a
            self.cls = class_grid_of(pipe)
            self.cls_new = True
            self.mods_new = True

    def _update_modules(self):
        """
        Update the module kinds of the tiles round the robot (ladder_detect).

        From the terrain node's height map (in process only), into the tile map.
        """
        if self.modules is None or self.tn is None:
            return
        pipe = self.tn.pipe
        m = pipe.map
        if m is None or pipe.ground_ref is None:
            return
        skip = set(self.tm.stairs) | {t for t, i in self.tm.tiles.items() if i.kind == 'blocked'}
        for n in self.modules.update(m.height, m.variance, m.origin, m.res, self.tm.grid,
                                     self.pose[:2], float(pipe.ground_ref), skip=skip):
            self.get_logger().info(f'[KIND] {n}')
        self.tm.modules = self.modules.kinds
        self.tm.roller_at = self.modules.rollers
        self.tm.levels = self.modules.levels

    def _push_terrain(self, enable: bool, keep: bool, now: float):
        """Set the terrain node's ~/enable and keep_rugged: direct (in_process) or by service."""
        if not self.use_terrain:
            return
        if self.tn is None:
            self.enable.sync(enable, now)
            self.keep.sync(keep, now)
            return
        pipe = self.tn.pipe
        if pipe.enabled != enable:
            pipe.enabled = enable
            self.get_logger().info('terrain node active' if enable else
                                   'terrain node pass-through')
        if pipe.sm.keep_rugged != keep:
            pipe.sm.keep_rugged = keep
            self.get_logger().info('terrain node: keep the rugged gait' if keep else
                                   'terrain node: flat gait after the zone')

    def _clear_round(self):
        """
        Clear the height map round the robot after a freeze, and the terrain node's memory.

        Out from under a curtain: the fabric the sensors saw beside the body (clear_r). After
        an odometry height jump (C2): what was drawn too high or low, over the whole height
        map (jump_clear_r), and the module identifier's votes there (17 Nov C6).
        """
        why = self.freeze.clear_why
        self.freeze.curtain_done = False
        r = clear_radius(why, self.freeze.p.clear_r, self.jump_clear_r)
        m = PointStamped()
        m.header.frame_id = 'odom'
        m.point.x, m.point.y = float(self.pose[0]), float(self.pose[1])
        m.point.z = float(r)
        self.clear_pub.publish(m)
        if self.tm is not None:
            self.tm.cleared_t = self._now()      # (the executor's free photos wait for a map)
        if self.tn is not None:
            self.tn.pipe.reset_memory()
        gone = []
        if 'height jump' in (why or '') and self.tm is not None:
            gone = forget_kinds_near(self.modules, self.tm.grid, self.pose[:2], r,
                                     keep=getattr(self.ex, 'level_tiles', ()))
            if self.modules is not None:
                self.modules.levels.clear()      # (the floor levels: read anew after a jump)
                self.tm.modules = self.modules.kinds
                self.tm.roller_at = self.modules.rollers
                self.tm.levels = self.modules.levels
        self.get_logger().info(f'height map cleared within {r:.1f} m of the robot ('
                               f'{why or "held by junk"})'
                               + (f'; module kinds forgotten for {len(gone)} tile(s)'
                                  if gone else ''))
        self.freeze.clear_why = ''

    def _after_stairs(self):
        """After the descent: forget the stairs in the height map, re-fit the grid now."""
        self._keep_landing_wall()
        if self.pose is not None:
            m = PointStamped()
            m.header.frame_id = 'odom'
            m.point.x, m.point.y = float(self.pose[0]), float(self.pose[1])
            m.point.z = float(self.freeze.p.clear_r)
            self.clear_pub.publish(m)
            if self.tn is not None:
                self.tn.pipe.reset_memory()
        if self.snap is not None:
            self.snap.last_t = -math.inf
        self.get_logger().info('after the stairs: height map cleared round the robot, grid '
                               're-fit on the next map')

    def _keep_landing_wall(self):
        """
        Keep the wall ahead of the landing the step detector reads, before the map is cleared.

        22 Nov F31: on the landing the step detector read the scene room's wall 20 times at
        0.31-0.41 m; the post-climb clear erased the map round the robot, from that close the
        wall was never mapped again, and the WALK went into it. A fresh wall reading (not a
        hidden one) within 0.30 m of the robot's next tile edge ahead: that edge a wall (not
        fixed: the map may still open it).
        """
        w = getattr(self, 'step_wall', None)
        if w is None or self.tm is None or self.pose is None or self.imu_yaw is None:
            return
        now = self._now()
        if now - w[0] > 1.0 or (len(w) > 2 and w[2]):
            return
        g = self.tm.grid
        yaw = self._yaw()
        h = int(round(math.degrees(math.atan2(math.sin(yaw - g.yaw), math.cos(yaw - g.yaw)))
                      / 90.0)) % 4
        du, dv, _ = DIRS[h]
        here = g.tile_of(self.pose[:2])
        loc = g.to_local(self.pose[:2])
        edge = (here[0] * du + here[1] * dv + 0.5 - (loc[0] * du + loc[1] * dv)) * g.size
        if abs(w[1] - edge) > 0.30:
            return
        nxt = (here[0] + du, here[1] + dv)
        e = self.tm.edge(here, nxt)
        if e.fixed or e.state == 'curtain':
            return
        self.tm.edges[edge_key(here, nxt)] = EdgeInfo('wall')
        self.get_logger().info(f'after the stairs: the wall {w[1]:.2f} m ahead (the step '
                               f'detector) kept as edge {here}-{nxt} before the map clear')

    def _rugged_hold(self, now: float):
        """
        Hold the rugged gait (SideCross, a stop on a module): terrain node to RUGGED_HOLD.

        The node is in pass-through while the executor sidesteps over the module; afterwards
        the next CROSS (from the module, keep_rugged) goes on in the rugged gait, and the node
        switches back to the flat gait after the zone as usual.
        """
        if self.tn is None:
            self.get_logger().error('SIDE: the rugged gait needs the terrain node in process '
                                    '(in_process:=true); stopping')
            self._stop('SIDE without the in-process terrain node')
            return
        from lite3_uneven_terrain.common import GAIT_RUGGED, State
        sm = self.tn.pipe.sm
        sm.reset(now)
        # reset() from a crossing (rugged already) queues the flat gait code for the next step:
        # 16 Nov R2, the room photos' stop on the blocks sent it. The hold stays rugged.
        sm._reset_gait_flat = False
        sm.state, sm.believed_gait, sm.keep_rugged = State.RUGGED_HOLD, GAIT_RUGGED, True
        sm.last_flat_t = sm.enter_t = now
        self.tn._queue_gait(GAIT_RUGGED, now)
        self.get_logger().info('SIDE / ARC: rugged gait sent, terrain node in RUGGED_HOLD')

    def _finish_crossing(self, now: float):
        """
        Put the terrain node back to FLAT (the flat gait code first if it was rugged).

        The robot is on flat ground but the node still thinks it is crossing.
        """
        if self.tn is not None:
            self.get_logger().info(f'terrain node: {self.tn.pipe.sm.reset(now)}')
            return
        if self.reset_cli.service_is_ready():
            self.reset_cli.call_async(Trigger.Request())
            self.get_logger().info('terrain node: ~/reset (finish the crossing)')

    def _ai_code(self, which: str, now: float):
        """Enter AI / Exit AI / the flat gait code for AIStairs (in process only)."""
        if self.tn is None:
            self.get_logger().error(f'AI gait {which}: needs the terrain node in process')
            return
        from lite3_uneven_terrain.common import GAIT_FLAT
        from .executor import ENTER_AI_CODE, EXIT_AI_CODE
        if which == 'enter':
            self.tn.queue_code(ENTER_AI_CODE, 'Enter AI', now)
            self.ai_active = True
        elif which == 'exit':
            self.tn.queue_code(EXIT_AI_CODE, 'Exit AI', now)
        elif which == 'flat':
            self.tn._queue_gait(GAIT_FLAT, now)
            self.tn.pipe.sm.believed_gait = GAIT_FLAT
            self.ai_active = False

    def _stop(self, why: str):
        from .routines import Cmd
        if self.ai_active and self.tn is not None:
            # Never left in the AI gait: out of it on any stop (then the flat gait code).
            self.get_logger().warn('stopping in the AI gait: Exit AI now')
            self._ai_code('exit', self._now())
            self.ai_active = False
        if self.climb_gh is not None:
            self.climb_gh.cancel_goal_async()       # the climb's own stop: manual mode
            self.get_logger().warn('/climb_stairs: cancelled')
        self._send(Cmd(), self._now())
        if self.mode != 'IDLE':
            self.get_logger().warn(f'stopped ({why})')
        self.mode, self.status = 'IDLE', 'STOPPED'
        self.photo.cancel()

    def _robot_down(self, now: float):
        """
        Stop all motion: the mission's robot-down watch fired (DownWatch), mission FAILED.

        21 Nov V49: fallen on the blocks, the look-back's TURN kept commanding 0.32 rad/s for
        15 s until the user's stop. Zero speed, the terrain node halted (ABORTED: zero speed,
        manual mode, as its own tip-over abort; ~/reset or a restart to go on), the AI gait left.
        """
        from .routines import Cmd
        for line in self.ex.log[self.logged:]:
            self.get_logger().info(line)
        self.logged = len(self.ex.log)
        why = self.ex.down_why
        # (22 Nov: C12 / C13 'ROBOT DOWN' was the robot not in auto mode: level, not moving)
        quiet = getattr(self.ex, 'fail_reason', '') == 'not responding'
        reason = 'robot not responding' if quiet else 'robot down'
        if quiet:
            self.get_logger().error(f'ROBOT NOT RESPONDING: {why}: mission stopped (the body is '
                                    'level: not lying; check auto mode, then a new command)')
        else:
            self.get_logger().error(f'ROBOT DOWN: {why}: all motion stopped, mission FAILED '
                                    '(check the robot before any new command)')
        if self.tn is not None:
            self.get_logger().error(f'terrain node: {self.tn.pipe.sm.halt(now, reason)}')
        self._send(Cmd(), now)
        self._stop(reason)
        self.status = FAILED
        self._publish_status()

    def _first_map_t(self) -> Optional[float]:
        """When the first height map came (the grid snap's, else the terrain node's own)."""
        if self.snap is not None and self.snap.t_map is not None:
            return self.snap.t_map
        if self.tn is not None and getattr(self.tn.pipe, 'map_t', None) is not None:
            if getattr(self, 'first_map_seen', None) is None:
                self.first_map_seen = self._now()
            return self.first_map_seen
        return None

    def _held_start(self, now: float):
        """Start a command held for the floor height (_start), once it may go."""
        if self.held_start is None or self.tn is None:
            return
        first = self._first_map_t()   # (grid snap off: the node's own, 22 Nov review)
        if getattr(self.tn.pipe, '_ground_from_map', True) or (
                first is not None and now - first >= 15.0):
            goal, mode, exit_mode = self.held_start
            self.held_start = None
            self._start(goal, mode, exit_mode=exit_mode)

    def _tick(self):
        now = self._now()
        self._held_start(now)
        if self.tn is not None:
            self._pull_terrain(now)
        self._step(now)
        if self.tn is not None:
            self.tn.tick()
        self._publish_map_tf(now)

    # ------------------------------------------------------------- FAST-LIO restart
    def _setup_odom_watchdog(self, p):
        """
        fastlio_restart (off by default): odom_watchdog.py restarts FAST-LIO when it stays lost.

        map_tf: publish map -> odom (the product of the re-anchors; identity until the first),
        instead of the launch's static identity (tiles.launch.py passes it with the restart).
        """
        self.watchdog = None
        self.map_T = (0.0, 0.0, 0.0)          # map -> odom, as (x, y, yaw)
        self.map_tf = None
        self.map_tf_t = -math.inf
        if bool(p('fastlio_restart', False).value):
            from .odom_watchdog import OdomWatchdog, ProcessRestarter, WatchdogParams
            wp = WatchdogParams(
                restart_after_s=float(p('fastlio_restart_after_s', 10.0).value),
                max_restarts=int(p('fastlio_max_restarts', 3).value))
            self.watchdog = OdomWatchdog(
                ProcessRestarter(str(p('fastlio_process', 'fastlio_mapping').value)), wp)
            from .odom_watchdog import MapHistory
            self.map_history = MapHistory()
            if not self.in_process:
                self.get_logger().warn('fastlio_restart needs in_process:=true (the terrain '
                                       "node's odometry latch): off")
                self.watchdog = None
        if bool(p('map_tf', False).value):
            from tf2_ros import TransformBroadcaster
            self.map_tf = TransformBroadcaster(self)

    def _publish_map_tf(self, now: float):
        if self.map_tf is None or now - self.map_tf_t < 0.1:
            return
        from geometry_msgs.msg import TransformStamped
        self.map_tf_t = now
        m = TransformStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id, m.child_frame_id = 'map', 'odom'
        m.transform.translation.x, m.transform.translation.y = self.map_T[0], self.map_T[1]
        m.transform.rotation.z = math.sin(self.map_T[2] / 2.0)
        m.transform.rotation.w = math.cos(self.map_T[2] / 2.0)
        self.map_tf.sendTransform(m)

    def _watch_odom(self, now: float) -> bool:
        """Run the FAST-LIO watchdog; True: hold the robot this tick (lost / restarting)."""
        from .routines import Cmd
        wd = self.watchdog
        of = getattr(self.tn.pipe, 'odom_filter', None) if self.tn is not None else None
        latched = bool(of is not None and of.bad)
        ok = bool(of is not None and not of.bad and not of.rejected)
        climbing = bool(self.ex is not None and getattr(self.ex, 'climbing', False))
        # 20 Nov V29 / V31: FAST-LIO lost in the AI climb; the hold stopped the robot on the
        # first step and the restart started the climb again from the tile before the stairs.
        # An AI climb walks on by the IMU (AIStairs): no hold, no restart until it is over;
        # crossed by the body, the re-anchor is on the landing's centre.
        ai_climb = bool(self.ex is not None and self.mode != 'IDLE'
                        and getattr(self.ex, 'ai_climbing', False))
        if of is not None:
            # 21 Nov V40: at the AI gait's 0.6 m/s each FAST-LIO update is ~6 cm on, over the
            # filter's jump limit: the walk went on the IMU with FAST-LIO fine. Raised while the
            # AI climb walks (AIStairsParams.odom_jump_s), back after.
            if not hasattr(self, 'odom_jump_base'):
                self.odom_jump_base = of.jump_max
            of.jump_max = odom_jump_limit(self.odom_jump_base, ai_climb,
                                          self.ex.p.ai if self.ex is not None else None)
        climbing = climbing or ai_climb
        land = self.ex.take_ai_crossed() if self.ex is not None and hasattr(
            self.ex, 'take_ai_crossed') else None
        if land is not None and self.tm is not None:
            note = wd.carried_to(self.tm.grid.centre(land), f'the AI climb crossed to {land} '
                                 'while FAST-LIO was lost')
            if note:
                self.get_logger().warn(note)
            elif not ok:
                # the watchdog not out of OK yet (it is on the next latched tick): again then
                self.tm.ai_crossed = land
        heading = self._yaw() if self.tm is not None and self.imu_yaw is not None \
            and self.yaw_offset is not None else None
        n = len(wd.log)
        was = wd.state
        if wd.state == 'OK':
            self.blind_carried = False
        elif wd.state == 'TROUBLE' and self.tn is not None \
                and not getattr(self, 'blind_carried', False) \
                and getattr(self.tn.pipe.sm, 'dash_blind_since', None) is None \
                and wd.last_good is not None and self.pose is not None:
            # (22 Nov review, R6w: the dash drove on blind after the last good pose; the
            # re-anchor put the robot up to ~0.9 m back. Carried forward by what it drove.)
            self.blind_carried = True
            d = self.tn.pipe.sm.blind_travel_since(wd.good_until)
            if d > 0.05:
                h = self.pose[2]
                xy = (wd.last_good[0] + d * math.cos(h), wd.last_good[1] + d * math.sin(h))
                note = wd.carried_to(xy, f'the roller dash drove on {d:.2f} m with the '
                                         'odometry jumping')
                if note:
                    self.get_logger().warn(note)
        imu_fresh = self.imu_t is not None and now - self.imu_t < 0.5
        tilt = self.tilt_deg if imu_fresh else None
        orp, irp = getattr(self, 'odom_rp', None), getattr(self, 'imu_rp', None)
        level_off = ((orp[0] - irp[0], orp[1] - irp[1])
                     if imu_fresh and orp is not None and irp is not None else None)
        # (23 Nov review: signed, so the watchdog measures a new frame against the steady
        # offset seen while the odometry was good, not against zero)
        anchor = wd.update(now, ok, latched, self.pose, self.pose_t, heading, climbing,
                           z=self.pose_z, tilt=tilt, level_off=level_off)
        for line in wd.log[n:]:
            self.get_logger().warn(line)
        if not ok or wd.busy or (self.freeze.frozen and 'height jump' in self.freeze.why):
            # 21 Nov V50: no snapshot of the map in or just after trouble (a jump, a height-jump
            # freeze and the clear at its end), and the restore goes back to before its first sign
            self.map_history.trouble(now)
        path = getattr(self.ex, 'tile_path', None)
        if path is not None and len(path) != getattr(self, 'fenced_path_n', 0):
            # a tile reached: the map is never restored to before it (MapHistory.fence, V57)
            self.fenced_path_n = len(path)
            if ok and not wd.busy:
                self.map_history.fence(now)
        if was != 'OK' and wd.state == 'OK':    # trouble over: undo what the jumps drew
            back = self.map_history.restore(self.tm, wd.good_until,
                                            getattr(self.ex, 'tile_path', ()), now)
            if back is not None:
                self.get_logger().warn(f'[ODOM] tile map back to {now - back:.1f} s ago '
                                       '(before FAST-LIO jumped)')
        elif wd.state == 'OK' and ok:
            self.map_history.note(now, self.tm)
        if anchor is not None:
            from .odom_watchdog import anchor_on_tiles, known_tiles
            if self.tm is not None and self.mode != 'IDLE':
                anchor, note = anchor_on_tiles(anchor, self.pose, self.tm.grid,
                                               known_tiles(self.ex))
                if note:
                    self.get_logger().warn(note)
            self._reanchor(anchor, now)
        if not wd.busy or ai_climb:
            return False
        self._send(Cmd(), now)
        self.status = 'HOLD'
        self._publish_status()
        return True

    def _reanchor(self, anchor, now: float):
        """FAST-LIO restarted: the tile map and the mission into its new frame (see above)."""
        from .odom_watchdog import (compose, reanchor_tile_map, reset_terrain_node,
                                    resume_mission, wrap)
        if self.tm is not None:
            reanchor_tile_map(self.tm, anchor)
            self.tm.protect(now + 3.0)          # the first maps of the new run: don't trust
        if getattr(self, 'map_history', None) is not None:
            self.map_history.fence(now)         # older snapshots are in the old frame (V57)
        if self.yaw_offset is not None:
            self.yaw_offset = wrap(self.yaw_offset - anchor[2])
        self.map_T = compose(self.map_T, anchor)
        if self.pose is not None:               # the whole height map was drawn in the old frame
            m = PointStamped()
            m.header.frame_id = 'odom'
            m.point.x, m.point.y = float(self.pose[0]), float(self.pose[1])
            m.point.z = 50.0
            self.clear_pub.publish(m)
        if self.tn is not None:
            stopped = reset_terrain_node(self.tn.pipe, self.pose_z, now)   # the new frame's floor
            if stopped:
                self.get_logger().warn(f'[ODOM] {stopped}')
        self.freeze.zs, self.freeze.z_jump = [], False
        self.cls, self.cls_new = None, False    # drawn in the old frame
        if self.snap is not None:
            self.snap.last_t = -math.inf        # re-fit the grid onto the walls next map
        here = (self.pose[0], self.pose[1], self._yaw()) if self.pose is not None \
            and self.yaw_offset is not None and self.imu_yaw is not None else None
        note = resume_mission(self.ex, anchor, here) \
            if self.ex is not None and self.mode != 'IDLE' else 'no mission running'
        self.get_logger().warn(f'[ODOM] map -> odom now ({self.map_T[0]:+.2f}, '
                               f'{self.map_T[1]:+.2f}, {math.degrees(self.map_T[2]):+.1f} deg); '
                               f'{note}')

    def _step(self, now: float):
        from .routines import Cmd
        frozen = False
        if self.tm is not None:
            n = len(self.freeze.log)
            routine = self.ex.routine if self.ex is not None and self.mode != 'IDLE' else None
            from .executor import Climb
            climbing = bool(self.ex is not None and getattr(self.ex, 'climbing', False)) \
                or isinstance(routine, Climb)           # (AIStairs is a Climb too)
            of = getattr(self.tn.pipe, 'odom_filter', None) if self.tn is not None else None
            self.freeze.odom_bad = bool(of is not None and of.bad)
            frozen = self.freeze.update(now, self.tilt_deg, self.rates, routine, self.tm,
                                        z=self.pose_z, climbing=climbing,
                                        xy=None if self.pose is None else self.pose[:2])
            for line in self.freeze.log[n:]:
                self.get_logger().info(line)
            if self.watchdog is not None and self.watchdog.busy:
                frozen = True                   # FAST-LIO lost / restarting: no map updates
            self._note_frozen(frozen, now)
            clear = self.ex is not None and self.mode != 'IDLE' and self.ex.clear_request
            if (self.freeze.curtain_done or clear) and self.pose is not None:
                self._clear_round()
        if self.mods_new and not frozen and self.tm is not None and self.pose is not None:
            self.mods_new = False
            self._update_modules()
        if self.tm is not None and self.cls is not None and self.cls_new and not frozen \
                and now >= self.next_map and self.pose is not None:
            self.next_map = now + self.map_period
            self.cls_new = False
            if self.snap is not None:
                idle = self.ex is None or self.mode == 'IDLE' or self.ex.routine is None
                self.snap.check(self.tm, self.cls, self.pose[:2], now, idle)
                for line in self.snap.log[self.snap_logged:]:
                    self.get_logger().info(line)
                self.snap_logged = len(self.snap.log)
            for n in self.tm.update(self.cls, now, self.pose[:2]):
                self.get_logger().info(f'[MAP] {n}')
            if self.rooms is not None:
                for n in self.rooms.update(self.tm, now,
                                           getattr(self.ex, 'tile_path', ())):
                    self.get_logger().info(f'[ROOM] {n}')
            if self.ex is not None and self.mode != 'IDLE':
                self.ex.note_map(self.cls, self.pose[:2])
        if self.mode == 'IDLE' or self.ex is None:
            by_hand = False
            if self.ex is not None and self.tm is not None and self.pose is not None:
                of = getattr(self.tn.pipe, 'odom_filter', None) if self.tn is not None else None
                here = None if of is not None and (of.bad or of.rejected) \
                    else hand_tile(self.tm.grid, self.pose[:2])   # (None: near an edge)
                if here is not None and len(self.idle_path) < 400 \
                        and (self.idle_path[-1] if self.idle_path else self.ex.tile) != here:
                    self.idle_path.append(here)     # driven by hand while stopped
                by_hand = self.imu_yaw is not None and self._driven_by_hand()
                wd = self.watchdog
                if wd is not None and of is not None and self.yaw_offset is not None \
                        and self.imu_yaw is not None and wd.state == 'OK':
                    if of.bad and by_hand:
                        # 22 Nov review: a hand drive faster than the filter's limit latched it
                        # ('keeps jumping'): the resume started from the stopped mission's tile
                        # and the watchdog re-anchored the map ~2 m off. The operator drove it:
                        # take the odometry from here.
                        self.tn.pipe.reset_odometry_filter()
                        self.get_logger().warn('[ODOM] the odometry filter latched during the '
                                               'hand drive: reset, the pose taken from here')
                    elif not of.bad and not of.rejected:
                        # (the watchdog's last good pose follows the hand drive while idle)
                        wd._track_good(now if self.pose_t is None else self.pose_t,
                                       self.pose, self._yaw(), self.pose_z, False)
            if self.tm is not None and self.pose is not None:
                # Standing still before the command counts as facing what is ahead (14 Nov
                # L4n: ~50 s facing the ladder before 'explore', then a stairs look at it).
                faced = self.tm.note_view(self.pose[:2], self._yaw(), now)
                if faced is not None:
                    self.get_logger().info(f'[MAP] {faced} seen head-on (before the command)')
            keep = False
            if self.tn is not None:
                # Driven by hand (teleop after a stop): the node passes through (no gait codes
                # under the remote, no tip-over abort); the resume puts it right (_resume_prep).
                self.tn.pipe.tip_watch = not by_hand
                keep, note = terrain_idle(self.tn.pipe.sm, now)
                if note:
                    self.get_logger().warn(note)
            self._push_terrain(not by_hand, keep, now)
            if self.tn is not None and self.tn.pipe.sm.state.value in (
                    'SWITCH_TO_RUGGED', 'CROSSING', 'EXIT_CONFIRM'):
                # Ended on (or at the edge of) a module: command a stop, so the node knows a
                # planner holds the robot; with nothing it aborted after 10 s at the wall
                # (12 Nov, every run that ended next to a module).
                self._send(Cmd(), now)
            self._publish_status()
            return
        if self.watchdog is not None and self._watch_odom(now):
            return                              # FAST-LIO lost / restarting: held, paused
        ai_climb = bool(self.ex is not None and getattr(self.ex, 'ai_climbing', False))
        stale = [n for n, t in (('/odom', self.pose_t), ('/imu/data', self.imu_t))
                 if (t is None or now - t > self.data_timeout)
                 and not (ai_climb and n == '/odom')]     # the AI climb walks on by the IMU
        if stale:
            self._send(Cmd(), now)
            self.status = 'HOLD'
            self.get_logger().warn(f'HOLD: no {", ".join(stale)} for {self.data_timeout} s',
                                   throttle_duration_sec=2.0)
            self._publish_status()
            return
        terrain_alive = self.node_state_t is not None and now - self.node_state_t < 1.0
        state = self.node_state if terrain_alive else None
        if self.tn is not None:
            blocked = self.tn_blocked
        else:
            blocked = (state in ('CROSSING', 'EXIT_CONFIRM') and self.wall_ahead is not None
                       and self.wall_ahead < self.blocked_dist)
        seen = self.stairs_seen
        fresh = seen is not None and now - seen[0] < 1.0
        stairs_dist = seen[1] if fresh else None
        recent = sorted(c for t, c in self.centres if now - t < 1.5)
        stairs_centre = recent[len(recent) // 2] if len(recent) >= 5 else None
        o = ExecObs(now, self.pose[0], self.pose[1], self._yaw(), self.rates,
                    stairs_dist=stairs_dist, stairs_hidden=bool(fresh and seen[2]),
                    stairs_centre=stairs_centre,
                    tilt_deg=self.tilt_deg,
                    node_state=state, node_blocked=blocked, node_steering=self.steering)
        o.roll_deg, o.pitch_deg = self.roll_deg, self.pitch_deg
        if self.pose_z is not None and self.pose_t is not None and now - self.pose_t < 1.0:
            o.z = self.pose_z
        if self.step_down is not None and now - self.step_down[0] < 1.0:
            o.step_down_m = self.step_down[1]
        if self.step_up is not None and now - self.step_up[0] < 1.0:
            o.step_up_m, o.step_up_h = self.step_up[1], self.step_up[2]
        if self.step_wall is not None and now - self.step_wall[0] < 1.0:
            o.step_wall_m = self.step_wall[1]
        if self.tn is not None:
            of = getattr(self.tn.pipe, 'odom_filter', None)
            o.odom_bad = bool(of is not None and (of.bad or of.rejected))
            o.odom_hold = bool(of is not None and (of.bad or len(of.rejected) >= 2))
        if self.photo.state in ('waiting', 'holding'):
            tile = tuple(self.ex.tile)
            was = self.photo.state
            if self.photo.gate(now, self.ex.routine is None, photo_kind(self.tm, tile), state,
                               self.ex.climbing, tile):
                if was != 'holding':
                    self.get_logger().info(f'photo {self.photo.id}: holding on {tile} for '
                                           f'{self.photo.s:.1f} s')
                self._send(Cmd(), now)
                self._publish_status()
                return
            if self.photo.state != was:
                self.get_logger().info(f'photo {self.photo.id}: {self.photo.state}'
                                       + (f' ({self.photo.why})' if self.photo.why else ''))
        if self.start_wait_until is not None:
            if now < self.start_wait_until and self.ex.routine is None \
                    and self.photo.state != 'waiting':
                self._send(Cmd(), now)          # still: the tree's start photo comes in now
                self._publish_status()
                return
            self.start_wait_until = None
        cmd, st = self.ex.step(o)
        if st == FAILED and getattr(self.ex, 'down_why', None):
            self._robot_down(now)
            return
        self._send_triggers()
        req = self.ex.take_ai_request()
        while req is not None:
            self._ai_code(req, now)
            req = self.ex.take_ai_request()
        enable, keep, note = terrain_push(self.ex, o, st,
                                          self.tn.pipe.sm if self.tn is not None else None)
        if note:
            self.get_logger().warn(note)
        self._push_terrain(enable, keep, now)
        bias = float(getattr(self.ex, 'lane_bias', 0.0))
        if self.tn is not None and self.tn.pipe.p.align.lane_bias != bias:
            self.tn.pipe.p.align.lane_bias = bias         # the node's lane choice (in-process)
        if self.tn is not None:
            # 22 Nov F14: the centre lane onto a ladder (no lane search off it)
            al = self.tn.pipe.p.align
            if getattr(self, 'lateral_base', None) is None:
                self.lateral_base = al.lateral_search
            centre = bool(getattr(self.ex, 'lane_centre', False))
            want = 0.0 if centre else self.lateral_base
            # 22 Nov F29 (the user): the lane on the tile's centre line, not the module's middle
            line = None
            if centre and self.tm is not None and getattr(self.ex, 'tile', None) is not None:
                c = self.tm.grid.centre(self.ex.tile)
                line = (float(c[0]), float(c[1]))
            al.line_xy = line            # (a run-time attribute: alignment.plan_entry)
            # (overnight audit: the line's heading too, the crossing line from the hold; and no
            # sidestep onto the line on a ladder's slats)
            r = getattr(self.ex, 'routine', None)
            al.line_heading = (float(r.heading) if line is not None and hasattr(r, 'heading')
                               else None)
            ex_ = getattr(self.ex, 'ex', self.ex)
            on_ladder = bool(line is not None and hasattr(ex_, '_ladder_at')
                             and ex_._ladder_at(self.ex.tile))
            al.centre_first_ok = not on_ladder
            if al.lateral_search != want:
                al.lateral_search = want
                self.get_logger().info('terrain node: the centre lane (the tile centre line)'
                                       if want == 0.0 else 'terrain node: lane search as usual')
        if self.tn is not None:
            self._roller_speed(getattr(self.ex, 'roller_speed_now', None))
        if self.tn is not None:
            self.tn.pipe.level_hint = bool(getattr(self.ex, 'level_hint', False))  # 21 Nov
            # (the node's tip-over abort in pass-through, not while a stairs climb drives:
            # 21 Nov gait audit, finding 5)
            self.tn.pipe.tip_watch = not (getattr(self.ex, 'climbing', False)
                                          or getattr(self.ex, 'ai_climbing', False))
        if self.ex.take_rugged_request():
            self._rugged_hold(now)
        if self.ex.finish_request:
            self._finish_crossing(now)
        self._climb(now)
        if self.ex.regrid_request:
            self._after_stairs()
        self._curtain_check()
        for line in self.ex.log[self.logged:]:
            self.get_logger().info(line)
        self.logged = len(self.ex.log)
        if not self.ex.climbing:
            self._send(cmd, now)    # (while the climb drives: nothing, the node goes silent)
        self.status = st
        if st != RUNNING:
            self.mode = 'IDLE'                 # ARRIVED / FAILED / EXPLORED / EXITED
        self._publish_status()

    def _note_frozen(self, frozen: bool, now: float):
        """Tell the executor's LOOK the map is frozen (TileMap.map_frozen_since, or None)."""
        if self.tm is not None:
            since = getattr(self.tm, 'map_frozen_since', None)
            self.tm.map_frozen_since = (since if since is not None else now) if frozen else None
            self.tm.map_frozen_why = self.freeze.why if frozen else ''   # (the free photos)

    def _curtain_check(self):
        """One curtain detector call when the executor asks (async); the answer goes back."""
        if self.ex is not None:             # (no targeted trips while it is down)
            self.ex.detector_down = self.curtain_on and not self.curtain_cli.service_is_ready()
        if self.curtain_call is not None:
            if not self.curtain_call.done():
                return
            res, self.curtain_call = self.curtain_call.result(), None
            if res is None or not res.success:
                self.get_logger().warn('curtain detector failed: '
                                       f'{res.message if res else "no answer"}')
                return                      # CHECK times out: the walls stay unchecked
            try:
                # (bearing, confidence, range or None): curtain_detector's range_m when depth
                # gave one (CheckCurtain pins a detection only to a wall that far, 21 Nov C12)
                dets = [(math.radians(float(d['bearing_deg'])), float(d['confidence']),
                         float(d['range_m']) if d.get('range_m') is not None else None)
                        for d in json.loads(res.message).get('detections', [])]
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.get_logger().error(f'curtain detector answer unreadable ({e}): '
                                        f'{res.message[:200]}')
                return
            self.ex.curtain_result(dets)
            return
        if self.ex is not None and self.ex.curtain_request is not None:
            if self.curtain_cli.service_is_ready():
                self.curtain_call = self.curtain_cli.call_async(Trigger.Request())
                return
            # no detector: nothing learnt, at once (not the check's 4 s timeout); said loudly
            self.ex.curtain_result(None)
            now = self._now()
            if now - getattr(self, 'curtain_warned', -math.inf) > 10.0:
                self.curtain_warned = now
                self.get_logger().error('NO CURTAIN DETECTOR: /curtain_detector/check is not '
                                        'up, a curtain check was skipped (curtains read as '
                                        'walls)')

    # ------------------------------------------------------------------ outputs
    def _not_ready(self) -> Optional[str]:
        """
        Why _start would refuse a goal / explore now, or None. Only for ~/status.

        The same tests as _start (keep the two in step): no tile grid yet; in process, no
        floor height from the map yet and less than 15 s since the first map.
        """
        if self.tm is None:
            return 'no tile grid'
        if self.tn is not None and not getattr(self.tn.pipe, '_ground_from_map', True):
            first = self._first_map_t()   # (grid snap off: the node's own, 22 Nov review)
            if first is None or self._now() - first < 15.0:
                return 'no floor height'
        return None

    def _publish_status(self):
        ex = self.ex
        routine = ex.routine.name if ex and ex.routine else None
        s = {'status': self.status, 'mode': self.mode, 'cmd_id': self.cmd_id,
             'tile': list(ex.tile) if ex else None,
             'heading': DIRS[ex.heading][2] if ex else None,
             'goal': list(ex.goal) if ex and ex.goal else None,
             'routine': routine, 'terrain_node': self.node_state,
             'keep_rugged': bool(ex.keep_rugged) if ex else False,
             'steps_done': (ex.done_steps + (ex.ex.done_steps if ex.ex else [])) if ex else []}
        # For a caller (lite3_bt's WaitForTileGrid): would "goal" / "explore" be taken now?
        not_ready = self._not_ready()
        s['ready'], s['not_ready'] = not_ready is None, not_ready
        s.update(self.photo.fields())
        s['rooms'] = self._rooms_list()
        s['curtain_detector'] = ('off' if not self.curtain_on else
                                 'up' if self.curtain_cli.service_is_ready() else 'DOWN')
        text = json.dumps(s)
        if text != self.last_status or int(self._now() * 2) % 2 == 0:
            self.status_pub.publish(String(data=text))
            self.last_status = text

    def _rooms_list(self):
        """
        List the rooms for ~/status: tile, way in, arena position.

        The position is the organisers' frame for 'pos': x ahead, y left of the start tile's
        centre, cell_m apart.
        """
        if self.tm is None:
            return []
        return [{'tile': list(t), 'door': list(d),
                 'pos': [round(t[0] * self.cell_m, 2), round(t[1] * self.cell_m, 2)]}
                for t, d in sorted(self.tm.rooms.items())]

    def _send_triggers(self):
        """Room photos the mission asked for: /scene/trigger, as lite3_bt's photo stops."""
        mission = self.ex
        if mission is None or not getattr(mission, 'triggers', None) or self.pose is None:
            return
        x, y, yaw = self.pose
        for tr in mission.triggers:
            tr = dict(tr, pose=[round(x, 3), round(y, 3), round(yaw, 3)], frame='odom')
            if self.map_T != (0.0, 0.0, 0.0):  # FAST-LIO restarted: also in 'map' (fixed)
                from .odom_watchdog import compose
                mx, my, myaw = compose(self.map_T, (x, y, yaw))
                tr['pose_map'] = [round(mx, 3), round(my, 3), round(myaw, 3)]
            room = tuple(tr['room'])
            tr['room_pos'] = [round(room[0] * self.cell_m, 2), round(room[1] * self.cell_m, 2)]
            # The room tile's centre, in the pose's frame (and 'map'): everything the photo
            # finds is in the room, so lite3_course's cv_findings places it there (18 Nov).
            cx, cy = (float(v) for v in self.tm.grid.centre(room))
            tr['room_xy'] = [round(cx, 3), round(cy, 3)]
            if 'pose_map' in tr:
                mx, my, _ = compose(self.map_T, (cx, cy, 0.0))
                tr['room_xy_map'] = [round(mx, 3), round(my, 3)]
            self.trigger_pub.publish(String(data=json.dumps(tr)))
            self.get_logger().info(f'room photo: /scene/trigger {json.dumps(tr)}')
        mission.triggers.clear()

    def _publish_tiles(self):
        if self.tm is None:
            return
        summ = self.tm.summary()
        for t in summ:                          # rooms (rooms.py): the room's way in
            door = self.tm.rooms.get((t['i'], t['j']))
            if door is not None:
                t['room_door'] = list(door)
        self.tiles_pub.publish(String(data=json.dumps(summ)))
        ma = MarkerArray()
        frame = 'odom'
        stamp = self.get_clock().now().to_msg()
        k = 0
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for tile, info in self.tm.tiles.items():
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = 'tiles', k, Marker.CUBE, Marker.ADD
            c = self.tm.grid.centre(tile)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(c[0]), float(c[1]), 0.0
            yaw = self.tm.grid.yaw
            m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            m.scale.x = m.scale.y = 0.96
            m.scale.z = 0.02
            rgba = KIND_RGBA.get(info.kind, KIND_RGBA['unknown'])
            if (info.kind in ('uneven', 'blocked') and not info.visited
                    and tile not in self.tm.stairs and not self.tm.faced.get(tile)):
                rgba = rgba[:3] + (0.15,)       # pale: not seen head-on yet (stairs?)
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            ma.markers.append(m)
            k += 1
        for tile, (kind, slots) in self.tm.modules.items():
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = 'modules', k, Marker.TEXT_VIEW_FACING, Marker.ADD
            c = self.tm.grid.centre(tile)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(c[0]), float(c[1]), 0.3
            m.pose.orientation.w = 1.0
            m.scale.z = 0.15
            m.color.r = m.color.g = m.color.b = m.color.a = 1.0
            m.text = f'ladder {slots}' if kind == 'ladder' else kind
            if kind == 'roller':
                m.color.r, m.color.g, m.color.b, m.color.a = ROLLER_RGBA
            ma.markers.append(m)
            k += 1
            if kind == 'roller':
                # the pipe: a line along its axis at its position across the tile
                at = self.tm.roller_at.get(tile)
                line = roller_line(self.tm.grid, tile, slots, 0.5 if at is None else at)
                if line is not None:
                    m = Marker()
                    m.header.frame_id, m.header.stamp = frame, stamp
                    m.ns, m.id, m.type, m.action = 'modules', k, Marker.LINE_STRIP, Marker.ADD
                    m.scale.x = 0.06
                    m.color.r, m.color.g, m.color.b, m.color.a = ROLLER_RGBA
                    m.pose.orientation.w = 1.0
                    for pt in line:
                        m.points.append(Point(x=float(pt[0]), y=float(pt[1]), z=0.2))
                    ma.markers.append(m)
                    k += 1
        for tile in self.tm.rooms:
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = 'rooms', k, Marker.TEXT_VIEW_FACING, Marker.ADD
            c = self.tm.grid.centre(tile)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(c[0]), float(c[1]), 0.5
            m.pose.orientation.w = 1.0
            m.scale.z = 0.2
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.8, 0.2, 1.0
            m.text = 'room'
            ma.markers.append(m)
            k += 1
        for (a, b), e in self.tm.edges.items():
            if e.state not in EDGE_RGBA:
                continue
            d = [i for i, (du, dv, _) in enumerate(DIRS) if (a[0] + du, a[1] + dv) == b][0]
            line = self.tm.grid.edge_line(a, d)
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = 'edges', k, Marker.LINE_STRIP, Marker.ADD
            m.scale.x = 0.05
            m.color.r, m.color.g, m.color.b, m.color.a = EDGE_RGBA[e.state]
            m.pose.orientation.w = 1.0
            for pt in line:
                m.points.append(Point(x=float(pt[0]), y=float(pt[1]), z=0.05))
            ma.markers.append(m)
            k += 1
        self.marker_pub.publish(ma)
        self._publish_decision(frame, stamp)

    def _publish_decision(self, frame, stamp):
        """Publish /tiles/decision and /tiles/cost (decision_viz); never stops the node."""
        from . import decision_viz as dv
        try:
            mission = self.ex if self.mode != 'IDLE' else None
            xy = (float(self.pose[0]), float(self.pose[1])) if self.pose is not None else None
            node = ''
            if self.tn is not None:
                node = str(getattr(getattr(self.tn.pipe, 'sm', None), 'state', '')).split('.')[-1]
            s = dv.mission_state(mission, xy, node)
            if s.robot_tile is None and xy is not None:
                s.robot_tile = self.tm.grid.tile_of(xy)
            if not s.arena[0] and getattr(self, 'arena', None):
                s.arena = tuple(self.arena)
            now = self.get_clock().now().nanoseconds * 1e-9
            plan_p = self.ex.p.plan if mission is not None else None
            ma, og = dv.to_ros(dv.markers(self.tm, s, now), frame, stamp,
                               dv.cost_grid(self.tm, s, plan_p))
            self.decision_pub.publish(ma)
            if og is not None:
                self.cost_pub.publish(og)
        except Exception as e:                    # a picture never stops the run
            if not getattr(self, 'decision_warned', False):
                self.decision_warned = True
                self.get_logger().warn(f'decision view: {type(e).__name__}: {e}')


def main(args=None):
    # Ctrl+C handled here, as the terrain node does: with rclpy's handler the context is
    # already shut down in the finally block and the zero command would be lost.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = tn = None
    try:
        node = TileExecutorNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        if node.in_process:
            from lite3_uneven_terrain.uneven_terrain_node import UnevenTerrainNode
            tn = UnevenTerrainNode()
            node.attach_terrain(tn)
            executor.add_node(tn)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except SystemExit as e:                  # the terrain node's start-up checks failed
        print(f'[tile_executor] {e}', flush=True)
    finally:
        if node is not None:
            try:
                node.cmd_pub.publish(Twist())
            except Exception:  # noqa: B902 - shutting down anyway
                pass
        if tn is not None:
            # As the terrain node's own main(): zero speed, and manual mode if it was crossing.
            from lite3_uneven_terrain.common import State
            if tn.driving():
                manual = (tn.p.safety.manual_on_abort and not tn.p.node.dry_run
                          and tn.pipe.sm.state != State.FLAT)
                for _ in range(3):
                    tn.stop_robot(manual)
                    time.sleep(0.1)
                print('[tile_executor] [SHUTDOWN] terrain node: sent zero velocity'
                      + (' and manual mode' if manual else ''), flush=True)
            tn.destroy_node()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
