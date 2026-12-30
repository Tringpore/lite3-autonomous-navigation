"""Terrain keepout mask for Nav2, from our elevation map.

Nav2 only sees /scan, a slice ~0.45-0.85 m above the floor, so the block field, slats, ramps and
stairs look like open floor to it. The elevation mapper (T4's stack) does see them. This node
marks the cells that stick out of the floor (or drop below it, or have a step edge), remembers them
in the map frame (the height map is only a 6 x 6 m window around the robot), and publishes them as
an OccupancyGrid for Nav2's keepout filter: 100 = keep out, -1 = no opinion (never 0, so it never
turns unknown space into free space).

  in : /elevation_mapper/elevation_map (grid_map_msgs/GridMap, odom frame: elevation, variance, step)
       TF map -> odom -> base_link
  out: /terrain/keepout_mask (nav_msgs/OccupancyGrid, map frame, transient local, on change, <= 1 Hz)

The floor level is taken from the height map around the robot when the node starts (robot standing
on the floor), then followed slowly while the robot is on the floor. While the robot itself is up on
terrain (base height off the floor level), the mask is not updated: from up there, the floor would
read as a drop. Cells within `clear_radius` of the robot are never published as keep-out, so Nav2
never thinks the robot stands inside an obstacle.

Evidence per cell is a score: +1 each update it reads as terrain, -1 each update it reads as floor,
clamped to [-score_max, score_max]; keep-out from `score_on` up. People walking past fade out again.
"""
import math

import numpy as np
import rclpy
from grid_map_msgs.msg import GridMap
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


def gridmap_layers(msg):
    """grid_map_msgs/GridMap -> ({name: (n_x, n_y) array, [ix, iy] with ix along +x}, origin_xy, res).

    grid_map stores cell (0, 0) at the +x/+y corner, column-major (as the elevation mapper writes it);
    this flips it back so index (0, 0) is the -x/-y corner. origin_xy = centre of cell (0, 0)."""
    res = msg.info.resolution
    nx = int(round(msg.info.length_x / res))
    ny = int(round(msg.info.length_y / res))
    out = {}
    for name, data in zip(msg.layers, msg.data):
        a = np.asarray(data.data, np.float32).reshape((nx, ny), order='F')
        out[name] = a[::-1, ::-1]
    cx, cy = msg.info.pose.position.x, msg.info.pose.position.y
    origin = (cx - nx * res / 2 + res / 2, cy - ny * res / 2 + res / 2)
    return out, origin, res


class MaskCore:
    """The mask logic without ROS, so bags can be replayed through it (test/terrain_mask_bag.py)."""

    def __init__(self, res=0.05, up=0.06, down=0.06, step=0.06, max_std=0.03, max_dist=2.5,
                 clear_radius=0.45, score_on=2, score_max=4, on_floor_tol=0.06, floor_ring=(0.5, 1.2),
                 max_size_m=60.0):
        self.res, self.up, self.down, self.step = res, up, down, step
        self.max_std, self.max_dist, self.clear_radius = max_std, max_dist, clear_radius
        self.score_on, self.score_max, self.on_floor_tol = score_on, score_max, on_floor_tol
        self.floor_ring, self.max_cells = floor_ring, int(max_size_m / res)
        self.score = None              # int8 [ix, iy] in the map frame
        self.origin = None             # map xy of cell (0, 0)'s corner
        self.floor = None              # floor height in the height map's frame (odom)
        self.base_above_floor = None   # robot base height above the floor, from the start

    def _ensure(self, xs, ys):
        """Grow the score grid so it covers the map points (xs, ys)."""
        r = self.res
        if self.score is None:
            self.origin = (math.floor(xs.min() / r) * r - 2.0, math.floor(ys.min() / r) * r - 2.0)
            self.score = np.zeros((int((xs.max() - self.origin[0]) / r) + 41,
                                   int((ys.max() - self.origin[1]) / r) + 41), np.int8)
            return
        x0, y0 = self.origin
        nx, ny = self.score.shape
        lo_x = max(0, int(math.ceil((x0 - xs.min()) / r)) + 20) if xs.min() < x0 else 0
        lo_y = max(0, int(math.ceil((y0 - ys.min()) / r)) + 20) if ys.min() < y0 else 0
        hi_x = max(0, int((xs.max() - (x0 + nx * r)) / r) + 21) if xs.max() >= x0 + nx * r else 0
        hi_y = max(0, int((ys.max() - (y0 + ny * r)) / r) + 21) if ys.max() >= y0 + ny * r else 0
        if lo_x or lo_y or hi_x or hi_y:
            if nx + lo_x + hi_x > self.max_cells or ny + lo_y + hi_y > self.max_cells:
                return                                   # don't grow past max_size_m; edge cells dropped
            self.score = np.pad(self.score, ((lo_x, hi_x), (lo_y, hi_y)))
            self.origin = (x0 - lo_x * r, y0 - lo_y * r)

    def update(self, layers, g_origin, g_res, T_map_odom, base_xyz_odom):
        """One height map. T_map_odom: (x, y, yaw) of odom in map. base_xyz_odom: robot base in odom.
        Returns a short status string (what it did)."""
        elev, var = layers['elevation'], layers['variance']
        stepl = layers.get('step')
        n_x, n_y = elev.shape
        ix, iy = np.meshgrid(np.arange(n_x), np.arange(n_y), indexing='ij')
        gx = g_origin[0] + ix * g_res
        gy = g_origin[1] + iy * g_res
        bx, by, bz = base_xyz_odom
        d = np.hypot(gx - bx, gy - by)
        valid = np.isfinite(elev) & np.isfinite(var) & (var < self.max_std ** 2) & (d < self.max_dist)
        if self.floor is None:
            ring = valid & (d > self.floor_ring[0]) & (d < self.floor_ring[1])
            if ring.sum() < 50:
                return 'waiting for floor cells around the robot'
            self.floor = float(np.median(elev[ring]))
            self.base_above_floor = bz - self.floor
            return f'floor at {self.floor:+.3f} m (base {self.base_above_floor:.2f} m above it)'
        floor_now = bz - self.base_above_floor
        if abs(floor_now - self.floor) > self.on_floor_tol:
            return f'robot not on the floor ({floor_now - self.floor:+.2f} m): mask frozen'
        self.floor += 0.05 * (floor_now - self.floor)    # follow slow FAST-LIO height drift
        rel = elev - self.floor
        terrain = valid & ((rel > self.up) | (rel < -self.down))
        if stepl is not None:
            terrain |= valid & np.isfinite(stepl) & (stepl > self.step)
        flat = valid & ~terrain
        # odom -> map
        tx, ty, yaw = T_map_odom
        c, s = math.cos(yaw), math.sin(yaw)
        mx = tx + c * gx - s * gy
        my = ty + s * gx + c * gy
        if not valid.any():
            return 'no valid cells'
        self._ensure(mx[valid], my[valid])
        ci = np.floor((mx - self.origin[0]) / self.res).astype(int)
        cj = np.floor((my - self.origin[1]) / self.res).astype(int)
        inside = (ci >= 0) & (ci < self.score.shape[0]) & (cj >= 0) & (cj < self.score.shape[1])
        delta = np.zeros(self.score.shape, np.int8)
        f = flat & inside
        delta[ci[f], cj[f]] = -1
        t = terrain & inside
        delta[ci[t], cj[t]] = 1                          # terrain wins where both fall in one cell
        self.score = np.clip(self.score.astype(np.int16) + delta, -self.score_max,
                             self.score_max).astype(np.int8)
        return f'{int(t.sum())} terrain / {int(f.sum())} floor cells'

    def keepout(self, robot_xy_map):
        """bool [ix, iy] keep-out cells (None before the first update), robot surroundings cleared."""
        if self.score is None:
            return None
        k = self.score >= self.score_on
        if robot_xy_map is not None:
            ii, jj = np.meshgrid(np.arange(k.shape[0]), np.arange(k.shape[1]), indexing='ij')
            cx = self.origin[0] + (ii + 0.5) * self.res
            cy = self.origin[1] + (jj + 0.5) * self.res
            k &= np.hypot(cx - robot_xy_map[0], cy - robot_xy_map[1]) > self.clear_radius
        return k


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class TerrainMask(Node):
    def __init__(self):
        super().__init__('terrain_mask')
        p = self.declare_parameter
        self.map_frame = p('map_frame', 'map').value
        self.base_frame = p('base_frame', 'base_link').value
        topic = p('elevation_topic', '/elevation_mapper/elevation_map').value
        self.period = 1.0 / p('rate_hz', 1.0).value
        self.core = MaskCore(
            res=p('resolution', 0.05).value, up=p('up', 0.06).value, down=p('down', 0.06).value,
            step=p('step', 0.06).value, max_std=p('max_std', 0.03).value,
            max_dist=p('max_dist', 2.5).value, clear_radius=p('clear_radius', 0.45).value,
            score_on=p('score_on', 2).value, score_max=p('score_max', 4).value,
            on_floor_tol=p('on_floor_tol', 0.06).value, max_size_m=p('max_size_m', 60.0).value)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, '/terrain/keepout_mask', q)
        self.create_subscription(GridMap, topic, self.on_map, 1)
        self.last_t = None
        self.last_status = ''
        self.last_sent = None
        self.get_logger().info(f'terrain mask from {topic} -> /terrain/keepout_mask '
                               f'(up {self.core.up}, down {self.core.down}, step {self.core.step} m)')

    def on_map(self, msg):
        now = self.get_clock().now()
        if self.last_t is not None and (now - self.last_t).nanoseconds < self.period * 1e9:
            return
        self.last_t = now
        stamp = Time.from_msg(msg.header.stamp)
        try:
            if not self.tf.can_transform(msg.header.frame_id, self.base_frame, stamp):
                stamp = Time()                           # map newer than the last TF: use the latest
            ob = self.tf.lookup_transform(msg.header.frame_id, self.base_frame, stamp)
            mo = self.tf.lookup_transform(self.map_frame, msg.header.frame_id, Time())
        except TransformException as e:
            self.get_logger().warn(f'no TF yet: {e}', throttle_duration_sec=5.0)
            return
        layers, origin, res = gridmap_layers(msg)
        b = ob.transform.translation
        t = mo.transform
        T = (t.translation.x, t.translation.y, yaw_of(t.rotation))
        status = self.core.update(layers, origin, res, T, (b.x, b.y, b.z))
        kind = 'updating' if ' terrain / ' in status else status.split(':')[0]
        if kind != self.last_status:                     # log changes of state, not every update
            self.get_logger().info(status)
        self.last_status = kind
        c, s = math.cos(T[2]), math.sin(T[2])
        robot = (T[0] + c * b.x - s * b.y, T[1] + s * b.x + c * b.y)
        self.publish(self.core.keepout(robot), msg.header.stamp)

    def publish(self, k, stamp):
        if k is None:
            return
        if self.last_sent is not None and self.last_sent.shape == k.shape and np.array_equal(self.last_sent, k):
            return
        self.last_sent = k.copy()
        g = OccupancyGrid()
        g.header.frame_id = self.map_frame
        g.header.stamp = stamp
        g.info.resolution = self.core.res
        g.info.width, g.info.height = k.shape[0], k.shape[1]
        g.info.origin.position.x, g.info.origin.position.y = self.core.origin
        g.info.origin.orientation.w = 1.0
        data = np.where(k, 100, -1).astype(np.int8)
        g.data = data.T.ravel().tolist()                 # row-major, y rows
        self.pub.publish(g)


def main():
    rclpy.init()
    n = TerrainMask()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
