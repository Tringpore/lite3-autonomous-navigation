"""How far is the first riser, even when the step detector can no longer see the floor in front of it?

Usage (robot-pc, with FAST-LIO, the mapper and the step detector running):
  ros2 run lite3_climb riser_distance

Close to the stairs the camera can't see the floor right in front of the robot, so the step detector
reports the first step as "HIDDEN somewhere before ..." instead of giving its distance. This node
remembers where the first riser was (in odom) the last time the detector saw it clearly, and keeps
printing the distance from base_link to it along the robot's heading, using FAST-LIO's pose. Like
that, the robot can be placed e.g. 0.51 m from the riser to about 1 cm.

Prints about twice a second:
  D 0.512 m (memory, seen 4.2 s ago at 0.72 m) | turn +0.8 deg | moved 0.21 m since
"live" = the detector sees the riser now; "memory" = the remembered riser position.
"""
import json
import math
from collections import deque

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def first_riser(det, spacing=(0.12, 0.40), min_h=0.06, max_h=0.16):
    """
    (distance, height, how) of the stairs' first riser in a detection, or None.

    'clear': the first edge is a clearly seen step up (stairs on a flat floor, 3-4 Nov).
    The course's stairs have 3 risers. On course 2 (14 Nov) the tile before them is a low tile
    (~7 cm lower): its edge is the first edge, always HIDDEN at the feet, then come the risers.
    'past a low step': a hidden first edge with 3 clear risers after it: the first clear one.
    'from the next two': a hidden first edge with 2 clear risers after it (the low step and the
    first riser merged, or the first riser in the blind spot): one spacing before the first clear.
    """
    edges = det.get('edges') or []
    if not edges:
        return None
    e0 = edges[0]
    if e0.get('kind') != 'up' or e0.get('distance') is None:
        return None
    if not e0.get('via_gap'):
        return e0['distance'], e0.get('height') or 0.0, 'clear'
    ds, hs = [], []
    for e in edges[1:]:
        h, d = e.get('height'), e.get('distance')
        if (e.get('kind') != 'up' or e.get('via_gap') or h is None or d is None
                or not min_h <= h <= max_h):
            break
        if ds and not spacing[0] <= d - ds[-1] <= spacing[1]:
            break
        ds.append(d)
        hs.append(h)
    if len(ds) >= 3:
        return ds[0], hs[0], 'past a low step'
    if len(ds) == 2:
        return ds[0] - (ds[1] - ds[0]), hs[0], 'from the next two'
    return None


def clear_first_up(det):
    """(distance, corridor turn deg) of the stairs' first riser (first_riser), else None."""
    r = first_riser(det)
    if r is None:
        return None
    return r[0], det.get('corridor_turn_deg') or 0.0


class RiserMemory:
    """The ROS-free part, so it can be tested on bags: feed odom poses and detections."""

    def __init__(self, keep=5):
        self.pose = None          # (t, x, y, yaw) of base_link in odom
        self.points = deque(maxlen=keep)   # the last clear sightings, as riser points in odom
        self.riser = None         # (x, y) of the first riser's centre point in odom (their median)
        self.normal = None        # unit vector across the riser, pointing up the stairs
        self.seen = None          # (t, distance when seen, x, y of base then)
        self.live = False

    def on_pose(self, t, x, y, yaw):
        self.pose = (t, x, y, yaw)

    def on_detection(self, t, det):
        if self.pose is None:
            return
        first = clear_first_up(det)
        self.live = first is not None
        if first is None:
            return
        dist, turn = first
        _, x, y, yaw = self.pose
        a = yaw + math.radians(turn)
        self.normal = (math.cos(a), math.sin(a))
        self.points.append((x + dist * self.normal[0], y + dist * self.normal[1]))
        xs, ys = sorted(p[0] for p in self.points), sorted(p[1] for p in self.points)
        self.riser = (xs[len(xs) // 2], ys[len(ys) // 2])   # median: one bad reading can't move it
        self.seen = (t, dist, x, y)

    def distance(self):
        """(D along the riser's normal, turn of the robot from that normal in deg) or None."""
        if self.pose is None or self.riser is None:
            return None
        _, x, y, yaw = self.pose
        d = (self.riser[0] - x) * self.normal[0] + (self.riser[1] - y) * self.normal[1]
        turn = math.degrees(math.atan2(self.normal[1], self.normal[0]) - yaw)
        return d, (turn + 180) % 360 - 180


class RiserDistance(Node):
    def __init__(self):
        super().__init__('riser_distance')
        self.mem = RiserMemory()
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(String, '/step_detector/detection', self.on_det, 10)
        self.create_timer(0.5, self.report)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_odom(self, msg):
        p = msg.pose.pose
        self.mem.on_pose(self.now(), p.position.x, p.position.y, yaw_of(p.orientation))

    def on_det(self, msg):
        self.mem.on_detection(self.now(), json.loads(msg.data))

    def report(self):
        r = self.mem.distance()
        if r is None:
            print('no riser seen yet: stand ~0.7-1.0 m from the stairs, square to them', flush=True)
            return
        d, turn = r
        ts, dist, x0, y0 = self.mem.seen
        _, x, y, _ = self.mem.pose
        src = 'live' if self.mem.live else f'memory, seen {self.now() - ts:.1f} s ago at {dist:.2f} m'
        print(f'D {d:.3f} m ({src}) | turn {turn:+.1f} deg | moved {math.hypot(x - x0, y - y0):.2f} m since',
              flush=True)


def main():
    rclpy.init()
    node = RiserDistance()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
