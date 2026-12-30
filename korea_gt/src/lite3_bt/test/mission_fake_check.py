"""The course tree (trees/course_v1.xml) end to end against fakes. ROS_DOMAIN_ID 93; never a robot.

Fakes: Nav2 (/navigate_to_pose: walks a pretend pose to the goal at 0.5 m/s and publishes TF
map -> odom -> base_link), /imu/data at 200 Hz, /stairs_status (stairs ahead once the route is done),
/climb_stairs (CROSSED after 2 s), and fake_teammates.py (terrain action, one terrain cell on the
route, scene answers). Records what the tree sent: Nav2 goals, terrain / climb goals, gait codes,
looks, findings.

  python3 mission_fake_check.py              # all cases
  python3 mission_fake_check.py crossed      # one case
Cases: crossed (whole course), nav_fails (Nav2 fails a point twice: tree FAILURE, no climb),
terrain_gives_up (the cell is given up: the route carries on), halt (Ctrl-C mid-terrain: cancelled).
Needs ROS, transfer_interfaces (laptop: ti_ws) and this workspace sourced.
"""
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '93'

import rclpy  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from lite3_interfaces.action import ClimbStairs  # noqa: E402
from lite3_interfaces.msg import Finding, StairsStatus  # noqa: E402
from nav2_msgs.action import NavigateToPose  # noqa: E402
from rclpy.action import ActionServer, CancelResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from transfer_interfaces.msg import MotionSimpleCMD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.join(HERE, '..', 'trees', 'course_v1.xml')
ROUTE = '1.0,0,0; 2.5,0,0; 2.5,-1.5,-90'
CELL = ['1.2', '0.0', '0.0']            # terrain cell entry on the first leg (map x y yaw)
FLAT = 0x21010300


class FakeRobot(Node):
    def __init__(self, nav_fail_goal=0):
        super().__init__('fake_robot')
        self.x = self.y = self.yaw = 0.0
        self.nav_goals, self.climb_goals, self.codes, self.looks, self.findings = [], 0, [], 0, []
        self.nav_fail_goal = nav_fail_goal
        self.route_done = False
        cb = ReentrantCallbackGroup()
        ActionServer(self, NavigateToPose, 'navigate_to_pose', self.navigate, callback_group=cb,
                     cancel_callback=lambda _: CancelResponse.ACCEPT)
        ActionServer(self, ClimbStairs, 'climb_stairs', self.climb, callback_group=cb,
                     cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.tf_pub = self.create_publisher(TFMessage, '/tf', 10)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 50)
        self.stairs_pub = self.create_publisher(StairsStatus, '/stairs_status', 10)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(MotionSimpleCMD, '/simple_cmd', lambda m: self.codes.append(m.cmd_code), q)
        self.create_subscription(String, '/scene/trigger', self.on_look, 10)
        self.create_subscription(Finding, '/findings', lambda m: self.findings.append(m.label), 10)
        self.create_timer(0.005, lambda: self.imu_pub.publish(Imu()))
        self.create_timer(0.05, self.publish_tf)
        self.create_timer(0.1, self.publish_stairs)

    def on_look(self, _):
        self.looks += 1

    def publish_tf(self):
        now = self.get_clock().now().to_msg()
        a = TransformStamped()
        a.header.stamp, a.header.frame_id, a.child_frame_id = now, 'map', 'odom'
        a.transform.rotation.w = 1.0
        b = TransformStamped()
        b.header.stamp, b.header.frame_id, b.child_frame_id = now, 'odom', 'base_link'
        b.transform.translation.x, b.transform.translation.y = self.x, self.y
        b.transform.rotation.z, b.transform.rotation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        self.tf_pub.publish(TFMessage(transforms=[a, b]))

    def publish_stairs(self):
        m = StairsStatus(stairs_ahead=self.route_done, distance=1.0 if self.route_done else float('nan'),
                         step_height=0.14, turn_deg=0.0, why='' if self.route_done else 'no riser')
        m.stamp = self.get_clock().now().to_msg()
        self.stairs_pub.publish(m)

    def navigate(self, gh):
        p = gh.request.pose.pose
        tx, ty = p.position.x, p.position.y
        self.nav_goals.append((round(tx, 2), round(ty, 2)))
        n = len(self.nav_goals)
        while True:
            if gh.is_cancel_requested:
                gh.canceled()
                return NavigateToPose.Result()
            d = math.hypot(tx - self.x, ty - self.y)
            if self.nav_fail_goal and n >= self.nav_fail_goal and d < 0.5:
                gh.abort()                                 # "blocked" just before the point
                return NavigateToPose.Result()
            if d < 0.02:
                break
            s = min(d, 0.05)                               # 0.5 m/s at 10 Hz
            self.x += s * (tx - self.x) / d
            self.y += s * (ty - self.y) / d
            time.sleep(0.1)
        self.yaw = 2 * math.atan2(p.orientation.z, p.orientation.w)
        if (round(tx, 2), round(ty, 2)) == (2.5, -1.5):
            self.route_done = True
        gh.succeed()
        return NavigateToPose.Result()

    def climb(self, gh):
        self.climb_goals += 1
        for _ in range(20):
            if gh.is_cancel_requested:
                gh.canceled()
                return ClimbStairs.Result(outcome='CANCELED')
            time.sleep(0.1)
        gh.succeed()
        return ClimbStairs.Result(outcome='CROSSED', climb='DONE', descent='DONE', reason='fake')


def run_case(name, nav_fail_goal=0, terrain_outcome='CROSSED', halt_after=None):
    robot = FakeRobot(nav_fail_goal)
    ex = MultiThreadedExecutor()
    ex.add_node(robot)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    env = dict(os.environ)
    mates = subprocess.Popen([sys.executable, os.path.join(HERE, 'fake_teammates.py'), '--terrain', '--cells',
                              '--scene', '--scene-s', '0.5', '--terrain-s', '2', '--terrain-outcome', terrain_outcome,
                              '--cell', *CELL], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)
    log = open(os.path.join(tempfile.gettempdir(), f'mission_fake_{name}.log'), 'w')
    bt = subprocess.Popen(['ros2', 'run', 'lite3_bt', 'bt_runner', '--ros-args', '-p', f'tree:={TREE}',
                           '-p', f'route:={ROUTE}', '-p', 'imu_min_hz:=50.0', '-p', 'groot_port:=1693'],
                          env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    if halt_after:
        time.sleep(halt_after)
        os.killpg(bt.pid, signal.SIGINT)
    try:
        code = bt.wait(timeout=90)
    except subprocess.TimeoutExpired:
        os.killpg(bt.pid, signal.SIGINT)
        code = 'timeout'
    time.sleep(1.0)
    mates.send_signal(signal.SIGINT)
    mates.wait(timeout=10)
    ex.shutdown()
    r = {'exit': code, 'secs': round(time.time() - t0, 1), 'nav goals': robot.nav_goals,
         'climbs': robot.climb_goals, 'gait codes': [hex(c) for c in robot.codes], 'looks': robot.looks,
         'findings': len(robot.findings), 'log': log.name}
    robot.destroy_node()
    return r


CASES = {
    'crossed': (dict(), lambda r: r['exit'] == 0 and r['climbs'] == 1 and r['nav goals'][0] == (1.2, 0.0)
                and len(r['nav goals']) == 4 and r['looks'] == 3 and r['findings'] >= 3
                and r['gait codes'] == [hex(FLAT)] * 9),
    'nav_fails': (dict(nav_fail_goal=3), lambda r: r['exit'] == 1 and r['climbs'] == 0
                  and len(r['nav goals']) == 4),                      # cell entry, p1, p2 twice
    'terrain_gives_up': (dict(terrain_outcome='GAVE_UP'), lambda r: r['exit'] == 0 and r['climbs'] == 1
                         and len(r['nav goals']) == 4 and r['gait codes'] == [hex(FLAT)] * 6),
    'halt': (dict(halt_after=5.0), lambda r: r['exit'] == 1 and r['climbs'] == 0 and len(r['nav goals']) == 1),
}


def main():
    names = sys.argv[1:] or list(CASES)
    rclpy.init()
    ok_all = True
    for n in names:
        kw, check = CASES[n]
        r = run_case(n, **kw)
        ok = check(r)
        ok_all &= ok
        print(f'{"ok  " if ok else "FAIL"} {n}: {r}', flush=True)
    rclpy.shutdown()
    print('\nALL PASSED' if ok_all else '\nSOME FAILED')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
