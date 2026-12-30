"""The climbing routine as a ROS 2 action, so a behaviour tree (lite3_bt, watched in Groot2) or a
mission controller can start it, follow it and cancel it.

  ros2 run lite3_climb climb_action_server

  /climb_stairs (lite3_interfaces/action/ClimbStairs): one goal = one `climb_routine` run, with the
      same logic and safety stops (pitch / roll limits, silent IMU or odom, stairs timeout). It does
      not ask for 'go' and does not watch the keyboard: **cancelling the goal is the stop button**
      (it stops and sends manual mode, like Enter). Only one goal at a time.
  /stairs_status (lite3_interfaces/msg/StairsStatus): the step detector's latest view boiled down
      for the tree: a climbable riser 0.6-2.0 m ahead (where the routine starts from), its distance
      and height, the turn to square up, or what it sees instead.

Every goal records a light bag of its run, ~/<label>_<time> (parameter record_bag, default true;
`--ros-args -p record_bag:=false` to switch it off): the 5 Nov fall happened in a run nobody had
started a bag for.

Start it like climb_routine: FAST-LIO, mapper and step detector running (stack.launch.py), robot in
lite3_auto. Keep a terminal with `lite3_manual` typed and a spotter, as always.
"""
import math
import os
import signal
import subprocess
import sys
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from lite3_interfaces.action import ClimbStairs
from lite3_interfaces.msg import StairsStatus
from lite3_climb.climb_routine import ClimbRoutine, check_args, make_parser, run
from lite3_climb.preflight import describe

# Light bag, like full_run.sh: no /livox/points or depth image (they load the course bridge)
BAG_TOPICS = ['/joint_states', '/imu/data', '/livox/imu', '/odom', '/tf', '/tf_static', '/cmd_vel', '/simple_cmd',
              '/step_detector/detection', '/stairs_status', '/camera/color/image_raw/compressed']


class Bag:
    """`ros2 bag record` of BAG_TOPICS in its own process group, stopped with Ctrl-C (SIGINT) so it
    closes the file properly."""

    def __init__(self, path, log):
        self.path = path
        self.p = subprocess.Popen(['ros2', 'bag', 'record', '-o', path, *BAG_TOPICS], stdout=log,
                                  stderr=subprocess.STDOUT, start_new_session=True)

    def stop(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGINT)
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGTERM)
                self.p.wait(timeout=5)

START_RANGE = (0.6, 2.0)      # m to the first riser the routine starts from (walks to 1.0 m)
STEP_RANGE = (0.04, 0.155)    # m: a step at all .. H-Step's limit


def stairs_status(det, stamp):
    """The detector's JSON -> StairsStatus."""
    s = StairsStatus(stamp=stamp, stairs_ahead=False, distance=math.nan, step_height=math.nan,
                     turn_deg=math.nan, why='')
    if det.get('yaw_to_square_deg') is not None:
        s.turn_deg = float(det['yaw_to_square_deg'])
    first = next(iter(det.get('edges') or []), None)
    if first and first.get('kind') == 'up' and first.get('height') is not None and first.get('distance') is not None:
        s.distance, s.step_height = float(first['distance']), float(first['height'])
        if not STEP_RANGE[0] <= s.step_height <= STEP_RANGE[1]:
            s.why = f'step {100 * s.step_height:.0f} cm: not climbable with H-Step'
        elif not START_RANGE[0] <= s.distance <= START_RANGE[1]:
            s.why = f'riser {s.distance:.2f} m away: outside {START_RANGE[0]}-{START_RANGE[1]} m'
        else:
            s.stairs_ahead = True
    else:
        s.why = describe(det)
    return s


def args_for(goal):
    """A goal -> the same arguments `climb_routine` would get on the command line."""
    g = lambda v, d: v if v > 0 else d
    argv = ['--speed', str(g(goal.speed, 0.15)), '--step-speed', str(g(goal.step_speed, 0.25)),
            '--top-speed', str(g(goal.top_speed, 0.10)), '--down-speed', str(g(goal.down_speed, 0.10)),
            '--label', goal.label or 'bt']
    if goal.drop_min > 0:
        argv += ['--drop-min', str(goal.drop_min)]
    if goal.standoff_min > 0:
        argv += ['--standoff-min', str(goal.standoff_min)]
    if goal.wall_behind:               # never backwards: no approach, no back-off retries
        argv += ['--no-approach', '--max-retries', '0']
    for flag, on in (('--descend', goal.descend), ('--align', goal.align), ('--dry-run', goal.dry_run)):
        if on:
            argv.append(flag)
    a = make_parser().parse_args(argv)
    a.yes = True                              # no 'go' prompt: the goal is the go
    return a


def outcome(res, descend):
    if res['stopped']:
        return 'STOPPED'
    if 'ABORTED' in (res['climb'], res['descent']):
        return 'ABORTED'
    if res['climb'] == 'DONE':
        if not descend:
            return 'CLIMBED'
        return 'CROSSED' if res['descent'] == 'DONE' else 'GAVE_UP'
    return 'GAVE_UP' if res['climb'] else 'REFUSED'


class ClimbActionServer(Node):
    def __init__(self):
        super().__init__('climb_action_server')
        self.busy = threading.Lock()       # held while a climb runs (the worker thread)
        self.active = False                # a goal accepted and not finished yet
        self.shutting_down = False
        # Single-threaded: the climb itself runs in its own thread (see execute). With a
        # MultiThreadedExecutor next to the climb's own spin loop, the climb missed odom for 0.5 s now
        # and then in the laptop test.
        self.server = ActionServer(self, ClimbStairs, '/climb_stairs', execute_callback=self.execute,
                                   goal_callback=self.on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.status_pub = self.create_publisher(StairsStatus, '/stairs_status', 10)
        self.record_bag = self.declare_parameter('record_bag', True).value
        self.bag = None
        # One climb node per /cmd_vel topic (real / dry run), made once and reused: new publishers and
        # subscriptions per goal meant a discovery round mid-start (the laptop test saw 0.5-1.7 s gaps).
        self.climbers = {dry: ClimbRoutine(args_for(ClimbStairs.Goal(dry_run=dry))) for dry in (False, True)}
        for c in self.climbers.values():
            c.use_keyboard = False
        self.create_subscription(String, '/step_detector/detection', self.on_det, 10)
        self.get_logger().info('/climb_stairs ready; /stairs_status from the step detector')

    def on_det(self, msg):
        import json
        try:
            det = json.loads(msg.data)
        except ValueError:
            return
        self.status_pub.publish(stairs_status(det, self.get_clock().now().to_msg()))

    def on_goal(self, goal):
        if self.active or self.busy.locked():
            self.get_logger().warn('a climb is already running: goal rejected')
            return GoalResponse.REJECT
        self.active = True
        return GoalResponse.ACCEPT

    async def execute(self, gh):
        """Run the climb in a worker thread and wait for it without blocking this node's executor, so
        cancel requests and /stairs_status keep flowing."""
        done = Future()

        def work():
            try:
                done.set_result(self.climb(gh))
            finally:
                self.active = False
        threading.Thread(target=work, daemon=True).start()
        return await done

    def climb(self, gh):
        with self.busy:
            goal = gh.request
            res = ClimbStairs.Result(outcome='REFUSED', climb='', descent='', reason='')
            try:
                a = args_for(goal)
            except SystemExit:
                res.reason = 'bad goal'
                gh.abort()
                return res
            why = check_args(a)
            if why:
                res.reason = why
                gh.abort()
                return res
            self.get_logger().info(f'climb goal: descend {goal.descend}, align {goal.align}, dry run {goal.dry_run}, '
                                   f'speeds {a.speed}/{a.step_speed}/{a.top_speed}, down {a.down_speed}')
            if self.record_bag:
                path = os.path.expanduser(f'~/{a.label}_{time.strftime("%Y%m%d_%H%M%S")}')
                self.bag = Bag(path, open(os.path.expanduser('~/.climb_action_bag.log'), 'w'))
                self.get_logger().info(f'recording {path}')
                time.sleep(2.0)                    # let it subscribe before anything moves
            node = self.climbers[bool(goal.dry_run)]
            node.configure(a)
            node.stop_request = lambda: ('goal cancelled' if gh.is_cancel_requested else
                                         'climb_action_server shutting down' if self.shutting_down else None)

            def feedback(phase, stage, pitch, roll, progress):
                gh.publish_feedback(ClimbStairs.Feedback(phase=phase, stage=stage, pitch=float(pitch),
                                                         roll=float(roll), progress=float(progress)))
            node.progress_cb = feedback
            try:
                r = run(node, a)
                res.climb, res.descent, res.reason = r['climb'], r['descent'], r['reason'] or ''
                res.outcome = outcome(r, goal.descend)
            except SystemExit as e:                # refused before moving
                res.reason = str(e)
            except Exception as e:                 # never leave the robot walking
                node.stop(abort=True)
                res.outcome, res.reason = 'ABORTED', f'error: {e}'
            finally:
                node.stop_request = node.progress_cb = None
                if self.bag:
                    self.bag.stop()
                    self.get_logger().info(f'bag closed: {self.bag.path}')
                    self.bag = None
            if gh.is_cancel_requested:
                res.outcome = 'CANCELED'
                gh.canceled()
            elif res.outcome in ('CROSSED', 'CLIMBED'):
                gh.succeed()
            else:
                gh.abort()
            self.get_logger().info(f'climb goal finished: {res.outcome} (climb {res.climb or "-"}, '
                                   f'descent {res.descent or "-"}) {res.reason}')
            return res


def main():
    # Ctrl-C must not shut ROS down under a running climb (it could not send its stop / manual mode):
    # take the signal ourselves, ask the climb to stop, wait for it, then shut down.
    rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
    node = ClimbActionServer()
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    quit_ = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: quit_.set())
    signal.signal(signal.SIGTERM, lambda *_: quit_.set())
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    quit_.wait()
    node.shutting_down = True
    if node.busy.locked():
        node.get_logger().warn('stopping the running climb first...')
        end = time.monotonic() + 8.0
        while node.busy.locked() and time.monotonic() < end:
            time.sleep(0.1)
    ex.shutdown(timeout_sec=1.0)
    th.join(timeout=2.0)
    for c in node.climbers.values():
        c.destroy_node()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
