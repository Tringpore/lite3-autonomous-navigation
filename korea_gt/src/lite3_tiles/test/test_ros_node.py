"""
The tile_executor node over real ROS topics, against a fake robot node (no terrain node).

The fake publishes /odom, /imu/data (heading with a -95 deg offset, like Robot 3's IMU) and a
class map of a 1 m wide corridor with walls, and moves on /cmd_vel_nav. Runs in real time
(~1 min in all). Skipped without rclpy.
"""

import json
import math
import os
import time
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip('rclpy')

from geometry_msgs.msg import Twist  # noqa: E402,I100
from lite3_tiles.fake_robot import FakeRobot  # noqa: E402
from lite3_tiles.routines import Cmd  # noqa: E402
from lite3_tiles.tile_executor_node import TileExecutorNode  # noqa: E402
from nav_msgs.msg import OccupancyGrid, Odometry  # noqa: E402
import numpy as np  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

IMU_OFFSET = math.radians(-95.0)


def corridor_map(closed_end=False) -> OccupancyGrid:
    """Flat corridor |y| < 0.5 from x = -0.5 to 3.5, walls at y = +-0.52; unknown outside."""
    res, x0, y0, w, h = 0.04, -1.0, -1.5, 125, 75
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y0 + (np.arange(h) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    data = np.full((h, w), -1, dtype=int)
    inside = (np.abs(yy) < 0.5) & (xx > -0.5) & (xx < 3.5)
    data[inside] = 0
    data[(np.abs(np.abs(yy) - 0.52) < 0.03) & (xx > -0.5) & (xx < 3.5)] = 100
    if closed_end:
        data[(np.abs(xx - 3.5) < 0.03) & (np.abs(yy) < 0.55)] = 100
    m = OccupancyGrid()
    m.header.frame_id = 'odom'
    m.info.resolution, m.info.width, m.info.height = res, w, h
    m.info.origin.position.x, m.info.origin.position.y = x0, y0
    m.info.origin.orientation.w = 1.0
    m.data = data.ravel().tolist()
    return m


class FakeBot(Node):
    def __init__(self):
        super().__init__('fake_bot')
        self.robot = FakeRobot(seed=1)
        self.cmd = Cmd()
        self.imu_on = True
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 10)
        self.map_pub = self.create_publisher(OccupancyGrid, '/uneven_terrain_node/class_map', 1)
        self.cmd_pub = self.create_publisher(String, '/tile_executor/command', 10)
        self.create_subscription(Twist, '/cmd_vel_nav', self.on_cmd, 10)
        self.statuses = []
        self.create_subscription(String, '/tile_executor/status',
                                 lambda m: self.statuses.append(json.loads(m.data)), 10)
        self.map = corridor_map()
        self.create_timer(0.05, self.tick)
        self.create_timer(0.5, lambda: self.map_pub.publish(self.map))

    def on_cmd(self, m: Twist):
        self.cmd = Cmd(m.linear.x, m.linear.y, m.angular.z)

    def tick(self):
        r = self.robot
        r.step(self.cmd, 0.05)
        o = Odometry()
        o.header.frame_id, o.child_frame_id = 'odom', 'base_link'
        o.pose.pose.position.x, o.pose.pose.position.y = r.x, r.y
        o.pose.pose.orientation.z = math.sin(r.yaw / 2)
        o.pose.pose.orientation.w = math.cos(r.yaw / 2)
        self.odom_pub.publish(o)
        if self.imu_on:
            i = Imu()
            yaw = r.yaw + IMU_OFFSET
            i.orientation.z, i.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            rates = r.obs().rates_dps
            i.angular_velocity.x = math.radians(rates[0])
            i.angular_velocity.y = math.radians(rates[1])
            i.angular_velocity.z = math.radians(rates[2])
            self.imu_pub.publish(i)

    def command(self, text):
        self.cmd_pub.publish(String(data=text))


@pytest.fixture
def nodes():
    # Always a private domain, kept on this machine: a shell with the robot's domain (6)
    # must never see the real /imu/data or /odom, nor send it the test's /cmd_vel.
    os.environ['ROS_DOMAIN_ID'] = '77'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    rclpy.init()
    ex = TileExecutorNode()
    ex.require_depth = False        # (no depth camera here; test_depth_refusal)
    bot = FakeBot()
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(ex)
    executor.add_node(bot)
    yield ex, bot, executor
    executor.shutdown()
    ex.destroy_node()
    bot.destroy_node()
    rclpy.shutdown()


def spin_until(executor, cond, timeout):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        executor.spin_once(timeout_sec=0.02)
        if cond():
            return True
    return False


def last(bot, key):
    return bot.statuses[-1].get(key) if bot.statuses else None


def test_goal_two_tiles_ahead_arrives_on_the_centre(nodes):
    ex, bot, executor = nodes
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0), 'no grid/map'
    assert math.isclose(math.degrees(ex.yaw_offset), 95.0, abs_tol=1.0)   # IMU -> map heading
    bot.command('goal 2 0')
    assert spin_until(executor, lambda: last(bot, 'status') == 'ARRIVED', 60.0), bot.statuses[-3:]
    spin_until(executor, lambda: False, 1.5)
    r = bot.robot
    assert abs(r.x - 2.0) <= 0.12 and abs(r.y) <= 0.08, (r.x, r.y)
    assert ex.tm.walls_of((1, 0))['left'] == 'wall' and ex.tm.walls_of((1, 0))['ahead'] == 'open'


def test_start_room_walls_set_with_the_grid(nodes):
    """start_room (default on): (0, 0) fixed walls left, right, behind; off: behind only."""
    ex, bot, executor = nodes
    assert spin_until(executor, lambda: ex.tm is not None, 5.0), 'no grid'
    assert ex.start_room and ex.close_behind
    for b in ((0, 1), (0, -1), (-1, 0)):
        e = ex.tm.edge((0, 0), b)
        assert e.state == 'wall' and e.fixed, (b, e)
    assert not ex.tm.edge((0, 0), (1, 0)).fixed
    ex.start_room = False                        # start_room:=false close_behind:=true
    ex._regrid()
    assert ex.tm.edge((0, 0), (-1, 0)).fixed
    assert not ex.tm.edge((0, 0), (0, 1)).fixed and not ex.tm.edge((0, 0), (0, -1)).fixed


def test_photo_stop_holds_still_on_a_flat_tile_and_goes_on(nodes):
    """'photo ID S' (lite3_bt PhotosOnNewTiles): zero speed S s at a step boundary, then on."""
    ex, bot, executor = nodes
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0), 'no grid/map'
    bot.command('photo 7 1.0')                       # no mission: nothing to hold
    spin_until(executor, lambda: False, 0.3)
    assert last(bot, 'photo_state') == ''
    bot.command('goal 2 0')
    assert spin_until(executor, lambda: last(bot, 'status') == 'RUNNING', 5.0)
    spin_until(executor, lambda: bot.robot.x > 0.6, 20.0)    # off the start tile (no photo)
    bot.command('photo 7 1.0')
    assert spin_until(executor, lambda: last(bot, 'photo_state') == 'holding', 20.0), \
        bot.statuses[-2:]
    assert last(bot, 'photo_id') == 7 and last(bot, 'photo_tile') in ([1, 0], [2, 0])
    spin_until(executor, lambda: False, 0.4)
    assert abs(bot.cmd.vx) < 1e-6 and abs(bot.cmd.vy) < 1e-6 and abs(bot.cmd.wz) < 1e-6
    assert spin_until(executor, lambda: last(bot, 'photo_state') == 'done', 3.0)
    assert spin_until(executor, lambda: last(bot, 'status') == 'ARRIVED', 60.0), bot.statuses[-3:]


def test_no_photo_on_the_start_tile(nodes):
    """The start room never holds a survivor or QR: the tree's start photo is skipped."""
    ex, bot, executor = nodes
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0), 'no grid/map'
    bot.command('goal 2 0')
    assert spin_until(executor, lambda: last(bot, 'status') == 'RUNNING', 5.0)
    bot.command('photo 9 1.0')
    assert spin_until(executor, lambda: last(bot, 'photo_state') == 'skipped', 2.0), \
        bot.statuses[-2:]
    assert last(bot, 'photo_tile') == [0, 0]
    assert spin_until(executor, lambda: bot.robot.x > 0.3, 20.0), 'on at once'


def test_the_first_step_waits_for_the_start_tile_photo(nodes):
    """start_photo:=true start_photo_wait:=1.5: the photo comes 0.05 s after the first step."""
    ex, bot, executor = nodes
    ex.start_photo, ex.start_photo_wait = True, 1.5
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0), 'no grid/map'
    bot.command('goal 2 0')
    assert spin_until(executor, lambda: last(bot, 'status') == 'RUNNING', 5.0)
    spin_until(executor, lambda: False, 0.2)
    assert ex.ex.routine is None and abs(bot.robot.x) < 0.05, 'waiting at the start'
    bot.command('photo 8 1.0')
    assert spin_until(executor, lambda: last(bot, 'photo_state') == 'holding', 3.0), \
        bot.statuses[-2:]
    assert last(bot, 'photo_tile') == [0, 0]
    assert spin_until(executor, lambda: last(bot, 'photo_state') == 'done', 3.0)
    assert spin_until(executor, lambda: bot.robot.x > 0.3, 20.0), 'on after the photo'


def test_status_says_when_a_start_would_be_taken(nodes):
    """~/status 'ready' / 'not_ready': lite3_bt's WaitForTileGrid waits on them."""
    ex, bot, executor = nodes
    assert ex._not_ready() == 'no tile grid'
    assert spin_until(executor, lambda: last(bot, 'ready') is True, 5.0), bot.statuses[-1:]
    assert last(bot, 'not_ready') is None
    # in process, before the terrain node has a floor height from the map: not yet
    ex.tn = SimpleNamespace(pipe=SimpleNamespace(_ground_from_map=False))
    ex.snap = SimpleNamespace(t_map=ex._now() - 5.0)
    assert ex._not_ready() == 'no floor height'
    ex.snap.t_map = ex._now() - 16.0                 # _start goes on with the guess
    assert ex._not_ready() is None
    ex.tn = None


def test_stop_service_zeroes_the_speed(nodes):
    ex, bot, executor = nodes
    spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    bot.command('goal 3 0')
    assert spin_until(executor, lambda: bot.cmd.vx > 0.1, 15.0)
    cli = bot.create_client(Trigger, '/tile_executor/stop')
    assert cli.wait_for_service(timeout_sec=2.0)
    fut = cli.call_async(Trigger.Request())
    assert spin_until(executor, fut.done, 5.0) and fut.result().success
    assert spin_until(executor, lambda: bot.cmd.is_zero(), 1.0)
    assert spin_until(executor, lambda: last(bot, 'status') == 'STOPPED', 2.0)
    spin_until(executor, lambda: False, 1.0)
    assert bot.cmd.is_zero(), 'stays stopped'


def test_stop_command_and_bad_commands(nodes):
    ex, bot, executor = nodes
    spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    for bad in ('goal one two', 'fly', 'goal 1'):
        bot.command(bad)
    spin_until(executor, lambda: False, 0.5)
    assert ex.mode == 'IDLE'
    bot.command('goal 3 0')
    assert spin_until(executor, lambda: bot.cmd.vx > 0.1, 15.0)
    bot.command('stop')
    assert spin_until(executor, lambda: bot.cmd.is_zero() and ex.mode == 'IDLE', 2.0)


def test_stop_drive_by_hand_and_resume_on_the_same_map(nodes):
    """
    Resume from where the robot was driven by hand, the map and the run kept.

    22 Nov (teleop at a penalty): stop, by hand one tile on (and turned round), the command again.

    Before, the new command started from the stopped mission's tile, (1, 0), not (2, 0).
    """
    ex, bot, executor = nodes
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0), 'no grid/map'
    bot.command('goal 3 0')
    assert spin_until(executor, lambda: ex.ex is not None and ex.ex.tile == (1, 0), 40.0)
    bot.command('stop')
    assert spin_until(executor, lambda: ex.mode == 'IDLE' and bot.cmd.is_zero(), 3.0)
    spin_until(executor, lambda: False, 1.0)
    tiles_before = dict(ex.tm.tiles)
    r = bot.robot
    for k in range(20):                             # by hand to (2, 0), facing back
        r.x, r.y, r.yaw = r.x + (2.0 - r.x) * (k + 1) / 20, r.y * 0.9, math.pi * (k + 1) / 20
        r.vx = r.vy = r.wz = r.carry = 0.0
        spin_until(executor, lambda: False, 0.1)
    spin_until(executor, lambda: False, 1.5)
    assert ex.idle_anchor is not None and ex.idle_anchor[3], 'not seen as driven by hand'
    assert ex.idle_path and ex.idle_path[-1] == (2, 0), ex.idle_path
    assert set(tiles_before) <= set(ex.tm.tiles)    # the map kept
    old = ex.ex
    bot.command('goal 3 0')
    assert spin_until(executor, lambda: ex.ex is not old and ex.mode == 'GOAL', 3.0)
    m = ex.ex
    assert m.resumed is not None and m.resumed['from'] == (1, 0) and m.resumed['moved']
    assert m.start_tile == (0, 0) and m.tile_path[:3] == [(0, 0), (1, 0), (2, 0)], m.tile_path
    assert ex.idle_path == [] and ex.idle_anchor is None
    assert spin_until(executor, lambda: last(bot, 'status') == 'ARRIVED', 60.0), \
        bot.statuses[-3:]
    assert abs(r.x - 3.0) <= 0.15, (r.x, r.y)


def test_repeated_command_counts_once(nodes):
    """The lab sheet sends each command 3 times (one may be lost before discovery)."""
    ex, bot, executor = nodes
    spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    for _ in range(3):
        bot.command('goal 3 0')
        spin_until(executor, lambda: False, 0.5)
    assert ex.cmd_id == 1 and ex.mode == 'GOAL'
    bot.command('stop')
    assert spin_until(executor, lambda: ex.cmd_id == 2 and ex.mode == 'IDLE', 2.0)


def test_imu_silent_holds_still(nodes):
    ex, bot, executor = nodes
    spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    bot.command('goal 3 0')
    assert spin_until(executor, lambda: bot.cmd.vx > 0.1, 15.0)
    bot.imu_on = False
    assert spin_until(executor, lambda: last(bot, 'status') == 'HOLD' and bot.cmd.is_zero(), 2.0)
    bot.imu_on = True
    assert spin_until(executor, lambda: bot.cmd.vx > 0.05, 5.0), 'carries on when data is back'


def test_goal_behind_walls_fails_without_touching_them(nodes):
    ex, bot, executor = nodes
    bot.map = corridor_map(closed_end=True)
    spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    bot.command('goal 0 3')               # beyond the corridor's side wall
    assert spin_until(executor, lambda: last(bot, 'status') == 'FAILED', 60.0), bot.statuses[-1]
    assert abs(bot.robot.y) < 0.4, 'never walked through the wall'


def test_blind_walk_gives_up(nodes):
    """Open corridor end, goal far into ground the map never sees: stop after 2 blind steps."""
    ex, bot, executor = nodes
    spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    bot.command('goal 8 0')
    assert spin_until(executor, lambda: last(bot, 'status') == 'FAILED', 150.0), bot.statuses[-1]
    assert any('unseen tiles' in line for line in ex.ex.log)
    assert bot.robot.x < 7.0


def test_preflight_reports_what_is_missing(nodes):
    """Executor + fake robot up, no terrain node: preflight runs, flags what's missing, exit 1."""
    import subprocess
    import sys
    ex, bot, executor = nodes
    spin_until(executor, lambda: ex.tm is not None, 5.0)
    env = dict(os.environ)
    proc = subprocess.Popen([sys.executable, '-m', 'lite3_tiles.preflight', '--seconds', '3'],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    spin_until(executor, lambda: proc.poll() is not None, 20.0)
    out = proc.communicate(timeout=5)[0]
    assert proc.returncode == 1, out
    lines = {line.split()[1]: line.split()[0] for line in out.splitlines()
             if line.strip().startswith(('ok', 'FAIL'))}
    assert lines['/odom'] == 'ok' and lines['/tile_executor/status'] == 'ok', out
    assert lines['/imu/data'] == 'FAIL', 'the fake IMU runs at 20 Hz'
    assert lines['terrain'] == 'FAIL', 'no terrain node'


def test_curtain_last_parameter_parses():
    from lite3_tiles.tile_executor_node import parse_edges
    assert parse_edges('none') == () and parse_edges('') == ()
    assert parse_edges('0,1:-1,1') == (((0, 1), (-1, 1)),)
    assert parse_edges(' 0,1:-1,1 ; 2,0:2,1 ') == (((0, 1), (-1, 1)), ((2, 0), (2, 1)))
    with pytest.raises(ValueError):
        parse_edges('0,1:2,1')                     # not neighbours


def test_no_mission_holds_the_terrain_node():
    """A stop (or the end) mid-approach / mid-crossing: the in-process node must not walk on."""
    from lite3_tiles.tile_executor_node import terrain_idle
    from lite3_uneven_terrain.common import Cmd as NCmd, GAIT_RUGGED, State
    from lite3_uneven_terrain.params import Params
    from lite3_uneven_terrain.state_machine import Observation, TerrainStateMachine
    sm = TerrainStateMachine(Params())
    # Approaching on flat ground: back to FLAT, nothing sent.
    sm.state = State.APPROACH
    keep, note = terrain_idle(sm, 1.0)
    assert sm.state == State.FLAT and not keep and 'approach given up' in note
    # Crossing, never blocked: walked on at straight_speed with a zero planner; now held.
    sm.state, sm.believed_gait, sm.keep_rugged = State.CROSSING, GAIT_RUGGED, True
    sm._start_crossing(Observation(t=2.0))
    sm.crossing_heading, sm.crossing_origin = 0.0, (0.0, 0.0)
    obs = Observation(t=2.1, planner_cmd=NCmd(0.0, 0.0, 0.0), feet=('uneven',) * 4)
    assert sm._terrain_cmd(obs, []).vx > 0.0, 'test setup: walks on by itself'
    keep, note = terrain_idle(sm, 2.2)
    assert keep and 'holds the robot' in note
    cmd = sm._terrain_cmd(obs, [])
    assert cmd.vx == 0.0 and cmd.vy == 0.0 and cmd.wz == 0.0
    assert terrain_idle(sm, 2.3) == (True, ''), 'said once'
    # Held rugged between modules: kept (no flat gait code on the module).
    sm.state = State.RUGGED_HOLD
    assert terrain_idle(sm, 3.0) == (True, '')
    sm.state = State.FLAT
    assert terrain_idle(sm, 4.0) == (False, '')


def test_preflight_reads_the_sourced_terrain_config(tmp_path, monkeypatch):
    """The rugged gait code from the package on the path (~/ws_tiles), as the launch loads."""
    import ament_index_python.packages as aip
    from lite3_tiles import preflight
    cfg = tmp_path / 'config'
    cfg.mkdir()
    (cfg / 'uneven_terrain.yaml').write_text('      rugged_code: "0x21010401"   # RUG\n')
    monkeypatch.setattr(aip, 'get_package_share_directory', lambda name: str(tmp_path))
    assert preflight.rugged_code() == '0x21010401'


def test_depth_refusal():
    # 21 Nov V42: the depth camera silent all run, the ladder ahead unseen, walked onto in the
    # flat gait. No mission without it.
    from lite3_tiles.tile_executor_node import depth_refusal
    assert depth_refusal(None, 10.0) == 'no depth camera image yet'
    assert 'silent for 5 s' in depth_refusal(5.0, 10.0)
    assert depth_refusal(9.5, 10.0) is None
