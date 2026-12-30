"""
The behaviour tree's GoToTile box (lite3_bt bt_runner) driving the tile_executor node over ROS.

bt_runner runs as a subprocess with a small tree; the executor and the fake robot (corridor
map) run in this process. Needs lite3_bt built: BT_RUNNER=<path to bt_runner>, or
`ros2 pkg prefix lite3_bt` resolving. Skipped otherwise. ~40 s.
"""

import os
import shutil
import signal
import subprocess
import tempfile

import pytest

rclpy = pytest.importorskip('rclpy')

from test_ros_node import FakeBot, spin_until  # noqa: E402,I100
from lite3_tiles.tile_executor_node import TileExecutorNode  # noqa: E402,I100


def bt_runner():
    path = os.environ.get('BT_RUNNER')
    if path and os.path.exists(path):
        return path
    try:
        prefix = subprocess.run(['ros2', 'pkg', 'prefix', 'lite3_bt'], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    p = os.path.join(prefix, 'lib', 'lite3_bt', 'bt_runner')
    return p if prefix and os.path.exists(p) else None


RUNNER = bt_runner()
pytestmark = pytest.mark.skipif(RUNNER is None, reason='lite3_bt bt_runner not built')

TREE = """<?xml version="1.0"?>
<root BTCPP_format="4" main_tree_to_execute="T">
  <BehaviorTree ID="T">
    <Sequence>
      <RetryUntilSuccessful num_attempts="10">
        <Sequence>
          <Sleep msec="500"/>
          <IMUHealthy min_hz="{{imu_min_hz}}" window_s="1.0"/>
        </Sequence>
      </RetryUntilSuccessful>
      <GoToTile i="{i}" j="{j}" timeout_s="{timeout}" tile="{{tile}}" routine="{{routine}}"
                terrain="{{terrain}}"/>
    </Sequence>
  </BehaviorTree>
</root>
"""


@pytest.fixture
def ros():
    # Always a private domain, kept on this machine: a shell with the robot's domain (6)
    # must never see the real /imu/data or /odom, nor send it the test's /cmd_vel.
    os.environ['ROS_DOMAIN_ID'] = '78'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    rclpy.init()
    ex, bot = TileExecutorNode(), FakeBot()
    ex.require_depth = False        # (no depth camera here)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(ex)
    executor.add_node(bot)
    tmp = tempfile.mkdtemp()
    yield ex, bot, executor, tmp
    executor.shutdown()
    ex.destroy_node()
    bot.destroy_node()
    rclpy.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)


def start_tree(tmp, i, j, timeout=120):
    path = os.path.join(tmp, 'tree.xml')
    with open(path, 'w') as f:
        f.write(TREE.format(i=i, j=j, timeout=timeout))
    return subprocess.Popen([RUNNER, '--ros-args', '-p', f'tree:={path}', '-p', 'groot_port:=1690',
                             '-p', 'imu_min_hz:=1.0'], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def test_gototile_succeeds_when_the_executor_arrives(ros):
    ex, bot, executor, tmp = ros
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    proc = start_tree(tmp, 2, 0)
    ok = spin_until(executor, lambda: proc.poll() is not None, 90.0)
    out = proc.communicate(timeout=5)[0] if ok else ''
    if not ok:
        proc.kill()
    assert ok and proc.returncode == 0, out[-2000:]
    assert 'SUCCESS' in out and ex.status == 'ARRIVED'
    assert abs(bot.robot.x - 2.0) <= 0.15


def test_halting_the_tree_stops_the_robot(ros):
    ex, bot, executor, tmp = ros
    assert spin_until(executor, lambda: ex.tm is not None and ex.tm.tiles, 5.0)
    proc = start_tree(tmp, 3, 0)
    assert spin_until(executor, lambda: bot.cmd.vx > 0.1, 30.0), 'never started walking'
    proc.send_signal(signal.SIGINT)                       # Ctrl-C on bt_runner: halt the tree
    assert spin_until(executor, lambda: ex.mode == 'IDLE' and bot.cmd.is_zero(), 5.0)
    proc.wait(timeout=10)
    assert ex.status == 'STOPPED'


def test_gototile_fails_without_an_executor(tmp_path):
    rclpy.init()
    try:
        proc = start_tree(str(tmp_path), 1, 0)
        out = proc.communicate(timeout=30)[0]
        assert proc.returncode != 0, out[-1500:]        # no IMU and no executor: fails
    finally:
        rclpy.shutdown()
