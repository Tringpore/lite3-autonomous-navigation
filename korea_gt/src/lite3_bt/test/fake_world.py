"""A pretend robot + stairs and the climb action server, kept running so you can try bt_runner and
Groot2 on the laptop. ROS_DOMAIN_ID 98 only: never talks to the real robot.

Usage (terminal 1, after sourcing ROS, a workspace with transfer_interfaces and ~/korea_gt/install):
  python3 fake_world.py                  # stairs 1.0 m ahead
  python3 fake_world.py --riser 3.5      # too far: the tree waits, then fails
  python3 fake_world.py --tip            # tips over on the stairs: the climb stops (STOPPED)
Then terminal 2:
  ROS_DOMAIN_ID=98 ros2 run lite3_bt bt_runner --ros-args -p imu_min_hz:=50.0
and Groot2: Monitor, address localhost, port 1667, Connect. (The pretend IMU runs at 100 Hz, hence
imu_min_hz 50.) Each tree run walks the pretend robot over the stairs; restart this script to put it
back at the start. Ctrl-C stops everything.
"""
import argparse
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'lite3_climb', 'test'))
import routine_fake_check as rfc  # noqa: E402
os.environ['ROS_DOMAIN_ID'] = '98'

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402

SERVER = os.path.join(HERE, '..', '..', 'lite3_climb', 'lite3_climb', 'climb_action_server.py')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--riser', type=float, default=1.0, help='m from the start to the first riser')
    ap.add_argument('--tip', action='store_true', help='tip over on the stairs')
    a = ap.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # we stop ROS ourselves, in order
    signal.signal(signal.SIGINT, signal.default_int_handler)     # Ctrl-C, even when started in the background
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    robot = rfc.FakeStairs(riser=a.riser, tip=a.tip)
    ex = SingleThreadedExecutor()
    ex.add_node(robot)
    threading.Thread(target=ex.spin, daemon=True).start()
    srv = subprocess.Popen([sys.executable, SERVER, '--ros-args', '-p', 'record_bag:=false'], start_new_session=True)
    print(f'Pretend robot: stairs {a.riser:.1f} m ahead{" (tips over)" if a.tip else ""}, domain 98. '
          'Now run bt_runner (see the top of this file) and connect Groot2 to localhost:1667. Ctrl-C to stop.',
          flush=True)
    try:
        while True:
            time.sleep(1.0)
            print(f'  robot x {robot.x:+.2f} m (riser at {robot.riser:.1f}, bottom edge {robot.bottom:.2f})',
                  end='\r', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        os.killpg(srv.pid, signal.SIGINT)
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
        ex.shutdown()
        time.sleep(0.2)
        robot.destroy_node()
        rclpy.try_shutdown()
        print('\nstopped')


if __name__ == '__main__':
    main()
