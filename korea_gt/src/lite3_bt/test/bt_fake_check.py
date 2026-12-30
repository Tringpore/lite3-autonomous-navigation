"""End to end: bt_runner + climb_action_server + the pretend robot and stairs of
lite3_climb/test/routine_fake_check.py (ROS_DOMAIN_ID 98, never a real robot).

Usage: source ROS, a workspace with transfer_interfaces and ~/korea_gt/install/setup.bash, then
  python3 bt_fake_check.py [case ...]

Cases:
  crossed    the tree checks the IMU, waits for the stairs, climbs and descends: SUCCESS (exit 0);
             Groot2's port (1667) accepts connections while it runs
  no_stairs  riser 3.5 m away (outside 0.6-2.0 m): WaitForStairs fails after 10 s, nothing moves
  imu_low    imu_min_hz 150 against the pretend robot's 100 Hz: IMUHealthy fails, nothing moves
  halt       Ctrl-C on bt_runner mid-climb: the climb is cancelled, the robot stops in manual mode
"""
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CLIMB_TEST = os.path.join(HERE, '..', '..', 'lite3_climb', 'test')
sys.path.insert(0, CLIMB_TEST)
import routine_fake_check as rfc  # noqa: E402  (sets ROS_DOMAIN_ID 99; the pretend robot)
os.environ['ROS_DOMAIN_ID'] = '98'   # own domain: routine_fake_check (99) may run at the same time

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402

SERVER = os.path.join(HERE, '..', '..', 'lite3_climb', 'lite3_climb', 'climb_action_server.py')
failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''), flush=True)
    if not ok:
        failures.append(name)


def stop(p, sig=signal.SIGINT, secs=20):
    if p.poll() is None:
        os.killpg(p.pid, sig)
    try:
        return p.communicate(timeout=secs)[0]
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        return p.communicate()[0]


def groot_port_open(port=1667):
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=1.0):
            return True
    except OSError:
        return False


def world(case, fake_kw, runner_args, body):
    robot = rfc.FakeStairs(**fake_kw)
    ex = SingleThreadedExecutor()
    ex.add_node(robot)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    home = tempfile.mkdtemp()
    env = dict(os.environ, HOME=home)
    srv = subprocess.Popen([sys.executable, SERVER], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, start_new_session=True)
    end = time.monotonic() + 20.0
    while time.monotonic() < end and 'ready' not in (srv.stdout.readline() or ''):
        pass
    time.sleep(2.0)
    run = subprocess.Popen(['ros2', 'run', 'lite3_bt', 'bt_runner', '--ros-args', *runner_args], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out_r = out_s = ''
    try:
        out_r = body(robot, run)
    finally:
        out_r = (out_r or '') + stop(run)
        out_s = stop(srv)
        if (failures and failures[-1].startswith(case)) or os.environ.get('BT_CHECK_VERBOSE'):
            print('   bt_runner:\n   ' + out_r.replace('\n', '\n   ')[-2500:])
            print('   server:\n   ' + out_s.replace('\n', '\n   ')[-2500:])
        ex.shutdown()
        th.join(timeout=2.0)
        robot.destroy_node()


def case_crossed():
    def body(robot, run):
        time.sleep(3.0)
        port = groot_port_open()
        code = run.wait(timeout=180)
        out = run.stdout.read()
        expect('crossed: tree SUCCESS (exit 0)', code == 0 and 'tree finished: SUCCESS' in out, code)
        expect('crossed: Groot2 port 1667 open while running', port)
        expect('crossed: climbed and descended past the bottom edge', robot.max_x - robot.bottom >= 0.2
               and rfc.MANUAL not in robot.codes, round(robot.max_x - robot.bottom, 2))
        expect('crossed: the tree saw the stairs and the climb result',
               'stairs ahead: riser' in out and 'climb finished: CROSSED' in out)
        return out
    world('crossed', {}, ['-p', 'imu_min_hz:=50.0'], body)


def case_no_stairs():
    def body(robot, run):
        code = run.wait(timeout=60)
        out = run.stdout.read()
        expect('no_stairs: tree FAILURE, nothing moved', code == 1 and robot.max_x - robot.min_x < 0.02
               and 'no stairs ahead' in out, (code, round(robot.max_x - robot.min_x, 3)))
        return out
    world('no_stairs', {'riser': 3.5}, ['-p', 'imu_min_hz:=50.0'], body)


def case_imu_low():
    def body(robot, run):
        code = run.wait(timeout=60)
        out = run.stdout.read()
        expect('imu_low: tree FAILURE at the IMU check, nothing moved', code == 1 and 'below 150 Hz' in out
               and robot.max_x - robot.min_x < 0.02, code)
        return out
    world('imu_low', {}, ['-p', 'imu_min_hz:=150.0'], body)


def case_halt():
    def body(robot, run):
        end = time.monotonic() + 60.0
        while robot.x < 0.4 and time.monotonic() < end:      # walking to the stairs
            time.sleep(0.05)
        out = stop(run)
        time.sleep(3.0)
        x_then = robot.x
        time.sleep(1.5)
        expect('halt: cancelled, robot stopped, manual mode sent', 'cancelling the climb' in out
               and abs(robot.x - x_then) < 0.02 and rfc.MANUAL in robot.codes,
               (round(robot.x - x_then, 3), robot.codes[-3:]))
        return out
    world('halt', {}, ['-p', 'imu_min_hz:=50.0'], body)


CASES = {'crossed': case_crossed, 'no_stairs': case_no_stairs, 'imu_low': case_imu_low, 'halt': case_halt}


def main():
    rclpy.init()
    names = [a for a in sys.argv[1:] if a in CASES] or list(CASES)
    for n in names:
        CASES[n]()
    rclpy.try_shutdown()
    print('\nALL PASSED' if not failures else '\nFAILED: ' + ', '.join(failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
