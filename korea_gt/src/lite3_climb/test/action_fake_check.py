"""Checks for climb_action_server against the pretend robot and stairs of routine_fake_check.py
(ROS_DOMAIN_ID 97, never a real robot).

Usage: source ROS, a workspace with transfer_interfaces and ~/korea_gt/install/setup.bash, then
  python3 action_fake_check.py [case ...]

Cases:
  status     /stairs_status says stairs ahead ~1.0 m before anything moves
  crossed    goal with descend: CROSSED, feedback from both the climb and the descent, H-Step sent,
             no manual mode; a bag of the run recorded and closed
  climbed    goal without descend: CLIMBED, stops on top
  cancel     goal cancelled half way to the stairs: CANCELED, robot stops, manual mode sent
  busy       a second goal while one runs: rejected
  tip        the pretend robot tips over 55 deg on the stairs: STOPPED, manual mode sent
"""
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import routine_fake_check as rfc  # noqa: E402  (sets ROS_DOMAIN_ID 99; the pretend robot)
os.environ['ROS_DOMAIN_ID'] = '97'   # own domain: routine_fake_check (99) may run at the same time

import rclpy  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402

from lite3_interfaces.action import ClimbStairs  # noqa: E402
from lite3_interfaces.msg import StairsStatus  # noqa: E402

SERVER = os.path.join(HERE, '..', 'lite3_climb', 'climb_action_server.py')
failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''), flush=True)
    if not ok:
        failures.append(name)


class Client(Node):
    def __init__(self):
        super().__init__('climb_client')
        self.ac = ActionClient(self, ClimbStairs, '/climb_stairs')
        self.status = None
        self.create_subscription(StairsStatus, '/stairs_status', lambda m: setattr(self, 'status', m), 10)
        self.feedback = []

    def send(self, **kw):
        g = ClimbStairs.Goal(speed=0.25, label='action_test', **kw)
        fut = self.ac.send_goal_async(g, feedback_callback=lambda f: self.feedback.append(f.feedback))
        return wait(fut, 10.0)


def wait(fut, secs):
    end = time.monotonic() + secs
    while not fut.done() and time.monotonic() < end:
        time.sleep(0.05)
    return fut.result() if fut.done() else None


def with_world(case, fake_kw, body):
    """Start the pretend robot + client in this process and the server as a subprocess, run body."""
    robot = rfc.FakeStairs(**fake_kw)
    client = Client()
    ex, ex_c = SingleThreadedExecutor(), SingleThreadedExecutor()   # the robot's 100 Hz timer gets its own
    ex.add_node(robot)
    ex_c.add_node(client)
    spinner = threading.Thread(target=ex.spin, daemon=True)
    spinner.start()
    spinner_c = threading.Thread(target=ex_c.spin, daemon=True)
    spinner_c.start()
    home = tempfile.mkdtemp()
    srv = subprocess.Popen([sys.executable, SERVER], env=dict(os.environ, HOME=home), stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        # wait for this server's own 'ready' line: an earlier case's server can linger in discovery and
        # make wait_for_server() return before the new one is connected
        end = time.monotonic() + 20.0
        while time.monotonic() < end and 'ready' not in (srv.stdout.readline() or ''):
            pass
        if not client.ac.wait_for_server(timeout_sec=15.0):
            expect(case + ': server up', False)
            return
        time.sleep(2.0)
        client.home = home
        body(robot, client)
    finally:
        os.killpg(srv.pid, 2)
        try:
            out = srv.communicate(timeout=15)[0]
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, 9)
            out = srv.communicate()[0]
        if failures and failures[-1].startswith(case):
            print('   server output:\n   ' + out.replace('\n', '\n   ')[-3000:])
        ex.shutdown()
        ex_c.shutdown()
        spinner.join(timeout=2.0)
        spinner_c.join(timeout=2.0)
        robot.destroy_node()
        client.destroy_node()


def case_status():
    def body(robot, client):
        end = time.monotonic() + 5.0
        while client.status is None and time.monotonic() < end:
            time.sleep(0.1)
        s = client.status
        expect('status: stairs ahead ~1.0 m, 14 cm', s is not None and s.stairs_ahead and abs(s.distance - 1.0) < 0.1
               and abs(s.step_height - 0.14) < 0.02, s and (s.stairs_ahead, round(s.distance, 2), s.why))
    with_world('status', {}, body)


def case_crossed():
    def body(robot, client):
        gh = client.send(descend=True)
        expect('crossed: goal accepted', gh is not None and gh.accepted)
        res = wait(gh.get_result_async(), 150.0)
        r = res.result if res else None
        phases = {f.phase for f in client.feedback}
        expect('crossed: CROSSED (climb DONE, descent DONE)', r is not None and r.outcome == 'CROSSED'
               and r.climb == 'DONE' and r.descent == 'DONE', r and (r.outcome, r.climb, r.descent, r.reason))
        expect('crossed: feedback from climb and descent', phases == {'climb', 'descent'}, phases)
        expect('crossed: H-Step sent, no manual mode', rfc.HSTEP in robot.codes and rfc.MANUAL not in robot.codes,
               robot.codes)
        expect('crossed: past the bottom edge', robot.max_x - robot.bottom >= 0.2, round(robot.max_x - robot.bottom, 2))
        import glob
        bags = glob.glob(os.path.join(client.home, 'action_test_*', 'metadata.yaml'))
        expect('crossed: the run was recorded and the bag closed (metadata written)', len(bags) == 1, bags)
    with_world('crossed', {}, body)


def case_climbed():
    def body(robot, client):
        gh = client.send(descend=False)
        res = wait(gh.get_result_async(), 120.0)
        r = res.result if res else None
        expect('climbed: CLIMBED, on top', r is not None and r.outcome == 'CLIMBED' and 0.40 <= robot.max_x - robot.riser <= 0.62,
               r and (r.outcome, round(robot.max_x - robot.riser, 2)))
    with_world('climbed', {}, body)


def case_cancel():
    def body(robot, client):
        gh = client.send(descend=True)
        end = time.monotonic() + 40.0
        while robot.x < 0.4 and time.monotonic() < end:      # walking towards the stairs
            time.sleep(0.05)
        wait(gh.cancel_goal_async(), 5.0)
        res = wait(gh.get_result_async(), 30.0)
        r = res.result if res else None
        x_then = robot.x
        time.sleep(2.0)
        expect('cancel: CANCELED', r is not None and r.outcome == 'CANCELED', r and (r.outcome, r.reason))
        expect('cancel: robot stopped and manual mode sent', abs(robot.x - x_then) < 0.02 and rfc.MANUAL in robot.codes,
               (round(robot.x - x_then, 3), robot.codes[-3:]))
    with_world('cancel', {}, body)


def case_busy():
    def body(robot, client):
        gh1 = client.send(descend=False)
        time.sleep(1.0)
        gh2 = client.send(descend=False)
        expect('busy: second goal rejected', gh1 is not None and gh1.accepted and gh2 is not None and not gh2.accepted)
        wait(gh1.cancel_goal_async(), 5.0)
        wait(gh1.get_result_async(), 30.0)
    with_world('busy', {}, body)


def case_tip():
    def body(robot, client):
        gh = client.send(descend=True)
        res = wait(gh.get_result_async(), 120.0)
        r = res.result if res else None
        expect('tip: STOPPED by the pitch limit, manual mode', r is not None and r.outcome == 'STOPPED'
               and 'pitch' in r.reason and rfc.MANUAL in robot.codes, r and (r.outcome, r.reason))
    with_world('tip', {'tip': True}, body)


CASES = {'status': case_status, 'crossed': case_crossed, 'climbed': case_climbed, 'cancel': case_cancel,
         'busy': case_busy, 'tip': case_tip}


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
