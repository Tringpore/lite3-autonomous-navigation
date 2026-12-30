"""The tile course tree (trees/tiles_course.xml) against a fake tile executor. ROS_DOMAIN_ID 94; never a robot.

The fake executor follows the real one's interface (lite3_tiles tile_executor_node.py): commands on
/tile_executor/command ("explore", "explore exit", "stop"; cmd_id counts them), JSON on
/tile_executor/status (status, cmd_id, tile, routine, terrain_node, ready, not_ready). Each explore
runs a few scripted steps (WALK, CROSS, CLIMB, WALK, 0.5 s each), then ends as the case says ("LONG":
walks until stopped). "ABORT":
the terrain node reads ABORTED from the CROSS on and the executor keeps RUNNING (as the real one does
while its CROSS waits), until /uneven_terrain_node/reset (served here). Also /imu/data at 200 Hz and a
recorder for the gait codes on /simple_cmd. Records the commands the tree sent and the resets.

  python3 tiles_course_check.py              # all cases
  python3 tiles_course_check.py abort_retry  # one case
Cases: exited, ends_on_terrain (explore ends with the terrain node CROSSING: no flat gait),
explored (plain explore variant), exit_explored (explore exit ends EXPLORED: fine too),
failed, abort_retry (abort, reset, explore again: EXITED), abort_twice, no_reset (abort, no reset
service), wait_grid (tile grid only after 4 s: nothing sent before), refused (the executor stays IDLE
after taking the command), halt (Ctrl-C mid-explore: stop sent), photos (a longer course: "photo ID S"
held only on flat tiles at a step boundary, as lite3_tiles/photo.py; /scene/trigger only while the
fake executor holds, never on a module), no_photos (photo_s 0: no photo commands), findings (made-up
/findings: one below 0.6 dropped, repeats merged by id, CSV written; HOME is a temp dir).
The photo commands are left out of the other cases' command lists.
m_* cases: the same against tiles_monitor.xml (the cut-down tree for free Groot2), whose size
(<= 20 nodes per tree, subtrees expanded) is checked first.
Needs ROS, transfer_interfaces (laptop: ti_ws) and this workspace sourced. ~2 min.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '94'

import rclpy  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402
from lite3_interfaces.msg import Finding  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from transfer_interfaces.msg import MotionSimpleCMD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.join(HERE, '..', 'trees', 'tiles_course.xml')
# the cut-down copy for free Groot2 (<= 20 nodes): no photos, no findings
MONITOR = os.path.join(HERE, '..', 'trees', 'tiles_monitor.xml')
FLAT = 0x21010300
STEPS = [('WALK', (0, 0)), ('CROSS', (1, 0)), ('CLIMB', (2, 0)), ('WALK', (3, 0))]
LONG_STEPS = [('WALK', (0, 0)), ('WALK', (1, 0)), ('CROSS', (2, 0)), ('WALK', (3, 0)),
              ('WALK', (4, 0)), ('WALK', (5, 0))]


class FakeExecutor(Node):
    def __init__(self, outcomes, ready_after=0.0, reset_service=True, refuse=False, steps=None):
        super().__init__('tile_executor')
        self.steps = steps or STEPS
        # photo stop (lite3_tiles/photo.py): id, state, tile, seconds, step index when asked
        self.photo = {'id': 0, 'state': '', 'tile': None, 's': 0.0, 'k': -1}
        self.hold = None                    # (from, until) while holding
        self.holds, self.triggers = [], []  # (tile, from, until); (time, JSON)
        self.create_subscription(String, '/scene/trigger', self.on_trigger, 10)
        self.finding_pub = self.create_publisher(Finding, '/findings', 10)
        self.outcomes = list(outcomes)      # one per explore: EXITED / EXPLORED / FAILED / ABORT
        self.t0 = time.monotonic()
        self.ready_after, self.refuse = ready_after, refuse
        self.status, self.cmd_id, self.routine, self.tile, self.terrain = 'IDLE', 0, None, None, 'FLAT'
        self.run = None                     # (start time, outcome) of the explore running
        self.commands, self.resets, self.codes = [], 0, []
        self.lock = threading.Lock()
        self.pub = self.create_publisher(String, '/tile_executor/status', 10)
        self.create_subscription(String, '/tile_executor/command', self.on_command, 10)
        if reset_service:
            self.create_service(Trigger, '/uneven_terrain_node/reset', self.on_reset)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 50)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(MotionSimpleCMD, '/simple_cmd', lambda m: self.codes.append(m.cmd_code), q)
        self.create_timer(0.005, lambda: self.imu_pub.publish(Imu()))
        self.create_timer(0.1, self.tick)

    def ready(self):
        return time.monotonic() - self.t0 >= self.ready_after

    def on_command(self, msg):
        text = msg.data.strip()
        with self.lock:
            self.commands.append((round(time.monotonic() - self.t0, 1), text))
            words = text.split()
            if words[0] in ('explore', 'stop', 'goal'):
                self.cmd_id += 1
            if words[0] == 'photo' and len(words) == 3 and self.run is not None \
                    and self.photo['state'] != 'holding':
                self.photo.update(id=int(words[1]), state='waiting', tile=None,
                                  s=min(3.0, float(words[2])), k=self.k())
            if words[0] == 'explore':
                if not self.ready() or self.refuse:
                    return                                     # refused: stays as it was
                self.run = [time.monotonic(), self.outcomes.pop(0) if self.outcomes else 'FAILED', False,
                            0.0]                       # paused for photos
                self.status = 'RUNNING'
            elif words[0] == 'stop':
                self.run, self.routine, self.status = None, None, 'STOPPED'

    def k(self):
        if self.run is None:
            return -1
        return int((time.monotonic() - self.run[0] - self.run[3]) / 0.5)

    def on_trigger(self, msg):
        with self.lock:
            self.triggers.append((time.monotonic(), json.loads(msg.data)))

    def send_finding(self, fid, kind, label, conf):
        f = Finding(id=fid, kind=kind, label=label, position_known=True, confidence=conf,
                    source='tiles_course_check')
        f.header.frame_id = 'map'
        f.position.x, f.position.y = 1.0, 2.0
        self.finding_pub.publish(f)
    def on_reset(self, request, response):
        with self.lock:
            self.resets += 1
            self.terrain = 'FLAT'
        response.success, response.message = True, 'FLAT (fake reset)'
        return response

    def tick(self):
        with self.lock:
            now = time.monotonic()
            if self.hold is not None and (self.run is None or now >= self.hold[1]):
                if self.run is not None:
                    self.run[3] += self.hold[1] - self.hold[0]
                self.holds.append((tuple(self.photo['tile']), self.hold[0], self.hold[1]))
                self.photo['state'], self.hold = 'done', None
            if self.run is not None and self.hold is None:
                t, outcome = self.run[0], self.run[1]
                k = self.k()
                if outcome == 'LONG':
                    k = 0                                      # walks on until stopped
                if outcome == 'ABORT':
                    k = min(k, 1)                              # stuck in the CROSS
                    if k == 1 and not self.run[2]:
                        self.terrain, self.run[2] = 'ABORTED', True
                if k < len(self.steps):
                    self.routine, self.tile = self.steps[k][0], list(self.steps[k][1])
                    if outcome != 'ABORT' or k == 0:
                        self.terrain = 'CROSSING' if self.routine == 'CROSS' else 'FLAT'
                    if self.photo['state'] == 'waiting' and k != self.photo['k']:
                        # a step boundary: hold on a flat tile (a WALK's), else skipped
                        self.photo['tile'] = list(self.tile)
                        if self.routine == 'WALK':
                            self.photo['state'] = 'holding'
                            self.hold = (now, now + self.photo['s'])
                        else:
                            self.photo['state'] = 'skipped'
                else:
                    self.run, self.routine, self.status = None, None, outcome
            ready = self.ready()
            s = {'status': self.status, 'mode': 'EXPLORE' if self.run else 'IDLE', 'cmd_id': self.cmd_id,
                 'tile': self.tile, 'heading': 'ahead', 'goal': None, 'routine': self.routine,
                 'terrain_node': self.terrain, 'keep_rugged': False, 'steps_done': [],
                 'ready': ready, 'not_ready': None if ready else 'no tile grid',
                 'photo_id': self.photo['id'], 'photo_state': self.photo['state'],
                 'photo_tile': self.photo['tile']}
        self.pub.publish(String(data=json.dumps(s)))


def run_case(name, outcomes, main_tree='', ready_after=0.0, reset_service=True, refuse=False,
             halt_after=None, steps=None, photo_s=1.0, findings=False, tree=TREE):
    fx = FakeExecutor(outcomes, ready_after, reset_service, refuse, steps)
    ex = MultiThreadedExecutor()
    ex.add_node(fx)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    log = open(os.path.join(tempfile.gettempdir(), f'tiles_course_{name}.log'), 'w')
    args = ['ros2', 'run', 'lite3_bt', 'bt_runner', '--ros-args', '-p', f'tree:={tree}',
            '-p', 'imu_min_hz:=50.0', '-p', 'groot_port:=1695']
    if main_tree:
        args += ['-p', f'main_tree:={main_tree}']
    args += ['-p', f'photo_s:={photo_s}']
    home = tempfile.mkdtemp(prefix=f'tiles_course_{name}_')     # ReportFindings' CSV goes here
    bt = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                          env=dict(os.environ, HOME=home))
    t0 = time.time()
    if findings:
        time.sleep(3.0)
        for fid, kind, label, conf in (('room_shop', 'room', 'shop', 0.7), ('qr_1', 'qr', 'go to shop', 0.8),
                                       ('room_shop', 'room', 'shop', 0.9), ('person_x', 'person', 'maybe', 0.4)):
            fx.send_finding(fid, kind, label, conf)
            time.sleep(0.2)
    if halt_after:
        time.sleep(halt_after)
        os.killpg(bt.pid, signal.SIGINT)
    try:
        code = bt.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(bt.pid, signal.SIGINT)
        code = 'timeout'
    time.sleep(1.0)
    ex.shutdown()
    log.close()
    text = open(log.name).read()
    csvs = [os.path.join(home, f) for f in os.listdir(home) if f.startswith('findings_')]
    rows = open(csvs[0]).read().splitlines() if csvs else []
    holds = fx.holds + ([(tuple(fx.photo['tile']), *fx.hold)] if fx.hold else [])
    r = {'exit': code, 'secs': round(time.time() - t0, 1),
         'commands': [c for _, c in fx.commands if not c.startswith('photo')],
         'photo cmds': [c for _, c in fx.commands if c.startswith('photo')],
         'holds': [h[0] for h in holds],
         'trigger tiles': [tuple(d.get('tile', [])) for _, d in fx.triggers],
         'triggers in holds': all(any(a <= t <= b + 0.3 for _, a, b in holds) for t, _ in fx.triggers),
         'csv rows': rows,
         'first_cmd_t': fx.commands[0][0] if fx.commands else None, 'resets': fx.resets,
         'gait codes': [hex(c) for c in fx.codes], 'climb logged': 'CLIMB from (2, 0)' in text,
         'log': log.name}
    fx.destroy_node()
    return r


FLAT3 = [hex(FLAT)] * 3
CASES = {
    'exited': (dict(outcomes=['EXITED']),
               lambda r: r['exit'] == 0 and r['commands'] == ['explore exit'] and r['gait codes'] == FLAT3
               and r['climb logged'] and r['resets'] == 0),
    'explored': (dict(outcomes=['EXPLORED'], main_tree='TilesCourseExplore'),
                 lambda r: r['exit'] == 0 and r['commands'] == ['explore'] and r['gait codes'] == FLAT3),
    'exit_explored': (dict(outcomes=['EXPLORED']),
                      lambda r: r['exit'] == 0 and r['commands'] == ['explore exit']),
    'failed': (dict(outcomes=['FAILED']),
               lambda r: r['exit'] == 1 and r['commands'] == ['explore exit'] and r['resets'] == 0
               and r['gait codes'] == [] and len(r['csv rows']) == 1),      # the list, empty
    'abort_retry': (dict(outcomes=['ABORT', 'EXITED']),
                    lambda r: r['exit'] == 0 and r['commands'] == ['explore exit', 'stop', 'explore exit']
                    and r['resets'] == 1 and r['gait codes'] == FLAT3),
    'abort_twice': (dict(outcomes=['ABORT', 'ABORT']),
                    lambda r: r['exit'] == 1 and r['commands'] == ['explore exit', 'stop'] * 2
                    and r['resets'] == 1 and r['gait codes'] == []),
    'no_reset': (dict(outcomes=['ABORT'], reset_service=False),
                 lambda r: r['exit'] == 1 and r['commands'] == ['explore exit', 'stop'] and r['resets'] == 0),
    'wait_grid': (dict(outcomes=['EXITED'], ready_after=4.0),
                  lambda r: r['exit'] == 0 and r['first_cmd_t'] is not None and r['first_cmd_t'] >= 4.0),
    'refused': (dict(outcomes=['EXITED'], refuse=True),
                lambda r: r['exit'] == 1 and r['commands'] == ['explore exit'] and r['secs'] < 20),
    'halt': (dict(outcomes=['LONG'], halt_after=5.0),
             lambda r: r['exit'] == 1 and r['commands'] == ['explore exit', 'stop'] and r['resets'] == 0),
    'photos': (dict(outcomes=['EXITED'], steps=LONG_STEPS),
               lambda r: r['exit'] == 0 and r['trigger tiles'] == [(1, 0), (4, 0)]
               and r['triggers in holds'] and r['holds'] == [(1, 0), (4, 0)]),
    'no_photos': (dict(outcomes=['EXITED'], steps=LONG_STEPS, photo_s=0.0),
                  lambda r: r['exit'] == 0 and r['photo cmds'] == [] and r['trigger tiles'] == []),
    'findings': (dict(outcomes=['EXITED'], findings=True, steps=[('WALK', (0, 0))] * 20),
                 lambda r: r['exit'] == 0 and len(r['csv rows']) == 3
                 and any(x.startswith('"room_shop"') and ',0.9,2,' in x for x in r['csv rows'])
                 and not any('person_x' in x for x in r['csv rows'])),
    # 17 Nov C3 / C6: explore ended with the robot on a module (terrain node CROSSING): no flat
    # gait at the end
    'ends_on_terrain': (dict(outcomes=['EXITED'], steps=[('WALK', (0, 0)), ('CROSS', (1, 0))]),
                        lambda r: r['exit'] == 0 and r['commands'] == ['explore exit']
                        and r['gait codes'] == []),
    # tiles_monitor.xml: the same behaviour without the photo / findings slots
    'm_exited': (dict(outcomes=['EXITED'], tree=MONITOR),
                 lambda r: r['exit'] == 0 and r['commands'] == ['explore exit'] and r['gait codes'] == FLAT3
                 and r['photo cmds'] == [] and r['csv rows'] == []),
    'm_explored': (dict(outcomes=['EXPLORED'], main_tree='TilesMonitorExplore', tree=MONITOR),
                   lambda r: r['exit'] == 0 and r['commands'] == ['explore'] and r['gait codes'] == FLAT3),
    'm_failed': (dict(outcomes=['FAILED'], tree=MONITOR),
                 lambda r: r['exit'] == 1 and r['commands'] == ['explore exit'] and r['gait codes'] == []),
    'm_abort_retry': (dict(outcomes=['ABORT', 'EXITED'], tree=MONITOR),
                      lambda r: r['exit'] == 0 and r['commands'] == ['explore exit', 'stop', 'explore exit']
                      and r['resets'] == 1 and r['gait codes'] == FLAT3),
    'm_abort_twice': (dict(outcomes=['ABORT', 'ABORT'], tree=MONITOR),
                      lambda r: r['exit'] == 1 and r['commands'] == ['explore exit', 'stop'] * 2
                      and r['resets'] == 1 and r['gait codes'] == []),
    'm_explore_abort': (dict(outcomes=['ABORT', 'EXPLORED'], main_tree='TilesMonitorExplore', tree=MONITOR),
                        lambda r: r['exit'] == 0 and r['commands'] == ['explore', 'stop', 'explore']
                        and r['resets'] == 1),
    'm_wait_grid': (dict(outcomes=['EXITED'], ready_after=4.0, tree=MONITOR),
                    lambda r: r['exit'] == 0 and r['first_cmd_t'] is not None and r['first_cmd_t'] >= 4.0),
    'm_ends_on_terrain': (dict(outcomes=['EXITED'], steps=[('WALK', (0, 0)), ('CROSS', (1, 0))],
                               tree=MONITOR),
                          lambda r: r['exit'] == 0 and r['gait codes'] == []),
    'm_halt': (dict(outcomes=['LONG'], halt_after=5.0, tree=MONITOR),
               lambda r: r['exit'] == 1 and r['commands'] == ['explore exit', 'stop'] and r['resets'] == 0),
}


def tree_sizes(path):
    """Nodes per main tree with subtrees expanded (free Groot2 monitors at most 20)."""
    import xml.etree.ElementTree as ET
    trees = {t.get('ID'): t for t in ET.parse(path).getroot().findall('BehaviorTree')}

    def count(el):
        kids = list(trees[el.get('ID')]) if el.tag == 'SubTree' else list(el)
        return 1 + sum(count(k) for k in kids if isinstance(k.tag, str))
    return {i: sum(count(c) for c in t if isinstance(c.tag, str)) for i, t in trees.items()}


def main():
    names = sys.argv[1:] or list(CASES)
    sizes = tree_sizes(MONITOR)
    ok_all = all(n <= 20 for n in sizes.values())
    print(f'{"ok  " if ok_all else "FAIL"} monitor tree sizes (<= 20 for free Groot2): {sizes}', flush=True)
    rclpy.init()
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
