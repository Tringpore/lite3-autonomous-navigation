"""/findings -> task_report JSON for the scoring server (booklet v5). DRY RUN BY DEFAULT.

  ros2 run lite3_course task_reporter --ros-args -p group_id:=group##_XXXX -p tasks_file:=<tasks.json>
  ros2 run lite3_course task_reporter --ros-args ... -p post:=true      # really POSTs (practice / run only)
  ros2 run lite3_course task_reporter --ros-args ... -p run:=V53        # writes ~/task_reports_V53.jsonl

  in   /findings   lite3_interfaces/msg/Finding (cv_findings; QR, rooms, objects, hazards, survivors)
  out  log + ~/task_reports_<run>.jsonl   every payload that changed, with what the server would be sent
       (21 Nov V52: one file per run, run_files; ~/task_reports.jsonl held V50's report too. Without
       a run name ~/task_reports.jsonl as before; out_file overrides)
  out  POST <server_url> (only with post:=true)

Every 3 s the best finding for each task is picked again (report.build_all); a payload is sent only when
it differs from the last one sent for that task (only the latest valid submission per task counts).
The server's reply decides: "accepted" -> done; "rejected" -> logged as an ERROR with its reason, not
sent again until the payload changes; no reply / unreadable -> tried again every tick.
Best guesses (guess:=true, the default): from guess_after_s (30 s) on, every task that has never had a
real report gets the best guess report.guess_all can make (a low-confidence finding, a room of the
likely scene, ...; logged "GUESS (why)"), so no task ends the run unanswered. A real finding later
replaces it, and a task that has had a real report is never guessed again. guess:=false turns it off.
A payload that fails validate() is logged and never sent. Looks only; never publishes velocity.
group_id has no default: pass it on the command line (the pin must not be in the repo).
Run on ROS: laptop (vision_faults_check.py, vision_bag_check.py) and on robot-pc standing still against
the real scoring server, guesses included (20 Nov, docs/LAB_vision.md stage 2). Not yet in a run.
"""
import json
import os
import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from lite3_interfaces.msg import Finding
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from lite3_course import report, run_files
from lite3_course.spin_guard import spin_guarded

# /task_reports: one JSON per send (report.report_event), for mission_monitor. Transient local, depth 50:
# a monitor started later still gets the last 50 sends. Never carries the pin.
REPORTS_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)


def to_dict(m):
    return {'id': m.id, 'kind': m.kind, 'label': m.label, 'x': float(m.position.x), 'y': float(m.position.y),
            'position_known': bool(m.position_known), 'position_sigma': float(m.position_sigma),
            'confidence': float(m.confidence), 'evidence': m.evidence, 'photo': m.photo, 'source': m.source,
            'stamp': m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec}


class TaskReporter(Node):
    def __init__(self):
        super().__init__('task_reporter')
        p = lambda n, d: self.declare_parameter(n, d).value
        self.group_id = p('group_id', '')
        self.tasks_file = os.path.expanduser(p('tasks_file', ''))
        self.url = p('server_url', 'http://198.51.100.141:8001/task_report')
        self.do_post = bool(p('post', False))
        self.origin = tuple(float(v) for v in p('origin', [0.0, 0.0, 0.0]))     # start cell centre + yaw, map frame
        self.min_conf = float(p('min_conf', 0.6))
        self.out_file = run_files.task_reports(p('run', ''), p('out_file', ''))
        self.tasks = {}
        self.finds = {}               # id -> the most confident Finding dict
        self.sent = {}                # task_id -> the payload last sent (or logged, in a dry run)
        self.sent_log = {}            # task_id -> the payload last written to out_file
        # Best guesses (report.guess_all) for tasks that never had a real report, from guess_after_s on.
        self.guess = bool(p('guess', True))
        self.guess_after_s = float(p('guess_after_s', 30.0))
        self.guess_min_conf = float(p('guess_min_conf', 0.2))
        self.guess_pos = tuple(float(v) for v in p('guess_pos', list(report.DEFAULT_POS)))
        self.real_tasks = set()       # task ids that had a real (not guessed) report: never guessed again
        self.t0 = time.monotonic()
        if not report.GROUP_RE.match(self.group_id):
            self.get_logger().error('group_id must look like group##_XXXX (-p group_id:=...): dry run only')
            self.do_post = False
        self.load_tasks()
        self.create_subscription(Finding, '/findings', self.on_finding,
                                 QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        self.events_pub = self.create_publisher(String, '/task_reports', REPORTS_QOS)
        self.create_timer(3.0, self.tick)
        self.get_logger().info(f'task_reporter ready: {len(self.tasks)} tasks, '
                               f'{"POSTING to " + self.url if self.do_post else "dry run (post:=false)"}, '
                               f'log {self.out_file}, '
                               + (f'best guesses from {self.guess_after_s:.0f} s' if self.guess else 'no guesses'))

    def load_tasks(self):
        try:
            with open(self.tasks_file) as f:
                raw = json.load(f)
        except (OSError, ValueError) as e:
            self.get_logger().error(f'tasks_file {self.tasks_file!r}: {e}')
            return
        # 22 Nov (audit 6): "Food" never matched "food" and nothing said so. Words are lowercased, and
        # anything that can't match is logged as an ERROR and left out (the task still reports).
        self.tasks, problems = report.check_tasks(raw)
        for level, text in problems:
            (self.get_logger().error if level == 'error' else self.get_logger().warn)(f'tasks file: {text}')
        self.get_logger().info('tasks: ' + ', '.join(
            f'{tid} {s["task_type"]}' + ''.join(f' {s[k]}' for k in ('label', 'scene_type') if k in s)
            for tid, s in sorted(self.tasks.items())) + (f'  ({len(problems)} problem(s) above)' if problems else ''))

    def on_finding(self, m):
        d = to_dict(m)
        old = self.finds.get(d['id'])
        if old is None or (d['confidence'], d['stamp']) >= (old['confidence'], old['stamp']):
            self.finds[d['id']] = d

    def tick(self):
        finds = list(self.finds.values())
        for p, info in report.build_all(self.tasks, finds, self.group_id, self.origin, self.min_conf):
            if not info['problems']:          # an invalid payload is never sent: the task stays open for a guess
                self.real_tasks.add(p['task_id'])
            self.send(p, info)
        if self.guess and time.monotonic() - self.t0 >= self.guess_after_s:
            for p, info in report.guess_all(self.tasks, finds, self.group_id, self.real_tasks, self.origin,
                                            self.min_conf, self.guess_min_conf, self.guess_pos):
                self.send(p, info)

    def send(self, p, info):
        """Post (or, in a dry run, log) one payload if it changed since the last one for its task."""
        tid = p['task_id']
        if info['problems']:
            self.get_logger().warn(f'{tid}: not sent, {info["problems"]} (from {info["finding"]})',
                                   throttle_duration_sec=10.0)
            return
        if self.sent.get(tid) == p:
            return
        status, text = (report.post(p, self.url) if self.do_post else ('dry run', ''))
        guess = f'GUESS ({info["guess"]}) ' if info.get('guess') else ''
        what = (f'{tid}: {guess}{json.dumps(p)} (finding {info["finding"] or "none"}, '
                f'conf {info["confidence"]:.2f}, position_known={info["position_known"]})')
        if status == report.ACCEPTED:
            self.get_logger().info(f'{what} -> ACCEPTED')
        elif status == report.REJECTED:
            self.get_logger().error(f'{what} -> REJECTED: {report.reply_reason(text)}')
        elif status == report.ERROR:
            self.get_logger().warn(f'{what} -> not recorded, trying again: {text}',
                                   throttle_duration_sec=10.0)
        else:
            self.get_logger().info(f'{what} -> dry run')
        if status != report.ERROR or self.sent_log.get(tid) != p:   # an ERROR retry is logged once
            now = time.time()
            try:
                with open(self.out_file, 'a') as f:
                    f.write(json.dumps({'t': now, 'payload': p, 'info': info, 'posted': status,
                                        'reply': text}) + '\n')
            except OSError as e:                  # (a full disk must not stop the reporting, 23 Nov)
                self.get_logger().error(f'report log {self.out_file}: {e}', throttle_duration_sec=30.0)
            self.sent_log[tid] = p
            try:
                self.events_pub.publish(String(data=json.dumps(report.report_event(p, info, status, text, now))))
            except Exception as e:                # the monitor topic must never stop a report
                self.get_logger().warn(f'/task_reports: {e}', throttle_duration_sec=30.0)
        # Accepted, rejected (the same payload would be rejected again) or a dry run: done until
        # the payload changes. A network error / unreadable reply is tried again on the next tick.
        if status != report.ERROR:
            self.sent[tid] = p


def main():
    rclpy.init()
    node = TaskReporter()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        # 21 Nov V50: one message that does not deserialise ended cv_findings' rclpy.spin; not here
        spin_guarded(lambda: executor.spin_once(timeout_sec=0.5), rclpy.ok, node.get_logger().error,
                     passthrough=(ExternalShutdownException,), name='task_reporter')
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C comes twice from launch
    try:
        node.destroy_node()                 # (Ctrl-C from launch: the context may be gone already)
    except BaseException:          # (a second Ctrl-C lands here as KeyboardInterrupt)
        pass
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
