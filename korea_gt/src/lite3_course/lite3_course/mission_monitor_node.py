"""mission_monitor: watch the scene-understanding queries and the mission tasks sent to the scoring server.
Looks only: subscribes, prints, logs; never publishes anything, never moves the robot.

  ros2 run lite3_course mission_monitor [--ros-args -p tasks_file:=$HOME/tasks.json]

  in  /scene/trigger  every photo asked (tile_executor's room looks, or by hand)
  in  /scene/result   scene_node: queued (photo taken) -> answered (the VLM's room type, survivors, hazard,
                      objects, seconds) / no_image / dropped
  in  /scene/qr       every QR code read
  in  /task_reports   task_reporter: every report it sent, how it went (accepted / rejected + reason /
                      dry run / error), the practice evaluation and score; transient local, so the
                      monitor started late still gets the last 50
  out the screen      a live summary, redrawn every `refresh_s` (1 s) when the output is a terminal;
                      else (piped, a log) one line per event
  out log_file        every event as one JSON line (default ~/mission_monitor_<date>_<time>.jsonl; '' = none).
                      Never the pin: task_reporter cuts the group ID to group##.

tasks_file (optional): the run's tasks, so the tasks not sent yet show as such. Light: only small JSON
topics, nothing through the course bridge; can run on robot-pc or on a laptop with ROS_DOMAIN_ID=6.
"""
import json
import os
import signal
import sys
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from lite3_course.monitor import MonitorState

CLEAR = '\033[H\033[2J'


class MissionMonitor(Node):
    def __init__(self):
        super().__init__('mission_monitor')
        p = lambda n, d: self.declare_parameter(n, d).value          # noqa: E731
        tasks = {}
        tf = os.path.expanduser(p('tasks_file', ''))
        if tf:
            try:
                with open(tf) as f:
                    tasks = json.load(f)
            except (OSError, ValueError) as e:
                self.get_logger().warn(f'tasks_file {tf!r}: {e}')
        self.state = MonitorState(tasks, keep=int(p('keep', 12)))
        log = p('log_file', '~/mission_monitor_' + time.strftime('%Y%m%d_%H%M%S') + '.jsonl')
        self.log = open(os.path.expanduser(log), 'a') if log else None
        self.tty = sys.stdout.isatty() and bool(p('screen', True))
        reports = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for topic, fn, qos in (('/scene/trigger', self.state.on_trigger, 10),
                               ('/scene/result', self.state.on_result, 10),
                               ('/scene/qr', self.state.on_qr, 10),
                               ('/task_reports', self.state.on_report, reports)):
            self.create_subscription(String, topic, lambda m, fn=fn: self.on_msg(fn, m), qos)
        self.create_timer(float(p('refresh_s', 1.0)), self.draw)
        if not self.tty:
            self.get_logger().info('mission_monitor: watching /scene/trigger, /scene/result, /scene/qr, /task_reports'
                                   + (f'; log {log}' if log else ''))

    def on_msg(self, fn, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            d = None
        ev = fn(d)
        if ev is None:
            return
        if self.log:
            self.log.write(json.dumps(ev, default=str) + '\n')
            self.log.flush()
        if not self.tty:
            self.get_logger().info(self.line(ev))

    @staticmethod
    def line(ev):
        k = ev.get('kind')
        if k == 'trigger':
            return f'trigger {ev.get("room") or ev.get("reason")}'
        if k == 'result':
            s = ev.get('status')
            tail = ev.get('summary') or ev.get('error') or ev.get('image') or ''
            return f'{s:<9} {ev.get("room") or ev.get("reason")}: {tail}'
        if k == 'qr':
            return f'QR {ev.get("text")!r}' + (f' in {ev["room"]}' if ev.get('room') else '')
        if k == 'report':
            p = ev.get('payload') or {}
            extra = ev.get('reason') or ''
            if isinstance(ev.get('evaluation'), dict):
                extra += f' evaluation {ev["evaluation"]} score {ev.get("score")}/{ev.get("max_score")}'
            return (f'{ev.get("task_id")} {"GUESS " if ev.get("guess") else ""}{p.get("task_type")} '
                    f'{p.get("label") or p.get("message") or ""} {p.get("scene_type") or ""} {p.get("pos")} '
                    f'-> {str(ev.get("status")).upper()} {extra}')
        return json.dumps(ev)

    def draw(self):
        if not self.tty:
            return
        sys.stdout.write(CLEAR + f'mission_monitor  {time.strftime("%H:%M:%S")}\n\n'
                         + '\n'.join(self.state.render()) + '\n')
        sys.stdout.flush()

    def close(self):
        if self.log:
            self.log.close()
            self.log = None


def main():
    rclpy.init()
    node = MissionMonitor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    node.close()
    try:
        node.destroy_node()
    except BaseException:
        pass
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
