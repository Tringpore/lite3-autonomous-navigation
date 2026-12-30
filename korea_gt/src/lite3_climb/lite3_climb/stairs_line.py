"""Stairs test (19 Nov): walk straight from the centre of one tile, over the stairs, to the centre of
the tile after them, in the AI gait (default), the rugged gait, or whatever gait the robot is in.

Usage (robot-pc, robot standing on the centre of the tile before the stairs, facing them square-on;
only korea_gt_bringup stack.launch.py running, NOT tiles.launch.py: nothing else may send /cmd_vel):
  ros2 run lite3_climb stairs_line                       # AI gait, 2.04 m (two tiles), 0.15 m/s
  ros2 run lite3_climb stairs_line --gait rugged         # the same in the rugged gait, no AI codes
  ros2 run lite3_climb stairs_line --gait none           # drive only: set the gait by hand first
  ros2 run lite3_climb stairs_line --dry-run             # sends nothing to the robot

What it does:
  1. Checks: /odom and /imu/data arriving, /cmd_vel and /simple_cmd reaching the robot (the course
     bridge links them on demand: the publishers are made first, then 2 s to link). Shows the tilt.
  2. Waits for you to type `go` (anything else cancels).
  3. Gait (codes on /simple_cmd, each sent 3x 0.3 s apart: a one-shot code can be lost, 19 Nov V5):
     first (ai, rugged): auto 0x21010C03, 2 s (the robot trots in place): /cmd_vel moves it only
             in auto, and /cmd_vel was ignored in AI on 19 Nov (AI1, AI1c) when AI came first
             (the official guide has no auto mode in the AI state): AI1d. --no-auto-first: skip.
     ai:     Enter AI 0x21010528, enter_s still (19 Nov AI0: the crouch takes ~1.5 s).
     rugged: the rugged gait 0x21010401, 2 s still.
     none:   nothing (set auto and the gait by hand).
  4. Drives on the line the robot stood on at `go` (its odometry pose then: position and heading),
     closed loop on /odom at 20 Hz: forward `speed` (ramped up over 0.5 s, slower over the last
     0.25 m), a sideways and a heading correction back onto the line, until `distance` along it.
  5. Stops (zero speed 1 s) at the end, or at once if: you press Enter or Ctrl-C (Ctrl-C never
     kills it part-way: it only asks for the stop, which always runs to the end), |pitch| over
     max-pitch or |roll| over max-roll, more than max-off off the line, no 10 cm of progress in
     stall-s, the time limit, /odom or /imu silent for 0.5 s, or /odom jumping over 0.3 m in one
     update (FAST-LIO lost: 19 Nov V5 / V9).
  6. Out of the gait: ai: Exit AI 0x2101052B, exit_s still, the flat gait 0x21010300; rugged: the
     flat gait. Always, also after an abort or Ctrl-C. After an abort also manual mode (like
     lite3_manual) unless --no-manual-on-abort.
  7. Prints a summary and writes ~/stairs_line_<time>.csv (time, phase, command, pose, along / off
     the line, pitch, roll).

The AI codes only from 1 cell before the stairs to 1 cell after (the course team, 17 Nov): start on
the tile before them, and `distance` ends on the tile after. Spotter by, `lite3_manual` ready.
"""
import argparse
import csv
import math
import os
import select
import signal
import sys
import time

AUTO_CODE = 0x21010C03
MANUAL_CODE = 0x21010C02
ENTER_AI_CODE = 0x21010528
EXIT_AI_CODE = 0x2101052B
FLAT_CODE = 0x21010300
RUGGED_CODE = 0x21010401


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clamp(v, lim):
    return max(-lim, min(lim, v))


class LineDrive:
    """The straight drive, no ROS: step(t, x, y, yaw) -> ((vx, vy, wz), status, why).

    status: 'run', 'done' or 'stop' (why says which stop). The line starts at the pose given to
    start() and runs along its heading.
    """

    def __init__(self, distance=2.04, speed=0.15, kp_lat=0.8, max_vy=0.06, kp_yaw=1.5, max_wz=0.3,
                 max_off=0.35, stall_s=12.0, progress_m=0.10, slow_m=0.25, min_speed=0.08,
                 arrive_tol=0.03, ramp_s=0.5, jump_m=0.3, timeout=None):
        self.distance, self.speed = distance, speed
        self.kp_lat, self.max_vy, self.kp_yaw, self.max_wz = kp_lat, max_vy, kp_yaw, max_wz
        self.max_off, self.stall_s, self.progress_m = max_off, stall_s, progress_m
        self.slow_m, self.min_speed, self.arrive_tol, self.ramp_s = slow_m, min_speed, arrive_tol, ramp_s
        self.jump_m = jump_m
        self.timeout = timeout if timeout is not None else distance / max(speed, 0.01) * 3.0 + 10.0
        self.x0 = self.y0 = self.yaw0 = None
        self.t0 = None
        self.best, self.best_t = 0.0, None
        self.last_xy = None
        self.along = self.off = 0.0

    def start(self, t, x, y, yaw):
        self.x0, self.y0, self.yaw0, self.t0 = x, y, yaw, t
        self.best, self.best_t, self.last_xy = 0.0, t, (x, y)

    def step(self, t, x, y, yaw):
        c, s = math.cos(self.yaw0), math.sin(self.yaw0)
        dx, dy = x - self.x0, y - self.y0
        self.along, self.off = c * dx + s * dy, -s * dx + c * dy
        step = math.hypot(x - self.last_xy[0], y - self.last_xy[1]) if self.last_xy else 0.0
        if step > self.jump_m:
            return (0.0, 0.0, 0.0), 'stop', f'odometry jumped {step:.2f} m in one update (FAST-LIO lost?)'
        self.last_xy = (x, y)
        if self.along >= self.distance - self.arrive_tol:
            return (0.0, 0.0, 0.0), 'done', f'{self.along:.2f} m along the line, {100 * self.off:+.0f} cm off it'
        if abs(self.off) > self.max_off:
            return (0.0, 0.0, 0.0), 'stop', f'{100 * self.off:+.0f} cm off the line (max {100 * self.max_off:.0f})'
        if t - self.t0 > self.timeout:
            return (0.0, 0.0, 0.0), 'stop', f'not there in {self.timeout:.0f} s ({self.along:.2f} m along)'
        if self.along > self.best + self.progress_m:
            self.best, self.best_t = self.along, t
        elif t - self.best_t > self.stall_s:
            return (0.0, 0.0, 0.0), 'stop', (f'no {100 * self.progress_m:.0f} cm of progress in '
                                             f'{self.stall_s:.0f} s ({self.along:.2f} m along)')
        left = self.distance - self.along
        v = self.speed * min(1.0, (t - self.t0) / self.ramp_s) if self.ramp_s > 0 else self.speed
        if left < self.slow_m:
            v = min(v, max(self.min_speed, self.speed * left / self.slow_m))
        vy = clamp(-self.kp_lat * self.off, self.max_vy)
        wz = clamp(self.kp_yaw * wrap(self.yaw0 - yaw), self.max_wz)
        return (v, vy, wz), 'run', ''


def key_pressed():
    """Enter typed in the terminal (not a closed or redirected stdin, which reads as EOF forever)."""
    try:
        if not sys.stdin.isatty():
            return False
        return bool(select.select([sys.stdin], [], [], 0)[0]) and sys.stdin.readline() != ''
    except (ValueError, OSError):
        return False


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gait', choices=('ai', 'rugged', 'none'), default='ai')
    ap.add_argument('--distance', type=float, default=2.04,
                    help='m along the line: 2.04 = from the tile before the stairs to the tile after (1.02 m cells)')
    ap.add_argument('--speed', type=float, default=0.15,
                    help='m/s forward (0.03-1.50; 20 Nov: /cmd_vel at 0.10 and 0.20 did not move the robot in AI)')
    ap.add_argument('--enter-s', type=float, default=1.0, help='s still after Enter AI (20 Nov bags)')
    ap.add_argument('--exit-s', type=float, default=1.5, help='s still after Exit AI (20 Nov bags)')
    ap.add_argument('--gait-s', type=float, default=2.0, help='s still after the rugged gait code / auto')
    ap.add_argument('--no-auto-first', dest='auto_first', action='store_false',
                    help='ai: do not send auto before Enter AI')
    ap.add_argument('--max-pitch', type=float, default=55.0, help='stop above this |pitch|, deg')
    ap.add_argument('--max-roll', type=float, default=25.0, help='stop above this |roll|, deg')
    ap.add_argument('--max-off', type=float, default=0.35, help='stop this far off the line, m')
    ap.add_argument('--stall-s', type=float, default=12.0, help='stop with no 10 cm progress in this long, s')
    ap.add_argument('--imu-topic', default='/imu/data')
    ap.add_argument('--cmd-topic', default='/cmd_vel')
    ap.add_argument('--dry-run', action='store_true',
                    help='publish on /cmd_vel_dryrun and /simple_cmd_dryrun: nothing reaches the robot')
    ap.add_argument('--yes', action='store_true', help='no `go` question (tests)')
    ap.add_argument('--no-manual-on-abort', dest='manual_on_abort', action='store_false')
    ap.add_argument('--csv-dir', default='~')
    a = ap.parse_args(argv)
    if not 0.03 <= a.speed <= 1.50:
        ap.error('--speed: 0.03 to 1.50 m/s')
    if not 0.2 <= a.distance <= 3.2:
        ap.error('--distance: 0.2 to 3.2 m')
    return a


def main(argv=None):
    a = parse(argv)
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Imu
    from lite3_climb.climb_test import SIMPLE_QOS, tilt_from_imu
    try:
        from transfer_interfaces.msg import MotionSimpleCMD
    except ImportError:
        MotionSimpleCMD = None
    if MotionSimpleCMD is None and a.gait != 'none' and not a.dry_run:
        print('transfer_interfaces not found (source ~/lite3_ws/install/setup.bash): no gait codes; stopping')
        return 2

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    # Ctrl-C (a terminal sends it to both `ros2 run` and this process, so often twice) and SIGTERM
    # never kill the script part-way: once anything was sent they only ask for the stop, and the
    # stop (zero speed, Exit AI, the flat gait, manual) always runs to the end.
    stop_req = {'why': None}
    phase = ['checks']

    def on_signal(sig, _frame):
        if phase[0] == 'checks':
            raise KeyboardInterrupt                 # nothing sent yet: just cancel
        stop_req['why'] = stop_req['why'] or ('Ctrl-C' if sig == signal.SIGINT else 'terminated')
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    n = Node('stairs_line')
    cmd_pub = n.create_publisher(Twist, '/cmd_vel_dryrun' if a.dry_run else a.cmd_topic, 10)
    code_pub = (n.create_publisher(MotionSimpleCMD, '/simple_cmd_dryrun' if a.dry_run else '/simple_cmd', SIMPLE_QOS)
                if MotionSimpleCMD is not None else None)
    st = {'odom': None, 'odom_t': None, 'imu': None, 'imu_t': None}

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        st['odom'] = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        st['odom_t'] = time.monotonic()

    def on_imu(m):
        st['imu'] = tilt_from_imu(m)
        st['imu_t'] = time.monotonic()
    n.create_subscription(Odometry, '/odom', on_odom, qos_profile_sensor_data)
    n.create_subscription(Imu, a.imu_topic, on_imu, qos_profile_sensor_data)

    def spin(s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.01)

    def send(vx=0.0, vy=0.0, wz=0.0):
        t = Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        cmd_pub.publish(t)

    def code(c, label, times=3):
        if code_pub is None:
            return
        for k in range(times):
            code_pub.publish(MotionSimpleCMD(cmd_code=int(c), size=0, type=0))
            spin(0.3)
        print(f'  sent {label} 0x{c:08X} x{times}' + (' (dry run: /simple_cmd_dryrun)' if a.dry_run else ''))

    def hold(s, stoppable=True):
        """Zero speed for s seconds (the robot standing); a stop asked for ends it early, except
        the waits of the stop itself."""
        end = time.monotonic() + s
        while time.monotonic() < end and not (stoppable and stop_req['why']):
            send()
            spin(0.05)

    rows = []
    state = {'ai_on': False, 'rugged_on': False}
    t_start = time.monotonic()

    def log(cmd, drive=None):
        o, i = st['odom'] or (math.nan,) * 3, st['imu'] or (math.nan, math.nan, '')
        rows.append([round(time.monotonic() - t_start, 3), phase[0], *[round(v, 3) for v in cmd],
                     *[round(v, 3) for v in o], round(drive.along, 3) if drive else '',
                     round(drive.off, 3) if drive else '', round(i[0], 1), round(i[1], 1)])

    def out_of_gait(abort):
        hold(1.0, stoppable=False)
        if state['ai_on']:
            print('  out of the AI gait:')
            code(EXIT_AI_CODE, 'Exit AI')
            hold(a.exit_s, stoppable=False)
            code(FLAT_CODE, 'the flat gait')
            state['ai_on'] = False
        elif state['rugged_on']:
            code(FLAT_CODE, 'the flat gait')
            state['rugged_on'] = False
        if abort and a.manual_on_abort and code_pub is not None:
            code(MANUAL_CODE, 'manual (like lite3_manual)')

    result, why = 'cancelled', ''
    try:
        # 1. checks
        if a.speed > 0.25:
            print(f'  NOTE: {a.speed:.2f} m/s is faster than anything this stack has sent (0.25 m/s): '
                  f'{a.speed:.2f} m every second; clear floor ahead, spotter ready')
        print(f'stairs_line: gait {a.gait}, {a.distance:.2f} m at {a.speed:.2f} m/s'
              + (', DRY RUN (nothing reaches the robot)' if a.dry_run else ''))
        spin(2.0)                                   # the bridge links /cmd_vel and /simple_cmd on demand
        ok = True
        for name, key in (('/odom', 'odom_t'), (a.imu_topic, 'imu_t')):
            fresh = st[key] is not None and time.monotonic() - st[key] < 0.5
            print(f'  {"ok  " if fresh else "FAIL"} {name} {"arriving" if fresh else "silent"}')
            ok &= fresh
        if not a.dry_run:
            for topic, pub in ((a.cmd_topic, cmd_pub), ('/simple_cmd', code_pub)):
                if pub is None:
                    continue
                k = pub.get_subscription_count()
                print(f'  {"ok  " if k else "FAIL"} {topic}: {k} listener(s)')
                ok &= k > 0
        if st['imu']:
            print(f'  tilt now: pitch {st["imu"][0]:+.1f} deg, roll {st["imu"][1]:+.1f} deg ({st["imu"][2]})')
        if not ok:
            why = 'checks failed: nothing sent'
            return 1
        # 2. go
        if not a.yes:
            print('\nRobot on the centre of the tile before the stairs, facing them? Spotter by, lite3_manual ready?')
            if input('Type go and Enter to start (anything else cancels): ').strip().lower() != 'go':
                return 0
        print('Press Enter at any time to stop.')
        # 3. gait
        phase[0] = 'gait'
        if a.auto_first and a.gait != 'none':   # /cmd_vel moves the robot only in auto
            code(AUTO_CODE, 'auto')
            hold(a.gait_s)
        if a.gait == 'ai' and not stop_req['why']:
            code(ENTER_AI_CODE, 'Enter AI')
            state['ai_on'] = True
            hold(a.enter_s)
        elif a.gait == 'rugged' and not stop_req['why']:
            code(RUGGED_CODE, 'the rugged gait')
            state['rugged_on'] = True
            hold(a.gait_s)
        # 4. drive
        if stop_req['why']:
            result, why = 'stop', stop_req['why']
        elif st['odom'] is None:
            result, why = 'stop', 'no odometry'
        else:
            phase[0] = 'drive'
            # slower over the last 0.25 m, or half a second's worth at speed (1.0 m/s: 0.5 m)
            d = LineDrive(distance=a.distance, speed=a.speed, max_off=a.max_off, stall_s=a.stall_s,
                          slow_m=max(0.25, 0.5 * a.speed))
            d.start(time.monotonic(), *st['odom'])
            print(f'  driving from ({st["odom"][0]:+.2f}, {st["odom"][1]:+.2f}), heading '
                  f'{math.degrees(st["odom"][2]):+.0f} deg')
            last_odom_t = st['odom_t']
            next_print = time.monotonic() + 1.0
            lastcmd = (0.0, 0.0, 0.0)
            while True:
                now = time.monotonic()
                if stop_req['why']:
                    result, why = 'stop', stop_req['why']
                    break
                if key_pressed():
                    result, why = 'stop', 'Enter pressed'
                    break
                if now - (st['odom_t'] or 0) > 0.5 or now - (st['imu_t'] or 0) > 0.5:
                    result, why = 'stop', '/odom or IMU silent for 0.5 s'
                    break
                pitch, roll = st['imu'][0], st['imu'][1]
                if abs(pitch) > a.max_pitch or abs(roll) > a.max_roll:
                    result, why = 'stop', f'tilt: pitch {pitch:+.0f} deg, roll {roll:+.0f} deg'
                    break
                if st['odom_t'] != last_odom_t:      # a new pose: the line logic
                    last_odom_t = st['odom_t']
                    cmd, status, w = d.step(now, *st['odom'])
                    if status != 'run':
                        result, why = status, w
                        break
                    lastcmd = cmd
                send(*lastcmd)
                log(lastcmd, d)
                if now >= next_print:
                    next_print = now + 1.0
                    print(f'  {d.along:5.2f} m along, {100 * d.off:+4.0f} cm off, '
                          f'pitch {pitch:+5.1f}, roll {roll:+5.1f}')
                spin(0.05)
    except KeyboardInterrupt:                       # only before anything was sent (on_signal)
        result, why = 'cancelled', 'Ctrl-C before anything was sent'
    finally:
        phase[0] = 'stop'
        try:
            out_of_gait(abort=result == 'stop')
        except Exception as e:                     # Ctrl-C twice: still try Exit AI once
            print(f'  stopping: {e}')
            if state['ai_on'] and code_pub is not None:
                code_pub.publish(MotionSimpleCMD(cmd_code=EXIT_AI_CODE, size=0, type=0))
        if rows:
            path = os.path.join(os.path.expanduser(a.csv_dir), time.strftime('stairs_line_%Y%m%d_%H%M%S.csv'))
            with open(path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['t', 'phase', 'vx', 'vy', 'wz', 'x', 'y', 'yaw', 'along', 'off', 'pitch', 'roll'])
                w.writerows(rows)
            print(f'  log: {path}')
        print(f'stairs_line: {result.upper()}' + (f': {why}' if why else ''))
        n.destroy_node()
        rclpy.try_shutdown()
    return 0 if result in ('done', 'cancelled') else 1


if __name__ == '__main__':
    sys.exit(main())
