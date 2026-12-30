"""Checks for lite3_climb.feet and foot_timing.py on made-up data (no robot needed).

Usage (laptop, after sourcing ROS + ~/korea_gt/install/setup.bash):
  python3 feet_check.py

1. Leg model: known joint angles give the feet where the URDF says; inverse -> forward round trip.
2. Touchdown finder: a made-up trot (0.30 s cycle, 8 cm lift, some feet stepping up 14 cm) gives
   every landing, within 20 ms.
3. foot_timing.py end to end: writes bags with a made-up robot walking from standstill towards a
   riser (joint states from the inverse model, odom, cmd_vel, a step detector message) and checks
   the printed riser position, touchdown positions and repeatability against the truth.
"""
import math
import os
import re
import subprocess
import sys
import tempfile

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import numpy as np
import rosbag2_py
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from lite3_climb import feet as F

HERE = os.path.dirname(os.path.abspath(__file__))
failures = []
STAND_Z = -0.32          # foot height below base_link while standing (made up, plausible)
CYCLE, LIFT = 0.30, 0.08  # trot cycle (s), swing height (m)
RISER_H = 0.14


def check(name, ok, detail=''):
    print(f'  {name}: {"ok" if ok else "FAIL"} {detail}')
    if not ok:
        failures.append(name)


def ik(leg, x, z):
    """HipY, Knee for a foot at (x, z) in base_link (HipX = 0, foot y where the leg puts it)."""
    front, _ = F.SIDE[leg]
    x = x - front * F.HIP_X
    r2 = x * x + z * z
    c = math.acos(max(-1.0, min(1.0, (r2 - F.THIGH ** 2 - F.SHANK ** 2) / (2 * F.THIGH * F.SHANK))))
    phi = math.atan2(x, -z)
    b = phi - math.atan2(F.SHANK * math.sin(c), F.THIGH + F.SHANK * math.cos(c))
    return b, c


def model_checks():
    print('Leg model:')
    p = F.foot_in_base('FL', 0, 0, 0)
    check('zero angles', np.allclose(p, [F.HIP_X, F.HIP_Y + F.THIGH_OFFSET, -(F.THIGH + F.SHANK)]),
          f'FL at {np.round(p, 4)}')
    p = F.foot_in_base('HR', 0, -math.pi / 2, 0)
    check('thigh + shank horizontal backwards', np.allclose(p[[0, 2]], [-F.HIP_X - F.THIGH - F.SHANK, 0], atol=1e-9))
    err = 0.0
    for leg in F.LEGS:
        for x, z in [(0.17, -0.32), (0.25, -0.25), (0.10, -0.38), (-0.20, -0.30)]:
            front, _ = F.SIDE[leg]
            b, c = ik(leg, front * abs(x), z)
            q = F.foot_in_base(leg, 0.0, b, c)
            err = max(err, abs(q[0] - front * abs(x)), abs(q[2] - z))
            if not (0.524 <= c <= 2.792 and -2.67 <= b <= 0.314):
                failures.append(f'ik outside joint limits {leg} {x} {z}: {b:.2f} {c:.2f}')
    check('inverse -> forward', err < 1e-9, f'max error {err:.1e} m, knee/hip within the URDF limits')
    names = list(F.JOINT_NAMES)[::-1]
    pos = [0.0] * 12
    pos[names.index('FR_Knee_joint')] = 1.0
    f = F.feet_from_joint_state(names, pos)
    check('joint names in any order', np.allclose(f['FR'], F.foot_in_base('FR', 0, 0, 1.0)))
    host = ['LF_Joint', 'LF_Joint_1', 'LF_Joint_2', 'RF_Joint', 'RF_Joint_1', 'RF_Joint_2',
            'LB_Joint', 'LB_Joint_1', 'LB_Joint_2', 'RB_Joint', 'RB_Joint_1', 'RB_Joint_2']  # Robot 3
    pos = [0.0, -0.8, 1.6] * 4
    pos[8] = 1.2                                    # LB knee = HL
    f = F.feet_from_joint_state(host, pos)
    check("Robot 3's joint names (LF_Joint ...)", np.allclose(f['HL'], F.foot_in_base('HL', 0, -0.8, 1.2))
          and np.allclose(f['FR'], F.foot_in_base('FR', 0, -0.8, 1.6)),
          f"standing crouch -0.8/1.6 -> FL at {np.round(100 * f['FL'], 1)} cm")


def gait(t, t_start, v, phase0, riser_s=None, start_s=0.0):
    """Made-up trot. Returns (body s, {leg: (x, z) foot in base_link}, {leg: [touchdown times]}).
    FL+HR swing together, then FR+HL. Feet land on the riser (14 cm higher) once past it."""
    body = start_s + v * np.clip(t - t_start, 0, None)
    out, lands = {}, {}
    nominal = {'FL': 0.17, 'FR': 0.17, 'HL': -0.17, 'HR': -0.17}
    for leg in F.LEGS:
        off = 0.0 if leg in ('FL', 'HR') else 0.5
        ph = ((t - t_start) / CYCLE + phase0 + off) % 1.0       # 0..0.5 swing, 0.5..1 stance
        cyc = np.floor((t - t_start) / CYCLE + phase0 + off)
        walking = t >= t_start
        stride = v * CYCLE
        # stance: foot fixed in the world; swing: moves forward by one stride
        land_s = start_s + nominal[leg] + (cyc + 0.5) * stride * walking
        prev_s = land_s - stride * walking
        sw = (ph < 0.5) & walking
        frac = np.clip(ph / 0.5, 0, 1)
        world_s = np.where(sw, prev_s + (land_s - prev_s) * (0.5 - 0.5 * np.cos(np.pi * frac)), land_s)
        ground = np.where((riser_s is not None) & (land_s >= (riser_s or 1e9)), RISER_H, 0.0)
        prev_ground = np.where((riser_s is not None) & (prev_s >= (riser_s or 1e9)), RISER_H, 0.0)
        z = np.where(sw, prev_ground + (ground - prev_ground) * frac + LIFT * np.sin(np.pi * frac), ground)
        out[leg] = (world_s - body, z + STAND_Z)
        k = np.where(walking[1:] & (ph[1:] >= 0.5) & (ph[:-1] < 0.5))[0] + 1
        lands[leg] = [(t[i], world_s[i]) for i in k]
    return body, out, lands


def touchdown_checks():
    print('Touchdown finder:')
    t = np.arange(0, 4, 0.005)
    _, feet_b, lands = gait(t, 0.5, 0.15, 0.25, riser_s=0.45)
    worst, missed = 0.0, 0
    for leg in F.LEGS:
        found = [t[k] for k in F.touchdowns(t, feet_b[leg][1])]
        for tl, _ in lands[leg]:
            d = min((abs(tl - f) for f in found), default=1.0)
            worst = max(worst, d)
            missed += d > 0.02
        if len(found) != len(lands[leg]):
            failures.append(f'{leg}: found {len(found)} touchdowns, truth {len(lands[leg])}')
    check('every landing found, on flat floor and stepping up 14 cm', missed == 0 and worst < 0.02,
          f'worst timing error {1000 * worst:.0f} ms')


def write_bag(path, runs, riser_s, still=False):
    """runs: list of (t_start, phase0). Robot walks 0.15 m/s for 3 s each run, then stops."""
    w = rosbag2_py.SequentialWriter()
    w.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    for i, (name, typ) in enumerate([('/joint_states', 'sensor_msgs/msg/JointState'), ('/odom', 'nav_msgs/msg/Odometry'),
                                     ('/cmd_vel', 'geometry_msgs/msg/Twist'), ('/step_detector/detection', 'std_msgs/msg/String')]):
        try:                                   # Jazzy has an id field, Humble (robot-pc) doesn't
            meta = rosbag2_py.TopicMetadata(id=i, name=name, type=typ, serialization_format='cdr')
        except TypeError:
            meta = rosbag2_py.TopicMetadata(name=name, type=typ, serialization_format='cdr')
        w.create_topic(meta)
    base = 1_000_000.0
    truth = []
    for n, (ts, ph0) in enumerate(runs):
        t0 = 20.0 * n                          # each run in its own 20 s, robot put back at s = 0
        t = np.arange(t0, t0 + 6.0, 0.004)
        v = 0.0 if still else 0.15
        body, feet_b, lands = gait(t, t0 + ts, v, ph0, riser_s=riser_s)
        moving = (t >= t0 + ts) & (t < t0 + ts + 3.0)
        body = np.where(t >= t0 + ts + 3.0, 0.15 * 3.0, body) if not still else body
        truth.append({leg: [(tl - (t0 + ts), sl) for tl, sl in lands[leg] if tl < t0 + ts + 3.0] for leg in F.LEGS})
        det = {'edges': [{'kind': 'up', 'distance': riser_s, 'height': RISER_H}], 'corridor_turn_deg': 0.0}
        w.write('/step_detector/detection', serialize_message(String(data=__import__('json').dumps(det))),
                int((base + t0 + 0.5) * 1e9))
        for k in range(0, len(t)):
            stamp = int((base + t[k]) * 1e9)
            q = []
            for leg in F.LEGS:
                b, c = ik(leg, feet_b[leg][0][k], feet_b[leg][1][k])
                q += [0.0, b, c]
            w.write('/joint_states', serialize_message(JointState(name=list(F.JOINT_NAMES), position=q)), stamp)
            if k % 25 == 0:
                o = Odometry()
                o.pose.pose.position.x = float(body[k])
                o.pose.pose.orientation.w = 1.0
                w.write('/odom', serialize_message(o), stamp)
        if not still:                          # climb_test: 20 Hz from the start of the run
            for tc in np.arange(t0 + ts - 1.0, t0 + ts + 4.0, 0.05):
                cmd = Twist()
                cmd.linear.x = 0.15 if t0 + ts - 1e-6 <= tc < t0 + ts + 3.0 else 0.0
                w.write('/cmd_vel', serialize_message(cmd), int((base + tc) * 1e9))
    del w
    return truth


def end_to_end_checks():
    print('foot_timing.py end to end:')
    tmp = tempfile.mkdtemp()
    tool = os.path.join(HERE, 'foot_timing.py')
    still = os.path.join(tmp, 'still')
    write_bag(still, [(1.0, 0.0)], 0.6, still=True)
    out = subprocess.run([sys.executable, tool, still, '--check'], capture_output=True, text=True).stdout
    check('--check on a standing robot', 'looks right' in out, '')

    same = os.path.join(tmp, 'same_start')
    truth = write_bag(same, [(1.0, 0.25), (1.0, 0.25), (1.0, 0.25)], 0.60)
    out = subprocess.run([sys.executable, tool, same], capture_output=True, text=True).stdout
    risers = [float(x) for x in re.findall(r'first riser at s = ([-\d.]+)', out)]
    check('riser position', len(risers) == 3 and all(abs(r - 0.60) < 0.005 for r in risers), f'{risers}')
    m = re.search(r'FL touchdowns: (\S+)s s=([-+\d.]+)', out)
    tl, sl = truth[0]['FL'][0]
    check('first FL touchdown matches the truth', m and abs(float(m.group(1)) - tl) < 0.03
          and abs(float(m.group(2)) - sl) < 0.01, f'found {m.groups() if m else None}, truth {tl:.2f}s s={sl:+.3f}')
    spreads = [float(x) for x in re.findall(r'spread \(max - min\) ([\d.]+) cm', out)]
    check('same start -> repeatable', spreads and max(spreads) < 0.5, f'spreads {spreads} cm')

    diff = os.path.join(tmp, 'diff_start')
    write_bag(diff, [(1.0, 0.0), (1.0, 0.33), (1.0, 0.66)], 0.60)
    out2 = subprocess.run([sys.executable, tool, diff], capture_output=True, text=True).stdout
    spreads2 = [float(x) for x in re.findall(r'spread \(max - min\) ([\d.]+) cm', out2)]
    check('different start phases -> spread shows up', spreads2 and max(spreads2) > 2.0, f'spreads {spreads2} cm')
    if failures:
        print(out, out2)


if __name__ == '__main__':
    model_checks()
    touchdown_checks()
    end_to_end_checks()
    print('\nALL PASSED' if not failures else '\nFAILED:\n  ' + '\n  '.join(failures))
    sys.exit(1 if failures else 0)
