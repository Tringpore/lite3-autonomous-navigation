"""Where did the front feet take off and land at the first riser, attempt by attempt, and did that
attempt get up? For climb_routine bags with /joint_states (27 Oct onwards).

Usage (after sourcing ROS + ~/korea_gt/install/setup.bash):
  python3 riser_feet.py ~/bags/routine_015_1 [...]

- The riser: from the step detector's clear "up" readings in the 3 s before the first attempt (like
  the routine's snapshot), placed in odom with FAST-LIO (reliable on flat floor).
- Attempts: stretches of forward /cmd_vel (backing off in between).
- Feet: leg angles -> lite3_climb.feet -> odom. s = foot centre past the riser line along the stairs
  (negative = before it; the foot is ~4 cm across, so a centre within ~2 cm before the line = toe
  touching the riser). z = foot centre above where it stood before the attempt.
- For each front foot: the last touchdown before the riser (take-off: how far before the riser) and
  the first one past it (landing: how deep onto the 20 cm tread, and whether it is up there, z > 9 cm,
  or still low = on the riser face / slipped off the nosing).
- Outcome: 'up' if base_link got 0.3 m past the riser during the attempt, else 'failed'.
"""
import json
import math
import os
import sys

os.environ.setdefault('ROS_DOMAIN_ID', '99')

import numpy as np

from foot_timing import Pose, read
from lite3_climb.feet import LEGS, touchdowns

FRONT = {'FL': 0, 'FR': 1}


def attempts(cmd, gap=0.3):
    out, start, last = [], None, None
    for t, v in cmd:
        if v > 0.01:
            if start is None or t - last > gap:
                if start is not None:
                    out.append((start, last))
                start = t
            last = t
    if start is not None:
        out.append((start, last))
    return out


def riser_from(det, pose, before):
    pts, normals = [], []
    for t, d in det:
        if not before - 3.0 <= t < before:
            continue
        e = (d.get('edges') or [None])[0]
        if not e or e.get('kind') != 'up' or e.get('via_gap') or e.get('distance') is None:
            continue
        p, R = pose.at(np.array([t]))
        a = R.as_euler('zyx')[0][0] + math.radians(d.get('corridor_turn_deg') or 0.0)
        n = np.array([math.cos(a), math.sin(a), 0.0])
        pts.append(p[0] + e['distance'] * n)
        normals.append(n)
    if len(pts) < 3:
        return None
    return np.median(pts, axis=0), np.median(normals, axis=0), len(pts)


def analyse(path):
    js, od, cmd, det = read(path)
    pose = Pose(od)
    runs = attempts(cmd)
    name = os.path.basename(os.path.normpath(path))
    if not js or not runs:
        print(f'== {name}: no joint states or no forward commands')
        return []
    r = riser_from(det, pose, runs[0][0])
    if r is None:
        print(f'== {name}: no clear riser reading before the first attempt')
        return []
    riser, n, views = r
    n = n / np.linalg.norm(n)
    t = np.array([s[0] for s in js])
    feet_b = np.array([s[1] for s in js])
    p, R = pose.at(t)
    feet_w = np.einsum('nij,nkj->nki', R.as_matrix(), feet_b) + p[:, None, :]
    s_all = (feet_w - riser) @ n                                   # (n, 4) past the riser line
    base_s = (p - riser) @ n
    print(f'== {name}: riser from {views} readings, {len(runs)} attempts')
    rows = []
    for k, (t0, t1) in enumerate(runs, 1):
        w = (t >= t0 - 0.3) & (t <= t1 + 0.5)
        if w.sum() < 50:
            continue
        idx = np.where(w)[0]
        z0 = {leg: np.median(feet_w[(t >= t0 - 1.0) & (t < t0), i, 2]) for leg, i in FRONT.items()}
        up = base_s[idx].max() > 0.30
        res = {'bag': name, 'attempt': k, 'up': up, 'start': -base_s[idx[0]]}
        for leg, i in FRONT.items():
            td = [idx[0] + j for j in touchdowns(t[idx], feet_b[idx, i, 2])]
            before = [j for j in td if s_all[j, i] < -0.02]
            after = [j for j in td if s_all[j, i] >= -0.02]
            res[leg] = {
                'takeoff': -s_all[before[-1], i] if before else None,
                'landing': s_all[after[0], i] if after else None,
                'land_z': feet_w[after[0], i, 2] - z0[leg] if after else None,
                'land_t': t[after[0]] - t0 if after else None,
            }
        lead = min(FRONT, key=lambda L: res[L]['land_t'] if res[L]['land_t'] is not None else 99)
        res['lead'] = lead
        rows.append(res)

        def fmt(L):
            f = res[L]
            to = f'{100 * f["takeoff"]:4.1f}' if f['takeoff'] is not None else '  - '
            if f['landing'] is None:
                return f'{L}: off {to} cm before -> never past the riser'
            where = 'up on the tread' if f['land_z'] > 0.09 else 'LOW (riser face / nosing)'
            return (f'{L}: off {to} cm before -> lands {100 * f["landing"]:+5.1f} cm past the riser line, '
                    f'z {100 * f["land_z"]:+5.1f} cm ({where})')
        print(f'  attempt {k}: {"UP    " if up else "failed"} started {res["start"]:.2f} m before | '
              f'leading {lead} | {fmt(lead)} | {fmt("FR" if lead == "FL" else "FL")}')
    return rows


def main():
    rows = []
    for path in sys.argv[1:]:
        rows += analyse(os.path.expanduser(path))
    if not rows:
        return
    print('\nLeading front foot, by outcome (cm):')
    for up in (True, False):
        sel = [r for r in rows if r['up'] == up]
        offs = [100 * r[r['lead']]['takeoff'] for r in sel if r[r['lead']]['takeoff'] is not None]
        lands = [100 * r[r['lead']]['landing'] for r in sel if r[r['lead']]['landing'] is not None]
        print(f'  {"UP    " if up else "failed"} ({len(sel)}): take-off before the riser '
              f'{sorted(round(v, 1) for v in offs)}; landing past the riser line {sorted(round(v, 1) for v in lands)}')


if __name__ == '__main__':
    main()
