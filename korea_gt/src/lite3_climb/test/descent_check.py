"""Checks for lite3_climb.descent on made-up data (no ROS, no robot).

Usage (after sourcing ~/korea_gt/install/setup.bash, or from this folder with PYTHONPATH=..):
  python3 descent_check.py

Made-up stairs = the lab's far side: the robot stands on top with the far edge 0.25 m ahead (its
front feet, 0.17 m ahead of base_link, still on top); going down 12 / 12 / 14 cm with 0.20 m
treads, so the bottom edge (to the floor) is 0.65 m ahead. It walks at the commanded speed;
its pitch is -30 deg while its body is over the steps, 0 elsewhere. Standing level on top the detector
reports a hidden drop at the feet (0.25 m) read 10 cm short, like 29 Oct (38 cm real -> 28 cm), and the
lower ground from 0.75 m. Cases:
  clean        settle (level views), snapshot (bottom edge 0.65 m ahead), descend, DONE ~0.35-0.45 m
               past it
  check_only   --check-only: settle, snapshot, then DONE without walking
  no_lower     the drop is seen but the lower ground only from 1.2 m: GAVE_UP, never moves
  not_level    rolled 8 deg on top: GAVE_UP, never moves
  no_steps     the detector sees no drop on top: GAVE_UP, never moves
  wrong_steps  steps of 25 cm: GAVE_UP
  tip          pitch goes to -55 deg on the stairs: ABORTED
  stuck        never gets down the stairs: ABORTED after 25 s on them
  odom_runaway odom flies off on the stairs (like FAST-LIO on the 27 Oct descent): logged, ignored,
               DONE by pitch
  odom_jump    one 30 cm odom jump on the stairs: ignored, DONE as normal
  nose_down    starts with the front legs over the edge, steady -30 deg (like full_pre4/6): no drop
               check, straight on down, DONE
  nose_down_check  the same with --check-only: DONE without walking
  nose_steep   starts at -45 deg: GAVE_UP, never moves
  nose_up      starts at +15 deg (back legs still on the stairs up): GAVE_UP, never moves
  nose_wobble  nose-down but swinging -12..-28 deg: not steady, GAVE_UP
  nose_off     nose-down with nose_down_ok off (--no-nose-down): GAVE_UP
"""
import math
import sys

from lite3_climb.descent import ABORTED, DONE, GAVE_UP, Config, Descent

EDGE_AHEAD = 0.25          # far edge ahead of base_link when the descent starts
TOP = 0.40                 # m, height of the top in odom
BODY = 0.345               # base_link above the ground
STEPS = [0.12, 0.12, 0.14]
TREAD = 0.20


def run(name, roll=0.0, sees=True, step_h=None, tip=False, stuck=False, runaway=False, jump=False,
        check_only=False, lower_from=0.75, start_x=0.0, top_pitch=None, wobble=False, nose_ok=True):
    d = Descent(Config(check_only=check_only, nose_down_ok=nose_ok))
    dt = 0.05
    x, t = start_x, 0.0
    bottom_x = EDGE_AHEAD + TREAD * (len(STEPS) - 1)
    steps = step_h or STEPS
    drift = 0.0
    jumped = False
    while t < 80.0:
        # pretend robot
        pitch = -30.0 if EDGE_AHEAD - 0.17 < x < bottom_x + 0.19 else 0.0
        if top_pitch is not None and x < EDGE_AHEAD + 0.05:
            pitch = top_pitch                       # standing on top at this tilt
        if wobble and x < EDGE_AHEAD + 0.05:
            pitch = -20.0 + 8.0 * math.sin(t * 3.0)
        if tip and x > EDGE_AHEAD + 0.1:
            pitch = -55.0
        ox = x
        pose_tick = round(t / 0.1, 3) % 1 == 0     # odom at 10 Hz
        if runaway and x > EDGE_AHEAD + 0.1:
            drift += 0.3
            ox += drift
        if jump and pose_tick and not jumped and x > EDGE_AHEAD + 0.15:
            ox += 0.30                              # one bad odom update
            jumped = True
        d.on_imu(t, pitch, roll)
        if pose_tick:
            ground = TOP - sum(steps[:max(0, sum(1 for i in range(len(steps)) if x > EDGE_AHEAD + TREAD * i))])
            d.on_pose(t, ox, 0.0, 0.0, ground + BODY)
            if abs(pitch) < 5 and x < EDGE_AHEAD - 0.1:          # level on top: what the detector says
                if sees:
                    det = {'edges': [{'kind': 'drop', 'distance': 0.25, 'height': -(sum(steps) - 0.10),
                                      'via_gap': True, 'level_before': TOP - 0.10, 'level_after': TOP - sum(steps)}],
                           'seen_from': lower_from, 'corridor_turn_deg': 0.0}
                else:
                    det = {'edges': [], 'seen_from': 0.75, 'corridor_turn_deg': 0.0}
                d.on_detection(t, det)
        vx, vy, wz = d.step(t)
        if stuck and x > EDGE_AHEAD + 0.2:
            vx = 0.0
        x += vx * dt
        t += dt
        if d.stage in (DONE, GAVE_UP, ABORTED):
            break
    q = x - bottom_x
    return d, q


def main():
    fails = []

    def check(name, ok, d, q, extra=''):
        print(f'{name}: {"ok" if ok else "FAIL"}  {d.stage} {d.reason or ""} | q {q:+.2f} m {extra}')
        if not ok:
            fails.append(name)
            for t, e in d.events:
                print(f'     {t:6.2f}  {e}')

    d, q = run('clean')
    s = d.snapshot or {}
    check('clean', d.stage == DONE and 0.33 <= q <= 0.50 and abs(s.get('dist', 0) - 0.65) < 0.03, d, q,
          f'(snapshot bottom {s.get("dist", float("nan")):.2f} m ahead: {s.get("steps_seen")})')
    d, q = run('no_lower', lower_from=1.2)
    check('no_lower', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('check_only', check_only=True)
    check('check_only', d.stage == DONE and 'check only' in d.events[-1][1] and q < -0.6, d, q,
          f'(stopped after the snapshot, bottom {(d.snapshot or {}).get("dist", float("nan")):.2f} m ahead)')
    d, q = run('not_level', roll=8.0)
    check('not_level', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('no_steps', sees=False)
    check('no_steps', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('wrong_steps', step_h=[0.25, 0.25, 0.25])
    check('wrong_steps', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('tip', tip=True)
    check('tip', d.stage == ABORTED and 'tipping' in d.reason, d, q)
    d, q = run('stuck', stuck=True)
    check('stuck', d.stage == ABORTED and 'on the stairs without getting down' in d.reason, d, q)
    d, q = run('odom_runaway', runaway=True)
    check('odom_runaway', d.stage == DONE and any('unreliable on the stairs' in e for _, e in d.events), d, q)
    d, q = run('odom_jump', jump=True)
    check('odom_jump', d.stage == DONE and any('jump' in e for _, e in d.events) and q >= 0.33, d, q)
    d, q = run('nose_down', start_x=0.12)
    check('nose_down', d.stage == DONE and any('nose-down on top' in e for _, e in d.events) and 0.33 <= q <= 0.50,
          d, q)
    d, q = run('nose_down_check', start_x=0.12, check_only=True)
    check('nose_down_check', d.stage == DONE and 'check only' in d.events[-1][1] and q < -0.5, d, q)
    d, q = run('nose_steep', start_x=0.12, top_pitch=-45.0)
    check('nose_steep', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('nose_up', start_x=0.12, top_pitch=15.0)
    check('nose_up', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('nose_wobble', start_x=0.12, wobble=True)
    check('nose_wobble', d.stage == GAVE_UP and q < -0.5, d, q)
    d, q = run('nose_off', start_x=0.12, nose_ok=False)
    check('nose_off', d.stage == GAVE_UP and q < -0.5, d, q)
    print('\nALL PASSED' if not fails else '\nFAILED: ' + ', '.join(fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
