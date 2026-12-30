"""Pretend-robot checks of the mission controller's decisions (lite3_course.mission; no ROS).

Usage: python3 mission_fake_check.py [-v]

A pretend robot drives straight to each Nav2 goal at 0.4 m/s (goals marked unreachable fail after
3 s). Frontiers vanish once the robot has been within 0.5 m of them. A look's answer arrives
answer_delay s later (4 s, or 40 s like a server that was down for a while, or never), carrying the
pose the photo was taken from, like scene_node's. The stairs are seen from 3 m away; a climb takes 20 s and
puts the robot on the far side. -v prints every case's event log.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course.mission import (CLIMB, DONE, EXIT, FAILED, IDLE, PAUSED, STOPPED,  # noqa: E402
                                  SUCCEEDED, ACTIVE, Config, Mission, Obs)

VERBOSE = '-v' in sys.argv
failures = []
DT = 0.1


def expect(case, name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {case}: {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(f'{case}: {name}')


KITCHEN = {'room_type': 'kitchen', 'room_evidence': ['stove'], 'confidence': 0.9,
           'survivors': [{'x_frac': 0.7, 'description': 'man'}], 'hazard': None, 'curtain': None}
OFFICE_UNSURE = {'room_type': 'office', 'room_evidence': ['desk'], 'confidence': 0.4,
                 'survivors': [], 'hazard': None, 'curtain': None}


class World:
    def __init__(self, frontiers, unreachable=(), scenes=None, vlm='ok', answer_delay=4.0, stairs=None, climb=('DONE',),
                 exit=(0.0, -1.0, 0.0), imu_silent_at=None, tilt=None):
        self.x, self.y, self.yaw = 0.0, 0.0, 0.0
        self.frontiers = list(frontiers)
        self.unreachable = list(unreachable)
        self.scenes = scenes or {}            # frontier index -> scene dict at that spot
        self.vlm = vlm                        # ok | silent
        self.answer_delay = answer_delay
        self.stairs = stairs                  # (approach x, y, yaw, far x, far y)
        self.climbs = list(climb)
        self.exit = exit
        self.imu_silent_at, self.tilt = imu_silent_at, tilt
        self.goal = None
        self.nav = IDLE
        self.goal_t = 0.0
        self.pending = []                     # [(t due, result)]
        self.looks = 0
        self.climb_due = None
        self.actions = []

    def apply(self, t, acts):
        for a in acts:
            self.actions.append((t, a))
            if a[0] == 'goal':
                self.goal, self.nav, self.goal_t = a[1:3], ACTIVE, t
            elif a[0] == 'cancel':
                self.goal, self.nav = None, IDLE
            elif a[0] == 'look':
                self.looks += 1
                pose = a[2]
                self.pending.append((t + 0.05, {'reason': a[1], 'status': 'queued', 'pose': pose}))
                if self.vlm != 'silent':
                    i = min(range(len(self.frontiers_all)), key=lambda k: math.hypot(
                        self.frontiers_all[k][0] - pose[0], self.frontiers_all[k][1] - pose[1]))
                    self.pending.append((t + self.answer_delay, {'ok': True, 'reason': a[1], 'image': f'{i}.jpg',
                                                                 'pose': pose, 'scene': self.scenes.get(i, {})}))
            elif a[0] == 'climb':
                self.climb_due = t + 20.0

    def tick(self, t):
        if self.goal is not None and self.nav == ACTIVE:
            if any(math.hypot(self.goal[0] - u[0], self.goal[1] - u[1]) < 0.1 for u in self.unreachable):
                if t - self.goal_t > 3.0:
                    self.nav = FAILED
            else:
                dx, dy = self.goal[0] - self.x, self.goal[1] - self.y
                d = math.hypot(dx, dy)
                if d < 0.05:
                    self.nav = SUCCEEDED
                else:
                    s = min(d, 0.4 * DT)
                    self.x, self.y = self.x + dx / d * s, self.y + dy / d * s
        self.frontiers = [f for f in self.frontiers if math.hypot(f[0] - self.x, f[1] - self.y) > 0.5]
        o = Obs(t=t, pose=(self.x, self.y, self.yaw), nav=self.nav, frontiers=list(self.frontiers), exit=self.exit)
        if self.imu_silent_at is not None and t > self.imu_silent_at:
            o.imu_age = t - self.imu_silent_at
        if self.tilt and self.tilt[0] <= t <= self.tilt[1]:
            o.pitch = 40.0
        if self.stairs and math.hypot(self.stairs[0] - self.x, self.stairs[1] - self.y) < 3.0:
            o.stairs = self.stairs[:3]
        due = [p for p in self.pending if p[0] <= t]
        if due:                               # one per tick, like one message per callback
            self.pending.remove(due[0])
            o.scene = due[0][1]
        if self.climb_due is not None and t >= self.climb_due:
            o.climb = self.climbs.pop(0) if self.climbs else 'DONE'
            if o.climb == 'DONE':
                self.x, self.y = self.stairs[3], self.stairs[4]
            self.climb_due = None
        return o


def run(case, world, cfg=None, until=600.0, resume_at=None):
    world.frontiers_all = list(world.frontiers)
    m = Mission(cfg or Config(time_budget=900.0))
    t = 0.0
    states = []
    m.look_time = 0.0
    while t < until:
        if m.state == 'LOOK':
            m.look_time += DT
        o = world.tick(t)
        acts = m.step(o)
        if o.nav in (SUCCEEDED, FAILED) and world.goal is not None:
            world.nav = IDLE if not any(a[0] == 'goal' for a in acts) else world.nav
        world.apply(t, acts)
        if not states or states[-1] != m.state:
            states.append(m.state)
        if m.state == PAUSED and resume_at is not None and t >= resume_at:
            resume_at = None
            world.unreachable = []
            m.resume(t)
        if m.state in (DONE, STOPPED) or (m.state == PAUSED and resume_at is None):
            for _ in range(int(60 / DT)):     # answers still on their way keep arriving
                if not world.pending:
                    break
                t += DT
                m.step(world.tick(t))
            break
        t += DT
    if VERBOSE:
        print(f'--- {case}')
        for te, e in m.events:
            print(f'   {te:6.1f}  {e}')
    return m, t, states


def main():
    F3 = [(2.0, 0.0), (2.0, 2.0), (-1.5, 1.5)]

    w = World(F3, scenes={0: KITCHEN, 2: OFFICE_UNSURE})
    m, t, st = run('explore_all', w)
    rep = [(f['kind'], f['label']) for f in m.findings if f['report']]
    expect('explore_all', 'explores, looks at every frontier, leaves by the exit',
           m.state == DONE and m.reason == 'at the exit' and w.looks == 3 and not w.frontiers, f'{m.reason}, {w.looks} looks, {t:.0f} s')
    expect('explore_all', 'stands only ~1 s per look', m.look_time <= 3 * 1.2, f'{m.look_time:.1f} s in LOOK')
    expect('explore_all', 'kitchen + survivor reported, unsure office not',
           ('room', 'kitchen') in rep and ('survivor', 'man') in rep and ('room', 'office') not in rep, rep)

    w = World(F3, vlm='silent')
    m, t, st = run('vlm_silent', w)
    expect('vlm_silent', 'no answers: explores everything just as fast',
           m.state == DONE and not w.frontiers and w.looks == 3 and m.findings == [], f'{t:.0f} s')

    w = World(F3, scenes={0: KITCHEN}, answer_delay=40.0)
    m, t, st = run('vlm_late', w)
    k = [f for f in m.findings if f['label'] == 'kitchen']
    expect('vlm_late', 'answer 40 s late: kitchen placed where the photo was taken, not where the robot is',
           k and abs(k[0]['x'] - F3[0][0]) < 0.1 and abs(k[0]['y'] - F3[0][1]) < 0.1, k)

    w = World([(1.0, 0.0), (5.0, 0.0)], stairs=(2.0, 0.0, 0.0, 3.5, 0.0))
    m, t, st = run('stairs', w)
    expect('stairs', 'seen -> approach -> climb -> explores the far side -> exit',
           m.state == DONE and m.stairs_done and CLIMB in st and not w.frontiers, st)
    expect('stairs', 'looks again on the far side', st[st.index(CLIMB):].count('LOOK') == 1, st)

    w = World([(5.0, 0.0)], stairs=(2.0, 0.0, 0.0, 3.5, 0.0), climb=('GAVE_UP', 'GAVE_UP'))
    m, t, st = run('climb_gives_up', w)
    expect('climb_gives_up', 'two GAVE_UPs -> PAUSED, operator asked',
           m.state == PAUSED and any(a[0] == 'operator' for _, a in w.actions), m.reason)

    w = World([(5.0, 0.0)], stairs=(2.0, 0.0, 0.0, 3.5, 0.0), climb=('GAVE_UP', 'DONE'))
    m, t, st = run('climb_retry', w)
    expect('climb_retry', 'GAVE_UP once, second approach crosses', m.state == DONE and m.stairs_done, st)

    w = World([(5.0, 0.0)], stairs=(2.0, 0.0, 0.0, 3.5, 0.0), climb=('ABORTED',))
    m, t, st = run('climb_aborted', w)
    expect('climb_aborted', 'ABORTED -> STOPPED with a stop action',
           m.state == STOPPED and w.actions[-1][1][0] == 'stop', m.reason)

    w = World(F3, unreachable=F3)
    m, t, st = run('all_unreachable', w)
    expect('all_unreachable', '3 failed goals -> PAUSED', m.state == PAUSED and len(m.failed_goals) == 3, m.reason)

    w = World(F3, unreachable=F3)
    m, t, st = run('resume', w, resume_at=30.0)
    expect('resume', 'after teleop it retries the failed frontiers and finishes',
           m.state == DONE and not w.frontiers and w.looks == 3, st)

    w = World(F3, unreachable=[F3[1]])
    m, t, st = run('one_unreachable', w)
    expect('one_unreachable', 'skips it, explores the rest, never retries it',
           m.state == DONE and m.failed_goals == [F3[1]]
           and sum(1 for _, a in w.actions if a[0] == 'goal' and a[1:3] == F3[1]) == 1, m.failed_goals)

    w = World([(10.0, 0.0), (10.0, 10.0)])
    m, t, st = run('time_up', w, Config(time_budget=60.0, exit_margin=20.0))
    expect('time_up', 'heads for the exit at budget - margin', EXIT in st and m.state == DONE
           and any('s used' in e for _, e in m.events), st)

    w = World(F3, exit=None)
    m, t, st = run('no_exit', w)
    expect('no_exit', 'explored everything, no exit known -> DONE', m.state == DONE and 'no exit' in m.reason, m.reason)

    w = World(F3, imu_silent_at=5.0)
    m, t, st = run('imu_silent', w)
    expect('imu_silent', 'STOPPED within 1 s', m.state == STOPPED and 'IMU' in m.reason and t < 6.0, (m.reason, round(t, 1)))

    w = World(F3, tilt=(3.0, 4.0))
    m, t, st = run('tilt', w)
    expect('tilt', 'tilt on the floor -> STOPPED', m.state == STOPPED and 'tilt' in m.reason, m.reason)

    w = World([(5.0, 0.0)], stairs=(2.0, 0.0, 0.0, 3.5, 0.0))
    w.tilt = None
    m0 = Mission(Config())
    # tilt during CLIMB is climb_routine's business: put the controller in CLIMB and tilt it
    m0.state, m0.t0, m0.stairs_done = CLIMB, 0.0, False
    acts = m0.step(Obs(t=1.0, pose=(2.0, 0.0, 0.0), pitch=40.0))
    expect('tilt_in_climb', 'no stop while climb_routine runs', m0.state == CLIMB and acts == [], m0.state)

    print('\nALL PASSED' if not failures else '\nFAILED: ' + ', '.join(failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
