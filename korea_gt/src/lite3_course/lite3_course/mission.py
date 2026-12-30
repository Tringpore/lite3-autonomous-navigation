"""Mission controller decisions (no ROS, testable with a pretend robot): explore, look, cross the
stairs, leave by the exit. The ROS node around it (later) turns its actions into Nav2 goals,
/scene/trigger messages, a climb_routine run and stops.

States:
  EXPLORE   drive (Nav2) to the nearest frontier. Reached -> LOOK (if far enough from the last look).
            A goal that fails is never tried again; nav_fail_max failures in a row -> PAUSED (ask
            the Captain for teleop). No frontiers left -> EXIT (or DONE if no exit is known).
  LOOK      stand still for photo_settle s (a sharp photo), ask the scene node once
            (/scene/trigger, with the pose), then straight back to EXPLORE. The answer arrives
            later, while driving (the scene node queues photos and copes with a slow or dead
            server, see scene_queue.py); findings are placed at the pose the photo was taken from.
  STAIRS    stairs seen and not crossed yet: Nav2 to the approach pose (~1 m in front, square), then
  CLIMB     hand over to climb_routine --align --descend; DONE -> EXPLORE on the far side;
            GAVE_UP -> one more approach, then PAUSED; ABORTED -> STOPPED.
  EXIT      time nearly up (time_budget - exit_margin) or nothing left to explore: Nav2 to the exit.
  DONE      at the exit, or explored everything with no exit known.
  PAUSED    the operator takes over (teleop); resume() goes back to EXPLORE.
  STOPPED   safety stop: operator Enter/stop, IMU or odom silent, tilt over the limits (not while
            climb_routine runs: it has its own stops), or the climb aborted.

CURTAIN and ROUGH come later (W7, W8); until then a curtain seen by the VLM is only logged.

step(obs) returns a list of actions, each a tuple:
  ('goal', x, y, yaw)   ('cancel',)   ('look', reason, pose)   ('climb',)
  ('stop', why)  (zero speed + manual mode)   ('operator', why)   ('log', text)
"""
import math
from dataclasses import dataclass, field

EXPLORE, LOOK, STAIRS, CLIMB, EXIT, DONE, PAUSED, STOPPED = (
    'EXPLORE', 'LOOK', 'STAIRS', 'CLIMB', 'EXIT', 'DONE', 'PAUSED', 'STOPPED')
IDLE, ACTIVE, SUCCEEDED, FAILED = 'idle', 'active', 'succeeded', 'failed'


@dataclass
class Config:
    time_budget: float = 600.0     # s for the whole attempt (TBC: attempt length not known yet)
    exit_margin: float = 90.0      # s kept for driving to the exit
    look_spacing: float = 1.5      # m: don't look again within this of the last look
    photo_settle: float = 1.0      # s standing still before the photo (no motion blur)
    nav_fail_max: int = 3          # failed goals in a row -> PAUSED
    goal_timeout: float = 60.0     # s for one Nav2 goal before cancelling it as failed
    frontier_min_dist: float = 0.5 # m: frontiers closer than this count as reached
    approach_retries: int = 1      # extra stairs approaches after a GAVE_UP
    imu_timeout: float = 0.5       # s
    odom_timeout: float = 1.0      # s
    max_pitch: float = 30.0        # deg, outside CLIMB (flat floor / terrain cells)
    max_roll: float = 25.0         # deg
    min_conf: float = 0.6          # findings below this are logged, not reported


@dataclass
class Obs:
    t: float
    pose: tuple = None             # (x, y, yaw) in map, None if not known
    imu_age: float = 0.0
    odom_age: float = 0.0
    pitch: float = 0.0             # deg, nose up +
    roll: float = 0.0
    nav: str = IDLE                # status of the last goal sent
    frontiers: list = field(default_factory=list)   # [(x, y)] from the explorer
    scene: dict = None             # a /scene/result, once, when it arrives (may be long after the look)
    stairs: tuple = None           # approach pose (x, y, yaw) once the stairs are found
    exit: tuple = None             # (x, y, yaw) of the exit once known
    climb: str = None              # climb_routine's result, once: DONE | GAVE_UP | ABORTED
    stop: bool = False             # operator pressed stop


class Mission:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.state, self.state_t = EXPLORE, None
        self.t0 = None
        self.events = []
        self.findings = []         # dicts: kind, label, x, y, x_frac, conf, image, t
        self.goal = None           # (x, y) of the goal being driven to
        self.goal_t = None
        self.failed_goals = []     # frontiers never to try again
        self.nav_fails = 0
        self.last_look = None      # (x, y)
        self.stairs_done = False
        self.looks = 0
        self.look_why = ''
        self.approaches = 0
        self.reason = ''

    # ---- helpers ------------------------------------------------------------------------------
    def log(self, t, text):
        self.events.append((t, text))

    def _go(self, t, state, why=''):
        self.state, self.state_t = state, t
        self.log(t, state + (f': {why}' if why else ''))
        if state in (STOPPED, PAUSED, DONE):
            self.reason = why

    def elapsed(self, t):
        return t - self.t0 if self.t0 is not None else 0.0

    def _near(self, a, b, d):
        return a is not None and b is not None and math.hypot(a[0] - b[0], a[1] - b[1]) < d

    def _pick_frontier(self, o):
        c = self.cfg
        cands = [f for f in o.frontiers
                 if not any(self._near(f, g, c.frontier_min_dist) for g in self.failed_goals)
                 and not self._near(f, o.pose, c.frontier_min_dist)]
        if not cands or o.pose is None:
            return None
        return min(cands, key=lambda f: math.hypot(f[0] - o.pose[0], f[1] - o.pose[1]))

    def _send(self, t, x, y, yaw=0.0):
        self.goal, self.goal_t = (x, y), t
        return [('goal', x, y, yaw)]

    # ---- decide -------------------------------------------------------------------------------
    def step(self, o):
        c = self.cfg
        if self.t0 is None:
            self.t0 = o.t
            self.state_t = o.t
        if self.state in (STOPPED, DONE):
            if o.scene is not None:             # answers still arriving after the end count too
                self._take_scene(o)
            return []
        acts = []
        why = self._safety(o)
        if why:
            self._go(o.t, STOPPED, why)
            return [('stop', why)]
        if o.scene is not None:
            acts += self._take_scene(o)
        if self.state == PAUSED:
            return acts
        if self.state == CLIMB:
            return acts + self._climb(o)

        # time nearly up: head for the exit (unless already there or climbing)
        if self.state != EXIT and self.elapsed(o.t) > c.time_budget - c.exit_margin and o.exit:
            self._go(o.t, EXIT, f'{self.elapsed(o.t):.0f} s used')
            return acts + [('cancel',)] + self._send(o.t, *o.exit)

        if self.state == LOOK:
            return acts + self._look(o)
        if self.state == STAIRS:
            return acts + self._stairs(o)
        if self.state == EXIT:
            return acts + self._exit(o)

        # EXPLORE
        if o.stairs and not self.stairs_done:
            self._go(o.t, STAIRS, 'stairs found')
            self.approaches = 0
            return acts + [('cancel',)] + self._send(o.t, *o.stairs)
        if self.goal is not None:
            r = self._nav_result(o)
            if r == SUCCEEDED:
                self.goal, self.nav_fails = None, 0
                if self.last_look is None or not self._near(o.pose, self.last_look, c.look_spacing):
                    return acts + self._start_look(o, 'frontier_reached')
            elif r == FAILED:
                self.failed_goals.append(self.goal)
                self.goal = None
                self.nav_fails += 1
                self.log(o.t, f'goal failed ({self.nav_fails} in a row)')
                if self.nav_fails >= c.nav_fail_max:
                    self._go(o.t, PAUSED, f'{self.nav_fails} goals failed in a row')
                    return acts + [('cancel',), ('operator', self.reason)]
            else:
                return acts
        f = self._pick_frontier(o)
        if f is None:
            if o.exit:
                self._go(o.t, EXIT, 'nothing left to explore')
                return acts + self._send(o.t, *o.exit)
            self._go(o.t, DONE, 'nothing left to explore, no exit known')
            return acts + [('stop', 'done')]
        return acts + self._send(o.t, f[0], f[1], math.atan2(f[1] - o.pose[1], f[0] - o.pose[0]))

    def _safety(self, o):
        c = self.cfg
        if o.stop:
            return 'operator stop'
        if o.imu_age > c.imu_timeout:
            return f'IMU silent for {o.imu_age:.1f} s'
        if o.odom_age > c.odom_timeout:
            return f'odom silent for {o.odom_age:.1f} s'
        if self.state != CLIMB and (abs(o.pitch) > c.max_pitch or abs(o.roll) > c.max_roll):
            return f'tilt: pitch {o.pitch:+.0f}, roll {o.roll:+.0f} deg'
        return None

    def _nav_result(self, o):
        """SUCCEEDED / FAILED / ACTIVE for the goal being driven to (a goal over goal_timeout fails)."""
        if o.nav in (SUCCEEDED, FAILED):
            return o.nav
        if o.t - self.goal_t > self.cfg.goal_timeout:
            self.log(o.t, f'goal timed out after {self.cfg.goal_timeout:.0f} s')
            return FAILED
        return ACTIVE

    def _start_look(self, o, why):
        self._go(o.t, LOOK, why)
        self.look_why = why
        return []

    def _look(self, o):
        """Stand still photo_settle s, ask once, carry on: the answer comes later."""
        if o.t - self.state_t < self.cfg.photo_settle:
            return []
        self.last_look = o.pose[:2] if o.pose else None
        self.looks += 1
        self._go(o.t, EXPLORE, 'photo taken')
        return [('look', self.look_why, tuple(o.pose) if o.pose else None)]

    def _take_scene(self, o):
        s = o.scene
        if s.get('status') == 'queued':
            return []
        if not s.get('ok'):
            self.log(o.t, f'look {s.get("reason")} failed: {s.get("error") or s.get("status")}')
            return []
        sc = s.get('scene') or {}
        x, y = (s.get('pose') or o.pose or (math.nan, math.nan))[:2]   # where the photo was taken
        conf = sc.get('confidence', 0.0)
        new = []
        if sc.get('room_type') not in (None, 'corridor', 'other') and sc.get('room_evidence'):
            new.append({'kind': 'room', 'label': sc['room_type'], 'x_frac': 0.5, 'conf': conf})
        for sv in sc.get('survivors') or []:
            new.append({'kind': 'survivor', 'label': sv.get('description', ''), 'x_frac': sv['x_frac'], 'conf': conf})
        if sc.get('hazard'):
            new.append({'kind': 'hazard', 'label': sc['hazard']['type'], 'x_frac': sc['hazard']['x_frac'], 'conf': conf})
        if sc.get('curtain'):
            new.append({'kind': 'curtain', 'label': '', 'x_frac': sc['curtain']['x_frac'], 'conf': conf})
        for f in new:
            f.update(x=x, y=y, t=o.t, image=s.get('image'), report=f['conf'] >= self.cfg.min_conf)
            self.findings.append(f)
            self.log(o.t, f'found {f["kind"]} {f["label"]!r} (conf {conf:.2f})'
                          + ('' if f['report'] else ': below min_conf, not reported'))
        return []

    def _stairs(self, o):
        r = self._nav_result(o)
        if r == SUCCEEDED:
            self.goal = None
            self._go(o.t, CLIMB, 'at the approach pose')
            return [('climb',)]
        if r == FAILED:
            self.goal = None
            self.approaches += 1
            if self.approaches > self.cfg.approach_retries:
                self._go(o.t, PAUSED, 'cannot reach the stairs approach pose')
                return [('operator', self.reason)]
            self.log(o.t, 'stairs approach failed: trying again')
            return self._send(o.t, *o.stairs)
        return []

    def _climb(self, o):
        if o.climb is None:
            return []
        if o.climb == 'DONE':
            self.stairs_done = True
            self.last_look = None               # new area: look again
            self._go(o.t, EXPLORE, 'stairs crossed')
            return []
        if o.climb == 'ABORTED':
            self._go(o.t, STOPPED, 'climb aborted')
            return [('stop', self.reason)]
        self.approaches += 1                    # GAVE_UP: still on the floor
        if self.approaches > self.cfg.approach_retries:
            self._go(o.t, PAUSED, f'climb gave up {self.approaches} times')
            return [('operator', self.reason)]
        self._go(o.t, STAIRS, 'climb gave up: approach again')
        return self._send(o.t, *o.stairs)

    def _exit(self, o):
        r = self._nav_result(o)
        if r == SUCCEEDED:
            self.goal = None
            self._go(o.t, DONE, 'at the exit')
            return [('stop', 'done')]
        if r == FAILED:
            self.nav_fails += 1
            if self.nav_fails >= self.cfg.nav_fail_max:
                self._go(o.t, PAUSED, 'cannot reach the exit')
                return [('operator', self.reason)]
            return self._send(o.t, *o.exit)
        return []

    def resume(self, t, why='operator done'):
        """After teleop (PAUSED): carry on exploring from where the robot now is, retrying failed goals."""
        if self.state == PAUSED:
            self.nav_fails, self.goal = 0, None
            self.failed_goals = []              # from the new spot they may be reachable
            self._go(t, EXPLORE, why)
