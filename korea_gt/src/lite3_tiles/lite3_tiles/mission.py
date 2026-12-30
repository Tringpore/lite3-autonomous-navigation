"""
Mission: one goal tile, or exploration, on top of the Executor (no ROS).

Shared by the tile_executor node and the simulators, so both run the same logic.

  GOAL     run the Executor to the goal; the status is the Executor's (ARRIVED / FAILED).
  EXPLORE  repeatedly: pick the cheapest unseen tile (planner.frontier_goal) and go there.
  Stairs looks (ExecParams.stairs_looks): stairs are only recognised square on; from the side
  they read as a module / blocked tile (13 Nov L1b). Such a tile counts as explored only once
  seen head-on (TileMap.note_view) along each way in: facing it from the tile next to it is a
  goal like an unseen tile (whichever is cheaper), with the robot still for stairs_look_s.
  Curtains (ExecParams.curtain_checks): before giving up (EXPLORE: nothing left; GOAL: no
  way), go to the nearest wall not checked yet that leads to an unseen tile, face it and take
  a photo (Executor face=..., CHECK), then try again; a curtain opens a way. The lidar sees a
  curtain as a wall, so a start closed in by one would otherwise end the run at once.
  21 Nov (the YOLO model): the rules in curtains.py's doc; the mission gives them (floor,
  the arena's placements), keeps curtains that may lead out for the end (_open_pending), and
  runs the exit search (_exit_search) when nothing is left and no way out is known.
           A goal that fails is skipped (never picked again), except a blind-walk failure
           (the map isn't updating): that stops the mission (FAILED). EXPLORED when no unseen
           tile is reachable any more. Goals stop being picked after max_goals (a loop guard).
  Room photos (ExecParams.room_looks): a room found on the map (TileMap.rooms, rooms.py) gets
           three photos once, from the tile it opens to (a module too, in the rugged gait; not
           stairs): facing into the room (its back wall), then room_side_deg left and right,
           still room_photo_s each; each photo is a trigger in Mission.triggers (the node sends
           /scene/trigger). EXPLORE only, when the next goal is picked. A room tile that may be
           stairs (not seen head-on yet; 19 Nov V2) is faced still stairs_look_s first: stairs
           found, no photos. Stairs are never photographed as a room.
  EXPLORE, exit=True ('explore exit'): as EXPLORE, but EXITED as soon as the robot is out of
           the maze: on flat floor with no walls within exit_radius (the open floor round the
           course), seen on two map updates in a row, after at least one goal. Plain EXPLORE
           would go on exploring the open floor outside.
"""

from dataclasses import replace
import math
from typing import List, Optional, Set, Tuple

import numpy as np

from .curtains import candidate_walls, CheckCurtain, curtain_sides
from .executor import ARRIVED, Climb, Cross, DownWatch, ExecObs, ExecParams, Executor
from .photo import photo_kind
from .planner import (carry_attrs, from_tile_map, frontier_goal, is_no_turn_module, is_roller,
                      plan)
from .rooms import fits_arena
from .routines import Cmd, DONE, FAILED, RUNNING, Turn
from .steps import grid_heading
from .tiles import ClassGrid, DIRS, edge_key, OBSTACLE, Tile, TileMap, UNKNOWN

EXPLORED = 'EXPLORED'
EXITED = 'EXITED'


def terrain_idle(sm, now: float) -> Tuple[bool, str]:
    """
    No mission (stopped, or over): keep the in-process terrain node from moving the robot.

    In APPROACH the node drives to its staging pose by itself, then switches to rugged and walks
    onto the module; in CROSSING it walks on at its own speed and ignores the planner unless it
    was blocked before. So a stop there, or a mission that ended there, did not hold the robot
    (B2 needed ~/halt). Still on flat ground (APPROACH): back to FLAT, the planner's zero holds
    the robot. On the terrain (the rugged gait switching, crossing): the node takes the planner's
    zero, in the rugged gait. Returns (keep_rugged to set, a note to log or ''): the rugged gait
    is kept where the robot may stand on a module (RUGGED_HOLD dropped to SWITCH_TO_FLAT and sent
    the flat gait code on it once keep_rugged went off).
    """
    from lite3_uneven_terrain.common import State
    st = sm.state
    if st == State.APPROACH:
        return False, f'terrain node: no mission, approach given up: {sm.reset(now)}'
    if st in (State.SWITCH_TO_RUGGED, State.CROSSING, State.EXIT_CONFIRM):
        note = ''
        if st != State.SWITCH_TO_RUGGED and not sm.steer_after_block:
            sm.steer_after_block = sm.handed_to_planner = True
            note = (f'terrain node: no mission, {st.value} on the terrain: it holds the robot '
                    '(planner zero, rugged gait kept)')
        return sm.keep_rugged and st != State.EXIT_CONFIRM, note
    if st == State.RUGGED_HOLD:
        return True, ''
    return False, ''


def terrain_push(m, o: ExecObs, status: str, sm=None) -> Tuple[bool, bool, str]:
    """
    Return the terrain node's ~/enable and keep_rugged after the mission's step, and a note.

    While it runs: the mission's own (terrain_wanted, keep_rugged). 21 Nov gait audit (finding
    1): on the tick the mission ends (ARRIVED / EXPLORED / FAILED) Mission.terrain_wanted is True
    and keep_rugged off, and the in-process node ticks right after: RUGGED_HOLD went to
    SWITCH_TO_FLAT ('no more terrain on the route') with all four feet on the module (random
    explore seeds 2, 16, 19). terrain_idle() kept it only from the next tick (tile_executor's
    IDLE branch); now on this one too. sm: the in-process node's state machine (else None).
    """
    if status != RUNNING and sm is not None:
        keep, note = terrain_idle(sm, o.t)
        return True, keep, note
    return m.terrain_wanted(o), m.keep_rugged, ''


def resume_pose(grid, xy, yaw: float) -> Tuple[Tile, int, float, float]:
    """
    Return (tile, heading, metres from its centre, degrees off the grid) for a resume.

    Where the robot stands now on the tile grid, as tile_executor's _here(): the tile under
    it and the grid heading nearest its yaw (0..3, DIRS). The distance and the angle are for
    the log: a resume far off a centre or square works (the walk and the turn re-centre),
    but the T1 line says so.
    """
    tile = grid.tile_of(xy)
    rel = math.degrees(yaw - grid.yaw)
    heading = int(round(rel / 90.0)) % 4
    off = float(np.hypot(*(np.asarray(xy, dtype=float)[:2] - grid.centre(tile))))
    err = (rel - 90.0 * heading + 180.0) % 360.0 - 180.0
    return tile, heading, off, err


def hand_tile(grid, xy, inside: float = 0.35) -> Optional[Tile]:
    """
    Return the tile the robot is well inside (within inside m of its centre on both axes).

    For the tiles driven over by hand while stopped (tile_executor's idle_path): near an edge
    or a corner the odometry's noise would flick between tiles that a wall parts, and the
    resume takes each tile after another as an edge walked over (Mission._walked_by_hand).
    None: near an edge, not counted.
    """
    tile = grid.tile_of(xy)
    rel = grid.to_local(np.asarray(xy, dtype=float)[:2]) - np.asarray(tile, dtype=float)
    lim = inside / grid.size                    # (to_local is in tiles)
    return tile if abs(float(rel[0])) <= lim and abs(float(rel[1])) <= lim else None


def resume_flat(tm: TileMap, tile: Tile) -> bool:
    """
    Tell whether a resume tile is floor (the terrain node goes back to FLAT, the flat gait).

    Floor: the map's 'flat' (or the identifier's) and no module, ladder or stairs on it; the
    start tile is floor too. A low tile read 'uneven' or a tile not read yet is not (the rugged
    gait there: resume_terrain).
    """
    if tile in tm.stairs:
        return False
    m = (tm.module(tile) or ('',))[0]
    if m in ('ladder', 'blocks', 'ramps', 'stairs', 'roller'):
        return False
    if tile in tm.__dict__.get('stood_flat', ()):
        return True
    # (overnight, the teleop guide's gap G3: a tile the map has not read yet, no module on it,
    # driven onto by hand: floor unless the feet are on terrain (the caller's feet check))
    return tm.tile(tile).kind in ('flat', 'unknown') or m == 'flat'


def feet_on_terrain(pipe, margin: float = 0.08) -> Optional[bool]:
    """
    Tell whether a foot of the robot is on (or within margin m of) module terrain, or None.

    The in-process terrain node's own map and feet (as its feet report): resume_flat looks at
    the tile under the body's centre only, and stopped part-way onto a module the centre is
    still over the floor tile with the front feet on the module (22 Nov audit). None: no map.
    """
    try:
        from lite3_uneven_terrain.geometry import body_to_world_2d, rot_to_rpy
        from lite3_uneven_terrain.terrain_classifier import feet_report, min_distance_to_uneven
    except ImportError:
        return None
    a, m, tb = pipe.analysis, pipe.map, pipe.t_odom_base
    if a is None or m is None or tb is None:
        return None
    geom = m.geometry
    x, y = float(tb[0, 3]), float(tb[1, 3])
    yaw = rot_to_rpy(tb[:3, :3])[2]
    feet = body_to_world_2d(x, y, yaw, pipe.feet_body)
    rep = feet_report(a, geom, feet, pipe.p.robot.foot_radius + geom.resolution)
    if any(s in ('uneven', 'rough') for s in rep.status):     # ('rough': too high, not stairs)
        return True
    d = min_distance_to_uneven(a, geom, feet, 1.0)
    return bool(d is not None and d < margin)


def resume_terrain(sm, flat_here: bool, now: float,
                   by_hand: bool = True) -> Tuple[str, Optional[str]]:
    """
    Put the in-process terrain node right for a resume: returns (a note or '', gait code).

    After a stop the node may still be held part-way (SWITCH_TO_RUGGED / CROSSING /
    RUGGED_HOLD: terrain_idle), or ABORTED (a robot-down stop halts it; only a reset leaves
    ABORTED); the robot was then driven by hand, perhaps in another gait, and the crossing the
    node was in is not where the robot is now. On floor (resume_flat): back to FLAT (sm.reset:
    the flat gait code first if it was rugged), else the flat gait code once more ('flat': the
    hand drive may have left another gait). Anywhere else (a module, a low tile, a tile not
    read yet): a fresh RUGGED_HOLD and the rugged gait code ('rugged'), as tile_executor's
    _rugged_hold: the new executor's next CROSS goes on from there in the rugged gait (never
    the flat gait with the feet on a module). The gait code is for the caller to send
    (tile_executor: the node's gait queue). by_hand False (stopped and not moved: a pause, or
    the next lab command): the node is where its state says, left as it is (as before 22 Nov),
    except an ABORTED one (reset as above).
    """
    from lite3_uneven_terrain.common import GAIT_FLAT, GAIT_RUGGED, State
    st = sm.state
    if not by_hand and st != State.ABORTED:
        return '', None
    if flat_here:
        note = ''
        if st != State.FLAT:
            note = f'terrain node {st.value} at the resume, on the floor: {sm.reset(now)}'
        if getattr(sm, '_reset_gait_flat', False):
            return note, None                   # the reset sends the flat gait code itself
        sm.believed_gait = GAIT_FLAT
        return note, 'flat'
    sm.reset(now)
    sm._reset_gait_flat = False                 # (as tile_executor's _rugged_hold)
    sm.state, sm.believed_gait, sm.keep_rugged = State.RUGGED_HOLD, GAIT_RUGGED, True
    sm.last_flat_t = sm.enter_t = now
    return (f'terrain node {st.value} at the resume, not on the floor: RUGGED_HOLD, the '
            'rugged gait code sent'), 'rugged'


class Mission:
    # A resume (22 Nov: a stop, teleop at a penalty, then 'explore' again on the same map): what
    # the new mission takes over from the stopped one (Mission(resume=old)). RESUME_KEEP: the
    # run's memory (rooms photographed, walls checked, looks taken, the identifier's votes, the
    # tiles stood on, the start, the deadline's clock and the trip budgets). RESUME_FRESH: what
    # belongs to one command or to the step under way when it stopped (a look, a room photo, a
    # curtain round, the goal, the robot-down watch). Every attribute is in one of the two
    # (test_resume checks it): a new one must be sorted in. 'skip' (goals given up) is kept
    # only when the robot is still on the tile it stopped on: from another tile they may be
    # reachable now.
    RESUME_KEEP = (
        'start_tile', 'start_ahead', 'past_modules', 'goals', 'tried', 'curtain_rounds',
        'final_round',
        'targeted_n', 'far_rounds', 'n_looks', 'looked', 'room_done', 'room_retried',
        'stairs_climbs', 'stairs_feet', 'stairs_called', 'kind_votes', 'level_tiles',
        'ladder_skips', 'junction_done', 'outside_tiles', 'exit_edge', 'floor_checked',
        'last_resort_n', 'last_resort_done', 'rechecked', 'pending_curtains', 'peeked', 't_start',
        'deadline_noted', 'outside_goals', 'exit_checks', 'exit_final', 'inside_first_noted',
        'exit_curtains', 'done_steps', 'room_behind')
    RESUME_FRESH = (
        'tm', 'p', 'exit_mode', 'exit_radius', 'exit_wall_cells', 'exit_known', 'open_streak',
        'use_terrain', 'mode', 'tile', 'heading', 'skip', 'max_goals', 'status', 'log',
        'ex', 'final_goal', 'looking', 'curtain_round', 'stairs_looking',
        'look_dir', 'look_from', 'hold_until', 'room_look', 'triggers', 'room_stop', 'room_wait',
        'exit_beyond', 'level_since', 'junction', 'tile_path', 'down',
        'down_why', 'down_noted', 'last_wz', 'last_v', 'fail_reason', 'peek', 'boxes_cache',
        'last_t',
        'wait_until', 'replanned_for', 'change_waits', 'resumed', 'detector_down',
        'redo_look', 'climb_waited', 'this_side_noted', 'landing_looked', 'room_blocked_noted')

    def __init__(self, tm: TileMap, start: Tile, heading: int, goal: Optional[Tile] = None,
                 p: Optional[ExecParams] = None, use_terrain_node: bool = True,
                 max_goals: int = 60, exit_mode: bool = False,
                 resume: Optional['Mission'] = None, teleop_path=(),
                 now: Optional[float] = None):
        """
        Start a goal (goal) or exploration (goal None) from tile start, facing heading.

        resume: the stopped mission of this run, on the same tile map (a stop, the robot driven
        by hand, then a new command): its memory is taken over (RESUME_KEEP) and start is where
        the robot is now. teleop_path: the tiles the robot was on while stopped, in order (they
        join the tiles stood on: edges driven over by hand count as walked over). now: the time
        (the first goal's choice already knows the deadline's clock; else from the first step).
        """
        self.tm, self.p = tm, p or ExecParams()
        if self.p.plan.roller_strategy != self.p.roller_strategy:
            # (the roller, docs/PLAN_roller.md: the mission's own plans as the executor's)
            self.p = replace(self.p, plan=replace(self.p.plan,
                                                  roller_strategy=self.p.roller_strategy))
        if self.p.side_cross and not self.p.plan.side_turns:
            # 23 Nov layout 1559: the mission's own plans (the climb to the stairs' foot, the
            # frontier) without the SideCross turns the executor plans with (Executor
            # __init__): the way over the ladder, a SIDE turn on it, was 'no way', so the
            # stairs found were never climbed (EXPLORED). As the executor's.
            self.p = replace(self.p, plan=replace(self.p.plan, side_turns=True,
                                                  side_min_gap=self.p.side.min_gap,
                                                  side_cases=self.p.side.cases,
                                                  side_from_module=self.p.side_from_module))
        self.exit_mode = exit_mode and goal is None
        self.exit_radius = 1.5          # m round the robot with no walls: out of the maze ...
        self.exit_wall_cells = 12       # ... at most this many obstacle cells (noise) ...
        self.exit_known = 0.5           # ... with at least this share of the disc seen
        self.open_streak = 0            # map updates in a row that looked like outside
        self.use_terrain = use_terrain_node
        self.mode = 'GOAL' if goal is not None else 'EXPLORE'
        self.tile, self.heading = start, heading
        self.start_tile = start
        # the tile ahead of the start: the start's only way out, a course tile (22 Nov F28)
        self.start_ahead = (start[0] + DIRS[heading % 4][0], start[1] + DIRS[heading % 4][1])
        self.skip: Set[Tile] = set()
        self.past_modules: Set[Tile] = set()   # modules explore looked past (_past_module)
        self.goals: List[Tuple[Tile, str]] = []       # (goal, outcome) in order
        self.max_goals = max_goals
        self.status = RUNNING
        self.log: List[str] = []
        self.done_steps: List[str] = []
        self.ex: Optional[Executor] = None
        self.final_goal = goal              # GOAL mode: the goal (looks for curtains between)
        self.looking = False                # the executor runs to a wall to check it
        self.tried = set()                  # walls gone to for a curtain check
        self.curtain_round: Optional[dict] = None   # the targeted round under way
        self.curtain_rounds: dict = {}      # wall -> targeted rounds without a curtain
        self.final_round = False            # the curtain checks' last round taken
        self.targeted_n = 0                 # targeted rounds so far (CurtainParams.max_targeted)
        self.far_rounds: dict = {}          # far tile -> targeted rounds on walls into it
        self.n_looks = 0                                    # stairs looks so far
        self.looked = {}            # (tile, axis) -> stairs looks made at it (a second: costly)
        self.redo_look = None         # a resume: the stairs look the stop cut short (tile)
        self.stairs_looking: Optional[Tile] = None          # the tile being looked at ...
        self.look_dir = 0                                   # ... facing this way
        self.hold_until: Optional[float] = None             # facing it, still, until then
        self.room_done: Set[Tile] = set()       # rooms photographed (or skipped)
        # 22 Nov, the user: the start tile is a room that is never photographed (its walls
        # never curtains: TileMap.close_start)
        st = self.tm.__dict__.get('start_room_tile')
        if st is not None:
            self.room_done.add(st)
        self.room_look: Optional[dict] = None   # the room look under way
        self.triggers: List[dict] = []          # photos to send (/scene/trigger), node empties it
        self.room_stop: Optional[Tile] = None   # a crossing told to stop on this way in
        self.room_wait: Optional[dict] = None   # on a candidate room's way in, waiting for it
        self.room_retried: Set[Tile] = set()    # rooms whose look was dropped once (wrong tile)
        self.stairs_climbs = 0                  # goals towards found stairs not climbed yet
        self.stairs_feet = 0                    # ... the walks to their foot (apart)
        # The exit curtain named by hand (ExecParams.curtain_last): walls until the end.
        self.exit_curtains = [edge_key(*k) for k in self.p.curtain_last]
        self.exit_beyond: Optional[Tile] = None  # going through: the tile past it
        for key in self.exit_curtains:
            if self.tm.edge(*key).state != 'curtain':
                self.tm.close_edge(*key, virtual='curtain')
            else:
                self.tm.edges[key].virtual = 'curtain'    # (never a room wall, V58)
        self.stairs_called: Set[Tile] = set()   # rooms the identifier has called stairs
        self.kind_votes: dict = {}              # tile -> {identifier kind: steps seen}
        # Tiles the robot stood on level (body tilt under low_tile_level_deg for 1.5 s, standing
        # or turning in place): 20 Nov V24, course 3's low tile (1, 2) before the stairs read
        # 'uneven' (13 cm below the start floor) and the identifier never classified it, so
        # the stairs look from it was refused and the stairs were never found.
        self.level_tiles: Set[Tile] = set()
        self.level_since = None                 # (tile, since)
        self.ladder_skips: Set[Tuple[Tile, Tile]] = set()   # stairs looks left out (ladder)
        # Junctions (ExecParams.junction_look): the sides still to face, then the goal choice.
        self.junction: Optional[dict] = None
        self.junction_done: Set[Tile] = set()
        # 'explore exit' with finish_inside: tiles the robot stood on out of the maze (the
        # open-floor test), not part of the course for the arena fit.
        self.outside_tiles: Set[Tile] = set()
        self.exit_edge: Optional[Tuple[Tile, Tile]] = None  # (inside tile, outside): way out
        self.tile_path: List[Tile] = [start]                # tiles stood on, in order
        self.floor_checked: Set[Tuple[Tile, Tile]] = set()  # open floor met, the goal then
        # The robot-down watch (21 Nov V49: fallen on the blocks, the TURN went on 15 s).
        self.down = DownWatch(self.p.down)
        self.down_why: Optional[str] = None     # why the mission stopped: the robot is down
        self.last_wz = 0.0                      # the turn rate commanded last tick (rad/s)
        self.last_v = 0.0                       # ... and the walk speed (m/s, F18 watch)
        self.fail_reason = ''
        self.last_resort_n = 0                  # last-resort stairs looks (_last_resort_look)
        self.last_resort_done: Set[Tuple[Tile, int]] = set()    # ... (tile, axis) taken
        self.rechecked: set = set()             # doubted walls / tiles re-read once
        self.pending_curtains: dict = {}        # camera curtains kept for the end -> far tile
        self.peek: Optional[dict] = None        # a look into a tile that may be a room
        self.peeked: Set[Tile] = set()          # ... tiles looked into so
        self.resumed: Optional[dict] = None     # a resume: {'from', 'moved', 'path'}
        if now is not None:
            self.last_t = now
        if resume is not None:
            self._carry(resume, teleop_path)
        self._new(goal)

    def _carry(self, old: 'Mission', teleop_path=()):
        """Take over the stopped mission's memory (RESUME_KEEP) for a resume from self.tile."""
        mine = list(self.exit_curtains)         # (the hand-named ones, closed in __init__)
        for name in self.RESUME_KEEP:
            if name in old.__dict__:
                setattr(self, name, old.__dict__[name])
        # The exit curtains the camera found (Mission._curtain_found / _open_pending close them
        # as a virtual wall that only this list opens at the end: 22 Nov audit) and the hand-
        # named ones; the steps done (CLIMB->: the stairs climbed), the leg under way's too.
        self.exit_curtains = list(dict.fromkeys(list(self.exit_curtains) + mine))
        self.done_steps = list(old.done_steps) + (list(old.ex.done_steps) if old.ex else [])
        undone = self._undo_under_way(old)
        moved = self.tile != old.tile
        if not moved:
            self.skip = set(old.skip)
        # The tiles stood on: the stopped mission's, the ones driven over by hand, then here.
        # Driven by hand from tile to tile, so the edges between were walked over (the room
        # finder's reachable(): two in a row in a straight line join the tiles between).
        path = list(old.tile_path) or [old.tile]
        hand = []
        for t in list(teleop_path) + [self.tile]:
            t = (int(t[0]), int(t[1]))
            if t != path[-1]:
                path.append(t)
                hand.append(t)
        self.tile_path = path
        # The edges driven over by hand were walked over (as the executor records a step's,
        # and odom_watchdog's restore): never read as walls after. 22 Nov sim_resume seed 3: a
        # stop mid-CROSS onto the module (2, 0), the edge back to (2, 1) never recorded (the
        # step had not finished), read as a wall (the module's frame): nothing reachable, the
        # run ended EXPLORED with 43 % seen. A virtual or fixed wall is left as it is.
        opened = self._walked_by_hand([old.tile] + hand)
        # (overnight, the teleop guide's gap G4: stairs driven over by hand were never counted
        # as climbed; from the landing climb_found_stairs went back down to climb them)
        over = [t for t in hand if t in self.tm.stairs]
        if over and not any(s.startswith('CLIMB->') for s in self.done_steps):
            self.done_steps.append(f'CLIMB->{self.tile}')
            self.log.append(f'[MISSION] resume: the stairs {over[0]} driven over by hand: '
                            'counted as climbed')
        self.resumed = {'from': old.tile, 'moved': moved, 'path': hand, 'opened': opened}
        how = (f'moved by hand from {old.tile} to {self.tile}'
               + (f' over {", ".join(map(str, hand[:-1]))}' if len(hand) > 1 else '')
               if moved else f'still on {self.tile}')
        self.log.append(f'[MISSION] resume: {how}, facing {DIRS[self.heading][2]}; kept: '
                        f'{len(self.room_done)} room(s) photographed, {len(self.tried)} '
                        f'wall(s) checked, {len(self.goals)} goal(s) so far, '
                        f'{len(set(self.tile_path))} tile(s) stood on'
                        + ('' if moved else f', {len(self.skip)} goal(s) given up')
                        + (f'; the clock from {self.t_start:.0f} s'
                           if self.__dict__.get('t_start') is not None else '')
                        + (f'; {len(opened)} edge(s) driven over by hand kept open'
                           if opened else '')
                        + (f'; not finished, to do again: {", ".join(undone)}' if undone else ''))

    def _undo_under_way(self, old: 'Mission') -> List[str]:
        """
        Take back the marks of what the stopped mission had started but not finished.

        Some memory is written when a look starts (a room's photos, a stairs look, a junction's
        looks, a curtain round, a look into a maybe-room): stopped part-way, it would never be
        done again (22 Nov sim_resume seed 3: stopped in the stairs look at (1, 2) from (2, 2),
        the stairs were never found). Returns what is to be done again.
        """
        out = []
        rl = old.room_look
        if rl is not None and rl.get('room') in self.room_done:
            self.room_done.discard(rl['room'])
            out.append(f"room {rl['room']}'s photos")
        if old.stairs_looking is not None:
            self.n_looks = max(0, self.n_looks - 1)
            key = (old.stairs_looking, old.look_dir % 2)
            if key in self.last_resort_done:
                self.last_resort_done.discard(key)
                self.last_resort_n = max(0, self.last_resort_n - 1)
            # (22 Nov sim_resume seed 3 'mod': the look at (1, 2) from (2, 2) began on the
            # ladder (2, 1); driven by hand to (2, 0), the way back to (2, 2) is over the
            # ladder, which a look's way never crosses (_over_flat): never looked at again,
            # the stairs never found. Until the next stairs look starts, a ladder walked over
            # may be crossed for one, as the stopped run was doing.)
            self.redo_look = old.stairs_looking
            out.append(f'the stairs look at {old.stairs_looking}')
        if old.junction is not None and old.tile in self.junction_done:
            self.junction_done.discard(old.tile)
            out.append(f'the junction looks on {old.tile}')
        cr = old.curtain_round
        if cr is not None and cr.get('key') in self.tried:
            self.tried.discard(cr['key'])
            self.targeted_n = max(0, self.targeted_n - 1)
            out.append(f"the curtain round on {cr['key']}")
        if old.peek is not None and old.peek.get('tile') in self.peeked:
            self.peeked.discard(old.peek['tile'])
            out.append(f"the look into {old.peek['tile']}")
        return out

    def _walked_by_hand(self, chain) -> List[Tuple[Tile, Tile]]:
        """
        Record the edges between tiles in a row of chain as walked over; returns them.

        chain: the stopped mission's tile, then the tiles the robot was on while stopped. The
        first pair may be up to 3 tiles in a line (stopped part-way through a CROSS over a
        module whole: the robot is past tiles the mission has not counted yet); after it only
        neighbours: driven by hand, sampled every tick, the robot is on each tile it passes
        (a gap is the odometry jumping, not a way: 22 Nov audit).
        """
        from .tiles import TileInfo
        out = []
        for k_pair, (a, b) in enumerate(zip(chain, chain[1:])):
            di, dj = b[0] - a[0], b[1] - a[1]
            n = abs(di) + abs(dj)
            if (di == 0) == (dj == 0) or n > (3 if k_pair == 0 else 1):
                continue                            # (a diagonal or a jump: not one line)
            line = [(a[0] + k * (di // n), a[1] + k * (dj // n)) for k in range(n + 1)]
            for u, v in zip(line, line[1:]):
                key = edge_key(u, v)
                e = self.tm.edges.get(key)
                if e is not None and (e.fixed or e.virtual):
                    continue
                self.tm.tiles.setdefault(v, TileInfo()).visited = True
                if key not in self.tm.passed:
                    out.append(key)
                self.tm.passed.add(key)
                if e is not None and e.state == 'wall':
                    e.state = 'open'
        return out

    def note_map(self, cls: ClassGrid, robot_xy):
        """Look at the class map round the robot: outside the maze? (exit mode only)."""
        if not self.exit_mode:
            return
        r = self.exit_radius
        s = np.arange(-r, r + 1e-9, cls.res)
        xx, yy = np.meshgrid(s, s)
        disc = xx ** 2 + yy ** 2 <= r * r
        pts = np.stack([xx[disc] + robot_xy[0], yy[disc] + robot_xy[1]], axis=-1)
        vals = cls.lookup(pts)
        known = float((vals != UNKNOWN).mean())
        walls = int((vals == OBSTACLE).sum())
        here = self.tm.tile(self.tm.grid.tile_of(robot_xy))
        flat = here.kind == 'flat' or (here.kind == 'unknown' and here.visited)
        if flat and known >= self.exit_known and walls <= self.exit_wall_cells:
            self.open_streak += 1
        else:
            self.open_streak = 0

    @property
    def outside(self) -> bool:
        return self.exit_mode and self.open_streak >= 2 and len(self.goals) >= 1

    def _new(self, goal: Optional[Tile]):
        if goal is None and self.outside:
            self.outside_tiles.add(self.tile)
            if self.p.finish_inside and self.exit_edge is None:
                self.exit_edge = self._find_exit_edge()
            inside = self._inside_frontier() if self.p.finish_inside else None
            if inside is None and self._look_at_room():
                # 22 Nov review: out of the maze with a room found but not photographed (seen
                # through its doorway on the way out), the run ended EXITED without its photos:
                # the room photos came only in the goal choice inside. Before leaving now.
                self.log.append('[MISSION] out of the maze, a room not photographed yet: '
                                'its photos before leaving')
                return
            if inside is None and self.p.finish_inside and self._before_leaving(
                    *from_tile_map(self.tm)):
                return
            if inside is None and self.p.finish_inside and self._last_resort_look():
                return
            if inside is None:
                self.status = EXITED
                self.log.append(f'[MISSION] out of the maze at {self.tile}: no walls within '
                                f'{self.exit_radius:.1f} m: stop exploring')
                return
            goal = inside[0]
            self.log.append(f'[MISSION] out of the maze at {self.tile}, but {goal} inside the '
                            'course is not explored yet: back in first (finish_inside'
                            + (f'; the way out {self.exit_edge[0]}-{self.exit_edge[1]})'
                               if self.exit_edge else ')'))
        if goal is None:
            self._open_pending(pinned_only=True)
            if len(self.goals) >= self.max_goals:
                self.status = FAILED
                self.log.append(f'[MISSION] {self.max_goals} goals without finishing: stop')
                return
            if self._deadline():
                return
            if self._start_landing_look() or self._start_junction_look():
                return
            if self._look_at_room():
                return
            kind, edge = from_tile_map(self.tm)
            if self._before_leaving(kind, edge):
                return
            if (self.exit_mode and self.p.finish_inside and self.goals
                    and self._arena() is not None and self._is_outside(self.tile)
                    and self._inside_frontier(kind, edge) is None):
                if self._last_resort_look():
                    return
                self.status = EXITED
                self.log.append(f'[MISSION] out of the course at {self.tile} (outside the '
                                f'{self._arena()[0]} x {self._arena()[1]} arena) and the inside '
                                'explored: stop exploring (finish_inside)')
                return
            if self._back_out(kind, edge):
                return
            fr = self._frontier(kind, edge)
            if fr is not None and self.pending_curtains and self._out_goal(fr) \
                    and self._open_pending():
                return                  # (a curtain kept for the end before the floor outside)
            if self._this_side_first(fr):
                return
            look = self._stairs_look()
            if look is not None and (fr is None or look[0] <= fr[1].cost):
                # A module / blocked tile not seen head-on is not explored yet: it may be
                # stairs (seen from the side they read as a module).
                self._start_stairs_look(look)
                return
            if fr is None:
                if self._start_landing_look() or self._after_climb_wait():
                    return
                if self._room_candidate_before_leaving():
                    return
                if self._peek_room():
                    return
                if self._open_pending():
                    return
                if self._look_for_curtain():
                    return
                if self._through_exit_curtain():
                    return
                if self._exit_search():
                    return
                # 14 Nov L4v: a glitchy map (after an odometry gap) turned the ladder being
                # stepped onto 'blocked' and the run ended here. Right after a map change: stand
                # still 3 s and plan again, once per change.
                ch = getattr(self.tm, 'last_change_t', None)
                t = getattr(self, 'last_t', None)
                at = self.tm.__dict__.get('last_change_at')
                # (22 Nov review: at most map_change_waits in a run, and not for a change
                # outside the arena: the hall round the course)
                waits = self.__dict__.get('change_waits', 0)
                if (ch is not None and t is not None and t - ch < 3.0
                        and getattr(self, 'replanned_for', None) != ch
                        and waits < self.p.map_change_waits
                        and not (at is not None and self._arena() is not None
                                 and self._is_outside(at))):
                    self.change_waits = waits + 1
                    self.replanned_for, self.wait_until = ch, t + 3.0
                    self.log.append('[MISSION] nothing left right after a map change: wait 3 s '
                                    'and plan again')
                    return
                if self._recheck_doubtful():
                    return
                if self._last_resort_look():
                    return
                self.status = EXPLORED
                self.log.append('[MISSION] nothing left to explore')
                return
            goal = fr[0]
            if self.exit_mode and self._arena() is not None and self._is_outside(goal):
                # (22 Nov review: trips outside the arena bounded)
                self.outside_goals = self.__dict__.get('outside_goals', 0) + 1
                if self.outside_goals > self.p.max_outside_goals:
                    self.skip.add(goal)
                    self.log.append(f'[MISSION] {goal} outside the arena: '
                                    f'{self.p.max_outside_goals} trips outside already, '
                                    'skipped')
                    self._new(None)
                    return
            self.log.append(f'[MISSION] explore: next unseen tile {goal}')
        # The blind-step count carries over: exploring, every goal is one step into an unseen
        # tile, so a per-goal count would never trip (a class map that stopped updating sent
        # the fake robot 50 tiles on, blind).
        self.looking = False
        self._executor(goal)

    def _deadline(self) -> bool:
        """
        After deadline_s of mission time: no more exploring (22 Nov review, the time budget).

        The room photos whose way in a plan reaches within deadline_room_cost, then the way
        out: the exit curtain named by hand, else a known way out (an edge open, a curtain or
        walked from inside the course to a tile outside the arena: the goal is that tile, the
        run EXITED there), else the exit search's walls; nothing of that: EXPLORED. True when a
        goal is under way (or the mission is over).
        """
        t0, t = self.__dict__.get('t_start'), getattr(self, 'last_t', None)
        if self.p.deadline_s <= 0 or self.mode != 'EXPLORE' or t0 is None or t is None \
                or t - t0 < self.p.deadline_s:
            return False
        if not self.__dict__.get('deadline_noted'):
            self.deadline_noted = True
            self.log.append(f'[MISSION] deadline: {t - t0:.0f} s gone (deadline_s '
                            f'{self.p.deadline_s:.0f}): no more exploring; the room photos in '
                            'reach, then the way out')
        kind, edge = from_tile_map(self.tm)
        for room, door in sorted(getattr(self.tm, 'rooms', {}).items()):
            if room in self.room_done:
                continue
            pl = plan(kind, edge, self.tile, self.heading, door, known=list(self.tm.tiles),
                      p=self.p.plan) if door != self.tile else None
            if (door == self.tile or (pl is not None and pl.cost <= self.p.deadline_room_cost)) \
                    and self._look_at_room(only=room):
                return True
            self.room_done.add(room)
            self.log.append(f'[MISSION] deadline: room {room} left (its way in {door} '
                            + ('out of reach)' if pl is None else f'costs {pl.cost:.1f})'))
        if self.exit_beyond is not None:
            return False                      # (on the way out already)
        if self._through_exit_curtain():
            return True
        out = self._known_way_out(kind, edge)
        if out is not None:
            here, beyond = out
            self.exit_beyond = beyond
            self.log.append(f'[MISSION] deadline: out through {here}-{beyond}')
            self._executor(beyond)
            return True
        if self._exit_search():
            return True
        self.status = EXPLORED
        self.log.append('[MISSION] deadline: no way out known: stop')
        return True

    def _known_way_out(self, kind, edge) -> Optional[Tuple[Tile, Tile]]:
        """Return (inside, outside) of the cheapest way out known, or None (_deadline)."""
        if self.exit_edge is not None:
            return self.exit_edge
        boxes = self._placements()
        if boxes is None:
            return None
        best = None
        keys = set(self.tm.edges) | set(self.tm.passed)
        for a, b in keys:
            ia, ib = self._in_boxes(a, boxes), self._in_boxes(b, boxes)
            if bool(ia) == bool(ib):
                continue
            if not (edge_key(a, b) in self.tm.passed or edge(a, b) in ('open', 'curtain')):
                continue
            here, beyond = (a, b) if ia else (b, a)
            pl = plan(kind, edge, self.tile, self.heading, beyond, known=list(self.tm.tiles),
                      p=self.p.plan)
            if pl is not None and (best is None or pl.cost < best[0]):
                best = (pl.cost, here, beyond)
        return None if best is None else best[1:]

    def _arena(self):
        a = tuple(self.p.arena or (0, 0))
        return a if a and min(a) > 0 else None

    def _walls(self, t: Tile) -> int:
        return sum(1 for du, dv, _ in DIRS
                   if self.tm.edge(t, (t[0] + du, t[1] + dv)).state == 'wall')

    def _course(self) -> Set[Tile]:
        """
        Return the course tiles so far: the start and the tiles with two or more walls read.

        Corridors, rooms, dead ends and the start room have two or more walls; the floor round
        the course has at most one (the course's outer wall beside it), and so does a T or +
        junction inside: those say nothing either way. In the order stood on, then the tiles
        only seen (a room photographed from its way in), each kept if it still fits the arena.
        21 Nov (the junction suite): with the one-wall tiles in, the floor walked along
        outside the exit filled the arena, and the far side of the course was taken for
        outside (a room left unphotographed).
        """
        arena = self._arena()
        course: Set[Tile] = {self.start_tile}
        order = list(dict.fromkeys(self.tile_path))
        order += [t for t, info in self.tm.tiles.items()
                  if info.kind != 'unknown' and t not in order]
        stood = set(self.tile_path)
        for t in order:
            if t in course or t in self.outside_tiles or self._walls(t) < 2:
                continue
            if t not in stood and not any(
                    (t[0] + du, t[1] + dv) in stood
                    and self.tm.edge(t, (t[0] + du, t[1] + dv)).state != 'wall'
                    for du, dv, _ in DIRS):
                # 22 Nov F25: (0, -2), ramps beyond the course's wall (the lab round it), two
                # walls read, never reached: taken for a course tile, the placements then put
                # the rooms (0, 1) / (2, 1) and the blocks (1, 1) outside the 5 x 3 arena, and
                # after the stairs 'back out to (1, 1)', the scene room (4, -1) missed. A tile
                # only seen counts when it opens onto a tile stood on (a room from its way in).
                continue
            info = self.tm.tiles.get(t)
            if info is not None and info.kind == 'blocked' and not info.visited \
                    and t not in self.tile_path:
                # 22 Nov F8 (the 5 x 3 arena): (2, -1), a solid 'blocked' tile beside the blocks
                # with two walls read, was taken for a course tile; the placements then left
                # (2, 2) outside, and the run ended at the curtain's far tile (2, 1), 'nothing
                # left to explore'. A tile never stood on that reads blocked says nothing.
                continue
            if arena is None or fits_arena(course | {t}, arena):
                course.add(t)
        return course

    def _is_outside(self, t: Tile) -> bool:
        """
        Tell whether tile t is probably outside the course (finish_inside).

        Stood on out of the maze (the open-floor test), or (arena known) it cannot fit in the
        arena together with the course walked so far.
        """
        if t in self.outside_tiles:
            return True
        arena = self._arena()
        return arena is not None and not fits_arena(self._course() | {t}, arena)

    def _frontier(self, kind, edge):
        """
        Return the next unseen tile to explore and the plan to it (frontier_goal).

        'explore exit' with finish_inside: once out of the maze and back in, only tiles inside
        (the way out closed); before that, a tile outside the course (the arena) only when
        nothing reachable is left inside (lowest priority: the way out last).
        """
        if self.exit_mode and self.p.finish_inside and self.exit_edge is not None:
            return self._inside_frontier(kind, edge)
        # (An identified ladder looked past, not mapped yet: never the goal again, V58.)
        skip = self.skip | {t for t in self.past_modules if self._on_ladder(t)}
        fr = frontier_goal(kind, edge, self.tile, self.heading, known=list(self.tm.tiles),
                           skip=skip, p=self._explore_plan_params())
        if fr is None or not (self.exit_mode and self.p.finish_inside):
            return fr
        # 23 Nov layout 5: (1, -1), inside the arena behind a curtain not found yet, planned
        # round the outside through the exit (unseen tiles outside the arena, not open floor
        # yet): 'choose again' on the floor outside, again and again, and the curtain, the
        # tile and the room beside it were never checked. An inside tile planned through
        # tiles outside every placement of the arena is no goal: the curtain checks next.
        round_out = (not self._is_outside(fr[0]) and fr[1] is not None
                     and any(self._is_outside(st.tile) for st in fr[1].steps))
        if self._is_outside(fr[0]):
            why = 'is outside the course'
        elif round_out or self._open_floor(fr[0]) or (fr[1] is not None and any(
                self._open_floor(st.tile) for st in fr[1].steps)):
            # 21 Nov (the junction suite): an inside tile planned round the outside of the
            # course, out through the exit (the arena could not tell yet).
            why = 'is over open floor (outside the course)'
        else:
            return fr
        inside = self._inside_frontier(kind, edge)
        if inside is not None and (inside[0] != fr[0] or round_out):
            if inside[0] != fr[0] and getattr(self, 'inside_first_noted', None) != (fr[0],
                                                                                    inside[0]):
                self.inside_first_noted = (fr[0], inside[0])
                self.log.append(f'[MISSION] {fr[0]} {why}: {inside[0]} inside first '
                                '(finish_inside)')
            return inside
        if round_out and inside is None:
            if getattr(self, 'inside_first_noted', None) != (fr[0], None):
                self.inside_first_noted = (fr[0], None)
                self.log.append(f'[MISSION] {fr[0]} is inside the arena, its only way known '
                                'round the outside: the curtain checks first (finish_inside)')
            return None
        return fr

    def _out_goal(self, fr) -> bool:
        """Tell whether an explore goal (tile, plan) lies out of the course, or over open floor."""
        if self._known_outside(fr[0], weak=True) or self._open_floor(fr[0]):
            return True
        return fr[1] is not None and any(self._open_floor(st.tile) for st in fr[1].steps)

    def _open_floor(self, t: Tile) -> bool:
        """Tell whether t, not stood on, is probably open floor outside the course."""
        info = self.tm.tiles.get(t)
        if info is None or info.visited or t in self.tile_path:
            return False
        return self._open_floor_tile(t)

    def _open_floor_tile(self, t: Tile) -> bool:
        """
        Tell whether t reads as open floor round the course (finish_inside).

        Seen, every edge read open (no wall), and at most one tile beside it with two or more
        walls (the course tile it is reached from). A + junction inside the course has walled
        tiles round it.
        """
        info = self.tm.tiles.get(t)
        if info is None or info.kind == 'unknown':
            return False
        if t in (self.start_tile, getattr(self, 'start_ahead', None)):
            # 22 Nov F28: the high flat tile (1, 0) ahead of the start, open on all four sides
            # (a + junction, nothing round it read yet), was 'open floor outside the course':
            # nothing inside to explore, 30 s of curtain checks turning on the start tile.
            return False
        nbrs = [(t[0] + a, t[1] + b) for a, b, _ in DIRS]
        if any(self.tm.edge(t, n).state != 'open' for n in nbrs):
            return False
        boxes = self._placements()
        if boxes and self._in_boxes(t, boxes) == len(boxes):
            # 23 Nov layout 5: a + junction inside the arena (inside every placement of it
            # round the course known) read as the floor round the course; nothing past it was
            # explored. Inside the arena whatever its placement: a course tile.
            return False
        return sum(1 for n in nbrs if self._walls(n) >= 2) <= 1

    def _find_exit_edge(self) -> Optional[Tuple[Tile, Tile]]:
        """
        Return the way out of the course the robot took: (last course tile, next tile).

        Along the tiles stood on from the start, the first step from a tile inside onto one
        outside (out of the maze, open floor, or outside the arena). 21 Nov (the junction
        suite): searched back from the end, a one-wall tile beside the course's outer wall,
        walked along outside, was taken for the way out.
        """
        path, arena = self.tile_path, self._arena()

        def out(t):
            return t in self.outside_tiles or self._open_floor_tile(t) or (
                arena is not None and self._is_outside(t))
        for k in range(len(path) - 1):
            if path[k] != path[k + 1] and not out(path[k]) and out(path[k + 1]):
                return (path[k], path[k + 1])
        return None

    def _out_here(self) -> bool:
        """Tell whether the robot stands outside the course (finish_inside)."""
        t = self.tile
        return t in self.outside_tiles or self._open_floor_tile(t) or (
            self._arena() is not None and self._is_outside(t))

    def _inside_frontier(self, kind=None, edge=None):
        """
        Return (tile, plan) of the cheapest unseen tile inside the course, or None.

        Searched from the inside of the way out, the way out closed, when the robot is (or
        was) out: the course only, never round its outside (21 Nov, the junction suite: tiles
        walled off inside the arena were chased round the outside); the plan is then from
        where the robot stands.
        """
        if kind is None:
            kind, edge = from_tile_map(self.tm)
        kind0, edge0 = kind, edge
        start, heading = self.tile, self.heading
        way_out = self.exit_edge
        if way_out is None and self._out_here():
            way_out = self._find_exit_edge()
        if way_out is not None:
            out_key = edge_key(*way_out)
            base = edge

            def edge(a, b, base=base, out_key=out_key):
                return 'wall' if edge_key(a, b) == out_key else base(a, b)
            carry_attrs(edge, base)
            start, heading = way_out[0], 0
        arena = self._arena()
        course = self._course()
        walked = set(self.tile_path)

        def out(t):
            return t in self.outside_tiles or self._open_floor(t) or (
                arena is not None and t not in course and not fits_arena(course | {t}, arena))
        # Not round the outside of the course: tiles outside are no way through (a walled-off
        # part of the course is inside the arena but only reachable from outside: nothing to
        # explore). Searched from the robot's own tile, the outside tiles it walked may be its
        # way back in.
        base_kind = kind

        def kind(t, base_kind=base_kind):
            if t != start and out(t) and (way_out is not None or t not in walked):
                return 'blocked'
            return base_kind(t)
        carry_attrs(kind, base_kind)                # (the rooms off limits too: 22 Nov)
        skip = set(self.skip) | self.outside_tiles
        for _ in range(80):
            fr = frontier_goal(kind, edge, start, heading, known=list(self.tm.tiles),
                               skip=skip, p=self.p.plan)
            if fr is None:
                return None
            if not out(fr[0]):
                break
            skip.add(fr[0])
        else:
            return None
        if start == self.tile:
            return fr
        pl = plan(kind0, edge0, self.tile, self.heading, fr[0], known=list(self.tm.tiles),
                  p=self.p.plan)
        return (fr[0], pl) if pl is not None else None

    def _explore_plan_params(self):
        """
        Return the planner parameters for the explore goal: a stairs tile costs stairs_explore.

        22 Nov F27 (the user): over the stairs to the unseen tile past them while this side
        still had its curtain checks and rooms, then back over them for those. The stairs
        nearly always lead to the exit: an explore goal over them comes after the rest.
        """
        c = getattr(self.p, 'stairs_explore_cost', 0.0)
        if c <= 0:
            return self.p.plan
        costs = dict(self.p.plan.tile_cost)
        costs['stairs'] = max(costs.get('stairs', 0.0), c)
        return replace(self.p.plan, tile_cost=costs)

    def _this_side_first(self, fr) -> bool:
        """
        Before an explore goal over the stairs: this side's room candidates and curtains first.

        True: one of them started (the goal waits). Only before the stairs have been climbed
        once in the run (F27: everything on this side, then over them).
        """
        if fr is None or fr[1] is None or getattr(self.p, 'stairs_explore_cost', 0.0) <= 0:
            return False
        if not any(st.tile in self.tm.stairs for st in fr[1].steps):
            return False
        if self.__dict__.get('this_side_noted') != fr[0]:
            self.this_side_noted = fr[0]
            self.log.append(f'[MISSION] the next unseen tile {fr[0]} is over the stairs: this '
                            'side first (room candidates, curtain checks)')
        return (self._room_candidate_before_leaving() or self._open_pending()
                or self._look_for_curtain(no_stairs=True))

    def _before_leaving(self, kind, edge) -> bool:
        """
        With nothing unseen left inside: the stairs first, if not found or not climbed yet.

        21 Nov (all-modules course seed 1): the inside read explored (every tile seen) while
        the stairs (2, 1), read blocked, were never faced head-on: the back-out (and the stop
        out of the course) came before the goal choice's stairs looks, and the run ended
        without them. Now a stairs look still due (a new one, inside the course) is taken
        first; and stairs found but never climbed are climbed once (climb_found_stairs: both
        ends were seen another way, so no explore goal ever went over them).
        """
        if self.mode != 'EXPLORE' or self.stairs_looking is not None:
            return False
        inside = (self._inside_frontier(kind, edge) if self.exit_mode and self.p.finish_inside
                  else self._frontier(kind, edge))
        if inside is not None:
            return False
        if self._peek_room():
            return True
        if not self.tm.stairs:
            look = self._stairs_look(again_ok=False)
            if look is not None:
                self.log.append(f'[MISSION] the inside reads explored, but {look[1]} may be '
                                'the stairs: look first')
                self._start_stairs_look(look)
                return True
        # (21 Nov review, random 3 x 5 seed 8: the stairs are one way; the curtains on this
        # side first, and the room candidates)
        if self._steps_climbed():
            return False
        if self._room_candidate_before_leaving() or self._open_pending() \
                or self._look_for_curtain():
            return True
        return bool(self.tm.stairs) and self._climb_found_stairs(kind, edge)

    def _steps_climbed(self) -> bool:
        steps = self.done_steps + (self.ex.done_steps if self.ex is not None else [])
        return any(s.startswith('CLIMB->') for s in steps)

    def _climb_found_stairs(self, kind, edge) -> bool:
        """Walk to the foot of the stairs found, then over them, once (climb_found_stairs)."""
        if not getattr(self.p, 'climb_found_stairs', True) or self.stairs_climbs >= 2:
            return False
        steps = self.done_steps + (self.ex.done_steps if self.ex is not None else [])
        if any(s.startswith('CLIMB->') for s in steps):
            return False
        run = sorted(self.tm.stairs.items())
        h = run[0][1]
        du, dv, _ = DIRS[h]
        along = sorted((t for t, _ in run), key=lambda t: t[0] * du + t[1] * dv)
        foot = (along[0][0] - du, along[0][1] - dv)
        top = (along[-1][0] + du, along[-1][1] + dv)
        goal = foot if self.tile != foot else top
        over = None                     # (the executor's plan_edge: none)
        if goal == top:
            # 23 Nov layouts 0, 1564 (class H): the stairs in a loop: the cheapest way to the
            # top tile went round the loop, not over the stairs ('no way over them', never
            # climbed). Planned (here and by the executor) with the other ways into the top
            # tile walled.
            last = along[-1]

            def walled(base):
                def e2(a, b):
                    if top in (a, b) and last not in (a, b):
                        return 'wall'
                    return base(a, b)
                carry_attrs(e2, base)
                return e2
            over = walled
            edge = over(edge)
        pl = plan(kind, edge, self.tile, self.heading, goal, known=list(self.tm.tiles),
                  p=self.p.plan)
        if pl is None or (goal == top and not any(s.tile in self.tm.stairs for s in pl.steps)):
            self.log.append(f'[MISSION] stairs {along[0]} found but no way over them from '
                            f'{self.tile}: not climbed')
            self.stairs_climbs = 2
            return False
        if goal == foot:
            # 23 Nov layout 1563: the walk to the foot held at a curtain twice, each walk one of
            # the two goals: the stairs were never climbed, and the run went on out of the
            # arena (ABORTED). The walks to the foot count apart (at most 3), the climbs as
            # before.
            self.stairs_feet += 1
            if self.stairs_feet > 3:
                self.log.append(f'[MISSION] stairs {along[0]} found, their foot {foot} not '
                                'reached in 3 walks: not climbed')
                self.stairs_climbs = 2
                return False
        else:
            self.stairs_climbs += 1
        self.log.append(f'[MISSION] stairs {along[0]} found, not climbed yet: '
                        + (f'to their foot {foot} first' if goal == foot
                           else f'over them to {top}') + ' (climb_found_stairs)')
        self.looking = False
        self._executor(goal)
        self.ex.plan_edge = over
        return True

    def _after_climb_wait(self) -> bool:
        """
        Wait (True) for the fresh map round the landing once, right after a stairs climb.

        22 Nov F12: on the landing 0.05 s after the climb, the height map round the robot just
        cleared, (3, 0) still 'blocked' from a read across the stairs: 'the inside explored',
        the exit search, back down the stairs. 3 s later the fresh map read the way on open.
        22 Nov F25: the same through finish_inside's back-out (before this wait): 2.5 s after
        the climb, the scene room (4, -1) ahead of the landing half read ('blocked'), 'the
        inside explored: back out', back over the stairs. Both wait now.
        """
        ce = self.tm.__dict__.get('climb_end_t')
        t = getattr(self, 'last_t', None)
        if (ce is None or t is None or t - ce >= self.p.after_climb_map_s
                or self.__dict__.get('climb_waited') == ce):
            return False
        self.climb_waited = ce
        self.wait_until = ce + self.p.after_climb_map_s
        self.log.append(f'[MISSION] nothing left right after the stairs: wait for the map round '
                        f'the landing ({self.wait_until - t:.1f} s), then plan again')
        return True

    def _back_out(self, kind, edge) -> bool:
        """
        Go back out to where it was out of the maze, the inside finished (finish_inside).

        The robot was out (the open-floor test) and came back in for the rest of the course;
        with nothing left inside, walk back to where it was out and stop there (EXITED, as
        through the exit curtain), not on round the outside of the course.
        """
        if not (self.exit_mode and self.p.finish_inside) or self.exit_beyond is not None:
            return False
        # Out of the maze by the open-floor test, or (21 Nov, the junction suite) stood on a
        # tile the arena now puts outside: out through the exit and in again before the
        # open-floor test could tell.
        outs = set(self.outside_tiles)
        if self._arena() is not None:
            outs |= {t for t in self.tile_path if t != self.start_tile and self._is_outside(t)}
        if not outs or self._inside_frontier(kind, edge) is not None:
            return False
        if self._after_climb_wait():
            return True

        def cost(t):
            pl = plan(kind, edge, self.tile, self.heading, t, known=list(self.tm.tiles),
                      p=self.p.plan)
            return (pl.cost if pl is not None else float('inf'), t)
        out = min(outs, key=cost)       # the nearest way, not straight-line (round the course)
        self.exit_beyond = out
        self.log.append(f'[MISSION] the inside of the course is explored: back out to {out} '
                        'and stop (finish_inside)')
        self.looking = False
        self._executor(out)
        return True

    def _junction_dirs(self) -> List[int]:
        """
        Return the ways from here not read yet into tiles not visited (junction_look).

        A way is unread if its edge is (no wall, no opening seen), or (21 Nov, the junction
        suite) if the edge reads open from afar but something within two tiles down it is
        still unread (a tile not seen, an edge not read): the lidar reads the openings of a
        junction before the robot gets there, not what is round the corner (a room beside the
        next tile).
        """
        dirs = []
        for d, (du, dv, _) in enumerate(DIRS):
            n = (self.tile[0] + du, self.tile[1] + dv)
            info = self.tm.tiles.get(n)
            state = self.tm.edge(self.tile, n).state
            if edge_key(self.tile, n) in self.tm.passed or state in ('wall', 'curtain') \
                    or (info is not None and info.visited):
                continue
            if state == 'unknown' or self._unread_down(n):
                dirs.append(d)
        return dirs

    def _unread_down(self, n: Tile, depth: int = 2) -> bool:
        """Tell whether something within `depth` tiles from n (away from here) is unread."""
        seen, front = {self.tile, n}, [n]
        for _ in range(depth):
            nxt = []
            for t in front:
                info = self.tm.tiles.get(t)
                if info is None or info.kind == 'unknown':
                    return True
                for a, b, _ in DIRS:
                    m = (t[0] + a, t[1] + b)
                    if m in seen:
                        continue
                    state = self.tm.edge(t, m).state
                    if state == 'unknown':
                        return True
                    if state == 'open':
                        seen.add(m)
                        nxt.append(m)
            front = nxt
        return any(self.tm.tiles.get(t) is None or self.tm.tiles[t].kind == 'unknown'
                   for t in front)

    def _out_on_the_way(self) -> bool:
        """
        Choose again when a walk steps out of the course onto open floor (finish_inside).

        21 Nov (the junction suite): a tile walled off inside the arena was planned round the
        outside, out through the exit, before the exit could be told; once on the floor
        outside, the rest of the course comes first. Once per tile and goal.
        """
        if (not (self.exit_mode and self.p.finish_inside) or self.mode != 'EXPLORE'
                or self.junction is not None or self.room_look is not None
                or self.stairs_looking is not None or self.looking or self.peek is not None
                or self.exit_beyond is not None or self.tile == self.ex.goal
                or (self.tile, self.ex.goal) in self.floor_checked
                or not self._open_floor_tile(self.tile)):
            return False
        self.floor_checked.add((self.tile, self.ex.goal))
        self.done_steps += self.ex.done_steps
        self.ex.done_steps = []
        self.log.append(f'[MISSION] {self.tile} on the way to {self.ex.goal} is open floor '
                        'outside the course: choose again (finish_inside)')
        self._new(None)
        return True

    def _junction_on_the_way(self) -> bool:
        """
        Stop a walk at a junction on its way to a farther goal, to look first (junction_look).

        21 Nov (the junction suite): a plan walks through a T junction without stopping, so
        the look at the tile where it stops never came. Flat tiles only, between steps.
        """
        if (not self.p.junction_look or self.mode != 'EXPLORE' or self.junction is not None
                or self.room_look is not None or self.stairs_looking is not None
                or self.looking or self.peek is not None or self.exit_beyond is not None
                or self.tile in self.junction_done or self.tile == self.ex.goal
                or self.tm.tile(self.tile).kind != 'flat' or self.tm.module(self.tile)
                or len(self._junction_dirs()) < 2):
            return False
        if self.exit_mode and self._out_here():
            return False
        self.done_steps += self.ex.done_steps
        self.ex.done_steps = []
        self.log.append(f'[MISSION] {self.tile} on the way to {self.ex.goal} is a junction: '
                        'stop and look')
        return self._start_junction_look()

    def _start_junction_look(self) -> bool:
        """
        At a junction, face each unread way in turn before the goal choice (junction_look).

        A flat tile (not a module) with two or more ways not read yet (_junction_dirs) into tiles
        not visited: turn to each, nearest turn first, stand still look_back_s at each (the
        map reads walls, openings, rooms, open floor), once per tile. Then the goal is chosen
        as usual: rooms seen from here get their photos here.
        """
        if not self.p.junction_look or self.mode != 'EXPLORE' or self.tile in self.junction_done:
            return False
        if self.exit_mode and self._out_here():
            return False                           # out of the course: nothing to choose
        if self._on_ladder(self.tile):
            return False
        # 22 Nov review: from flat floor only (a low tile the identifier calls flat too): the
        # looks are turns on the spot, and on a module (blocks, ramps) every one is a turn on
        # the terrain for no step of the route (V49 fell on the blocks in such a look).
        m = self.tm.module(self.tile)
        if self.tile in self.tm.stairs or not (
                from_tile_map(self.tm)[0](self.tile) == 'flat' or (m and m[0] == 'flat')):
            return False
        dirs = self._junction_dirs()
        if len(dirs) < 2:
            return False
        self.junction_done.add(self.tile)
        order, h = [], self.heading
        while dirs:                                    # nearest turn first, from the last
            d = min(dirs, key=lambda x: (min((x - h) % 4, (h - x) % 4), x))
            dirs.remove(d)
            order.append(d)
            h = d
        self.junction = {'dirs': order, 'hold': None}
        self.log.append(f'[MISSION] junction at {self.tile}: {len(order)} ways not read yet, '
                        'looking '
                        + ', then '.join(DIRS[d][2] for d in order) + ' before choosing')
        self._junction_next()
        return True

    def _start_landing_look(self) -> bool:
        """
        Right after a stairs climb: face each side of the landing but the stairs, then choose.

        23 Nov F33 (the user: after the stairs check all sides but behind): the landing's left
        edge, the way on, read 'wall' from (1, 0) across the stairs 220 s before; after the
        climb it read open 0.7 s after the goal choice had sent the robot back down. The sides
        read from afar are not trusted: turn to each (nearest turn first, the junction look's
        turns and look_back_s), once per climb; then the goal choice as usual.
        """
        ce = self.tm.__dict__.get('climb_end_t')
        if (not getattr(self.p, 'landing_look', True) or self.mode != 'EXPLORE'
                or ce is None or self.__dict__.get('landing_looked') == ce
                or self.junction is not None or not self._steps_climbed()
                or self.tile in self.tm.stairs or self._on_ladder(self.tile)):
            return False
        self.landing_looked = ce
        back = [d for d, (du, dv, _) in enumerate(DIRS)
                if (self.tile[0] + du, self.tile[1] + dv) in self.tm.stairs]
        dirs = [d for d in range(4) if d not in back and d != self.heading]
        if not dirs:
            return False
        order, h = [], self.heading
        while dirs:                                    # nearest turn first, from the last
            d = min(dirs, key=lambda x: (min((x - h) % 4, (h - x) % 4), x))
            dirs.remove(d)
            order.append(d)
            h = d
        self.junction = {'dirs': order, 'hold': None}
        self.log.append(f'[MISSION] after the stairs on {self.tile}: looking '
                        + ', then '.join(DIRS[d][2] for d in order)
                        + ' (the sides read from across the stairs are not trusted) before '
                          'choosing')
        self._junction_next()
        return True

    def _junction_next(self):
        if self.junction and self.junction['dirs']:
            d = self.junction['dirs'].pop(0)
            self.junction['hold'] = None
            self._executor(self.tile, face=d, why='junction look')
            return
        self.junction = None
        self._new(None)

    def _peek_room(self) -> bool:
        """
        Before leaving (one-way stairs, the exit) or giving up: look into a possible room.

        21 Nov (the 3 x 5 curtain course): room B (0, 3), its way in the blocks (1, 3), was seen
        only through its doorway from (2, 3): flat, two walls read, its back wall not; no goal
        ever went there (the tile was seen), the stairs were climbed (one way) and the room was
        never photographed. With the arena known: a tile seen, not stood on, inside the arena,
        with one way in read (reachable, not stairs, not a ladder: no turns on the slats), two
        walls and the rest not read, one of those onto a tile outside the arena (its back wall
        may be the boundary): go to its way in, face it, stand still look_back_s (the room
        finder reads it), then choose again (the photos if it is a room). Once per tile;
        room_looks only; never a tile beside the exit curtain.
        """
        if not self.p.room_looks or self.mode != 'EXPLORE' or self.peek is not None \
                or self._arena() is None:
            return False
        from .rooms import _exit_curtain, _ways
        rooms = set(getattr(self.tm, 'rooms', {})) | set(getattr(self.tm, 'room_candidates', {}))
        arena = self._arena()
        course = self._course_known() if arena is not None else set()
        kind, edge = from_tile_map(self.tm)
        best = None
        for t, info in sorted(self.tm.tiles.items()):
            if t in self.peeked or t in rooms or t in self.room_done or info.visited \
                    or t in self.tm.stairs or info.kind != 'flat' or t == self.start_tile \
                    or (self.tm.module(t) or ('flat',))[0] != 'flat' or self._known_outside(t):
                continue
            if arena is not None and not fits_arena(course | {t}, arena):
                continue
            ways = _ways(self.tm, t)
            walls = [n for n, w in ways if w == 'wall']
            opens = [n for n, w in ways if w == 'open']
            if len(walls) != 2 or len(opens) != 1 or _exit_curtain(self.tm, t) is not None \
                    or not any(w == 'unknown' and not fits_arena(course | {t, n}, arena)
                               for n, w in ways):
                continue
            door = opens[0]
            if door in self.tm.stairs or self._on_ladder(door) or door in rooms:
                continue
            pl = plan(kind, edge, self.tile, self.heading, door, known=list(self.tm.tiles),
                      p=self.p.plan) if door != self.tile else None
            if door != self.tile and pl is None:
                continue
            cost = pl.cost if pl is not None else 0.0
            if best is None or cost < best[0]:
                best = (cost, t, door)
        if best is None:
            return False
        _, t, door = best
        self.peeked.add(t)
        d = [k for k, (du, dv, _) in enumerate(DIRS) if (door[0] + du, door[1] + dv) == t][0]
        self.peek = {'tile': t, 'door': door, 'hold': None}
        self.log.append(f'[MISSION] {t} may be a room (one way in, {door}; its other walls '
                        f'not read): look into it from {door} first')
        self.looking = False
        self._executor(door, face=d, why='room look')
        return True

    def _room_candidate_before_leaving(self) -> bool:
        """
        Nothing left to explore, but a tile reads as a room not yet confirmed: wait for it.

        21 Nov V59: the arc onto (0, 1) read the room (0, 2)'s third wall 0.4 s before the
        mission found nothing left and left through the exit curtain (the map frozen for the
        crossing, the run over on the far side): the room, never confirmed, had no photos.
        Now the robot stands still until the candidate has read as a room for the room
        finder's hold_s (_room_wait_until); then the photos (_look_at_room), or, if it is not
        confirmed, the exit as before. Once per candidate.
        """
        if not self.p.room_looks or self.mode != 'EXPLORE' or self.exit_beyond is not None:
            return False
        t = getattr(self, 'last_t', None)
        if t is None:
            return False
        waited = self.__dict__.setdefault('leave_waited', set())
        for room, (door, t0) in sorted(getattr(self.tm, 'room_candidates', {}).items()):
            if room in self.room_done or room in getattr(self.tm, 'rooms', {}) \
                    or room in waited or door in self.tm.stairs or room in self.tm.stairs \
                    or self._held_for_look(room):
                continue
            waited.add(room)
            self.wait_until = self._room_wait_until(t0, t)
            self.log.append(f'[MISSION] nothing left to explore, but {room} reads as a room '
                            f'(way in {door}), not confirmed yet: waiting up to '
                            f'{self.wait_until - t:.1f} s before leaving')
            return True
        return False

    def _through_exit_curtain(self) -> bool:
        """
        Nothing left to explore: open the exit curtain named by hand and head through it.

        The edge (curtain_last) was a fixed wall while exploring; now it is a curtain
        (TileMap.set_curtain: passable, walked through slowly at its middle, the map frozen)
        and the goal is the tile beyond it. The mission stops there (EXITED, step()).
        """
        if self.exit_beyond is not None:
            return False                      # once
        # Reachable as the executor plans (through edges not read yet too): open edges only
        # (rooms.reachable) refused the curtain whenever the way to it ran through an edge the
        # map had not read, or read as a wall for a moment (C5 490 s: the ladder - floor-tile
        # edge flickered open / wall / open).
        kind, edge = from_tile_map(self.tm)

        def can_reach(t: Tile) -> bool:
            return t == self.tile or plan(kind, edge, self.tile, self.heading, t,
                                          known=list(self.tm.tiles), p=self.p.plan) is not None
        for key in self.exit_curtains:
            a, b = key
            ra, rb = can_reach(a), can_reach(b)
            if ra and rb:
                # Both by unseen ground: the near side is the one the map has seen.
                seen_a, seen_b = a in self.tm.tiles, b in self.tm.tiles
                ra, rb = (seen_a, seen_b) if seen_a != seen_b else (True, True)
            if ra == rb:
                self.log.append(f'[MISSION] exit curtain {key}: '
                                f'{"both sides" if ra else "neither side"} reachable '
                                'from here: not this one')
                continue
            here, beyond = (a, b) if ra else (b, a)
            if self.tm.tile(here).kind not in ('flat', 'unknown'):
                # 17 Nov C6: the lab's floor tile (0, 1) reads 'uneven' on the map, and this
                # refused the curtain. The edge is named by hand: trust the hint, only note the
                # map (22 Nov: the sides may be terrain; the step through then goes in the
                # rugged gait, Executor._curtain_rugged_wait).
                self.log.append(f'[MISSION] exit curtain {key}: the map reads {here} as '
                                f'{self.tm.tile(here).kind}; named by hand: going through')
            self.tm.set_curtain(key)
            self.exit_beyond = beyond
            self.log.append(f'[MISSION] nothing left to explore: through the exit curtain '
                            f'{key} (curtain_last) from {here} to {beyond}, slowly')
            self.looking = False
            self._executor(beyond)
            return True
        return False

    def _executor(self, goal: Tile, face: Optional[int] = None, why: str = 'curtain check',
                  target=None):
        self.ex = Executor(self.tm, self.tile, self.heading, goal, self.p,
                           use_terrain_node=self.use_terrain,
                           blind=self.ex.blind if self.ex else 0,
                           keep_rugged=self.ex.keep_rugged if self.ex else False, face=face,
                           face_why=why)
        self.ex.final_goal = self.mode == 'GOAL' and goal == self.final_goal
        self.ex.floor_fn = self._flat_tile      # floor to step off a ladder onto (votes, level)
        if self.p.curtain_checks:
            self.ex.curtain_sides = self._curtain_sides
            self.ex.curtain_found = self._curtain_found
            self.ex.curtain_floor = self._floor_tile
            self.ex.curtain_target = target

    # -- curtains (21 Nov, the YOLO model; see curtains.py) ----------------------------------

    def _floor_tile(self, t: Tile) -> bool:
        """
        Say if tile t is floor for a curtain check (the robot's side of the wall).

        Identified flat (the identifier's votes over the run), or stood on level, or the start;
        a tile stood on that the map reads flat and the identifier never called a module; with
        no identifier in this run, the map's flat. Never by the class map's 'uneven' alone (the
        low tiles read uneven) nor its 'flat' alone for a tile not stood on.
        """
        if t in self.tm.stairs or self._on_ladder(t):
            return False
        if t in self.level_tiles or t in self.tm.__dict__.get('stood_flat', ()):
            return True
        v = dict(self.kind_votes.get(t, {}))
        m = self.tm.module(t)
        if m:
            v[m[0]] = v.get(m[0], 0) + 1
        flat = v.get('flat', 0)
        mods = sum(v.get(k, 0) for k in self.MODULE_KINDS)
        if flat or mods:
            return flat > mods
        info = self.tm.tile(t)
        if info.kind == 'flat' and (info.visited or t in self.tile_path):
            return True
        return not self.kind_votes and not self.tm.modules and (
            info.kind == 'flat' or (info.visited and info.kind == 'unknown'))

    def _course_known(self) -> Set[Tile]:
        """
        Return the course tiles known for the arena's placements (Mission._course).

        The start and the tiles with two or more walls read. Not every tile stood on (21 Nov
        review, random 3 x 5 seed 12: out through an open exit early, the lab floor walked
        shifted the placements and an interior curtain was taken for the exit): a one-wall tile
        says nothing (a junction inside, or the floor round the course).
        """
        return set(self._course())

    def _placements(self):
        """Return _boxes(), cached for the tick (the curtain rules ask it per wall)."""
        stamp = (getattr(self, 'last_t', None), len(self.tile_path), len(self.tm.tiles),
                 len(self.tm.edges), len(self.outside_tiles))
        c = self.__dict__.get('boxes_cache')
        if c is None or c[0] != stamp:
            c = self.boxes_cache = (stamp, self._boxes())
        return c[1]

    def _boxes(self):
        """
        Return the arena's placements left (boxes i0, i1, j0, j1) round the known course.

        Either way round, anywhere that holds every course tile known (the start's place in it
        is not given); None: no arena (or the course known does not fit one: no limit then).
        """
        arena = self._arena()
        if arena is None:
            return None
        course = self._course_known()
        i = [t[0] for t in course]
        j = [t[1] for t in course]
        boxes = set()
        for a, b in {(arena[0], arena[1]), (arena[1], arena[0])}:
            for i0 in range(max(i) - a + 1, min(i) + 1):
                for j0 in range(max(j) - b + 1, min(j) + 1):
                    boxes.add((i0, i0 + a - 1, j0, j0 + b - 1))
        return sorted(boxes) or None

    @staticmethod
    def _in_boxes(t: Tile, boxes) -> int:
        return sum(1 for i0, i1, j0, j1 in boxes if i0 <= t[0] <= i1 and j0 <= t[1] <= j1)

    def _curtain_sides(self, key, boxes=None, inside: bool = True, rooms_ok: bool = False):
        """
        Return (near, far) if wall `key` may be a curtain into the course, else None.

        curtains.curtain_sides with the mission's floor (_floor_tile), and (arena known) the
        far tile still possibly a course tile: inside at least one placement of the arena
        round the course known (_placements). inside=False: the opposite, a wall on the
        course's boundary (the far tile outside every placement): the end-of-run exit search.
        rooms_ok: a room's walls too (asked from its doorway: the room photos, the targeted
        check of a dead end's back wall; 21 Nov review: the tile before a curtain often reads
        as a room, its side walls and the curtain three walls).
        """
        if self.start_tile in key and key != edge_key(self.start_tile, self.start_ahead):
            # 22 Nov F28, the user: the start tile's walls are never curtains, and no check
            # turns on the start tile (F28: 30 s turning right and left there; the start room,
            # and lab runs with start_room:=false read its side walls from the lidar, not as
            # virtual walls). Only its way out ahead (facing it already: no turn).
            return None
        sides = curtain_sides(self.tm, key, floor=self._floor_tile, rooms_ok=rooms_ok,
                              terrain_ok=not self.p.curtain.flat_only)
        if sides is None:
            return None
        if boxes is None:
            boxes = self._placements()
        if boxes is None:
            return sides if inside else None
        n = self._in_boxes(sides[1], boxes)
        if inside != bool(n) or not self._in_boxes(sides[0], boxes):
            return None
        return sides

    def _curtain_found(self, key, far: Tile, notes: List[str]):
        """Mark a curtain the camera found (confirmed): passable, the far tile drawn flat."""
        boxes = self._placements()
        n_in = None if boxes is None else self._in_boxes(far, boxes)
        out = boxes is not None and not n_in
        self.tm.camera_curtains.add(key)
        drawn = False
        if boxes is not None and 0 < n_in < len(boxes):
            # Possibly inside, possibly the way out (the arena's place not known yet): a wall
            # for the planner until nothing else is left (_open_pending), then inside or exit
            # as the arena says then (course 2 copy: the exit curtain found at 26 s, with
            # (-1, 1) still possibly inside; crossed then, the run explored the lab floor).
            self.tm.close_edge(*key, virtual='curtain_pending')
            self.pending_curtains[key] = far
            notes.append(f'edge {key}: CURTAIN (camera, confirmed); {far} may be inside or '
                         'out: kept for when nothing else is left')
            return
        if out:
            # On the course's boundary (the exit search): the way out, a wall for the planner
            # until _through_exit_curtain takes it (as the exit curtain named by hand); its
            # crossing proves it all the same (camera_curtains).
            self.tm.close_edge(*key, virtual='curtain')
            if key not in self.exit_curtains:
                self.exit_curtains.append(key)
        else:
            self.tm.set_curtain(key)
            drawn = self.tm.draw_flat(far, key)
        notes.append(f'edge {key}: CURTAIN (camera, confirmed), passable'
                     + (f'; {far} drawn flat behind it' if drawn else '')
                     + ('; outside the arena: the exit curtain' if out else ''))

    def _open_pending(self, pinned_only: bool = False) -> bool:
        """
        Open the curtains kept for now (_curtain_found): inside or exit as the arena says.

        Nothing else left: all of them. pinned_only (every goal choice): only those the
        placements have pinned since (the far tile inside every placement, or outside all).
        """
        if not self.pending_curtains:
            return False
        boxes = self._placements()
        opened = False
        for key, far in sorted(self.pending_curtains.items()):
            n = None if boxes is None else self._in_boxes(far, boxes)
            if pinned_only and boxes is not None and 0 < n < len(boxes):
                continue
            del self.pending_curtains[key]
            if boxes is None or self._in_boxes(far, boxes):
                self.tm.set_curtain(key, virtual='')
                drawn = self.tm.draw_flat(far, key)
                self.log.append(f'[MISSION] nothing else left: the curtain {key} leads inside '
                                '(the arena): passable' + (f', {far} drawn flat' if drawn
                                                           else ''))
                opened = True
            else:
                e = self.tm.edges[key]
                e.virtual = 'curtain'
                if key not in self.exit_curtains:
                    self.exit_curtains.append(key)
                self.log.append(f'[MISSION] the curtain {key} leads out of the arena: the exit '
                                'curtain')
        if opened and not pinned_only:
            self._new(None)
            return True
        return False

    def _curtain_goal(self, key, stops, why: str, far=None):
        """Start a targeted round on wall `key`: stand on each stop, facing it, in turn."""
        self.tried.add(key)
        self.targeted_n += 1
        if far is not None:
            self.far_rounds[far] = self.far_rounds.get(far, 0) + 1
        # (frames0: the wall's frames so far; a round with none answered is not counted, R3)
        self.curtain_round = {'key': key, 'stops': list(stops), 'i': 0,
                              'frames0': self.tm.curtain_frames.get(key, 0)}
        here, d = stops[0]
        self.looking = True
        self.log.append(f'[MISSION] {why}: check wall {key} for a curtain from '
                        + ', then '.join(str(t) for t, _ in stops) + f', facing {DIRS[d][2]}')
        self._executor(here, face=d, target=key)

    def _curtain_round_next(self) -> bool:
        """After a targeted stop: the next stop of the round (True), or end the round."""
        cr = self.curtain_round
        if cr is None:
            return False
        key = cr['key']
        e = self.tm.edges.get(key)
        settled = e is None or e.state == 'curtain' or e.fixed or e.checked
        cr['i'] += 1
        # (21 Nov, the detector votes within a call: closer only if this call saw a curtain it
        # could not pin to the wall: 'no wall there', or not at its range)
        closer = self.tm.__dict__.get('curtain_unpinned', {}).pop(key, False)
        if not settled and closer and cr['i'] < len(cr['stops']):
            here, d = cr['stops'][cr['i']]
            self.log.append(f'[MISSION] wall {key}: closer, from {here}')
            self.looking = True
            self._executor(here, face=d, target=key)
            return True
        self.curtain_round = None
        if not settled and self.tm.curtain_frames.get(key, 0) <= cr.get('frames0', 0):
            # 23 Nov curtain review (R3): no frame answered in this round (no photo taken
            # there, the detector silent): it says nothing, not counted; the final round asks
            # once more
            self.log.append(f'[MISSION] wall {key}: no frame answered in this round: not '
                            'counted (once more in the final round)')
            return False
        if not settled:
            n = self.curtain_rounds[key] = self.curtain_rounds.get(key, 0) + 1
            h, f = self.tm.curtain_hits.get(key, 0), self.tm.curtain_frames.get(key, 0)
            if n >= self.p.curtain.rounds_max:
                e.checked = True
                self.log.append(f'[MISSION] wall {key}: {h} hit(s) in {f} frame(s) after {n} '
                                'round(s): no curtain (checked)')
            else:
                self.log.append(f'[MISSION] wall {key}: {h} hit(s) in {f} frame(s): no curtain '
                                'yet (once more at the end if nothing else is left)')
        return False

    def _viewpoints(self, here: Tile, there: Tile, kind, edge, rooms):
        """
        Return [(tile, facing)] to check wall here-there from: ~1.5 m first, then closer.

        The camera is ~25 cm ahead of the body's centre, pitched ~20 deg down: from the near
        tile's centre the curtain is ~0.25 m from the lens and only its bottom shows (21 Nov
        review); the tile before the near one, in line, sees it whole. A room's walls: from
        its doorway only (never into a room).
        """
        d = [k for k, (du, dv, _) in enumerate(DIRS) if (here[0] + du, here[1] + dv) == there]
        d = d[0]
        du, dv, _ = DIRS[d]
        back = (here[0] - du, here[1] - dv)
        if here in rooms:
            door = rooms.get(here) if isinstance(rooms, dict) else None
            door = door or self.tm.__dict__.get('room_candidates', {}).get(here, (None,))[0]
            if door is None:
                return []
            dd = [k for k, (a, b, _) in enumerate(DIRS) if (door[0] + a, door[1] + b) == here]
            # (never from a module: curtain_detect C15 / C16, slips standing on the ladder)
            return [(door, dd[0])] if dd and self._floor_tile(door) else []
        out = []
        info = self.tm.tiles.get(back)
        if (info is not None and back not in rooms and edge(back, here) not in ('wall', 'unknown')
                and self._floor_tile(back)):
            out.append((back, d))
        # (22 Nov, the user: the tile before a curtain may be terrain: from blocks / ramps /
        # props too, as the room photos; never from a ladder or the stairs)
        out += [(here, d)] if self._floor_tile(here) or self._check_on_module(here) else []
        if not out:
            out = self._side_viewpoints(here, there, rooms)
        # (22 Nov, the user: never a turn on the start tile for a curtain check)
        start_h = next((k for k, (a, b, _) in enumerate(DIRS) if (self.start_tile[0] + a,
                        self.start_tile[1] + b) == self.start_ahead), None)
        return [(t, h) for t, h in out if t != self.start_tile or h == start_h]

    def _side_viewpoints(self, here: Tile, there: Tile, rooms):
        """
        Return [(tile, facing)] beside the near tile here, facing it, that see wall here-there.

        23 Nov layout study, class B (run 6): a wall of a ladder / roller tile (no check stands
        on it, and the tile in line behind it not floor) was never checked for a curtain. From
        a floor tile beside here (open to it; not a room, a module, the stairs), facing here:
        the wall's middle ~27 deg off the heading, ~0.9 m from the camera, inside the
        camera's field and range (CurtainParams fov_deg / range_m, as curtains._in_view).
        """
        cp = self.p.curtain
        g = self.tm.grid
        d = [k for k, (du, dv, _) in enumerate(DIRS) if (here[0] + du, here[1] + dv) == there][0]
        mid = g.edge_line(here, d).mean(axis=0)
        out = []
        for h, (du, dv, _) in enumerate(DIRS):
            if h % 2 == d % 2:
                continue                    # (in line: _viewpoints' own; or the far tile)
            s = (here[0] - du, here[1] - dv)        # facing h from s looks at here
            if (s in rooms or s in self.tm.stairs or not self._floor_tile(s)
                    or self.tm.edge(s, here).state != 'open'):
                continue
            c = g.centre(s)
            yaw = grid_heading(g, h)
            x = c[0] + cp.camera_ahead_m * math.cos(yaw)
            y = c[1] + cp.camera_ahead_m * math.sin(yaw)
            rel = math.atan2(mid[1] - y, mid[0] - x) - yaw
            if (abs(math.atan2(math.sin(rel), math.cos(rel))) > math.radians(cp.fov_deg)
                    or math.hypot(mid[0] - x, mid[1] - y) > cp.range_m):
                continue
            out.append((s, h))
        return out

    def _check_on_module(self, t: Tile) -> bool:
        """
        Say if a curtain check may stand on terrain tile t (flat_only off).

        22 Nov, the user: the photos on any terrain. Not the ladder: facing the wall is a turn
        on the slats (never); the stairs and a roller too (22 Nov: any terrain).
        """
        if self.p.curtain.flat_only or self._on_ladder(t):
            return False
        m = (self.tm.module(t) or ('',))[0]
        return m != 'ladder' and (self.tm.tile(t).kind in ('uneven', 'stairs')
                                  or t in self.tm.stairs or bool(m))

    def _curtain_targets(self, inside: bool):
        """
        Return [(rank, key, stops, far)] of walls to go and face for a targeted check.

        inside: walls into the course whose far tile may be inside the arena (or, no arena,
        any) and is not reachable now (21 Nov review: the lidar may see floor under a curtain,
        so the far tile can read flat: unreachable, not unseen); a room's walls from its
        doorway. Ranked: far tile inside every placement first, not seen yet, the cheapest.
        """
        kind, edge = from_tile_map(self.tm)
        boxes = self._placements()
        rooms = dict(getattr(self.tm, 'rooms', {}))
        for r, (door, _) in getattr(self.tm, 'room_candidates', {}).items():
            rooms.setdefault(r, door)
        known = list(self.tm.tiles)

        def reachable(t, key):
            # not through the wall itself (an edge read unknown, or a narrow opening, may be
            # planned through: 'reachable', the explore goal given up there, never checked)
            if t == self.tile:
                return True
            if t in self.skip:
                return False

            def edge_wo(a, b, key=key):
                return 'wall' if edge_key(a, b) == key else edge(a, b)
            carry_attrs(edge_wo, edge)
            return plan(kind, edge_wo, self.tile, self.heading, t, known=known,
                        p=self.p.plan) is not None
        out = []
        for key in list(self.tm.edges):
            if key in self.tried:
                continue
            sides = self._curtain_sides(key, boxes, inside=inside, rooms_ok=True)
            if sides is None:
                continue
            here, there = sides
            if boxes is None and self.tm.curtain_free_asks.get(key, 0) >= 0.5:
                # No arena: every outer wall borders a tile not reached; one a free photo saw
                # without a curtain is not gone back to, as before 21 Nov (random 5 x 4
                # courses: +130-170 s median with a trip to each)
                continue
            if self.far_rounds.get(there, 0) >= self.p.curtain.walls_per_tile:
                continue                    # (a walled-off block: not every wall round it)
            if reachable(there, key):
                continue                    # another way there: nothing to check
            stops = self._viewpoints(here, there, kind, edge, rooms)
            best = None
            best_over = False
            for k, (t, d) in enumerate(stops):
                if t in rooms and t != self.tile:
                    continue
                over = False
                if t == self.tile:
                    cost, h_end = 0.0, self.heading
                else:
                    pl = plan(kind, edge, self.tile, self.heading, t, known=known, p=self.p.plan)
                    if pl is None or any(st.tile not in (t, self.tile) and st.tile in rooms
                                         for st in pl.steps):
                        continue
                    cost = pl.cost
                    h_end = pl.steps[-1].heading if pl.steps else self.heading
                    over = any(st.kind == 'stairs' or st.tile in self.tm.stairs
                               for st in pl.steps)
                # 23 Nov curtain review (R4): the turn to face the wall at the stop counts too
                # (the plan ends on the tile, not facing the wall: a wall behind the robot
                # ranked as 'free' as the one ahead)
                q = min((d - h_end) % 4, (h_end - d) % 4)
                cost += q * (self.p.plan.turn_cost if self._floor_tile(t)
                             else self.p.plan.turn_cost_uneven)
                best, best_over = (cost, stops[k:]), over
                break
            if best is None:
                continue
            certain = boxes is not None and self._in_boxes(there, boxes) == len(boxes)
            # (22 Nov F12, the user: the stairs almost always lead to the exit: the exit search
            # goes back over them only as a last resort)
            back = (not inside and best[0] > 0.0 and best_over)
            out.append(((int(back), 0 if certain else 1, self.tm.tile(there).kind != 'unknown',
                         best[0]), key, best[1], there))
        return sorted(out)

    def _known_outside(self, t: Tile, weak: bool = False) -> bool:
        """
        Tell whether t is outside the course (finish_inside; else False).

        Stood on out of the maze, or outside the arena; `weak`: also a tile not stood on that
        reads as open floor (a 4-way junction inside reads so too before the walls round it
        are read: 21 Nov, all-modules course, (1, -2); weak only for the tiles on the way).
        """
        if not self.p.finish_inside or t == self.start_tile:
            return False
        return (t in self.outside_tiles or (self._arena() is not None and self._is_outside(t))
                or (weak and self._open_floor(t)))

    def _stairs_look(self, again_ok: bool = True):
        """Find the cheapest (cost, tile, from, heading) to face a module / blocked tile."""
        p = self.p
        if not p.stairs_looks or self.tm.stairs or self.n_looks >= p.max_stairs_looks:
            return None
        kind0 = from_tile_map(self.tm)[0]

        def over_flat(end=None):
            return self._over_flat(kind0, end)
        kind = over_flat()
        best = self._look_candidates(kind, over_flat, again=False)
        if best is None and again_ok:
            # Nothing new to look at: look again at what was looked at once, if it is still a
            # module / blocked tile (14 Nov: the view can be wrong once), at a high cost.
            best = self._look_candidates(kind, over_flat, again=True)
        return best

    def _over_flat(self, kind0, end: Optional[Tile] = None):
        """Return a kind function for a look's way: over flat ground (and modules walked)."""
        start = self.tile

        def kind(t):
            # Over flat ground only (13 Nov L4: a look sent the robot back over the ladder,
            # turning on it where it had just slipped twice); turning where it stands is
            # fine, and so is ending on a dead-end module (below).
            k = kind0(t)
            if t in (start, end) or k not in ('uneven', 'stairs'):
                return k
            # 20 Nov (the user; course 3 copy): a module the robot has already walked over
            # (blocks, ramps) may be crossed again to reach a look; never a ladder (no turns
            # on the slats), never stairs. Inside the room beside course 3's stairs the look
            # from (1, 2) was behind the blocks (1, 1): the stairs were never climbed.
            info = self.tm.tiles.get(t)
            if k == 'uneven' and info is not None and info.visited \
                    and (not self._on_ladder(t) or self.redo_look is not None):
                return k
            return 'blocked'
        carry_attrs(kind, kind0)                    # (the rooms off limits too: 22 Nov)
        return kind

    LAST_RESORT_LOOKS = 3           # at most this many last-resort stairs looks per run

    def _stairs_done(self) -> bool:
        """Tell whether the stairs are found or were climbed (no last resort needed)."""
        steps = self.done_steps + (self.ex.done_steps if self.ex is not None else [])
        return bool(self.tm.stairs) or any(s.startswith('CLIMB->') for s in steps)

    def _look_from_ok(self, here: Tile, there: Tile, edge) -> Optional[str]:
        """
        Say why `here` will do for a last-resort stairs look at `there` (None: it won't).

        The tile before the stairs is always flat floor; course 3's is a low tile the map reads
        'uneven' (and, after FAST-LIO trouble, the identifier may never have seen it). A tile
        that may be a module only at a dead end (one way on besides `there`: no turns on a
        module with two ways out, 14 Nov L4n).
        """
        info = self.tm.tiles.get(here)
        if info is None or info.kind == 'blocked' or here in self.tm.stairs \
                or self._on_ladder(here):
            return None
        if self._flat_tile(here):
            return 'flat'
        if here in self.level_tiles:
            return 'stood on level'
        ways = sum(1 for du, dv, _ in DIRS
                   if (here[0] + du, here[1] + dv) != there
                   and edge(here, (here[0] + du, here[1] + dv)) != 'wall')
        if ways > 1:
            return None
        if info.visited and info.kind == 'uneven':
            return 'a module walked over'
        mods = sum(self.kind_votes.get(here, {}).get(k, 0) for k in self.MODULE_KINDS)
        if info.kind == 'uneven' and not mods:
            return 'never identified as a module (a low flat tile?)'
        return None

    def _last_resort_look(self) -> bool:
        """
        Before the run ends with no stairs found or climbed: a stairs look the rules left out.

        21 Nov V50 (and the course-2 fault sims at 35 s): after FAST-LIO's trouble the flat
        tile before the stairs had no identifier votes ('not a flat tile'), or the landing
        past them read 'uneven' (the far-side rule), so every stairs look was skipped and the
        run ended 'nothing left to explore' on the blocks, the stairs never reached. Now, once
        nothing else is left: any 'uneven' / 'blocked' tile not faced head-on along an axis,
        from a reachable tile next to it that is flat, stood on level, a module walked over
        (not a ladder), or 'uneven' but never identified as a module (those two at a dead end
        only); the far side may read anything. Never from or turning on a ladder, never outside
        the course. At most
        LAST_RESORT_LOOKS per run, each tile and axis once.
        """
        if self.mode != 'EXPLORE' or not self.p.stairs_looks or self.stairs_looking is not None \
                or self._stairs_done() or self.last_resort_n >= self.LAST_RESORT_LOOKS:
            return False
        kind0, edge = from_tile_map(self.tm)
        best = None
        for there, info in sorted(self.tm.tiles.items()):
            if info.kind not in ('uneven', 'blocked') or info.visited or self._on_ladder(there) \
                    or self._known_outside(there) or self._beside_start(there):
                continue
            for d, (du, dv, _) in enumerate(DIRS):
                if self.tm.faced_along(there, d) or (there, d % 2) in self.last_resort_done:
                    continue
                here = (there[0] - du, there[1] - dv)
                why = self._look_from_ok(here, there, edge)
                if why is None or self._known_outside(here) or self.tm.edge(here, there).fixed \
                        or self._in_room(here, there, edge) is not None:
                    continue
                pl = plan(self._over_flat(kind0, here), edge, self.tile, self.heading, here,
                          known=list(self.tm.tiles), p=self.p.plan)
                if pl is None or any(st.tile != here and self._known_outside(st.tile, weak=True)
                                     for st in pl.steps) \
                        or any(st.tile not in (here, self.tile)
                               and st.tile in getattr(self.tm, 'rooms', {}) for st in pl.steps) \
                        or any(st.action != 'forward' and self._on_ladder(st.tile)
                               for st in pl.steps):
                    continue
                cost = pl.cost + (0.0 if why == 'flat' else 3.0) \
                    + (self.p.stairs_look_uneven if info.kind == 'uneven' else 0.0)
                if best is None or cost < best[0]:
                    best = (cost, there, here, d, why)
        if best is None:
            return False
        cost, there, here, d, why = best
        self.last_resort_n += 1
        self.last_resort_done.add((there, d % 2))
        self.log.append(f'[MISSION] nothing left and no stairs found: last-resort stairs look '
                        f'at {there} ({self.tm.tile(there).kind}) from {here} ({why})')
        self._start_stairs_look((cost, there, here, d))
        return True

    def _recheck_doubtful(self) -> bool:
        """
        Re-read, once, the walls and blocked tiles read during FAST-LIO trouble (TileMap.doubt).

        21 Nov V50 / V51: walls read right after the clear that followed the jumps (or within
        3 s of one) closed the way to the tile before the stairs; the run ended 'nothing left'
        (after three 'wait 3 s and plan again' in V51). When nothing is left: those still read
        wall / blocked (not fixed, not walked through) are forgotten once, so the map reads them
        again from where the robot is (an unseen tile becomes a goal again); then plan again.
        """
        tm = self.tm
        edges = [k for k in sorted(tm.doubt_edges)
                 if k not in self.rechecked and tm.edges.get(k) is not None
                 and tm.edges[k].state == 'wall' and not tm.edges[k].fixed
                 and k not in tm.passed]
        tiles = [k for k in sorted(tm.doubt_tiles)
                 if k not in self.rechecked and tm.tile(k).kind == 'blocked'
                 and not tm.tile(k).visited and k not in tm.stairs]
        if not edges and not tiles:
            return False
        for k in edges:
            self.rechecked.add(k)
            del tm.edges[k]
            tm.doubt_edges.discard(k)
        for k in tiles:
            self.rechecked.add(k)
            del tm.tiles[k]
            tm.doubt_tiles.discard(k)
            tm.__dict__.get('block_since', {}).pop(k, None)
        what = [f'{a}-{b}' for a, b in edges] + [f'{k} blocked' for k in tiles]
        self.log.append(f'[MISSION] nothing left: {", ".join(what)} read during FAST-LIO trouble: '
                        'read again once, then plan again')
        t = getattr(self, 'last_t', None)
        self.wait_until = (t if t is not None else 0.0) + 1.5
        return True

    def _beside_start(self, t: Tile) -> bool:
        """
        Tell whether tile t is beside or behind the start, or beside the tile ahead of it.

        23 Nov, the user: the start's sides and back are never the stairs (the start is a
        3-walled room, its only way out ahead).
        """
        if self._arena() is None:
            return False                     # (the arena runs only: the lab's and the final)
        st = self.tm.__dict__.get('start_room_tile') or self.start_tile
        ahead = getattr(self, 'start_ahead', None)
        if abs(t[0] - st[0]) + abs(t[1] - st[1]) == 1 and t != ahead:
            return True
        # ... nor the two tiles beside the one ahead of it (23 Nov, the user: (1, 1) and
        # (1, -1); F36 turned on (1, 0) at the start to look at (1, -1))
        if ahead is None:
            return False
        side = (ahead[0] - st[0], ahead[1] - st[1])
        return t in ((ahead[0] + side[1], ahead[1] + side[0]),
                     (ahead[0] - side[1], ahead[1] - side[0]))

    def _look_candidates(self, kind, over_flat, again: bool):
        p = self.p
        edge = from_tile_map(self.tm)[1]
        best = None
        for there, info in self.tm.tiles.items():
            if info.kind not in ('uneven', 'blocked') or info.visited or self._beside_start(there):
                continue
            for d, (du, dv, _) in enumerate(DIRS):
                n_before = self.looked.get((there, d % 2), 0)
                if again:
                    if n_before != 1:
                        continue                  # one second look at most
                elif not self.tm.needs_face(there, d):
                    continue
                here = (there[0] - du, there[1] - dv)
                beyond = (there[0] + du, there[1] + dv)
                # The stairs always have flat ground before and after them: not this way if
                # the far side is a module. (Blocked is allowed: L4 read the tile past course
                # 2's stairs as blocked, the raised landing or the stairs' far half.)
                if self.tm.tile(beyond).kind == 'uneven':
                    continue
                if self._on_ladder(here):
                    # 17 Nov C1: stopped at the ladder's edge, a look at (0, 1) from it turned
                    # the robot on the slats (with a 46 cm centring along them); FAST-LIO was
                    # lost. Never look from a ladder: facing the tile means turning on it.
                    self._note_ladder_skip(there, here, 'from')
                    continue
                if self._known_outside(here) or self._known_outside(there):
                    # 21 Nov (all-modules course seed 1): a look from (0, -3), out through the
                    # exit and round, +70 s; the stairs are inside the course.
                    if here in self.tm.tiles:
                        self._note_look_skip(there, here, 'from', 'outside the course')
                    continue
                why_room = self._in_room(here, there, edge)
                if why_room is not None:
                    self._note_look_skip(there, here, 'from', why_room)
                    continue
                h = self.tm.tile(here)
                # From a flat tile only (17 Nov, the user: the tiles before and after the stairs
                # are always flat; C2 looked from the slope at a dead end, C1 from the ladder).
                # Flat by the identifier's votes over the run (course 2's low tile (1, 2) reads
                # 'uneven' on the map), else by the map. Never turn on a module just to look
                # (14 Nov L4n: two turns on (1, 1), ~33 s, at a wall).
                if not self._flat_tile(here):
                    # (Noted only for a tile seen or stood on: C6 logged ~18 at once, mostly
                    # from tiles outside the course nobody had seen.)
                    if here in self.tm.tiles:
                        self._note_look_skip(there, here, 'from', 'not a flat tile')
                    continue
                end_on = h.kind == 'uneven'          # flat by the identifier, not the map
                # A fixed wall is never stairs: the start room's walls (start_room; 16 Nov
                # K2/B1 spent 7-10 s at the start looking through the course wall). Skipping
                # walls seen solid as well (e91daaa) cost 10 of 100 random courses: the
                # simulated risers read solid, and the stairs behind them were never looked at.
                if self.tm.edge(here, there).fixed:
                    continue                          # (a wall that isn't fixed: risers?)
                pl = plan(over_flat(here) if end_on else kind, edge, self.tile, self.heading,
                          here, known=list(self.tm.tiles), p=p.plan)
                if pl is None:
                    continue
                out = [st.tile for st in pl.steps
                       if st.tile != here and self._known_outside(st.tile, weak=True)]
                if out:
                    self._note_look_skip(there, here, f'over {out[0]} to', 'outside the course')
                    continue
                through = [st.tile for st in pl.steps if st.tile not in (here, self.tile)
                           and st.tile in getattr(self.tm, 'rooms', {})]
                if through:
                    self._note_look_skip(there, here, f'through the room {through[0]} to',
                                         'never into a room for a look')
                    continue
                turn_on = [st.tile for st in pl.steps
                           if st.action != 'forward' and self._on_ladder(st.tile)]
                if turn_on:
                    self._note_ladder_skip(there, here, f'turning on {turn_on[0]} to get to')
                    continue
                cost = pl.cost + p.stairs_look_offset + (p.stairs_look_uneven
                                                         if info.kind == 'uneven' else 0.0)
                if again:
                    cost += p.stairs_relook_cost
                if best is None or cost < best[0]:
                    best = (cost, there, here, d)
        return best

    def _on_ladder(self, t: Tile) -> bool:
        """
        Tell whether the identifier calls tile t a ladder (slats: no turns on it), or did.

        Or a roller (roller_detect, docs/PLAN_roller.md: no turns on it either; planner
        is_no_turn_module). With the roller off there are no 'roller' verdicts.
        """
        return is_no_turn_module(self.tm, t)

    def _note_ladder_skip(self, there: Tile, here: Tile, how: str):
        self._note_look_skip(there, here, how, 'no turns on a ladder')

    def _note_look_skip(self, there: Tile, here: Tile, how: str, why: str):
        if (there, here) not in self.ladder_skips:
            self.ladder_skips.add((there, here))
            self.log.append(f'[MISSION] stairs look at {there} {how} {here}: skipped ({why})')

    MODULE_KINDS = ('ladder', 'blocks', 'ramps', 'stairs', 'roller')

    def _in_room(self, here: Tile, there: Tile, edge) -> Optional[str]:
        """
        Say why a look at `there` may not be taken from inside the room `here` (None: it may).

        21 Nov V58: after the photos of the room (0, 2) from (0, 1) the robot walked into the
        room for a stairs look at (1, 2) beyond its wall. A room has walls on three sides:
        nothing past them is reached through it, so it is never walked into for a look (nor
        does a path to a look go through one). Only a wall that may be the first riser of
        stairs is looked at from inside (course 3 copy: the stairs (0, 2) were found from the
        tile before them, read as a room by their riser): the far side not a module or blocked,
        its edge not a wall (V58's (1, 2)-(2, 2) was). It may be outside the arena: the exit.
        """
        # (22 Nov sim_random35 seed 9: a room candidate too, the room finder's hold not over
        # yet: the stairs look at (2, 1) was taken from inside the room (2, 0))
        rooms = set(getattr(self.tm, 'rooms', {})) | set(getattr(self.tm, 'room_candidates', {}))
        if here not in rooms or here == self.tile:     # (in it already: only a turn there)
            return None
        if there is None:
            return 'inside a room'
        beyond = (2 * there[0] - here[0], 2 * there[1] - here[1])
        # (Not 'beyond outside the arena': course 3's stairs (0, 2) lead out of the 2 x 3
        # arena to the exit (-1, 2); with arena:=2x3 that refused the look, and the stairs were
        # never found or climbed. V58's look is refused by its far wall.)
        if edge(there, beyond) == 'wall' or self.tm.tile(beyond).kind in ('uneven', 'blocked'):
            return 'inside a room: nothing beyond its walls'
        return None

    def _note_level(self, o: ExecObs):
        """Remember the tile the robot stands on if it has stood there level for 1.5 s."""
        tilt = getattr(o, 'tilt_deg', None)
        r = self.ex.routine if self.ex is not None else None
        still = r is None or isinstance(r, Turn)
        if (tilt is None or tilt >= self.p.low_tile_level_deg or not still
                or getattr(o, 'odom_bad', False)):
            self.level_since = None
            return
        here = self.tm.grid.tile_of((o.x, o.y))
        if self.level_since is None or self.level_since[0] != here:
            self.level_since = (here, o.t)
        elif o.t - self.level_since[1] >= 1.5:
            self.level_tiles.add(here)

    def _flat_tile(self, t: Tile) -> bool:
        """
        Say if tile t is flat floor for a stairs look from it.

        The identifier's kinds seen on it over the run (votes, each step, and what it reads
        now): flat if 'flat' won more often than all the module kinds together; with no vote,
        the map (flat, or the visited start / a tile stood on whose kind is unknown).
        """
        v = dict(self.kind_votes.get(t, {}))
        m = self.tm.module(t)
        if m:                                       # what it reads now counts too
            v[m[0]] = v.get(m[0], 0) + 1
        flat = v.get('flat', 0)
        mods = sum(v.get(k, 0) for k in self.MODULE_KINDS)
        if flat and t in self.level_tiles:
            # 21 Nov V50: stood on level and called flat by the identifier: the floor, whatever
            # the map drew there after FAST-LIO's jumps and the height-map clears (a module
            # kind read later from a shifted or half-cleared map must not outvote it)
            return True
        if flat or mods:
            return flat > mods
        if any(t in key for key in self.exit_curtains) and self.tm.tile(t).visited \
                and t not in self.tm.__dict__.get('tilt_marked', set()):
            # 21 Nov V59: on (0, 1) after the arc (never identified, the map reading the low
            # floor 'uneven') the stairs look at (0, 2) was 'not a flat tile', and that look is
            # what had found the room (0, 2) in V58. The exit curtain is named by hand (as
            # _through_exit_curtain trusts it). 22 Nov, the user: the tiles each side of a
            # curtain are not always flat: only one stood on (V59's was) that never tilted
            # the body in the flat gait (WALK tilt stop: tilt_marked).
            return True
        info = self.tm.tile(t)
        # (V24: a tile stood on level that the identifier never called anything: a low flat
        # tile the map reads 'uneven'; a slope tilts the body, a ladder is skipped before this)
        return info.kind == 'flat' or (info.visited and info.kind == 'unknown') or (
            info.visited and info.kind == 'uneven' and t in self.level_tiles)

    def _start_stairs_look(self, look) -> None:
        _, there, here, d = look
        self.n_looks += 1
        self.stairs_looking, self.look_dir, self.look_from = there, d, here
        self.redo_look = None
        self.log.append(f'[MISSION] stairs look: {there} ({self.tm.tile(there).kind}, not seen '
                        f'head-on along this way) from {here}, facing {DIRS[d][2]}')
        self._executor(here, face=d, why='stairs look')

    def _look_for_stairs(self) -> bool:
        look = self._stairs_look()
        if look is None:
            return False
        self._start_stairs_look(look)
        return True

    def _end_stairs_look(self):
        there, self.stairs_looking, self.hold_until = self.stairs_looking, None, None
        found = there in self.tm.stairs
        # Looked (whatever it saw): faced along this axis, not looked at again that way.
        self.tm.faced.setdefault(there, set()).add(self.look_dir % 2)
        key = (there, self.look_dir % 2)
        self.looked[key] = self.looked.get(key, 0) + 1
        self.log.append(f'[MISSION] stairs look at {there}: '
                        + ('stairs' if found else 'no stairs seen'))
        if self.mode == 'GOAL':
            self._executor(self.final_goal)
        else:
            self._new(None)

    def _held_for_look(self, room: Tile) -> bool:
        """
        Tell whether `room` is the viewpoint of the stairs look under way (no photos yet).

        21 Nov (all-modules course): the stairs' riser read as the wall of the landing beside
        them, a 'room' of three walls; its photos put off the stairs look from it, the stairs
        were found late (over the ladder) or never. The look first: stairs found, RoomFinder
        drops the room (a way through); none, the photos after the look.
        """
        return self.stairs_looking is not None and room == getattr(self, 'look_from', None)

    def _pending_room(self, door: Tile) -> Optional[Tile]:
        """Return a room not photographed yet whose way in is this tile (exploring), else None."""
        if not self.p.room_looks or self.mode != 'EXPLORE' or self.room_look is not None:
            return None
        for room, d in sorted(getattr(self.tm, 'rooms', {}).items()):
            if d == door and room not in self.room_done and door not in self.tm.stairs \
                    and room not in self.tm.stairs and not self._held_for_look(room):
                return room
        return None

    # s: a room candidate's wait on its way in lasts until it has read as a room for the room
    # finder's hold_s plus this, and at least ROOM_WAIT_MIN_S from now (21 Nov V52: the wait
    # was 1.7 s, the room confirmed 1.2 s after it ended; the robot turned away and came back,
    # ~6 s; was hold_s + 1 s with no minimum).
    ROOM_WAIT_MARGIN_S = 3.0
    ROOM_WAIT_MIN_S = 3.0

    def _room_wait_until(self, since: float, now: float) -> float:
        """Return when a wait for a room candidate on its way in ends."""
        hold = getattr(self.tm, 'room_hold_s', 3.0)
        return max(since + hold + self.ROOM_WAIT_MARGIN_S, now + self.ROOM_WAIT_MIN_S)

    def _pending_candidate(self, door: Tile):
        """Return (room, since) of an unconfirmed room candidate with this way in, or None."""
        if not self.p.room_looks or self.mode != 'EXPLORE' or self.room_look is not None:
            return None
        for room, (d, t0) in sorted(getattr(self.tm, 'room_candidates', {}).items()):
            if d == door and room not in self.room_done and room not in self.tm.rooms \
                    and door not in self.tm.stairs and room not in self.tm.stairs \
                    and not self._held_for_look(room):
                return room, t0
        return None

    def _start_room_here(self, room: Tile):
        """Start the photos of `room` now, from the tile the robot stands on (its way in)."""
        # 16 Nov F1: the room turned up during a stairs look; on arrival the mission took
        # the room look's end for the stairs look's, and the photos were never taken.
        # The look (or curtain check) is dropped; it is picked again later if needed.
        if self.stairs_looking is not None:
            self.log.append(f'[MISSION] stairs look at {self.stairs_looking}: put off '
                            'for the room photos')
        self.stairs_looking, self.hold_until, self.looking = None, None, False
        self.peek = None
        if self.junction is not None:
            # 21 Nov (the junction suite): the junction look went on after the photos had
            # started and sent the robot off, the photos never taken. Dropped; looked again
            # after the photos if ways are still unread.
            self.log.append(f'[MISSION] junction look at {self.tile}: put off for the room '
                            'photos')
            self.junction = None
            self.junction_done.discard(self.tile)
        self.done_steps += self.ex.done_steps
        self.ex.done_steps = []
        self._look_at_room(only=room)

    def _room_wait_step(self, o: ExecObs) -> Optional[Tuple[Cmd, str]]:
        """On a candidate room's way in: stand until it is confirmed (then the photos) or not."""
        w = self.room_wait
        if w is None:
            return None
        room = self._pending_room(w['door'])
        if room is not None:
            self.room_wait = None
            self.log.append(f'[MISSION] room {room}: confirmed while waiting on {w["door"]}')
            self._start_room_here(room)
            return Cmd(), RUNNING if self.status == RUNNING else self.status
        if self._pending_candidate(w['door']) is not None and o.t < w['until']:
            return Cmd(), RUNNING
        self.room_wait = None
        self.log.append(f'[MISSION] room candidate {w["room"]}: not confirmed on '
                        f'{w["door"]}: carry on')
        if w['ended'] != RUNNING:             # the executor had arrived: what next
            self.done_steps += self.ex.done_steps
            self.ex.done_steps = []
            if self.junction is not None:     # a junction look's turn: the next side
                self._junction_next()
                return Cmd(), RUNNING if self.status == RUNNING else self.status
            self.goals.append((self.ex.goal, w['ended']))
            self._new(None)
        return Cmd(), RUNNING if self.status == RUNNING else self.status

    def _door_look_step(self, o: ExecObs) -> Optional[Tuple[Cmd, str]]:
        """
        Check, while the executor stands in a bumpy tile's way in, whether it is a room.

        Confirmed: the photos from here. A candidate: wait here for it (room_wait), then the
        photos, or the CROSS if it is not confirmed. Either way the tile is not crossed into.
        """
        dw = getattr(self.ex, 'door_wait', None) if self.ex is not None else None
        if dw is None or self.ex.routine is not None:
            return None
        here, t = self.ex.tile, dw[0]
        room = self._pending_room(here)
        if room == t:
            self.ex.door_wait = None
            self.tm.__dict__.setdefault('door_looked', set()).add(t)
            self.log.append(f'[MISSION] room {t}: read as a room from its way in {here}: '
                            'photos from here, not going in')
            self._start_room_here(t)
            return Cmd(), RUNNING if self.status == RUNNING else self.status
        cand = self._pending_candidate(here)
        if cand is not None and cand[0] == t:
            self.ex.door_wait = None
            self.tm.__dict__.setdefault('door_looked', set()).add(t)
            until = self._room_wait_until(cand[1], o.t)
            self.room_wait = {'room': t, 'door': here, 'ended': RUNNING, 'until': until}
            self.log.append(f'[MISSION] room candidate {t}: seen from its way in {here}, '
                            f'waiting up to {until - o.t:.1f} s for it to read as a room')
            return Cmd(), RUNNING
        return None

    def _arm_room_stop(self, o: Optional[ExecObs] = None):
        """
        Stop the running crossing on a room's way in (16 Nov R2, the user).

        The room behind course 2's blocks was found while the robot crossed the blocks towards
        the dead end; the look came only at the next goal, from the dead end, back over the
        blocks. Now a CROSS whose target is the way in stops there (rugged hold at its centre)
        and the photos follow at once.
        """
        r = self.ex.routine if self.ex is not None else None
        if not isinstance(r, Cross) or r.stop_on or self.room_stop is not None:
            return
        door = self.tm.grid.tile_of(np.asarray(r.target))
        room = self._pending_room(door)
        what = 'for its photos'
        if room is None:
            # 18 Nov timing review: a room confirms only after reading as one for hold_s (3 s);
            # at terrain_speed 1.6 the crossing passed its way in first and came back. A
            # candidate's way in stops the crossing too; the confirmation is waited for there.
            cand = self._pending_candidate(door)
            if cand is None:
                return
            room, what = cand[0], 'to wait for it to read as a room'
        if self._on_ladder(door):
            # (V58: on a ladder only the view straight ahead, _room_next: no stop on the slats
            # unless this crossing arrives facing the room)
            after = getattr(self.ex, 'after', None)
            if after is None or (door[0] + DIRS[after.heading][0],
                                 door[1] + DIRS[after.heading][1]) != room:
                return
            # 22 Nov F15: the stop asked 0.28 m past the ladder's centre (0.36 m/s): it stopped
            # there, half off the slats. Past the centre (along the way): no stop on it; the
            # crossing goes on off the ladder, the photos from where it ends.
            if o is not None:
                along = r.errors(o)[0] if hasattr(r, 'errors') else None
                if along is not None and along < -self.p.ladder_late_stop:
                    self.log.append(f'[MISSION] room {room}: {-along:.2f} m past the centre of '
                                    f'the ladder {door} already: no stop on its slats, off it '
                                    'first')
                    return
        r.stop_on = True
        self.ex.keep_rugged = True
        self.room_stop = door
        self.log.append(f'[MISSION] room {room}: stop on {door} (this crossing) {what}')

    def _room_stand_behind(self, room: Tile, door: Tile) -> Optional[Tile]:
        """
        Return the floor tile in line behind a room's way in (a ladder / roller), or None.

        The tile past the way in from the room, open to it (read open, or crossed), floor
        (_floor_tile: not a module, the stairs, a ladder), not a room, inside the course.
        """
        du, dv = room[0] - door[0], room[1] - door[1]
        stand = (door[0] - du, door[1] - dv)
        rooms = getattr(self.tm, 'rooms', {})
        if stand in rooms or stand in self.tm.__dict__.get('room_candidates', {}) \
                or stand in self.tm.stairs or self._on_ladder(stand) \
                or not self._floor_tile(stand) or self._is_outside(stand):
            return None
        k = edge_key(stand, door)
        if self.tm.edge(stand, door).state not in ('open', 'curtain') and k not in self.tm.passed:
            return None
        return stand

    def _look_at_room(self, only: Optional[Tile] = None) -> bool:
        """Start the photos of a room not photographed yet; False if there is none."""
        if not self.p.room_looks:
            return False
        # Nearest way in first (was by tile coordinates: with two rooms, the far one could come
        # first while the robot stood at the other's way in).
        here = self.tile
        for room, door in sorted(getattr(self.tm, 'rooms', {}).items(),
                                 key=lambda rd: (abs(rd[1][0] - here[0]) + abs(rd[1][1] - here[1]),
                                                 rd[0])):
            if room in self.room_done or (only is not None and room != only):
                continue
            stand = self._room_stand_behind(room, door) if self._on_ladder(door) and (
                self.tile != door or room in self.__dict__.get('room_behind', ())) else None
            if stand is not None:
                # 23 Nov layout study, class C (17 rooms in 36 layouts): a room whose way in is
                # a ladder or a roller was never photographed. From the floor tile in line
                # behind its way in, facing through it (the views as from the way in).
                self.room_done.add(room)
                d = [k for k, (du, dv, _) in enumerate(DIRS)
                     if (door[0] + du, door[1] + dv) == room][0]
                self.room_look = {'room': room, 'door': stand, 'd': d, 'k': -1, 'turn': None,
                                  'hold': None, 'base': None, 'module': False, 'ladder': False}
                self.log.append(f'[MISSION] room {room}: its way in {door} is a '
                                f'{"roller" if is_roller(self.tm, door) else "ladder"}: '
                                f'photos from {stand} behind it, facing {DIRS[d][2]} through '
                                f'it, then {self.p.room_side_deg:.0f} deg left and right')
                self._executor(stand, face=None, why='room photos')
                return True
            if self._on_ladder(door) and self.tile != door \
                    and getattr(self.p, 'room_photos_on_ladder', True):
                # 21 Nov V58: the 'room' (0, 1) had its way in on the ladder (1, 1); the robot
                # went back onto the ladder for the photos and turned 151, 33 and 27 deg on the
                # slats. Never onto a ladder just for photos: taken (the view straight ahead
                # only, _room_next) if the robot stands on it on its way somewhere else.
                if (room, door) not in self.ladder_skips:
                    self.ladder_skips.add((room, door))
                    self.log.append(f'[MISSION] room {room}: no photos from here (its way in, '
                                    f'{door}, is a ladder: not onto the slats just for them; '
                                    'taken if the robot stands there facing it)')
                continue
            self.room_done.add(room)
            if room in self.tm.stairs:
                # 19 Nov V2: course 2's stairs on a dead end read as a room; stairs are never
                # photographed as one (RoomFinder drops it on its next update).
                self.log.append(f'[MISSION] room {room}: no photos (it is the stairs)')
                continue
            d = [k for k, (du, dv, _) in enumerate(DIRS)
                 if (door[0] + du, door[1] + dv) == room][0]
            if self._on_ladder(door) and not getattr(self.p, 'room_photos_on_ladder', True):
                # 21 Nov (all-modules course): the landing beside the stairs read as a room
                # with its way in the ladder; the photos meant turns on the slats (V14).
                # room_photos_on_ladder (default on, the user: a room missed costs more; the
                # identifier also calls props a ladder at times) takes them all the same.
                self.log.append(f'[MISSION] room {room}: no photos (its way in, {door}, is a '
                                'ladder: no turns on the slats)')
                continue
            if door in self.tm.stairs or self.tm.tile(door).kind == 'blocked':
                if door not in self.tm.stairs:
                    # 23 Nov F36: (1, -1) read 'blocked' from (1, 0) at first, so the room
                    # (0, -1) was given up; the robot stood on (1, -1) later and never went
                    # back. Not given up: asked again once its way in reads otherwise.
                    self.room_done.discard(room)
                    noted = self.__dict__.get('room_blocked_noted')
                    if noted is None:
                        noted = self.room_blocked_noted = set()
                    if (room, door) in noted:
                        continue
                    noted.add((room, door))
                self.log.append(f'[MISSION] room {room}: no photos (its way in, {door}, is '
                                f'{"stairs" if door in self.tm.stairs else "blocked"})'
                                + ('' if door in self.tm.stairs else ' for now'))
                continue
            # 16 Nov, the user: a room's way in may be terrain (course 2: the blocks). Then the
            # photos are taken standing on the module, in the rugged gait, turning as on a
            # module (turn_uneven); the executor keeps the terrain node as it is between steps.
            on_module = photo_kind(self.tm, door) != 'flat'
            self.room_look = {'room': room, 'door': door, 'd': d, 'k': -1, 'turn': None,
                              'hold': None, 'base': None, 'module': on_module,
                              'ladder': self._on_ladder(door)}
            self.log.append(f'[MISSION] room {room}: photos from {door}'
                            f'{" (terrain: rugged gait)" if on_module else ""}, facing '
                            f'{DIRS[d][2]} (its back wall), then '
                            f'{self.p.room_side_deg:.0f} deg left and right')
            # The views start from the heading it arrived with (no turn to face the room
            # first): 17 Nov F3, ~350 deg of turns on the blocks, then FAST-LIO jumped; on flat
            # too since 18 Nov (the timing review: 270 deg of turns instead of 180); see
            # _room_views.
            self._executor(door, face=None, why='room photos')
            self.ex.stop_on_goal = on_module     # stop on the module, not across it (R1)
            return True
        return False

    # No turn back to the centre after the last photo (18 Nov timing review: 5-9 s per room;
    # the next step turns from where the robot faces, Executor square_up_deg).
    ROOM_VIEWS = (('centre', 0), ('left', 1), ('right', -1))
    LADDER_VIEW_DEG = 35.0      # deg: on a ladder, the one photo if facing the room this close

    def _room_views(self, base: float, yaw: float, suspect: bool):
        """
        Order the views: from the one nearest the robot's heading, turning one way only.

        Facing the room already: centre, left, right (3 x room_side_deg of turns). Arrived
        side-on (no turn to face it first, on a module or on flat): the near side, the centre,
        the far side (135 deg instead of 270 with a face turn and a turn back at 45 deg; 17 Nov
        F3, 18 Nov timing review). No turn back at the end. A tile that may be stairs
        (`suspect`, _room_stairs_check): the centre first, facing it for the step detector
        before any photo (_room_hold).
        """
        off = math.atan2(math.sin(yaw - base), math.cos(yaw - base))
        if suspect or abs(off) <= math.radians(30.0):
            return self.ROOM_VIEWS
        near = 1 if off > 0 else -1
        name = {1: 'left', -1: 'right'}
        return ((name[near], near), ('centre', 0), (name[-near], -near))

    def _room_next(self, o: ExecObs):
        """Room look: on to the next view (turn there, then hold for the photo)."""
        rl = self.room_look
        rl['k'] += 1
        if rl['k'] == 0:
            rl['stairs_check'] = self._room_stairs_check(rl)
            rl['views'] = self._room_views(rl['base'], o.yaw, rl['stairs_check'])
            if rl.get('ladder'):
                # On a ladder (room_photos_on_ladder): never a turn on the slats (V58), so only
                # the view the robot faces now, and only if that is the room (within
                # LADDER_VIEW_DEG of its back wall); no centring either.
                off = abs(math.atan2(math.sin(o.yaw - rl['base']), math.cos(o.yaw - rl['base'])))
                if off > math.radians(self.LADDER_VIEW_DEG):
                    self.log.append(f'[MISSION] room {rl["room"]}: on the ladder {rl["door"]} '
                                    f'facing {math.degrees(off):.0f} deg off the room: no '
                                    'photos (no turns on the slats)')
                    if self._room_stand_behind(rl['room'], rl['door']) is not None:
                        # (23 Nov class C: then from the floor tile behind the ladder)
                        self.__dict__.setdefault('room_behind', set()).add(rl['room'])
                        self.room_done.discard(rl['room'])
                    self._end_room_look('not taken (on a ladder, not facing the room)', o)
                    return
                rl['views'] = (('centre', 0),)
                self.log.append(f'[MISSION] room {rl["room"]}: on the ladder {rl["door"]}: '
                                'the view straight ahead only (no turns on the slats)')
                self._room_hold(o)
                return
        if rl['k'] >= len(rl['views']):
            self._end_room_look('done', o)
            return
        side = rl['views'][rl['k']][1]
        to = rl['base'] + math.radians(self.p.room_side_deg) * side
        # 17 Nov F4: stopped on the blocks 0.44 m short of the way in's centre, and on a module
        # there is no turn to face the room first (the executor's, which centred): the photos
        # were taken from the module's edge. Off its centre by more than room_centre_m: the
        # first view's turn centres first.
        # Before every view, not only the first (21 Nov V48: on the blocks the rugged gait crept
        # from 8 to 13-17 cm off the centre during the stairs check and the views).
        centre = None
        cx, cy = self.tm.grid.centre(rl['door'])
        off = math.hypot(cx - o.x, cy - o.y)
        if off > self.p.room_centre_m:
            centre = (float(cx), float(cy))
            self.log.append(f'[MISSION] room {rl["room"]}: {off:.2f} m off the centre of '
                            f'{rl["door"]}: centre first'
                            + (f' (before the {rl["views"][rl["k"]][0]} view)' if rl['k'] else ''))
        if centre is not None or \
                abs(math.atan2(math.sin(to - o.yaw), math.cos(to - o.yaw))) > math.radians(3.0):
            rugged = rl['module'] and not (self.use_terrain and o.node_state == 'FLAT')
            # Side turns (room_side_deg; 2x it): one phase (a module's 2 phases took ~7 s per
            # 45 deg, course-2 replica)
            tp = replace(self.p.steps.turn_uneven, phases=1) if rugged else self.p.steps.turn_flat
            if centre is not None:
                # centred to within room_centre_m, not the turns' usual 6 cm (on a module too
                # since 21 Nov V48, its centre_time caps it); forward up to 15 cm even with the
                # node's way ahead blocked (the room's props 0.4 m ahead; the doorway is 0.5 m
                # from the centre)
                tol = max(0.03, self.p.room_centre_m - 0.01)
                tp = replace(tp, centre_tol=min(tp.centre_tol, tol), blocked_forward_max=0.15)
            rl['turn'] = Turn(to, tp, centre=centre)
        else:
            self._room_hold(o)

    def _room_hold(self, o: ExecObs):
        rl = self.room_look
        view = rl['views'][rl['k']][0]
        if view is None:                          # back to facing the room: done
            self._room_next(o)
            return
        if view == 'centre' and rl.get('stairs_check') and not rl.get('checked'):
            # 17 Nov F3: course 2's stairs read as a room from the dead end (three walls, one
            # way in) until the step detector sees them. A tile that may be stairs
            # (_room_stairs_check): face it still for stairs_look_s first; stairs found, no
            # photos (_room_step: ruled out), and the mission plans on (the climb).
            rl['checked'] = True
            rl['check_until'] = o.t + self.p.stairs_look_s
            why = ('called stairs before' if rl['room'] in self.stairs_called
                   else 'not seen head-on yet, may be stairs')
            self.log.append(f'[MISSION] room {rl["room"]}: {why}: facing it '
                            f'{self.p.stairs_look_s:.0f} s for the step detector first')
            return
        rl['hold'] = o.t + self.p.room_photo_s
        rl['taken'] = rl.get('taken', 0) + 1
        on_terrain = rl.get('module') and not rl.get('ladder') \
            and rl['door'] not in self.tm.stairs
        if self.p.curtain_checks and (on_terrain or (not rl.get('module')
                                                     and self._floor_tile(rl['door']))):
            # Standing still for the photo anyway: the curtain check of the walls in view too
            # (on floor only: curtain_detect C15, slipped on the ladder standing for a photo).
            # 22 Nov sim_random35 seed 12: the 'room' (2, 1) photographed from the props (1, 1)
            # had the course's only curtain for its back wall; no check from a module, and
            # half the course was never seen. From blocks / ramps / props too (the robot
            # stands still there for the photo all the same), never from a ladder.
            # 18 Nov: with the face turn gone the executor's own CHECK (at the face turn's end)
            # never saw the room's walls, and the mission went back later to check one
            # (random course 5: +79 s).
            walls = candidate_walls(self.tm, o.x, o.y, o.yaw, self.p.curtain,
                                    sides=lambda k: self._curtain_sides(k, rooms_ok=True))
            if walls:
                rl['ccheck'] = CheckCurtain(walls, self.p.curtain, confirm=True,
                                            found=self._curtain_found, tm=self.tm,
                                            sides=lambda k: self._curtain_sides(k, rooms_ok=True))
                rl['ccheck'].start(o)
        self.triggers.append({'reason': 'room_entered', 'view': view,
                              'room': list(rl['room']), 'tile': list(rl['door'])})
        self.log.append(f'[MISSION] room {rl["room"]}: photo {view}')

    def _room_stairs_check(self, rl) -> bool:
        """
        Say if the room under look may be stairs: then faced still stairs_look_s first.

        19 Nov V2: course 2's stairs (0, 2), on a dead end (three walls), read as a room; the
        robot photographed them from (1, 2) (1 s per view, nothing marked) and the mission
        ended with nothing left to explore: the room look had faced the tile, so no stairs look
        was due (and none from (1, 2), a module). Every room tile not ruled out as stairs gets
        the check (V2's (0, 2) read flat on the map at times: the map's kind can't rule it
        out); not one seen head-on along this way already (a stairs look, the way here:
        TileMap.faced), nor once stairs are found elsewhere (one stairs per course, as the
        stairs looks). A tile the identifier called stairs: always (17 Nov F3).
        """
        room = rl['room']
        if room in self.stairs_called:
            return True
        if not self.p.stairs_looks or self.tm.stairs:
            return False
        return not self.tm.faced_along(room, rl['d'])

    def _end_room_look(self, how: str, o: Optional[ExecObs] = None):
        rl, self.room_look, self.room_stop = self.room_look, None, None
        self.log.append(f'[MISSION] room {rl["room"]}: photos {how}')
        if o is not None:
            # The photo turns leave the robot facing another way than the executor's heading
            # (17 Nov F5, 932 s: on a module the look starts side-on and ends facing the room;
            # the mission kept the arrival heading and the next CROSS hid a 90 deg turn in its
            # pre-crossing centring, timed out after 6 s). Plan on from the way it faces.
            rel = o.yaw - self.tm.grid.yaw
            self.heading = int(round(math.atan2(math.sin(rel), math.cos(rel))
                                     / (math.pi / 2))) % 4
            if how == 'done':
                # 18 Nov: the look ends on its last side view, room_side_deg off the room's way
                # (no turn back). Plan on as if facing the room, as before: rounding the yaw
                # changed the next goal's choice (random course 3: another order, +99 s). The
                # first step turns from the real yaw (Turn targets are absolute) or squares up.
                self.heading = rl['d']
        if self.mode == 'GOAL':
            self._executor(self.final_goal)
        else:
            self._new(None)

    def _room_ruled_out(self) -> Optional[str]:
        """Say why the room under look is not one any more (stairs found there...), or None."""
        room = self.room_look['room']
        if room in self.tm.stairs:
            return 'stairs'
        if room not in getattr(self.tm, 'rooms', {}):
            return 'no longer a room'
        return None

    def _room_step(self, o: ExecObs) -> Optional[Tuple[Cmd, str]]:
        """Run the photo part of a room look; None when not in it."""
        rl = self.room_look
        if rl is None or rl['k'] < 0:
            return None
        out = self._room_ruled_out()
        if out is not None and not rl.get('taken'):
            self._end_room_look(f'not taken ({out})', o)     # a turn in place: stops at once
            return Cmd(), RUNNING if self.status == RUNNING else self.status
        if rl.get('check_until') is not None:
            if o.t < rl['check_until']:
                return Cmd(), RUNNING
            rl['check_until'] = None
            # Faced still along this way, as a stairs look would (no stairs look at it later).
            self.tm.faced.setdefault(rl['room'], set()).add(rl['d'] % 2)
            self.log.append(f'[MISSION] room {rl["room"]}: no stairs seen: the photos')
            self._room_hold(o)
            return Cmd(), RUNNING
        if rl['turn'] is not None:
            if rl['turn'].t0 is None:
                # 21 Nov V49: no turn while the body still rocks after the arc / a sidestep
                n = len(self.ex.log)
                wait = self.ex.settle_wait(o, 'the room photo turn')
                self.log += self.ex.log[n:]
                if wait:
                    return Cmd(), RUNNING
            n = len(rl['turn'].log)
            cmd, st = rl['turn'].step(o)
            self.log += rl['turn'].log[n:]
            if st == RUNNING:
                return cmd, RUNNING
            rl['turn'] = None
            if st != DONE:
                self._end_room_look(f'stopped (turn {st})', o)
            else:
                self._room_hold(o)
            return Cmd(), RUNNING if self.status == RUNNING else self.status
        cc = rl.get('ccheck')
        if cc is not None:                    # the curtain check with the photo
            n = len(cc.log)
            _, cst = cc.step(o)
            self.log += cc.log[n:]
            if cst == RUNNING:
                return Cmd(), RUNNING
            for note in cc.apply(self.tm, o.t):
                self.log.append(f'[MISSION] {note}')
            rl['ccheck'] = None
        if rl['hold'] is not None:
            if o.t < rl['hold']:
                return Cmd(), RUNNING
            rl['hold'] = None
        self._room_next(o)
        return Cmd(), RUNNING if self.status == RUNNING else self.status

    def _target_settled(self) -> bool:
        """
        Drop a targeted curtain check whose wall is settled on the way (a free photo found it).

        Between steps only; then the next goal is chosen as after the check.
        """
        ex = self.ex
        key = getattr(ex, 'curtain_target', None)
        if not self.looking or key is None or ex.target_asked or ex.routine is not None:
            return False
        e = self.tm.edges.get(key)
        if e is None or not (e.state == 'curtain' or e.checked or e.fixed):
            return False
        self.log.append(f'[MISSION] wall {key}: settled on the way '
                        f'({"a curtain" if e.state == "curtain" else "checked"}): no need to '
                        'face it')
        self.done_steps += ex.done_steps
        ex.done_steps = []
        self.looking = False
        self.curtain_round = None
        self._new(None)
        return True

    def _faced_well(self, key) -> bool:
        """
        Say if a targeted check faced wall `key` well already (no final round for it).

        23 Nov curtain review (R8): head-on, from close (CurtainParams free_near_m), a frame
        answered and no detection doubted on it (CheckCurtain._faced_well): the final round
        from the same stops says no more.
        """
        d = self.tm.__dict__
        return key in d.get('curtain_faced', ()) and key not in d.get('curtain_doubted', ())

    def _look_for_curtain(self, no_stairs: bool = False) -> bool:
        """
        Nothing reachable left: go and face a wall that may be a curtain into the course.

        Walls (_curtain_targets) to a tile that may be inside the arena (any placement left
        round the course known; no arena: any) and cannot be reached now. A round: from the
        tile before the near one (~1.5 m), then from the near tile, CurtainParams
        .targeted_frames frames each; need_hits hits over the run make the curtain. A wall
        without them is asked once more at the end (a final round, when nothing else is left,
        also for walls a crossing proved a wall fewer than prove_fixed_after times), then
        checked. Walls on the course's boundary are left to the exit search (_exit_search).
        """
        if not self.p.curtain_checks or self.targeted_n >= self.p.curtain.max_targeted \
                or self._detector_down():
            return False
        best = self._curtain_targets(inside=True)
        if not best and not self.final_round and self._placements() is not None:
            self.final_round = True
            again = {k for k in self.tried if self.curtain_rounds.get(k, 0)
                     < self.p.curtain.rounds_max and not self._faced_well(k)}
            back = {k for k in self.tm.not_curtains if self.tm.curtain_proof_fails.get(k, 0)
                    < self.p.curtain.prove_fixed_after}
            self.tried -= again | back
            self.tm.not_curtains -= back
            if again or back:
                self.log.append(f'[MISSION] nothing else left: the curtain checks once more '
                                f'({len(again | back)} wall(s))')
            well = sorted(k for k in self.tried if self._faced_well(k)
                          and self.curtain_rounds.get(k, 0) < self.p.curtain.rounds_max)
            if well:
                self.log.append(f'[MISSION] not again: {", ".join(str(k) for k in well)} '
                                '(faced head-on from close already)')
            best = self._curtain_targets(inside=True)
        if best and (no_stairs or self._steps_climbed()) and self.tm.stairs:
            # 22 Nov F31: 'this side first' went to check (1, 2)-(2, 2) from (2, 2), 14 steps
            # over the stairs (and back): only the checks reached without them. 23 Nov F33:
            # and once climbed, never back down them for a check (the landing read walled on
            # three sides; the check of (2, 1)-(3, 1) from (1, 1) went back over the stairs,
            # stalled on them and pitched the body 37 deg)
            best = [b for b in best if b[2] and self._reached_without_stairs(b[2][0][0])]
        if not best:
            return False
        _, key, stops, there = best[0]
        self._curtain_goal(key, stops, f'no way on to {there}', far=there)
        return True

    def _reached_without_stairs(self, goal) -> bool:
        """Tell whether the robot can walk to tile goal without going over the stairs."""
        kind, edge = from_tile_map(self.tm)
        stairs = set(self.tm.stairs)

        def kind_ns(t, base=kind):
            return 'blocked' if t in stairs else base(t)
        carry_attrs(kind_ns, kind)
        return plan(kind_ns, edge, self.tile, self.heading, goal, known=list(self.tm.tiles),
                    p=self.p.plan) is not None

    def _detector_down(self) -> bool:
        """Tell whether the curtain detector is down now (tile_executor sets detector_down)."""
        if not getattr(self, 'detector_down', False):
            return False
        if not getattr(self, 'down_noted', False):
            self.down_noted = True
            self.log.append('[MISSION] no curtain detector: no walls gone to for a curtain '
                            'check while it is down')
        return True

    def _way_out_known(self) -> bool:
        """Tell whether a way out of the course is known (open, a curtain, or walked)."""
        if self.outside_tiles or self.exit_edge is not None or self.exit_curtains:
            return True
        boxes = self._placements()
        if boxes is None:
            return True
        kind, edge = from_tile_map(self.tm)
        keys = set(self.tm.edges) | set(self.tm.passed)
        for t in self.tm.stairs:
            for du, dv, _ in DIRS:
                keys.add(edge_key(t, (t[0] + du, t[1] + dv)))
        for a, b in keys:
            ia, ib = self._in_boxes(a, boxes), self._in_boxes(b, boxes)
            if bool(ia) == bool(ib):
                continue
            if edge_key(a, b) in self.tm.passed or edge(a, b) in ('open', 'curtain'):
                return True
        return False

    def _exit_search(self) -> bool:
        """
        Nothing left inside and no way out known: look for the exit curtain on the boundary.

        21 Nov (the user: course 2's exit curtain (0, 1)-(-1, 1) is on the boundary; no
        curtain_last in the competition): walls whose far tile is outside every placement of
        the arena (curtains.curtain_sides: floor on the robot's side, not a start-room wall,
        not a room's), nearest first; faced, two frames; a curtain found is the exit curtain
        (_curtain_found), crossed at once (_through_exit_curtain) with the push check, the
        run over on the far side (EXITED). Never with a way out known (an open doorway: course
        3's after the stairs), at most CurtainParams.max_exit_checks walls.
        """
        if not self.p.curtain_checks or self.mode != 'EXPLORE' or self.exit_beyond is not None \
                or self._arena() is None or self._way_out_known() or self._detector_down():
            return False
        n = self.__dict__.get('exit_checks', 0)
        if n >= self.p.curtain.max_exit_checks:
            return False
        best = self._curtain_targets(inside=False)
        if not best and not self.__dict__.get('exit_final'):
            self.exit_final = True              # once more, as the inside's final round
            again = {k for k in self.tried if self.curtain_rounds.get(k, 0)
                     < self.p.curtain.rounds_max and not self._faced_well(k)}
            self.tried -= again
            best = self._curtain_targets(inside=False)
        if best and self._steps_climbed() and self.tm.stairs:
            # (23 Nov F33: never back down the stairs for an exit check either)
            best = [b for b in best if b[2] and self._reached_without_stairs(b[2][0][0])]
        if not best:
            return False
        self.exit_checks = n + 1
        _, key, stops, there = best[0]
        self._curtain_goal(key, stops, 'the inside explored and no way out known: exit '
                                       f'search ({n + 1})')
        return True

    @property
    def goal(self) -> Optional[Tile]:
        return self.ex.goal if self.ex else None

    @property
    def routine(self):
        return self.ex.routine if self.ex else None

    @property
    def keep_rugged(self) -> bool:
        """Return the terrain node's keep_rugged: off once the mission is over."""
        return self.status == RUNNING and self.ex is not None and self.ex.keep_rugged

    @property
    def clear_request(self) -> bool:
        """Take the executor's height-map clear request (True once per request)."""
        if self.ex is not None and self.ex.clear_request:
            self.ex.clear_request = False
            return True
        return False

    @property
    def climb_request(self):
        return self.ex.climb_request if self.status == RUNNING and self.ex else None

    @property
    def climbing(self) -> bool:
        return self.status == RUNNING and self.ex is not None and self.ex.climbing

    def take_ai_request(self):
        """Return the AI gait code to send now ('enter' / 'exit' / 'flat'; AIStairs), or None."""
        return self.ex.take_ai_request() if self.ex is not None else None

    @property
    def ai_on(self) -> bool:
        return self.ex is not None and self.ex.ai_on

    @property
    def ai_climbing(self) -> bool:
        return self.status == RUNNING and self.ex is not None and self.ex.ai_climbing

    def take_ai_crossed(self):
        """Return the landing of an AI climb that crossed with the odometry lost (once)."""
        t, self.tm.ai_crossed = getattr(self.tm, 'ai_crossed', None), None
        return t

    def take_rugged_request(self) -> bool:
        """Take the executor's 'send the rugged gait now' request (SideCross; True once)."""
        return self.status == RUNNING and self.ex is not None and self.ex.take_rugged_request()

    def climb_accepted(self):
        if self.ex is not None:
            self.ex.climb_accepted()

    def climb_result(self, outcome: str, reason: str = ''):
        if self.ex is not None:
            self.ex.climb_result(outcome, reason)

    @property
    def regrid_request(self) -> bool:
        """Take the executor's 're-fit the grid' request (after stairs; True once)."""
        if self.ex is not None and self.ex.regrid_request:
            self.ex.regrid_request = False
            return True
        return False

    @property
    def lane_bias(self) -> float:
        """Return the executor's lane bias for the terrain node (m, + left; 0 outside a CROSS)."""
        return float(getattr(self.ex, 'lane_bias', 0.0)) if self.ex is not None else 0.0

    @property
    def roller_speed_now(self) -> Optional[float]:
        """Return the executor's roller crossing speed for the terrain node now, or None."""
        return getattr(self.ex, 'roller_speed_now', None) if self.ex is not None else None

    @property
    def roller_no_dash(self) -> bool:
        """Return the executor's no-dash flag (a level step before the roller, layout 1555)."""
        return bool(getattr(self.ex, 'roller_no_dash', False)) if self.ex is not None else False

    @property
    def lane_centre(self) -> bool:
        """Return the executor's centre-lane flag for the terrain node (onto a ladder)."""
        return bool(getattr(self.ex, 'lane_centre', False)) if self.ex is not None else False

    @property
    def cross_speed_scale(self) -> float:
        """Return the executor's crossing speed factor (from a low tile onto a ladder)."""
        return float(getattr(self.ex, 'cross_speed_scale', 1.0)) if self.ex is not None else 1.0

    @property
    def level_hint(self) -> bool:
        """Return the executor's level_hint for the terrain node (level on a flat tile, 21 Nov)."""
        return bool(getattr(self.ex, 'level_hint', False)) if self.ex is not None else False

    @property
    def finish_request(self) -> bool:
        """Take the executor's 'terrain node to FLAT' request (True once per request)."""
        if self.ex is not None and self.ex.finish_request:
            self.ex.finish_request = False
            return True
        return False

    @property
    def curtain_request(self):
        cc = self.room_look.get('ccheck') if self.room_look else None
        if cc is not None:
            return cc.request
        return self.ex.curtain_request if self.status == RUNNING and self.ex else None

    def curtain_result(self, detections):
        cc = self.room_look.get('ccheck') if self.room_look else None
        if cc is not None:
            cc.give(detections)
        elif self.ex is not None:
            self.ex.curtain_result(detections)

    def terrain_wanted(self, o: ExecObs) -> bool:
        """Terrain node active (True) or pass-through; active when no mission runs."""
        if self.status != RUNNING or self.ex is None:
            return True
        # Room photos: the executor's step is done (no routine), so it keeps the terrain node
        # as between two steps: pass-through on flat ground, rugged on a module.
        return self.ex.terrain_wanted(o)

    def _past_module(self) -> bool:
        """
        Look past a module the explore goal turned out to be (side_cross).

        Exploring with side_cross: the next unseen tile turned out to be a module right ahead
        of the flat tile the robot stands on. Stopping on it would mean a turn on it to go on
        (15 Nov, course-2 replica: explore never went sideways, it walked onto the ladder and
        turned there). Pick the next unseen tile again, now past the module: the plan then
        goes over it, where SideCross can take the turn on the flat tile (once per tile; with
        ladder_detect only once the tile is known as a ladder).

        21 Nov V58 (course 2): from the slopes (1, 0) the goal was the ladder (1, 1), unseen
        when chosen and identified during the turn on the slopes; the plan ended on the slats
        ('CROSS 1 tile(s) to (1, 1)'), so the arc (arc_from_module), which needs the turn after
        the ladder in the same plan, never ran, and the turn came on the slats. An identified
        ladder is never the end of an explore goal from a module tile either (not the stairs),
        with side_cross or ladder_arc: the plan goes on past it (the arc from the module, or
        the crossing onto it and SideOff off it, ladder_step_off).
        """
        ex, p = self.ex, self.p
        g = ex.goal
        # (Nor during the room photos, a wait for a room, a junction look: 21 Nov, all-modules
        # course seed 1: the goal of the room photos, a props tile identified as a ladder, was
        # dropped here while the look stayed set; on the next arrival, 4 m away, the photos
        # were taken from there.)
        if (self.mode != 'EXPLORE' or not (p.side_cross or p.ladder_arc)
                or ex.routine is not None
                or self.stairs_looking is not None or self.looking or g is None
                or self.peek is not None
                or self.room_look is not None or self.room_wait is not None
                or self.junction is not None
                or g == ex.tile or g in self.past_modules or g in self.tm.stairs
                or abs(g[0] - ex.tile[0]) + abs(g[1] - ex.tile[1]) != 1):
            return False
        kind, _ = from_tile_map(self.tm)        # (the robot's own tile: visited, so flat)
        # From a module tile too (20 Nov V14 / V15, course 2: from the ramp tile the explore goal
        # was the ladder beside it; the robot stopped on it and turned on the slats), with
        # side_from_module; never from the stairs.
        ladder = self._on_ladder(g)
        # (V58: past an identified ladder from any module tile but the stairs)
        here_ok = ('flat', 'uneven') if getattr(p, 'side_from_module', False) or ladder \
            else ('flat',)
        if kind(g) not in (('uneven', 'unknown') if ladder else ('uneven',)) \
                or kind(ex.tile) not in here_ok or ex.tile in self.tm.stairs:
            return False
        if (p.side.cases or kind(ex.tile) == 'uneven' or not p.side_cross) and not ladder:
            return False                    # (from a module, or the arc only: a ladder only)
        self.past_modules.add(g)
        self.log.append(f'[MISSION] explore: {g} is a module, look past it instead')
        self._new(None)
        return True

    def _climb_drives(self) -> bool:
        """Tell whether a stairs climb drives now (from Enter AI on; /climb_stairs)."""
        r = self.ex.routine if self.ex is not None else None
        return (self.climbing or self.ai_climbing
                or (isinstance(r, Climb) and getattr(r, 'phase', None) != 'CENTRE'))

    def _robot_down(self, o: ExecObs, why: str) -> Tuple[Cmd, str]:
        """
        Stop everything: the robot is down (DownWatch). The caller halts the terrain node.

        22 Nov: a turn that does not turn with the body level is 'not responding' (the robot not
        in auto mode, C12 / C13), not 'robot down': its own reason and message.
        """
        reason = 'not responding' if self.down.kind == 'not responding' else 'robot down'
        self.status = FAILED
        self.fail_reason = reason
        self.down_why = why
        r = self.ex.routine
        n = len(self.ex.log)
        self.ex._flush(r)                       # the routine's lines so far
        self.log += self.ex.log[n:]
        self.ex.status, self.ex.fail_reason = FAILED, reason
        head = 'ROBOT NOT RESPONDING' if reason == 'not responding' else 'ROBOT DOWN'
        self.log.append(f'{o.t:7.2f} [MISSION] {head}: {why} (during '
                        f'{r.name if r is not None else "no routine"} on {self.ex.tile}): '
                        'all motion stopped, mission FAILED')
        return Cmd(), FAILED

    def step(self, o: ExecObs) -> Tuple[Cmd, str]:
        """One tick: the robot-down watch, then the mission (_step)."""
        if self.status != RUNNING or self.ex is None:
            return Cmd(), self.status
        if self.p.down.tilt_deg > 0:
            why = self.down.update(o, self.last_wz, self._climb_drives(), v=self.last_v)
            if why is not None:
                return self._robot_down(o, why)
        settle = self.tm.__dict__.get('settle_due')
        if settle is not None:
            settle.add(o)
        cmd, st = self._step(o)
        self.last_wz = cmd.wz
        self.last_v = math.hypot(cmd.vx, cmd.vy)
        return cmd, st

    def _step(self, o: ExecObs) -> Tuple[Cmd, str]:
        self.last_t = o.t
        if self.__dict__.get('t_start') is None:
            self.t_start = o.t                  # (the deadline's clock)
        if getattr(o, 'odom_bad', False) and hasattr(self.tm, 'doubt'):
            # 21 Nov V50: walls / blocked tiles read within 3 s of a FAST-LIO jump are doubted
            # (re-read once before the run gives up: _recheck_doubtful)
            self.tm.doubt(o.t - 3.0, o.t + 3.0)
        if getattr(self, 'wait_until', None) is not None:
            if o.t < self.wait_until:
                return Cmd(), RUNNING
            self.wait_until = None
            self._new(None)
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        for room in getattr(self.tm, 'rooms', {}):
            m = self.tm.module(room)
            if m is not None and m[0] == 'stairs':
                self.stairs_called.add(room)
        for t, m in getattr(self.tm, 'modules', {}).items():
            if m:
                v = self.kind_votes.setdefault(t, {})
                v[m[0]] = v.get(m[0], 0) + 1
        # A ladder's rules (no turns on the slats) kept through a later misread while 'ladder'
        # was the identifier's answer longest (votes: steps seen), not after a single read: 22
        # Nov V58 read the curtain's flat tile (-1, 1) a ladder for 23 s between 28 s and 79 s
        # of flat (kept for the run, no turn there, the curtain behind: no way off).
        seen = self.tm.__dict__.setdefault('ladder_seen', set())
        seen.clear()
        seen.update(t for t, v in self.kind_votes.items()
                    if v.get('ladder', 0) > 0 and v['ladder'] >= max(v.values()))
        if any('roller' in v for v in self.kind_votes.values()):
            # (the roller, roller_detect: kept as the ladder, no turns on it; planner.is_roller)
            rs = self.tm.__dict__.setdefault('roller_seen', set())
            rs.clear()
            rs.update(t for t, v in self.kind_votes.items()
                      if v.get('roller', 0) > 0 and v['roller'] >= max(v.values()))
        self._note_level(o)
        self.ex._update_level_hint(o)   # also while a look or the room photos hold the robot
        faced = self.tm.note_view((o.x, o.y), o.yaw, o.t)
        if faced is not None and self.tm.tile(faced).kind in ('uneven', 'blocked'):
            self.log.append(f'[MAP] {faced} seen head-on from {self.tm.grid.tile_of((o.x, o.y))}')
        if self.junction is not None and self.junction['hold'] is not None:
            if o.t < self.junction['hold']:            # a junction look: still, facing it
                return Cmd(), RUNNING
            self._junction_next()
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if self.peek is not None and self.peek['hold'] is not None:
            pk = self.peek                  # a look into a possible room: still, facing it
            if o.t < pk['hold'] and pk['tile'] not in getattr(self.tm, 'rooms', {}):
                return Cmd(), RUNNING
            self.peek = None
            self.log.append(f'[MISSION] look into {pk["tile"]} from {pk["door"]}: '
                            + ('a room' if pk['tile'] in getattr(self.tm, 'rooms', {})
                               else 'not read as a room'))
            self._new(None)
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if self.hold_until is not None:     # a stairs look: still, facing the tile
            if o.t < self.hold_until and self.stairs_looking not in self.tm.stairs:
                return Cmd(), RUNNING
            self._end_stairs_look()
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        room = self._room_step(o)
        if room is not None:
            return room
        wait = self._room_wait_step(o)
        if wait is not None:
            return wait
        if self._past_module():
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        door = self._door_look_step(o)
        if door is not None:
            return door
        self._arm_room_stop(o)
        if self._target_settled():
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        n_log, n_done = len(self.ex.log), len(self.ex.done_steps)
        cmd, st = self.ex.step(o)
        self.log += self.ex.log[n_log:]
        moved = self.tile != self.ex.tile
        self.tile, self.heading = self.ex.tile, self.ex.heading
        if self.tile_path[-1] != self.tile:
            self.tile_path.append(self.tile)
        if self.exit_beyond is not None and self.tile == self.exit_beyond \
                and (st != RUNNING or self.ex.routine is None):
            # Through the exit curtain: stop here, never explore the hall beyond.
            self.status = EXITED
            self.log.append(f'[MISSION] through the exit curtain, on {self.tile}: stop'
                            if self.exit_curtains else
                            f'[MISSION] back out of the course, on {self.tile}: stop')
            return Cmd(), EXITED
        if st == RUNNING and len(self.ex.done_steps) > n_done:
            # A step just ended on a room's way in (a crossing stopped there, or a walk):
            # the photos now, before going on.
            self.room_stop = None
            room = self._pending_room(self.ex.tile)
            if room is not None:
                self._start_room_here(room)
                return Cmd(), RUNNING
        if (st == RUNNING or (st == ARRIVED and self.stairs_looking is None
                              and self.room_look is None and not self.looking)) \
                and len(self.ex.done_steps) > n_done:
            cand = self._pending_candidate(self.ex.tile)
            if cand is not None:
                room, t0 = cand
                until = self._room_wait_until(t0, o.t)
                self.room_stop = None
                self.room_wait = {'room': room, 'door': self.ex.tile, 'ended': st,
                                  'until': until}
                self.log.append(f'[MISSION] room candidate {room}: on its way in '
                                f'{self.ex.tile}, waiting up to {until - o.t:.1f} s '
                                'for it to read as a room')
                return Cmd(), RUNNING
        if st == RUNNING and len(self.ex.done_steps) > n_done and self._junction_on_the_way():
            return Cmd(), RUNNING
        if st == RUNNING and moved and len(self.ex.done_steps) > n_done \
                and self._out_on_the_way():
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if st == RUNNING:
            return cmd, RUNNING
        self.done_steps += self.ex.done_steps
        for key in self.tm.not_curtains & set(self.exit_curtains):
            self.exit_curtains.remove(key)          # an exit curtain that was a wall
            self.exit_beyond = None
            self.log.append(f'[MISSION] {key}: not the exit curtain after all')
        if self.junction is not None:           # a junction look: not a goal of its own
            self.ex.done_steps = []
            if st == ARRIVED:
                self.junction['hold'] = o.t + max(1.0, self.p.look_back_s)
                return Cmd(), RUNNING
            self._junction_next()               # could not face it: the next side
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if self.peek is not None:               # a look into a possible room
            self.ex.done_steps = []
            if st == ARRIVED:
                self.peek['hold'] = o.t + max(1.0, self.p.look_back_s)
                return Cmd(), RUNNING
            self.peek = None
            self._new(None)
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if self.stairs_looking is not None:     # a stairs look: not a goal of its own
            self.ex.done_steps = []
            if st == ARRIVED:
                self.hold_until = o.t + self.p.stairs_look_s
                return Cmd(), RUNNING
            self._end_stairs_look()
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if self.room_look is not None:      # room photos: not a goal of its own
            self.ex.done_steps = []
            out = self._room_ruled_out()
            if st == ARRIVED and out is not None:
                self._end_room_look(f'not taken ({out})', o)
                return Cmd(), RUNNING if self.status == RUNNING else self.status
            rl = self.room_look
            if st == ARRIVED and self.ex.tile != rl['door']:
                # Never from another tile (21 Nov, all-modules course seed 1: photos of (0, -1)
                # taken from (0, 2)). Dropped; the room is picked again later (once).
                self.log.append(f'[MISSION] room {rl["room"]}: arrived on {self.ex.tile}, not '
                                f'its way in {rl["door"]}: no photos from here')
                if rl['room'] not in self.room_retried:
                    self.room_retried.add(rl['room'])
                    self.room_done.discard(rl['room'])
                self._end_room_look('not taken (not on its way in)')
                return Cmd(), RUNNING if self.status == RUNNING else self.status
            if st == ARRIVED:
                self.room_look['base'] = grid_heading(self.tm.grid, self.room_look['d'])
                self._room_next(o)
                return Cmd(), RUNNING if self.status == RUNNING else self.status
            self._end_room_look(f'not taken (could not reach {self.room_look["door"]}: {st})')
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if self.looking:                    # a curtain check: not a goal of its own
            self.looking = False
            self.ex.done_steps = []
            if self.ex.fail_reason != 'not curtain' and self._curtain_round_next():
                return Cmd(), RUNNING
            if self.mode == 'GOAL':
                self._executor(self.final_goal)
                return Cmd(), RUNNING
            self._new(None)
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        if st == FAILED and self.ex.fail_reason == 'not curtain':
            # The crossing proved the camera wrong (Executor._not_a_curtain): choose again,
            # the goal not given up (it may be reached another way).
            self.ex.done_steps = []
            self.log.append('[MISSION] not a curtain after all: choose again')
            if self.mode == 'GOAL':
                self._executor(self.final_goal)
                return Cmd(), RUNNING
            self.looking = False
            self._new(None)
            return Cmd(), self.status if self.status != RUNNING else RUNNING
        self.goals.append((self.ex.goal, st))
        if self.mode == 'GOAL':
            if st == FAILED and self.ex.fail_reason == 'no way' and (
                    self._look_for_stairs() or self._look_for_curtain()):
                return Cmd(), RUNNING
            self.status = st
            return Cmd(), st
        if st == FAILED and self.ex.fail_reason == 'climb':
            self.status = FAILED
            self.log.append('[MISSION] the climb did not finish: stop')
            return Cmd(), FAILED
        if st == FAILED and self.ex.fail_reason == 'ladder':
            self.status = FAILED
            self.log.append('[MISSION] could not get off the ladder: stop')
            return Cmd(), FAILED
        if st == FAILED and self.ex.fail_reason in ('side', 'arc'):
            # 22 Nov review: a SideCross / SideOff / arc that did not finish leaves the robot on
            # the module (the executor says 'stop'); the mission skipped the goal and planned on
            # from there. Stop, as for the climb and the ladder.
            self.status = FAILED
            self.fail_reason = self.ex.fail_reason
            self.log.append('[MISSION] the '
                            + ('sideways crossing' if self.ex.fail_reason == 'side' else 'arc')
                            + ' did not finish (the robot may be on the module): stop')
            return Cmd(), FAILED
        if st == FAILED and self.ex.fail_reason == 'blind':
            # The map isn't seeing the tiles it walks into: stop, don't try another one.
            self.status = FAILED
            self.log.append('[MISSION] the map is not updating (blind steps): stop exploring')
            return Cmd(), FAILED
        if st == FAILED:
            self.skip.add(self.ex.goal)
        self.ex.done_steps = []
        self._new(None)
        return Cmd(), self.status if self.status != RUNNING else RUNNING


__all__ = ['ARRIVED', 'EXITED', 'EXPLORED', 'feet_on_terrain', 'hand_tile', 'Mission',
           'resume_flat', 'resume_pose', 'resume_terrain']
