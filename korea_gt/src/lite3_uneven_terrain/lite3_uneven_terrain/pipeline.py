"""
Ties map, classifier, planner and state machine together. No ROS imports.

The ROS node only converts messages and calls:
    update_base_pose(), set_map(), add_imu(), set_planner_cmd(), tick()
The simulation tests call exactly the same methods, so what is tested is
what runs on the robot.

Inputs come from the korea_gt stack, nothing is rebuilt here:
    pose   /odom from lite3_launcher's odom_relay: base_link in 'odom', which is
           base_link's own pose when FAST-LIO started (start it standing still on
           level floor, as stack.launch.py says), so 'up' is already gravity.
           Jumps are filtered with lite3_climb's OdomFilter.
    map    lite3_elevation_mapper's GridMap: elevation, variance and step
           layers (see map_input.py)
    IMU    /imu/data roll and pitch, as lite3_climb reads them (tilt_from_imu),
           compared with the standing attitude taken at start-up

The classification is kept twice: live_analysis (this map only), which alone
starts an approach, and analysis (live, with the cells the map forgot near the
robot filled in from TerrainMemory), used for the feet, the zone and walls.
"""

from dataclasses import dataclass, field, replace
import math
import time
from typing import Dict, List, Optional, Tuple

from lite3_climb.descent import OdomFilter
import numpy as np

from .alignment import EntryPlan, plan_entry
from .common import Cmd, State
from .geometry import body_to_world_2d, foot_positions_body, rot2, rot_to_rpy, support_extent
from .imu_monitor import ImuMonitor
from .map_input import MapSnapshot
from .memory import TerrainMemory
from .params import Params, rugged_code_configured
from .state_machine import Observation, StepResult, TerrainStateMachine, ZoneInfo
from .terrain_classifier import (classify, compute_features, corridor_scan,
                                 estimate_ground, feet_report, lane_uneven_s,
                                 min_distance_to_uneven, solid_obstacles, split_runs,
                                 summarize, TerrainAnalysis)


@dataclass
class Corridor:
    start_xy: Tuple[float, float]
    direction: Tuple[float, float]
    length: float
    half_width: float


@dataclass
class TickResult:
    t: float
    state: State
    cmd: Cmd
    gait_request: Optional[str]
    events: List[str]
    awaiting_confirm: bool
    pending: Optional[str]
    data_issues: List[str]
    debug: Dict[str, object]
    plan: Optional[EntryPlan] = None
    corridor: Optional[Corridor] = None
    feet_xy: Optional[np.ndarray] = None
    feet_status: List[str] = field(default_factory=list)
    # False: this node is idle (FLAT or disabled, no planner for idle_release_s)
    # and must not publish /cmd_vel, so lite3_climb's routines can drive.
    publish_cmd: bool = True


class UnevenTerrainPipeline:

    def __init__(self, p: Params):
        self.p = p
        self.map: Optional[MapSnapshot] = None
        self.map_t: Optional[float] = None
        self._map_new = False
        self.imu = ImuMonitor(max_window=max(p.exit_check.imu_window, 1.0) + 1.0,
                              rate_units=p.node.imu_rate_units)
        self.sm = TerrainStateMachine(p, step_mode=p.node.step_mode)
        self.dash_pipe: Optional[Tuple[float, float]] = None   # the roller's pipe (dash)
        self.dash_seen = 0                                     # ... maps seen clear in a row
        self.enabled = p.node.enabled
        self.rugged_ready = rugged_code_configured(p) or p.node.dry_run
        self.feet_body = foot_positions_body(p.robot.foot_x, p.robot.foot_y)
        self.odom_filter = OdomFilter(p.safety.odom_jump_max, p.safety.odom_bad_n,
                                      p.safety.odom_max_speed, p.safety.odom_z_jump_max)
        self._odom_raw: Optional[Tuple[float, float, float]] = None   # last update received
        self._odom_steady: Optional[float] = None    # ran away: steady since
        self._odom_ref: Optional[Tuple[float, float]] = None   # last good pose before it
        self._odom_far_said = False

        self.t_odom_base: Optional[np.ndarray] = None
        self.base_t: Optional[float] = None
        self.odom_rx_t: Optional[float] = None
        self.ground_ref: Optional[float] = None
        self.ground_source = 'none'
        self._ground_from_map = False
        self._last_ground_warn = -math.inf
        self._relevel: Optional[Tuple[float, int]] = None   # (new level, maps in a row)
        # Set by the owner (lite3_tiles, in-process) while the robot stands level on a tile it
        # knows is flat: the relevel then needs ground.relevel_share_hint of the cells around
        # on the new level, not relevel_share (the low floor, 21 Nov; _level_around).
        self.level_hint = False
        # The tip-over abort in pass-through too (21 Nov gait audit, finding 5): the owner
        # (lite3_tiles, in-process) turns it off while a stairs climb drives (the AI gait, or
        # lite3_climb: they watch the body themselves; an abort there is manual mode on the
        # stairs).
        self.tip_watch = True
        self._planner: Optional[Tuple[float, Cmd]] = None
        # analysis: the live classification with unknown cells filled from memory;
        # live_analysis: the live classification alone.
        self.analysis: Optional[TerrainAnalysis] = None
        self.live_analysis: Optional[TerrainAnalysis] = None
        self.memory: Optional[TerrainMemory] = None
        self.last_classify_ms = 0.0
        self.level_rp: Optional[Tuple[float, float]] = None   # standing roll/pitch (deg)
        self._pending_events: List[str] = []
        self._said_stairs_t = -math.inf

    # ------------------------------------------------------------------ inputs
    def update_base_pose(self, t: float, t_odom_base: np.ndarray):
        """t_odom_base: base_link pose in the odom frame (4x4)."""
        pose = np.asarray(t_odom_base, dtype=float)
        self.odom_rx_t = t
        x, y = float(pose[0, 3]), float(pose[1, 3])
        was_bad = self.odom_filter.bad
        last_good = self.odom_filter.last
        ok = self.odom_filter.accept(t, x, y, float(pose[2, 3]))
        if self.odom_filter.bad and not was_bad and last_good is not None:
            self._odom_ref, self._odom_steady = (last_good[1], last_good[2]), None
        if self.odom_filter.bad:
            ok = self._odom_release(t, x, y)
        self._odom_raw = (t, x, y)
        if not ok:
            return                              # jump: keep the last good pose (goes stale)
        if self.level_rp is None:              # standing attitude, once the robot is still
            s = self.imu.stats(t, 1.0)
            if s is not None and s.n >= 20 and s.max_rate_dps <= self.p.node.still_max_rate_dps:
                self.level_rp = (s.mean_roll_deg, s.mean_pitch_deg)
        self.t_odom_base = pose
        self.base_t = t
        if self.ground_ref is None:
            self.ground_ref = float(pose[2, 3]) - (self.p.ground.guess_base_height
                                                   or self.p.robot.nominal_base_height)
            self.ground_source = 'base_height'

    def _odom_release(self, t: float, x: float, y: float) -> bool:
        """
        Odometry ran away (the filter's latch): carry on once it is steady again.

        Steady: every update within odom_jump_max of the one before (0.3 s apart at most), for
        odom_release_s, while this node holds the robot still, and within odom_release_max_m
        of the last good pose (further: settled somewhere wrong). Then the pose is the reference
        again, the filter starts afresh and the remembered terrain is dropped (it was drawn
        with the old pose). Returns whether this pose is taken.
        """
        s = self.p.safety
        prev = self._odom_raw
        steady = (prev is not None and t - prev[0] <= 0.3
                  and math.hypot(x - prev[1], y - prev[2]) <= s.odom_jump_max)
        if not steady or s.odom_release_s <= 0.0:
            self._odom_steady = None
            return False
        if self._odom_steady is None:
            self._odom_steady = t
            return False
        if t - self._odom_steady < s.odom_release_s:
            return False
        ref = self._odom_ref
        shift = math.hypot(x - ref[0], y - ref[1]) if ref is not None else 0.0
        if shift > s.odom_release_max_m:
            if not self._odom_far_said:
                self._odom_far_said = True
                self._pending_events.append(
                    f'[ODOM] steady again but {shift:.1f} m from the last good pose (more '
                    f'than {s.odom_release_max_m:.1f} m): still holding; restart the stack')
            return False
        self._pending_events.append(f'[ODOM] steady again for {t - self._odom_steady:.1f} s: '
                                    f'carry on (pose shifted by {shift * 100:.0f} cm)')
        self.odom_filter = OdomFilter(s.odom_jump_max, s.odom_bad_n, s.odom_max_speed,
                                      s.odom_z_jump_max)
        self.odom_filter.accept(t, x, y)
        self._odom_steady = self._odom_ref = None
        self._odom_far_said = False
        self.reset_memory()
        return True

    def set_map(self, t: float, snapshot: MapSnapshot):
        """Take a new elevation map from lite3_elevation_mapper."""
        self.map = snapshot
        self.map_t = t
        self._map_new = True

    def add_imu(self, t: float, roll: float, pitch: float,
                wx: float = 0.0, wy: float = 0.0, wz: float = 0.0):
        self.imu.add(t, roll, pitch, wx, wy, wz)

    def set_planner_cmd(self, t: float, cmd: Cmd):
        self._planner = (t, cmd)

    def reset_odometry_filter(self):
        """After ~/reset: forget a FAST-LIO runaway (restart the stack first)."""
        self.odom_filter = OdomFilter(self.p.safety.odom_jump_max, self.p.safety.odom_bad_n,
                                      self.p.safety.odom_max_speed,
                                      self.p.safety.odom_z_jump_max)
        self._odom_steady = self._odom_ref = None

    # -------------------------------------------------------------------- tick
    def tick(self, t: float) -> TickResult:
        p = self.p
        issues: List[str] = []
        events: List[str] = self._pending_events
        self._pending_events = []
        events.extend(f'[ODOM] {e}' for _, e in self.odom_filter.events)
        self.odom_filter.events = []
        odom_ok = self.base_t is not None and t - self.base_t <= p.safety.odom_timeout
        if self.odom_filter.bad:
            odom_ok = False
            issues.append('odometry keeps jumping (FAST-LIO lost?): restart the stack with '
                          'the robot standing still, then call ~/reset')
        elif self.odom_filter.rejected:
            odom_ok = False
            issues.append(f'odometry jumped: {len(self.odom_filter.rejected)} update(s) ignored')
        elif not odom_ok:
            issues.append('odometry stale' if self.base_t is not None else 'no odometry yet')
        map_ok = self.map_t is not None and t - self.map_t <= p.safety.map_timeout
        if not map_ok:
            issues.append('elevation map stale (is lite3_elevation_mapper running?)'
                          if self.map_t is not None else 'no elevation map yet')
        imu_last = self.imu.last_time()
        if imu_last is None or t - imu_last > p.safety.imu_timeout:
            issues.append('imu stale (exit check falls back to geometry + timeout)')
        planner = None
        if self._planner is not None and t - self._planner[0] <= p.crossing.planner_timeout:
            planner = self._planner[1]
        planner_age = math.inf if self._planner is None else t - self._planner[0]
        idle = planner is None and planner_age > p.node.idle_release_s

        if not self.enabled:
            # Pass-through, but keep classifying the map: the class map (~/class_map) stays
            # live for whoever uses it (lite3_tiles' tile map, which disables this node
            # outside its CROSS steps so it only crosses the modules the plan chose).
            if self.t_odom_base is not None and self.map is not None and (
                    self.analysis is None or self._map_new):
                x, y, z = (float(v) for v in self.t_odom_base[:3, 3])
                self._classify(t, x, y, z, events)
            cmd = planner if planner is not None else Cmd.zero()
            if self.tip_watch and planner is not None and self.sm.state != State.ABORTED:
                # 21 Nov gait audit (finding 5): in pass-through the state machine never steps,
                # so its tip-over abort never ran for the planner's WALK / TURN: V42 walked onto
                # the ladder in the flat gait, and the +35.5 deg abort only fired once the stop
                # made the node active. The same check here (pitch / roll limits -> ABORTED,
                # manual mode), whenever the planner drives through this node.
                tilt = self._tilt(t)
                if tilt is not None:
                    obs = Observation(t=t, planner_cmd=planner, tilt_deg=tilt)
                    why = self.sm._tipping(obs)
                    if why:
                        self.sm._go(State.ABORTED, f'{why} (pass-through)', obs, events)
            if self.sm.state == State.ABORTED:      # halted / aborted: nothing passes through
                cmd = Cmd.zero()
            events.extend(self.sm._halt_events)
            self.sm._halt_events = []
            s = p.safety
            return TickResult(t=t, state=self.sm.state,
                              cmd=cmd.clamped(s.max_vx, s.max_vy, s.max_wz),
                              gait_request=None, events=events, awaiting_confirm=False,
                              pending=None, data_issues=issues,
                              debug={'enabled': False, 'state': self.sm.state.value},
                              publish_cmd=not idle)

        obs = Observation(t=t, data_ok=odom_ok and map_ok, data_issues=tuple(issues),
                          planner_cmd=planner, rugged_ready=self.rugged_ready)
        corridor = None
        feet_xy = None
        feet_status: List[str] = []
        debug: Dict[str, object] = {}

        if self.t_odom_base is not None and self.map is not None:
            x, y, z = (float(v) for v in self.t_odom_base[:3, 3])
            _, _, yaw = rot_to_rpy(self.t_odom_base[:3, :3])
            obs.robot_xy, obs.robot_yaw = (x, y), yaw
            geom = self.map.geometry

            if self.analysis is None or self._map_new:
                self._classify(t, x, y, z, events)
            a = self.analysis               # live + memory: feet, zone, walls
            live = self.live_analysis       # live only: what starts an approach

            feet_xy = body_to_world_2d(x, y, yaw, self.feet_body)
            rep = feet_report(a, geom, feet_xy, p.robot.foot_radius + geom.resolution)
            feet_status = rep.status
            obs.feet = tuple(rep.status)
            obs.feet_min_dist = min_distance_to_uneven(a, geom, feet_xy, 1.0)

            d_world = self._travel_direction(planner, yaw)
            if d_world is not None:
                d_body = rot2(yaw).T @ d_world
                lead, half = support_extent(self.feet_body, d_body)
                start = np.array([x, y]) + d_world * lead
                hw = half + p.robot.foot_radius + p.trigger.corridor_margin
                corridor = Corridor((float(start[0]), float(start[1])),
                                    (float(d_world[0]), float(d_world[1])),
                                    p.trigger.lookahead, hw)
                hit = corridor_scan(live, geom, start, d_world, p.trigger.lookahead, hw)
                if hit is not None:
                    obs.uneven_ahead = hit.distance
                    if self.sm.state in (State.FLAT, State.APPROACH):
                        obs.plan = plan_entry(live, geom, hit.label, hit.xy, (x, y), d_world,
                                              p.robot, p.align,
                                              foot_z=self._foot_height(feet_xy),
                                              prefer_xy=self._locked_entry())
                    debug['hit'] = {'distance': round(hit.distance, 3),
                                    'xy': [round(hit.xy[0], 3), round(hit.xy[1], 3)],
                                    'label': hit.label,
                                    'region_cells': live.region_sizes.get(hit.label),
                                    'region_max_h': round(
                                        live.region_max_height.get(hit.label, 0.0), 3),
                                    'region_h': round(
                                        live.region_height.get(hit.label, 0.0), 3)}
                if live.stairs and self.sm.state == State.FLAT:
                    near = corridor_scan(live, geom, start, d_world, p.trigger.lookahead, hw,
                                         eligible_only=False)
                    if near is not None and near.label in live.stairs:
                        self._say_stairs(t, near.distance, events)
                        debug['stairs_ahead'] = round(near.distance, 3)
            if self.sm.state not in (State.CROSSING, State.EXIT_CONFIRM):
                self.dash_pipe, self.dash_seen = None, 0
            if self.sm.state in (State.CROSSING, State.EXIT_CONFIRM):
                if p.crossing.dash:
                    obs.pipe_ahead = self._pipe_ahead(a, geom, x, y, yaw)
                    debug['pipe_ahead'] = (None if obs.pipe_ahead is None
                                           else round(obs.pipe_ahead, 3))
                tl = self._tilt(t) if p.crossing.dash else None
                self.dash_tilted = (tl is not None and max(abs(tl[0]), abs(tl[1]))
                                    > p.crossing.dash_wall_tilt_deg)
                obs.wall_ahead = self._wall_ahead(a, geom, x, y, yaw)
                if p.crossing.dash:
                    self._dash_track(obs, x, y, yaw, events)
                    if self.dash_pipe is not None:
                        rp = p.robot
                        back = rp.foot_x + rp.foot_radius
                        rear = (x - back * math.cos(yaw), y - back * math.sin(yaw))
                        past = ((rear[0] - self.dash_pipe[0]) * math.cos(yaw)
                                + (rear[1] - self.dash_pipe[1]) * math.sin(yaw))
                        obs.pipe_cleared = past > p.crossing.dash_clear_m
                obs.side_gap = self._side_gap(a, geom, x, y, yaw)
                debug['wall_ahead'] = (None if obs.wall_ahead is None
                                       else round(obs.wall_ahead, 3))
                if obs.side_gap is not None:
                    debug['side_gap'] = [None if not math.isfinite(v) else round(v, 3)
                                         for v in obs.side_gap]
            line = self.sm.crossing_line()
            if line is not None:
                obs.zone = self._zone(a, geom, (x, y), yaw, line)
                zn = obs.zone
                debug['zone'] = {'base_s': round(zn.base_s, 3), 'rear_s': round(zn.rear_s, 3),
                                 'lateral_error': round(zn.lateral_error, 3),
                                 'run': None if zn.run is None else [round(v, 3) for v in zn.run],
                                 'past_mid': zn.past_mid, 'blocked': zn.blocked,
                                 'why': zn.why}
            debug.update({'pose': [round(x, 3), round(y, 3), round(z, 3),
                                   round(math.degrees(yaw), 1)],
                          'map': summarize(a), 'ground_source': self.ground_source,
                          'memory_cells': (self.memory.remembered_cells(t)
                                           if self.memory is not None else 0)})

        # The IMU does not need the map: the body-tilt trigger still works without one.
        obs.imu_exit = self._relative(self.imu.stats(t, p.exit_check.imu_window))
        obs.imu_settle = self.imu.stats(t, 0.5)
        obs.body_tilt_deg = self._body_tilt(t)
        obs.tilt_deg = self._tilt(t)
        if obs.tilt_deg is not None:
            debug['tilt'] = [round(v, 1) for v in obs.tilt_deg]
        res: StepResult = self.sm.step(obs)
        events.extend(res.events)
        debug.update({
            't': round(t, 3),
            'state': res.state.value,
            'cmd': [round(v, 3) for v in res.cmd.as_tuple()],
            'planner': [round(v, 3) for v in planner.as_tuple()] if planner else None,
            'uneven_ahead': None if obs.uneven_ahead is None else round(obs.uneven_ahead, 3),
            'feet': list(obs.feet),
            'feet_min_dist': (None if obs.feet_min_dist is None
                              else round(obs.feet_min_dist, 3)),
            'plan_now': obs.plan.describe() if obs.plan else None,
            'imu_exit': obs.imu_exit.describe() if obs.imu_exit else None,
            'issues': issues,
            'classify_ms': round(self.last_classify_ms, 1),
            'awaiting_confirm': res.awaiting_confirm,
            'pending': res.pending,
            'sm': res.info,
        })
        owner = (res.state != State.FLAT or res.awaiting_confirm or not idle
                 or res.gait_request is not None)
        return TickResult(t=t, state=res.state, cmd=res.cmd, gait_request=res.gait_request,
                          events=events, awaiting_confirm=res.awaiting_confirm,
                          pending=res.pending, data_issues=issues, debug=debug,
                          plan=self.sm.locked_plan or obs.plan, corridor=corridor,
                          feet_xy=feet_xy, feet_status=feet_status, publish_cmd=owner)

    # ----------------------------------------------------------------- helpers
    def _relative(self, s):
        """IMU stats with the standing roll / pitch taken off (mounting offset)."""
        if s is None or self.level_rp is None:
            return s
        return replace(s, mean_roll_deg=s.mean_roll_deg - self.level_rp[0],
                       mean_pitch_deg=s.mean_pitch_deg - self.level_rp[1])

    def _locked_entry(self):
        plan = self.sm.locked_plan
        return plan.entry_xy if plan is not None and self.sm.state == State.APPROACH else None

    def _foot_height(self, feet_xy) -> float:
        """Median mapped height under the front feet, else the floor estimate."""
        a = self.analysis
        geom = self.map.geometry
        raw = a.features.raw if a.features.raw is not None else a.features.elev
        ix, iy, ok = geom.world_to_index(np.asarray(feet_xy[:2]))
        vals = raw[ix[ok], iy[ok]] if ok.any() else np.zeros(0)
        vals = vals[~np.isnan(vals)]
        return float(np.median(vals)) if len(vals) else a.ground_ref

    def _zone(self, a: TerrainAnalysis, geom, xy, yaw: float, line) -> ZoneInfo:
        """
        Where the robot is on the crossing line, from the map and odometry.

        blocked: eligible uneven cells in the lane anywhere from exit_margin
        behind the rear feet to merge_gap ahead of the front feet. So the robot
        leaves rugged only once the rear feet are past the far edge AND no next
        module starts within merge_gap.
        """
        c, rp = self.p.crossing, self.p.robot
        origin, heading = line
        d = np.array([math.cos(heading), math.sin(heading)])
        pv = np.array([-d[1], d[0]])
        rel = np.asarray(xy, dtype=float) - np.asarray(origin, dtype=float)
        base_s, lat = float(rel @ d), float(rel @ pv)
        # Feet along the line (the body may be turned a little).
        f = rot2(yaw) @ self.feet_body.T
        along = f.T @ d
        rear_s = base_s + float(along.min()) - rp.foot_radius
        front_s = base_s + float(along.max()) + rp.foot_radius
        half = rp.foot_y + rp.foot_radius + c.lane_margin
        # The lane line follows the robot sideways, so the zone is read under it.
        lane_origin = np.asarray(origin, dtype=float) + lat * pv
        s_vals = lane_uneven_s(a, geom, lane_origin, heading, half,
                               rear_s - c.exit_margin - 0.6, front_s + c.merge_gap)
        ahead = s_vals[s_vals >= rear_s - c.exit_margin]
        behind = s_vals[s_vals < rear_s - c.exit_margin]
        passed_end = float(behind.max()) if len(behind) else None
        blocked = len(ahead) > 0
        why = ''
        if blocked:
            nearest = float(ahead.min())
            if nearest > front_s:
                why = (f'next module {nearest - front_s:.2f} m ahead of the front feet '
                       f'(< merge_gap {c.merge_gap:.2f} m): staying rugged')
            else:
                why = (f'uneven cells in the lane up to {float(ahead.max()) - rear_s:+.2f} m '
                       'from the rear feet')
        run = None
        past_mid = False
        for r0, r1 in split_runs(s_vals, c.module_gap):
            if r1 >= rear_s - c.exit_margin:
                run = (r0, r1)
                break
        if run is not None:
            past_mid = rear_s >= run[0] and base_s >= 0.5 * (run[0] + run[1])
        return ZoneInfo(base_s=base_s, rear_s=rear_s, front_s=front_s, lateral_error=lat,
                        blocked=blocked, why=why, run=run, past_mid=past_mid,
                        passed_end=passed_end)

    def _wall_ahead(self, a: TerrainAnalysis, geom, x: float, y: float,
                    yaw: float) -> Optional[float]:
        """
        Distance from the front feet to an obstacle in the body's path (None: clear).

        Only solid obstacle cells count (solid_obstacles: tall or deep, or
        remembered), and the distance is that of the wall_min_cells-th nearest
        one: on the manual_2 bag (6 Nov) single tall cells inside the modules (a
        leg in view, a blip) and floor cells flagged only for a steep edge kept
        stopping the walk over the wedges and blocks, while a real wall is a line
        of dozens of cells.
        """
        c, rp = self.p.crossing, self.p.robot
        d = np.array([math.cos(yaw), math.sin(yaw)])
        pv = np.array([-d[1], d[0]])
        start = np.array([x, y]) + d * (rp.foot_x + rp.foot_radius)
        half = rp.body_width / 2.0 + c.wall_clearance + geom.resolution / 2.0
        reach = c.wall_lookahead + half + geom.resolution
        r_cells = int(np.ceil(reach / geom.resolution)) + 1
        cx, cy, _ = geom.world_to_index(start)
        x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
        y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
        if x0 >= x1 or y0 >= y1:
            return None
        solid = solid_obstacles(a)[x0:x1, y0:y1]
        f = a.features
        raw = None if f is None else (f.raw if f.raw is not None else f.elev)
        if raw is not None:
            # On a module: a step onto the next one is no wall (see crossing.wall_min_height).
            h = raw[x0:x1, y0:y1]
            with np.errstate(invalid='ignore'):
                low = ((h >= a.ground_ref + self.p.height_map.obstacle_min_height)
                       & (h < a.ground_ref + c.wall_min_height))
            solid = solid & ~low
        idx = np.argwhere(solid)
        if len(idx) == 0:
            return None
        rel = geom.index_to_world(idx[:, 0] + x0, idx[:, 1] + y0) - start
        s, lat = rel @ d, rel @ pv
        if c.dash and self.dash_pipe is not None:
            # the roller's pipe, once confirmed (_dash_track), is no wall (crossing.dash_pipe_band)
            sp = float((np.asarray(self.dash_pipe) - start) @ d)
            keep = (s < sp - c.dash_pipe_before) | (s > sp + c.dash_pipe_band)
            s, lat = s[keep], lat[keep]
        # In front of the middle of the body only: posts beside the path are for
        # _side_gap (terrain_3, 6 Nov: a doorway's posts stopped the walk-in).
        core = min(half, c.wall_core_half_width)
        s = np.sort(s[(s >= -geom.resolution) & (s <= c.wall_lookahead) & (np.abs(lat) <= core)])
        n = c.wall_min_cells
        if c.dash and getattr(self.sm, 'dash_phase', None) == 'go' \
                and getattr(self, 'dash_tilted', False):
            n = max(n, c.dash_wall_min_cells)     # (on the pipe: stray cells are no wall, R6l)
        if len(s) < n:
            return None
        return max(0.0, float(s[n - 1]))

    def _pipe_ahead(self, a: TerrainAnalysis, geom, x: float, y: float,
                    yaw: float) -> Optional[float]:
        """
        Distance from the front feet to the roller's pipe ahead (crossing.dash; None: unseen).

        The nearest of the cells at least dash_height over the floor in front of the middle of
        the body (wall_core_half_width), the wall_min_cells-th nearest one, from 10 cm behind
        the front feet (over the pipe already: negative) to dash_lookahead ahead. 22 Nov R6c /
        R6e: the pipe (~21 cm over the floor) was in the map from 0.9 m away until the feet
        reached it.
        """
        c, rp = self.p.crossing, self.p.robot
        f = a.features
        raw = None if f is None else (f.raw if f.raw is not None else f.elev)
        if raw is None:
            return None
        d = np.array([math.cos(yaw), math.sin(yaw)])
        pv = np.array([-d[1], d[0]])
        start = np.array([x, y]) + d * (rp.foot_x + rp.foot_radius)
        reach = c.dash_lookahead + c.wall_core_half_width + geom.resolution
        r_cells = int(np.ceil(reach / geom.resolution)) + 1
        cx, cy, _ = geom.world_to_index(start)
        x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
        y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
        if x0 >= x1 or y0 >= y1:
            return None
        h = raw[x0:x1, y0:y1]
        with np.errstate(invalid='ignore'):
            tall = np.isfinite(h) & (h >= a.ground_ref + c.dash_height)
        idx = np.argwhere(tall)
        if len(idx) == 0:
            return None
        rel = geom.index_to_world(idx[:, 0] + x0, idx[:, 1] + y0) - start
        s, lat = rel @ d, rel @ pv
        hh = h[idx[:, 0], idx[:, 1]] - a.ground_ref
        inside = (s >= -0.10) & (s <= c.dash_lookahead) & (np.abs(lat) <= c.wall_core_half_width)
        s, hh = s[inside], hh[inside]
        under = hh < c.dash_pipe_max
        if c.dash_top_band > 0.0 and under.sum() >= c.wall_min_cells:
            # (the pipe's top, not a raised base's edge: R6r) - of the nearest cluster only (its
            # first 0.5 m), 85th percentile: a few stray taller cells, or a block / wall foot
            # further on, don't take it (22 Nov review: the pipe 0.5 m ahead lost to cells 1 m on)
            s0 = float(np.min(s[under]))
            near_c = under & (s <= s0 + 0.50)
            top = float(np.percentile(hh[near_c], 85))
            under &= near_c & (hh >= top - c.dash_top_band)
        low = np.sort(s[under])
        if len(low) < c.wall_min_cells:
            return None
        near = float(low[c.wall_min_cells - 1])
        # a wall (or its foot) there, not a pipe: R6f-g replays, C2 / L3d walls read as pipes
        wall = (hh >= c.dash_pipe_max) & (s >= near - 0.06) & (s <= near + 0.30)
        if int(wall.sum()) >= c.wall_min_cells:
            return None
        return near

    def _dash_track(self, obs, x: float, y: float, yaw: float, events: List[str]):
        """
        Confirm the roller's pipe (crossing.dash): its near face kept for _wall_ahead's band.

        Confirmed once it reads within dash_confirm_reach (at least the wall search,
        wall_lookahead less 5 cm) with no wall in front, dash_confirm_maps maps in a row; then
        kept for the crossing. 22 Nov R6g: the
        pipe read clear 1.0-0.45 m ahead, then 3-4 cells at its edge read 0.41 m over the floor
        and it became a 'wall' 0.30 m ahead (under the 0.40 m wall stop). A real wall in the
        wall search reads as one, so it is never confirmed as a pipe (bags C1 / C2 / L3d / L4k:
        their walls read under dash_pipe_max, as a pipe could, so height alone won't do).
        """
        c = self.p.crossing
        if self.dash_pipe is not None:
            return
        gap = obs.pipe_ahead
        reach = max(c.wall_lookahead - 0.05, c.dash_confirm_reach)
        if gap is None or gap > reach or obs.wall_ahead is not None:
            self.dash_seen = 0
            return
        if getattr(self, 'dash_seen_map_t', None) == self.map_t:
            return                        # (maps, not ticks: 10 Hz maps, 20 Hz ticks)
        self.dash_seen_map_t = self.map_t
        self.dash_seen += 1
        if self.dash_seen >= c.dash_confirm_maps:
            reach = self.p.robot.foot_x + self.p.robot.foot_radius + gap
            self.dash_pipe = (x + reach * math.cos(yaw), y + reach * math.sin(yaw))
            events.append(f'[DASH] the pipe {gap:.2f} m ahead of the front feet, no wall: '
                          'not a wall from here')

    def _side_gap(self, a: TerrainAnalysis, geom, x: float, y: float,
                  yaw: float) -> Optional[Tuple[float, float]]:
        """(left, right) gap from the body's sides to solid cells beside it (inf: none)."""
        c, rp = self.p.crossing, self.p.robot
        d = np.array([math.cos(yaw), math.sin(yaw)])
        pv = np.array([-d[1], d[0]])
        half_w, half_l = rp.body_width / 2.0, rp.body_length / 2.0
        reach = half_l + 0.3 + half_w + 0.3
        r_cells = int(np.ceil(reach / geom.resolution)) + 1
        cx, cy, ok = geom.world_to_index(np.array([x, y]))
        if not ok:
            return None
        x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
        y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
        idx = np.argwhere(solid_obstacles(a)[x0:x1, y0:y1])
        if len(idx) == 0:
            return math.inf, math.inf
        rel = geom.index_to_world(idx[:, 0] + x0, idx[:, 1] + y0) - np.array([x, y])
        s, lat = rel @ d, rel @ pv
        beside = (s >= -half_l) & (s <= half_l + 0.3) & (np.abs(lat) > c.wall_core_half_width)
        gap = np.abs(lat) - half_w - geom.resolution / 2.0
        left = gap[beside & (lat > 0)]
        right = gap[beside & (lat < 0)]
        return (float(left.min()) if len(left) else math.inf,
                float(right.min()) if len(right) else math.inf)

    def _tilt(self, t: float) -> Optional[Tuple[float, float]]:
        """Mean (roll, pitch) in deg over safety.tilt_window, against the standing attitude."""
        s = self.imu.stats(t, self.p.safety.tilt_window)
        if s is None or s.n < 3:
            return None
        r0, p0 = self.level_rp if self.level_rp is not None else (0.0, 0.0)
        return s.mean_roll_deg - r0, s.mean_pitch_deg - p0

    def _body_tilt(self, t: float) -> Optional[float]:
        """Largest change of mean roll or pitch from the standing attitude."""
        if self.level_rp is None or self.p.trigger.imu_tilt_deg <= 0.0:
            return None
        s = self.imu.stats(t, self.p.trigger.imu_tilt_window)
        if s is None or s.n < 5:
            return None
        return max(abs(s.mean_roll_deg - self.level_rp[0]),
                   abs(s.mean_pitch_deg - self.level_rp[1]))

    def _travel_direction(self, planner: Optional[Cmd], yaw: float) -> Optional[np.ndarray]:
        h = self.sm.travel_heading()
        if h is not None:
            return np.array([math.cos(h), math.sin(h)])
        if planner is not None and planner.linear_speed() >= self.p.trigger.min_travel_speed:
            d_body = np.array([planner.vx, planner.vy]) / planner.linear_speed()
            return rot2(yaw) @ d_body
        return None

    def _classify(self, t: float, x: float, y: float, z: float, events: List[str]):
        p = self.p
        t0 = time.perf_counter()
        m = self.map
        geom = m.geometry
        hp = p.height_map
        ground = self.ground_ref
        known = m.known_mask(hp.max_std, ground, hp.band_below)
        obstacle = m.obstacle_mask(known, ground, hp.obstacle_min_height)
        if hp.deep_is_obstacle:
            deep = m.deep_mask(hp.max_std, ground, hp.band_below)
            known = known | deep
            obstacle = obstacle | deep
        features = compute_features(m.height, known, obstacle, geom.resolution, p.classifier,
                                    mapper_step=m.step if hp.use_mapper_step else None)
        if self.sm.state == State.FLAT:
            self._update_ground(features, geom, x, y, z, events)
        elif self.p.ground.relevel_on_terrain and self.sm.state in (
                State.CROSSING, State.EXIT_CONFIRM, State.RUGGED_HOLD):
            # 18 Nov (D1): the floor before the curtain and the ladder bed were 14 cm below
            # the start tile. The node crossed from the slope on and never came back to FLAT,
            # so the floor stayed at the start tile's level: the low floor read 'uneven' to
            # the end (the lane never clear, the exit check never passing). On the terrain
            # only a whole new level under the feet is taken (relevel: smooth, under the
            # feet, relevel_count maps in a row), never the small low-pass corrections.
            self._update_ground(features, geom, x, y, z, events, relevel_only=True)
        live = classify(features, self.ground_ref, p.classifier)
        self.live_analysis = live
        if self.memory is None or abs(self.memory.res - geom.resolution) > 1e-9:
            self.memory = TerrainMemory(geom.resolution, hp.memory_s)
        self.memory.update(live, m.origin, t)
        self.analysis = self.memory.fill(live, m.origin, t, center=(x, y),
                                         radius=hp.memory_radius)
        self._map_new = False
        self.last_classify_ms = (time.perf_counter() - t0) * 1000.0

    def reset_memory(self):
        """Forget the remembered terrain (after ~/reset with the robot moved by hand)."""
        if self.memory is not None:
            self.memory.clear()

    def _say_stairs(self, t: float, distance: float, events: List[str]):
        """Log (at most every 5 s) that the stairs check keeps this node off a region."""
        if t - self._said_stairs_t >= 5.0:
            self._said_stairs_t = t
            events.append(f'[STAIRS] uneven cells {distance:.2f} m ahead next to a raised '
                          'platform: stairs, left to lite3_climb (not crossed by this node)')

    def _level_around(self, features, geom, x: float, y: float, level: float) -> bool:
        """
        Check that the ground around the robot is one smooth level at `level`.

        relevel_share of the known cells within relevel_radius must be smooth and
        on it (relevel_share_hint while level_hint is set). Over the ladder (manual_2,
        6 Nov) the slot bottoms 10 cm down were 'a level under the feet', but the rungs
        between them are not on it.
        """
        gp, cp = self.p.ground, self.p.classifier
        r_cells = int(np.ceil(gp.relevel_radius / geom.resolution))
        cx, cy, ok = geom.world_to_index(np.array([x, y]))
        if not ok:
            return False
        x0, x1 = max(int(cx) - r_cells, 0), min(int(cx) + r_cells + 1, geom.n)
        y0, y1 = max(int(cy) - r_cells, 0), min(int(cy) + r_cells + 1, geom.n)
        e = features.elev[x0:x1, y0:y1]
        ii, jj = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing='ij')
        c = geom.index_to_world(ii, jj)
        near = ((c[..., 0] - x) ** 2 + (c[..., 1] - y) ** 2) <= gp.relevel_radius ** 2
        known = near & ~np.isnan(e)
        if int(known.sum()) < gp.min_cells:
            return False
        with np.errstate(invalid='ignore'):
            on = (known & (features.step[x0:x1, y0:y1] <= cp.step_threshold)
                  & (features.rough[x0:x1, y0:y1] <= cp.rough_threshold)
                  & (np.abs(e - level) <= 1.5 * gp.level_bin))
        share = gp.relevel_share_hint if self.level_hint else gp.relevel_share
        return float(on.sum()) / float(known.sum()) >= share

    def _update_ground(self, features, geom, x, y, z, events: List[str],
                       relevel_only: bool = False):
        gp = self.p.ground
        if relevel_only and not self._ground_from_map and not self.level_hint:
            # (With level_hint, the first map estimate also on the terrain: 21 Nov, the start
            # tile alone high, the rest of the course 13 cm lower. The start tile's own cells
            # in view were too few (V24: 101, floor_min_cells 100) and the first estimate, the
            # low floor, was refused 'below the feet'; on the low floor in the rugged gait
            # there was none either, until the flat gait, 60 s in, sim_lowcourse course3.)
            return
        # (the standing height the floor guess uses, ground.guess_base_height, else nominal: the
        # first estimate's limits around the same feet as the guess, 22 Nov review: R6m / R6u
        # took a 10 cm base's top within the 0.10 m limit from exactly 200 cells)
        feet = z - (gp.guess_base_height or self.p.robot.nominal_base_height)
        # On the terrain the rugged gait may stand lower (the robot: 7 cm; the simulator: not).
        feet_alt = feet + gp.rugged_stance_drop if relevel_only else feet
        est, count = estimate_ground(features, geom, (x, y), self.p.classifier, gp,
                                     feet_z=feet)
        if est is None:
            return
        if est > max(feet, feet_alt) + gp.max_above_feet:
            if time.monotonic() - self._last_ground_warn > 5.0:
                self._last_ground_warn = time.monotonic()
                events.append(f'[GROUND] ignored a floor estimate {est - feet:+.3f} m above the '
                              'feet (a module top in view, the floor not seen yet)')
            return
        if gp.max_below_feet > 0.0 and not self._ground_from_map \
                and est < feet - gp.max_below_feet:
            # First estimate only: launched standing on the course floor (the rule), so the
            # floor is at the feet. Later, the robot may stand on a module (floor below the
            # feet, fine) and max_jump guards the estimate.
            if time.monotonic() - self._last_ground_warn > 5.0:
                self._last_ground_warn = time.monotonic()
                events.append(f'[GROUND] ignored a floor estimate {est - feet:+.3f} m below the '
                              'feet (pits or slots in view, the floor not seen yet)')
            return
        if (not self._ground_from_map and gp.wide_min_cells > 0
                and abs(est - feet) > 0.05 and count < gp.wide_min_cells):
            if time.monotonic() - self._last_ground_warn > 5.0:
                self._last_ground_warn = time.monotonic()
                events.append(f'[GROUND] ignored a floor estimate {est - feet:+.3f} m from the '
                              f'feet from only {count} cells (needs {gp.wide_min_cells})')
            return
        if not self._ground_from_map:
            events.append(f'[GROUND] floor height from map: {est:+.3f} m from {count} cells '
                          f'(was {self.ground_ref:+.3f} m from base height). Implied base '
                          f'height {z - est:.3f} m (nominal '
                          f'{self.p.robot.nominal_base_height:.3f} m).')
            self.ground_ref = est
            self._ground_from_map = True
            self.ground_source = 'map'
            return
        jump = est - self.ground_ref
        if abs(jump) > (gp.relevel_min_jump if relevel_only else gp.max_jump):
            # A new level the robot itself stands on (stepped off or onto a platform:
            # manual_2, 6 Nov, 14 cm down to the lab floor), seen relevel_count maps
            # in a row, becomes the floor. Anything else is rejected.
            under_feet = (min(abs(est - feet), abs(est - feet_alt)) <= gp.relevel_tolerance
                          and self._level_around(features, geom, x, y, est))
            same = (self._relevel is not None
                    and abs(est - self._relevel[0]) <= 1.5 * gp.level_bin)
            n = (self._relevel[1] + 1 if same else 1) if under_feet else 0
            self._relevel = (est, n) if n else None
            if n >= gp.relevel_count:
                events.append(f'[GROUND] the robot is on a new level: floor {est:+.3f} m '
                              f'(was {self.ground_ref:+.3f} m, {jump:+.3f} m), from {count} '
                              'cells under the feet')
                self.ground_ref = est
                self._relevel = None
                return
            if time.monotonic() - self._last_ground_warn > 5.0:
                self._last_ground_warn = time.monotonic()
                events.append(f'[GROUND][WARN] rejected floor estimate jump of {jump:+.3f} m '
                              '(is a large raised area near the robot?)')
            return
        self._relevel = None
        if relevel_only:
            return
        self.ground_ref += gp.alpha * jump
