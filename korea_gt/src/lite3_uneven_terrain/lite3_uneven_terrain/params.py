"""
All tunable parameters, with defaults, in one place. No ROS imports.

The ROS node declares one ROS parameter per field here, named
'<section>.<field>' (for example 'height_map.max_std'). config/uneven_terrain.yaml
mirrors this structure. test/test_params.py checks that the YAML and these
defaults never drift apart (same keys, same types).

Units: metres, seconds, radians unless the name ends in _deg or _dps.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Dict, List, Tuple


@dataclass
class NodeParams:
    rate_hz: float = 20.0               # supervisor loop rate (classification runs per map)
    debug_rate_hz: float = 2.0          # debug topics (grid, markers, json)
    dry_run: bool = True                # True: never command the robot
    step_mode: bool = False             # True: every transition waits for ~/continue
    enabled: bool = True                # False: pure pass-through of planner commands
    odom_frame_fallback: str = 'odom'   # used if the odometry header has no frame_id
    log_every_tick: bool = False        # very verbose per-tick DEBUG summary
    # Standing roll/pitch baseline for the body-tilt trigger: taken once the
    # body rate has stayed below this for 1 s.
    still_max_rate_dps: float = 10.0
    imu_rate_units: str = 'rad'         # 'rad' or 'deg': units of /imu/data angular_velocity
    # With no planner command for this long (and in FLAT, or disabled), stop
    # publishing /cmd_vel altogether, so climb_routine / descend_routine (which
    # publish /cmd_vel themselves) are not overridden by a stream of zeros.
    idle_release_s: float = 1.0


@dataclass
class TopicParams:
    odom: str = '/odom'                         # lite3_launcher odom_relay: odom -> base_link
    elevation_map: str = '/elevation_mapper/elevation_map'   # lite3_elevation_mapper GridMap
    imu: str = '/imu/data'                      # Lite3 body IMU (course bridge)
    cmd_in: str = '/cmd_vel_nav'                # planner output (Nav2 or a test publisher)
    cmd_out: str = '/cmd_vel'                   # robot (course bridge -> motion_sender)
    gait_cmd: str = '/simple_cmd'               # transfer_interfaces/MotionSimpleCMD


@dataclass
class MapParams:
    """How cells of lite3_elevation_mapper's GridMap are read (see map_input.py)."""

    max_std: float = 0.05               # cells less certain than this are unknown (0 = off)
    band_below: float = 0.30            # cells lower than ground - this are unknown (holes)
    obstacle_min_height: float = 0.25   # cells this far above the ground are obstacles
    # Use the mapper's own 'step' layer (largest jump to the 8 neighbours) as the
    # local step feature. Next to walls and unknown cells it is recomputed from
    # the masked map, so a wall does not make the floor beside it look rough.
    use_mapper_step: bool = True
    # A measured cell more than band_below under the floor is a hole or a drop:
    # an obstacle the feet must not go into, not 'unknown' ground to walk over.
    deep_is_obstacle: bool = True
    # Terrain memory (odom frame): a cell the map no longer knows (unseen for
    # ~20 s: the cells under the robot are never seen) keeps its last class for
    # this long. 0 = off. Without it, standing on a module for 20 s (step mode,
    # turning on the spot as in the manual_1 bag) emptied the map under the
    # feet, and the exit check could pass on unknown ground.
    memory_s: float = 120.0
    # ... only within this radius of the robot: memory is for the ground around
    # and under it. It never starts an approach (that uses the live map only).
    memory_radius: float = 1.0


@dataclass
class RobotParams:
    """Lite3 geometry from the Motion Development Guide, section 1.2."""

    body_length: float = 0.548
    body_width: float = 0.370
    foot_x: float = 0.1745              # hip x offset (feet stand under the hips)
    foot_y: float = 0.164               # half of Wleg = 328 mm
    foot_radius: float = 0.02
    nominal_base_height: float = 0.345  # base_link above the ground (korea_gt: 0.334-0.354)


@dataclass
class GroundParams:
    ring_radius: float = 1.2            # cells within this radius estimate the floor
    min_cells: int = 30                 # need this many smooth cells to trust it
    alpha: float = 0.2                  # low-pass on the floor height estimate
    max_jump: float = 0.08              # reject estimates that jump more than this
    # The floor is a flat level near the robot (see estimate_ground), with
    # heights grouped in bins this high.
    level_bin: float = 0.02
    # A floor estimate more than this ABOVE the feet (base z - nominal_base_height)
    # is impossible and refused. On wedge_still the first map had only the box
    # top in view (+0.096 m, 17 cm above the feet). Lower is fine: standing on
    # terrain, the floor is below the feet.
    max_above_feet: float = 0.05
    # Until the map gives the floor: base z less this (m; 0: robot.nominal_base_height). 22 Nov:
    # the robot's real standing height read 0.29-0.31 m in nearly every run (V40-V61, R6-R6g),
    # the nominal 0.345 put the guessed floor 4 cm low; with the start floor out of view (R6j: a
    # start room's walls, the roller on a 10 cm base ahead) the guess was used and the pipe read
    # 4 cm taller: its tile 'blocked'. lite3_tiles' tiles.launch.py sets 0.30.
    guess_base_height: float = 0.0
    # ... and, for the first estimate only, lower than this below them (8 Nov): launched
    # standing on the course floor, the floor is at the feet. With the start tile's floor out
    # of view (too close) and walls hiding the rest, the slot bottoms of a slotted ladder
    # ahead were the only level in view and became 'the floor' (-0.10 m), so every flat tile
    # read uneven (random courses with line of sight). 0 = off (the default: a run may start
    # standing on a module, floor below the feet); lite3_tiles' tiles.launch.py sets 0.05,
    # its runs start on the course floor.
    max_below_feet: float = 0.0
    # First estimate only: one more than 5 cm from the feet needs at least this many cells
    # (0 = no check, the default). lite3_tiles sets 200: with max_above_feet 0.10 (the real
    # standing height varies 0.29-0.40 m), 104-128 cells of a ladder top facing the robot
    # were taken for the floor on 12 Nov; the real floor came from 290-390 cells.
    wide_min_cells: int = 0
    # The floor is the level nearest the feet among levels this big (cells); a
    # small module top the robot stands on is not the floor.
    floor_min_cells: int = 100
    # A floor estimate that jumps more than max_jump is rejected, unless it is the
    # level under the feet (within relevel_tolerance of base z - nominal height)
    # relevel_count maps in a row: the robot stepped onto a new level.
    # ... and relevel_share of the known cells within relevel_radius of the robot
    # are smooth and on that level (not the bottoms of the ladder's slots).
    relevel_count: int = 10
    relevel_tolerance: float = 0.06
    relevel_radius: float = 0.6
    relevel_share: float = 0.8
    # ... this share instead while the owner says the robot stands level on a tile it knows
    # is flat (UnevenTerrainPipeline.level_hint; lite3_tiles: identified flat, centred, body
    # level). 21 Nov, the course's low floor (13 cm below the start): on a 1 m tile the 0.6 m
    # disc also holds the walls and the higher tiles beside it, 0.57-0.74 on level (V24 / K2 /
    # M8 at the tile centre), so 0.8 refused the low floor for 13-30 s there; it read 'uneven';
    # near a ladder's or the blocks' centre it never held 0.55 for relevel_count maps in a row
    # (21 bags replayed; single maps 0.56 at most).
    relevel_share_hint: float = 0.55
    # The relevel above also while crossing / in the rugged hold (not only in FLAT): 18 Nov
    # D1, the floor before the curtain 14 cm below the start tile, reached from a module.
    relevel_on_terrain: bool = True
    # ... there a level this far from the floor is already a new one (it makes the whole
    # floor read uneven, classifier.height_threshold 0.05; D1: 7.4 cm), and the feet are
    # this much lower than base z - nominal_base_height (the rugged gait's stance; D1 on
    # the low floor: base 0.274 m above it, 0.345 in the flat gait).
    relevel_min_jump: float = 0.04
    rugged_stance_drop: float = 0.07


@dataclass
class ClassifierParams:
    step_window: int = 3                # cells, odd
    step_threshold: float = 0.04        # local max-min height above this -> uneven
    rough_window: int = 3               # cells, odd (5 grows regions by 2 cells)
    rough_threshold: float = 0.02       # local height std above this -> uneven
    height_threshold: float = 0.05      # |height - floor| above this -> uneven
    slope_threshold_deg: float = 15.0   # local slope above this -> uneven
    slope_min_step: float = 0.01        # ...only where the cell is not locally level
    obstacle_step: float = 0.25         # local step above this -> obstacle
    min_region_cells: int = 12          # smaller clusters (~14 x 14 cm) are noise
    # Taller regions are not 'rough ground'. 0.24, not 0.20: the crossed-ramps box
    # (wedge_still bag, 5 Nov) peaks at 0.217 m at the high end of a slab.
    max_region_height: float = 0.24
    # A region's height is this percentile of |height - floor| over its INTERIOR
    # cells: those at least fringe_cells from any obstacle or unknown cell. The
    # single highest cell is almost always the foot of a wall the mapper only
    # partly saw (manual_1 bag, 6 Nov: module interiors <= 12 cm, wall feet 21 to
    # 25 cm), which made every module 'too high'. With fewer than
    # min_interior_cells interior cells, all of the region's cells are used.
    region_height_percentile: float = 95.0
    fringe_cells: int = 1
    min_interior_cells: int = 6
    # Stairs check: a region next to a raised PLATFORM (obstacle cells lower than
    # stairs_wall_height, at least 3 x 3 cells after removing thin walls) belongs
    # to a staircase, so it is left to lite3_climb. Without it the first 14 cm
    # step of the lab stairs is an eligible region (the next steps are obstacles).
    stairs_check: bool = True
    stairs_wall_height: float = 0.42    # taller cells are walls / side frames, not steps
    stairs_search_cells: int = 3        # how far from the region to look for a platform
    # A platform is an obstacle block at least this many cells across (odd, >= 3).
    # 5, not 3: on the terrain_1/2 bags (5 Nov) the far wall of the module read as a
    # 3 to 4 cell thick 'platform', so the box was flagged as stairs on 65 to 95% of
    # the maps. A 20 cm deep tread is 5 cells and still survives a 5 x 5 erosion.
    stairs_platform_cells: int = 5
    # ... and a stair has two more signatures, both needed (manual_1 bag, 6 Nov:
    # the whole course touched small flat blocks of wall, 1 to 12 cells after the
    # erosion, and was flagged as stairs on every map):
    #   the platform is a tread: at least stairs_min_platform_cells after the
    #   erosion (a 0.95 m wide, 20 cm deep tread leaves about 20; seen from 2 m
    #   away, as few as 10);
    #   the region is a step: at least stairs_flat_share of its interior cells
    #   lie on one level (+- stairs_level_tol), stairs_step_min or more above the
    #   floor (the lab's first step is one flat 14 cm level; blocks, 15 deg wedges
    #   and ladder slots are not).
    stairs_min_platform_cells: int = 8
    stairs_step_min: float = 0.06
    stairs_flat_share: float = 0.5
    stairs_level_tol: float = 0.015     # +- this around the level counts as on it


@dataclass
class TriggerParams:
    lookahead: float = 1.2              # scan this far ahead of the leading feet
    corridor_margin: float = 0.08       # added to the half width of the feet
    debounce_ticks: int = 3             # consecutive detections before reacting
    min_travel_speed: float = 0.03      # planner must be moving at least this fast
    feet_on_uneven_min: int = 1         # feet on uneven cells that force rugged mode
    cooldown: float = 1.0               # seconds after returning to flat
    # The map is re-classified on every update and the terrain flickers in and out
    # of view (terrain_2 bag: 'uneven ahead' present on about half the ticks).
    # A missed tick therefore does not reset the debounce count; only more than
    # miss_ticks in a row do (0 = the old behaviour: any miss resets it).
    miss_ticks: int = 10
    # Step mode only: after a pending transition is withdrawn (the trigger
    # flickered away), keep the robot still in FLAT this long instead of passing
    # the planner straight through (terrain_2: the dog walked onto the terrain).
    pending_hold_s: float = 2.0
    # Body-tilt trigger for ground the sensors never saw (the Mid-360 sees the
    # floor only from ~1.2 m ahead and ~3.9 m to the sides, never behind; the
    # camera faces forward). 0 disables it.
    imu_tilt_deg: float = 4.0           # mean |roll| or |pitch| change over the window
    imu_tilt_window: float = 0.4


@dataclass
class AlignParams:
    """
    Square up and pick the lane, then stop and switch gait.

    The stop pose puts the front feet `standoff` before the detected edge.
    0.35 m (not 0.10): turning on the spot swings the front feet forward by up
    to ~6 cm and the gait switch marches in place, so at 10 cm a foot can land
    on the edge before the rugged gait is on. The rugged gait then walks the
    last 0.35 m in on heading + lane hold.
    """

    standoff: float = 0.35              # front feet to the DETECTED edge at the switch pose
    edge_radius: float = 0.35           # contour used to fit the edge: +- this across
    edge_detect_height: float = 0.02    # cells this far above the floor outline the patch
    min_edge_bins: int = 4              # contour samples needed for a line fit
    max_edge_residual: float = 0.03     # contour std above this -> keep travel heading
    snap_angle_deg: float = 6.0         # smaller edge angles snap to the travel heading
    max_edge_angle_deg: float = 35.0    # never turn more than this to face an edge
    # Lane choice. Each candidate lane is scored over the whole module, not
    # just the first step:
    #   entry_weight * worst |first-step height - current foot height|
    # + lane_weight * worst step along either foot track
    # + unknown_weight * share of unmapped samples on the tracks
    # + lateral_weight * distance from the module centre
    # If the best lane is not at least centre_margin better than the module
    # centre, the centre is used ('no clear lowest point').
    lateral_search: float = 0.25        # candidates +- this around the module centre
    # (overnight audit) with line_xy and line_heading set: an edge within line_snap_deg of
    # the tile line's heading is faced along the line (not squared to the fitted edge)
    line_snap_deg: float = 12.0
    # (22 Nov F29: the tile executor sets align.line_xy, a point (odom x, y) on the tile's
    # centre line, at run time (not a ROS parameter): the lane is that line, not the module's
    # middle as seen; unset / None: as before. alignment.plan_entry reads it.)
    max_shift: float = 0.45             # ... and never more than this from the robot's line
    entry_depth: float = 0.15           # first-step height measured over this depth
    lane_depth: float = 1.40            # lane scored over this length past the edge
    strip_half_width: float = 0.04      # half width of each foot track
    entry_weight: float = 1.0
    lane_weight: float = 1.0
    unknown_weight: float = 0.10
    lateral_weight: float = 0.10        # per metre away from the module centre
    centre_margin: float = 0.02         # m of cost a lane must beat the centre by
    # m, + = left of the travel direction: the 'centre' the lateral term and centre_margin
    # aim at is moved this far (kept on the module). lite3_tiles sets it per crossing when the
    # plan turns on the module next (14 Nov, course 2: the lane was often 8-12 cm right of
    # the ladder's middle before a left turn on it). 0 = the module's middle (as before).
    lane_bias: float = 0.0
    # lateral_weight while lane_bias is set (14 Nov L4x: with 0.10 a lane on the turn side won
    # only if its steps were < ~2 cm worse; 0.5: ~7 cm for a 0.15 m bias)
    bias_weight: float = 0.5
    lane_hysteresis: float = 0.02       # a new lane must beat the locked one by this
    body_clearance: float = 0.03        # extra clearance to obstacle cells
    # 6 cm / 5 deg, not 3 cm / 3 deg: standing in auto mode the dog's reported pose
    # wanders 3 to 4 cm (body sway + FAST-LIO), and each 0.05 m/s correction
    # overshoots by as much, so on terrain_4 / terrain_5 (6 Nov) it hunted round the
    # target until the 20 s timeout. 0.35 m of standoff leaves room for a few cm.
    pos_tolerance: float = 0.06         # per axis: this / sqrt(2)
    yaw_tolerance_deg: float = 5.0
    settle_time: float = 0.5            # must stay aligned this long
    # Close enough: within converge_factor x the tolerances for converge_time
    # without settling inside them -> switch anyway (never time out hunting).
    converge_factor: float = 2.0
    converge_time: float = 3.0
    kp_lin: float = 1.0
    kp_yaw: float = 1.5
    max_vx: float = 0.20
    max_vy: float = 0.12
    max_wz: float = 0.50
    min_lin_cmd: float = 0.05           # Robot 3 obeyed 0.05 m/s sideways on 29 Oct
    min_ang_cmd: float = 0.20           # ... and 0.2 rad/s turning
    rotate_first_deg: float = 25.0      # above this yaw error, mostly rotate
    timeout: float = 20.0
    # Obstacle clearance (an inflation cost, as dddmr_navigation's perception
    # layer uses): a lane whose body corridor passes within clearance_soft of an
    # obstacle cell (wall) pays clearance_weight per metre short of it. Lanes that
    # touch an obstacle (body_clearance) are still rejected outright.
    clearance_soft: float = 0.10
    clearance_weight: float = 0.20
    replan_threshold: float = 0.03      # move the locked target if it shifts more
    replan_min_distance: float = 0.25   # stop re-planning once this close
    plan_lost_timeout: float = 1.5


@dataclass
class GaitParams:
    """
    Lite3 gait codes, sent on /simple_cmd (Motion Host Communication Interface V1.1.0).

    0x21010401 RUG general: the rugged gait for the terrain modules (works across
               them on Robot 3, 6 Nov).
    0x21010407 RUG H-Step: confirmed on Robot 3 (27 Oct), what lite3_climb uses on
               the stairs; the alternative here.
    0x21010300 flat slow: in the official list, works on Robot 3 (6 Nov).
    Each code is sent send_times times, send_gap s apart, with lite3_climb's QoS
    (reliable + transient local): on 29 Oct the course bridge dropped codes from a
    default publisher, and a single message could arrive before its link was up.
    """

    flat_code: str = '0x21010300'
    rugged_code: str = '0x21010401'   # RUG general
    cmd_size: int = 0                   # 'size' field of MotionSimpleCMD (cmd value)
    cmd_type: int = 0
    send_times: int = 3
    send_gap: float = 0.5
    # s after the rugged code before crossing (then the rate check below). 20 Nov, the IMU in
    # 55 rugged switches of the tile bags (robot standing): the body's roll / pitch rate is back
    # to standing still ~2.0 s after the first of the 3 codes (90 % under 4 deg/s from 1.5 s).
    # Was 2.5.
    settle_time: float = 2.0
    # ... and after the flat code, before the planner gets the robot back (with the same rate
    # check): 18 flat switches settled ~1.5 s after the first code (median 0.3 deg/s from 1.5 s).
    # Was settle_time (2.5), without the rate check.
    flat_settle_time: float = 1.5
    # RMS of the roll and pitch rates over 0.5 s must drop below this. Not the
    # peak of all three axes: on the manual_1 bag one step on flat floor peaked at
    # 39 dps, and turning on the spot adds up to 70 dps of yaw.
    settle_max_rate_dps: float = 25.0
    settle_timeout: float = 6.0         # give up waiting for the rate and continue


@dataclass
class CrossingParams:
    """
    On the terrain the node walks straight, holding the entry heading and lane.

    The local planner is ignored on the terrain unless planner_after_mid is
    true: then, once all four feet are past the entry edge and the body is past
    the middle of the zone, a fresh planner command is passed through with its
    turn rate capped at planner_max_wz. A silent planner means straight on.

    Obstacles ahead (walls, too-tall cells) stop the forward motion on the
    terrain. With planner_when_blocked the planner then steers for the rest of
    the crossing (capped as above, never forward into the obstacle): the course
    turns 90 deg on the ladder in the manual_1 bag (6 Nov), and straight on is
    the back wall. Without a planner the robot waits, and aborts after
    blocked_timeout.
    """

    straight_speed: float = 0.15        # forward speed on the terrain (rugged gait)
    max_vx: float = 0.20
    max_vy: float = 0.08
    max_wz: float = 0.35
    heading_kp: float = 1.2
    lateral_kp: float = 1.0             # lane hold: vy = -kp * lateral error
    lateral_tolerance: float = 0.03     # no sideways command inside this error
    # (overnight audit) The tile centre line (align.line_xy / line_heading, set by lite3_tiles)
    # is the crossing line when no entry plan is locked (from RUGGED_HOLD, the feet trigger),
    # if the robot faces within line_max_yaw_deg of it and stands within align.max_shift.
    line_max_yaw_deg: float = 20.0
    # Centre first: entering CROSSING more than centre_first_tol off the crossing line (and at
    # most centre_first_max), sidestep onto it (no forward speed) for at most centre_first_time.
    centre_first_tol: float = 0.04
    centre_first_max: float = 0.20
    centre_first_time: float = 5.0
    # The sidestep away from a post never takes the robot further than this off the line.
    side_step_max: float = 0.08
    planner_after_mid: bool = False
    planner_max_wz: float = 0.15
    planner_timeout: float = 0.5
    max_time: float = 30.0              # warn (stay rugged) after this long
    exit_margin: float = 0.06           # rear feet this far past the zone's far edge
    lane_margin: float = 0.04           # zone lane = foot track width + this each side
    # Gaps smaller than this are one module when finding 'the middle' (the ladder's
    # slots read flat inside, ~15 cm).
    module_gap: float = 0.30
    # A next module (eligible uneven cells in the lane) closer than this ahead of
    # the front feet keeps the robot rugged: back-to-back modules are one zone.
    merge_gap: float = 1.0
    no_contact_distance: float = 0.80   # left without touching terrain after this far
    max_unknown_feet: int = 1
    wall_lookahead: float = 0.60        # obstacles searched this far past the front feet
    # ... and stop forward motion closer than this. 0.4, not 0.2: the robot must
    # turn on the spot there (the course turns 90 deg at the ladder's end wall). Its
    # corners sweep 0.33 m around the base and it walks on ~0.1 m after the stop, so
    # at 0.2 (front feet to wall, base 0.37 m from it) it hit the wall while turning
    # (ladder_5, 6 Nov). At 0.4 the base ends ~0.47 m from the wall.
    wall_stop_distance: float = 0.40
    wall_clearance: float = 0.03        # search width: body half width + this
    # Solid obstacle cells (tall or deep) needed in the way before it counts as a
    # wall: single cells (a leg in view, a blip) must not stop the crossing.
    wall_min_cells: int = 3
    # While crossing, a cell solid only for its height is a wall from wall_min_height
    # above the floor. 0.25 = height_map.obstacle_min_height: the rule is off (as before
    # 13 Nov). 0.35 let the robot step off course 2's ladder onto module (1, 1) (its edge
    # maps up to 0.30 m; L4 / L4g were refused there), but in 50 random simulated courses it
    # also walked into 0.30 m blocks and stairs from a module and tipped (14 aborts, from 0):
    # see docs/TERRAIN_NODE_WALL_FIX.md before raising it.
    wall_min_height: float = 0.25
    # Only solid cells in front of the body itself (within this of its centre
    # line: half the body width; the scan used to add 3 cm + half a cell) are a
    # wall ahead. Posts beside the path (the doorway into the ladder area:
    # terrain_3, 6 Nov, mapped 22 to 26 cm off the centre line) are not; the
    # robot sidesteps away from them instead: when the gap between a body side
    # and the nearest solid cell beside it is under side_clearance and the other
    # side has more room.
    wall_core_half_width: float = 0.185
    side_clearance: float = 0.05
    planner_when_blocked: bool = True
    blocked_timeout: float = 10.0       # blocked with no planner this long: ABORTED
    # Stuck: walking forward this long without moving stuck_distance: ABORTED
    # (zero speed, manual mode). A foot caught in a ladder slot, a block that
    # gave way. Turning on the spot does not count as stuck.
    stuck_time: float = 8.0
    stuck_distance: float = 0.08
    # The roller (22 Nov R6b-R6e; lite3_tiles turns this on for a roller crossing): on at
    # straight_speed (the usual terrain speed) until the front feet are dash_gap from the pipe
    # (the nearest cells at least dash_height over the floor in front of the body, up to
    # dash_lookahead ahead of the front feet), stand still dash_pause s, then on at dash_speed
    # for the rest of the crossing. The pipe not seen within dash_max_creep m of walking in:
    # said, and on at straight_speed with the usual corrections (no dash; 23 Nov review, it
    # may not be a roller). The dash itself ends past the confirmed pipe (dash_clear_m) or
    # after dash_go_max m at the latest.
    # R6c got over at 0.35 m/s after a 1 s stall on the pipe; R6b (0.15) and R6e (0.45, the
    # robot already moving onto it) stalled. Off: straight_speed throughout, as before.
    dash: bool = False
    dash_gap: float = 0.10
    dash_pause: float = 1.0
    dash_speed: float = 0.45
    dash_height: float = 0.12
    dash_lookahead: float = 1.2
    dash_max_creep: float = 1.2
    dash_go_max: float = 1.0
    # ... and once the pipe is confirmed (read within the wall search with no wall in front,
    # dash_confirm_maps maps in a row), the band from its near face to this far (m) past it is
    # never a wall: 22 Nov R6f / R6g,
    # standing before the pipe and with the feet at it, 3-4 cells at its edge read 0.40-0.43 m
    # over the floor (twice its height), wall_ahead = the pipe (0.21-0.32 m < the 0.40 m wall
    # stop): the dash's 0.45 m/s lasted 0.1 s, then no forward at all. Walls elsewhere as usual.
    dash_pipe_band: float = 0.45
    dash_pipe_before: float = 0.20     # ... and from this far (m) before its near face (R6g:
    #                                    blips 14 cm before it, the pipe read at a distance)
    # A pipe reads at most this high over the floor (its edge's blips 0.40-0.43 m, R6g); cells
    # this high or more within dash_pipe_band of it make it a wall, not the pipe.
    dash_pipe_max: float = 0.45
    dash_confirm_maps: int = 3
    # ... confirmed from this far (m) ahead of the front feet (was the wall search, 0.55 m).
    # 22 Nov F3: the floor re-levelled 9.5 cm down 1 s into the dash, the pipe on its raised
    # base not confirmed yet (1.0 m ahead): read 9.5 cm taller, it became a wall 0.38 m ahead
    # and the dash stopped short. Seen clear from further, it is confirmed before; a wall in
    # front of it reads as the nearest tall cells (with cells over dash_pipe_max: no pipe).
    dash_confirm_reach: float = 1.0
    # ... the pipe: cells at least dash_height over the floor AND within dash_top_band (m) of
    # the highest cells ahead under dash_pipe_max (the pipe's top). 22 Nov R6r: a roller on a 10 cm
    # base, the base's front edge (10-13 cm) read as the pipe, its no-wall band ended where the
    # real pipe (0.25-0.26 m) began: a 'wall' on it, the dash stopped on the pipe. 0: off.
    dash_top_band: float = 0.08
    # ... and during the dash (from 'go' on, 22 Nov the user after R6i: the robot fell off the
    # pipe after the node stopped 0.3-0.5 s on it for an 8 cm odometry jump, then went on from
    # a standstill steering +-0.3 rad/s): straight on at dash_speed, no heading or lane
    # corrections; an odometry jump, or FAST-LIO lost ('keeps jumping', R6w: held still 14 s on
    # the pipe), the only data issue, does not stop it: decisions frozen, straight on, at most
    # dash_blind_max s, then resumed once the odometry is steady (held still if it is not).
    dash_blind_max: float = 2.0
    # ... and the dash ends ('done': straight_speed, corrections, the usual walls) once the rear
    # feet are this far (m) past the confirmed pipe's near face: off it (the pipe ~15 cm wide).
    # 22 Nov review: it went on at 0.45 m/s straight to the end of the crossing, over a module
    # merged into the same CROSS (blocks after the roller) too.
    dash_clear_m: float = 0.25
    # ... and from 'go' on, a wall needs at least this many solid cells (wall_min_cells
    # otherwise): R6l, the rear legs up on the pipe (the body 15 cm high, nose down), 4 cells
    # 0.37-0.49 m over the floor 0.19 m ahead (its own legs or edge noise in view) made a wall:
    # no forward, the robot stood 4 s nose down at the base's far end. Real walls: 16+ cells.
    dash_wall_min_cells: int = 10
    # ... only while the body is tilted more than this (deg, roll or pitch against standing): on
    # the pipe. Level past it, a wall is wall_min_cells as usual (22 Nov, the simulator's
    # roller-then-turn: the wall past the roller tile read under 10 cells, the dash ran into it).
    dash_wall_tilt_deg: float = 6.0


@dataclass
class ExitParams:
    """
    Confirms the exit, after the geometry (zone_clear) says the rear feet are past it.

    Roll and pitch are measured against the standing attitude taken at start-up,
    so an IMU mounting offset does not count, and averaged over imu_window: the
    rugged gait rocks the body 2 to 3 deg on flat floor.
    """

    confirm_time: float = 1.2           # roughly 4 to 5 steps at Lite3 cadence
    imu_window: float = 1.2
    imu_mean_tol_deg: float = 3.0
    imu_std_tol_deg: float = 1.5
    min_imu_samples: int = 15
    imu_timeout: float = 4.0            # geometry says clear but IMU never settles


@dataclass
class SafetyParams:
    odom_timeout: float = 0.3
    map_timeout: float = 1.0            # the mapper publishes at 10 Hz
    imu_timeout: float = 0.5
    stop_if_blind: bool = False         # FLAT state: stop if map data is stale
    max_vx: float = 0.8                 # global clamp on everything we publish
    max_vy: float = 0.4
    max_wz: float = 1.0
    # FAST-LIO jump filter, lite3_climb's OdomFilter: an update further than this
    # from the last accepted one is ignored (the robot holds still meanwhile);
    # 3 that agree = a lasting shift, accepted; odom_bad_n in a row = ran away.
    odom_jump_max: float = 0.05
    odom_bad_n: int = 10
    # ... plus this speed (m/s) x the time since the last accepted update (lite3_climb's
    # OdomFilter max_speed): the robot's own motion is no jump (22 Nov review: 5 cm a fixed
    # limit took 0.45 m/s for jumps on the roller, 0.55 m/s latched 'keeps jumping').
    odom_max_speed: float = 0.8
    # ... and a lasting shift up or down by more than this (m) is never taken (23 Nov F34:
    # FAST-LIO 2.1 m down in a turn on the spot, taken; the robot thought it was a tile over).
    # 0: off.
    odom_z_jump_max: float = 0.15
    # ... and once it ran away, carry on after this long with every update within
    # odom_jump_max of the one before (the robot is held still meanwhile): the new pose is
    # the reference from then (17 Nov, the user: F3 held the robot until a restart with the
    # odometry steady again). 0 = never (hold until ~/reset, as before).
    odom_release_s: float = 3.0
    # ... only that close to the last good pose: further, FAST-LIO settled somewhere wrong
    # (C1, 17 Nov: steady again 7.1 m off, outside the 2 x 2 course; F3 / C6 9 and 36 cm).
    odom_release_max_m: float = 0.5
    # Like climb_routine: on ABORTED, and on Ctrl+C while this node is driving,
    # send manual mode (0x21010C02, what lite3_manual sends). In auto mode the
    # handheld remote does NOT stop the robot; manual mode does.
    manual_on_abort: bool = True
    # Tip-over guard: mean roll or pitch (vs the standing attitude) over
    # tilt_window beyond these -> ABORTED, whenever this node is driving. The
    # manual_1 bag (6 Nov, dog walked over and turned on all three modules)
    # peaked at 10 deg roll and 18 deg pitch (0.4 s means); terrain_2 (5 Nov)
    # passed 29 deg pitch, then 130 deg roll, on its way over. 0 = off.
    max_roll_deg: float = 30.0
    max_pitch_deg: float = 35.0
    tilt_window: float = 0.3


@dataclass
class Params:
    node: NodeParams = field(default_factory=NodeParams)
    topics: TopicParams = field(default_factory=TopicParams)
    height_map: MapParams = field(default_factory=MapParams)
    robot: RobotParams = field(default_factory=RobotParams)
    ground: GroundParams = field(default_factory=GroundParams)
    classifier: ClassifierParams = field(default_factory=ClassifierParams)
    trigger: TriggerParams = field(default_factory=TriggerParams)
    align: AlignParams = field(default_factory=AlignParams)
    gait: GaitParams = field(default_factory=GaitParams)
    crossing: CrossingParams = field(default_factory=CrossingParams)
    exit_check: ExitParams = field(default_factory=ExitParams)
    safety: SafetyParams = field(default_factory=SafetyParams)


def parse_code(text) -> int:
    """Parse '0x21010300' (or a plain int) into an int. Raises ValueError."""
    if isinstance(text, bool):
        raise ValueError(f'invalid command code: {text!r}')
    if isinstance(text, int):
        return text
    try:
        return int(str(text).strip(), 0)
    except ValueError:
        raise ValueError(f'invalid command code: {text!r}') from None


def flatten_params(p: Params) -> Dict[str, object]:
    """Return {'section.field': value} for every parameter."""
    out = {}
    for sec in fields(p):
        sub = getattr(p, sec.name)
        for f in fields(sub):
            out[f'{sec.name}.{f.name}'] = getattr(sub, f.name)
    return out


def params_from_flat(values: Dict[str, object], strict: bool = True) -> Params:
    """Build Params from a flat dict. Unknown keys raise if strict."""
    p = Params()
    unknown = []
    for key, value in values.items():
        if '.' not in key:
            unknown.append(key)
            continue
        sec_name, field_name = key.split('.', 1)
        sub = getattr(p, sec_name, None)
        if sub is None or not is_dataclass(sub) or not hasattr(sub, field_name):
            unknown.append(key)
            continue
        default = getattr(sub, field_name)
        setattr(sub, field_name, _coerce(value, default, key))
    if unknown and strict:
        raise ValueError(f'unknown parameter(s): {sorted(unknown)}')
    return p


def _coerce(value, default, key):
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        raise ValueError(f'{key}: expected bool, got {value!r}')
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{key}: expected int, got {value!r}')
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{key}: expected float, got {value!r}')
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError(f'{key}: expected str, got {value!r}')
        return value
    return value


# lite3_elevation_mapper's cell size (its config/params.yaml: resolution 0.04).
MAPPER_RESOLUTION = 0.04
# Smallest commands Robot 3 was seen to obey in auto mode (korea_gt HANDOFF, 29 Oct).
ROBOT_MIN_SIDEWAYS = 0.05
ROBOT_MIN_FORWARD = 0.10
ROBOT_MIN_TURN = 0.20


def validate_params(p: Params) -> Tuple[List[str], List[str]]:
    """Return (errors, warnings). Errors mean the node must not start."""
    errors, warnings = [], []

    def need(cond, msg):
        if not cond:
            errors.append(msg)

    need(p.node.rate_hz > 0, 'node.rate_hz must be > 0')
    need(p.node.debug_rate_hz > 0, 'node.debug_rate_hz must be > 0')
    need(p.node.imu_rate_units in ('rad', 'deg'), "node.imu_rate_units must be 'rad' or 'deg'")
    need(p.node.idle_release_s >= 0.0, 'node.idle_release_s must be >= 0')
    need(p.height_map.max_std >= 0.0, 'height_map.max_std must be >= 0')
    need(p.height_map.obstacle_min_height > 0.0, 'height_map.obstacle_min_height must be > 0')
    if p.height_map.obstacle_min_height <= p.classifier.max_region_height:
        warnings.append(
            f'height_map.obstacle_min_height ({p.height_map.obstacle_min_height:.2f}) <= '
            f'classifier.max_region_height ({p.classifier.max_region_height:.2f}): no region '
            'can ever be "too high", so only the stairs check keeps this node off the stairs.')
    if 0.0 < p.height_map.max_std < 0.03:
        warnings.append(f'height_map.max_std {p.height_map.max_std} m forgets the cells under '
                        'the feet within a few seconds; the exit check needs them (0.05 keeps '
                        'about 20 s)')
    need(p.classifier.step_window % 2 == 1, 'classifier.step_window must be odd')
    need(p.classifier.rough_window % 2 == 1, 'classifier.rough_window must be odd')
    need(p.classifier.stairs_platform_cells % 2 == 1 and p.classifier.stairs_platform_cells >= 3,
         'classifier.stairs_platform_cells must be odd and >= 3')
    need(p.classifier.stairs_search_cells >= 1, 'classifier.stairs_search_cells must be >= 1')
    if p.classifier.stairs_check and \
            p.classifier.stairs_wall_height <= p.height_map.obstacle_min_height:
        errors.append('classifier.stairs_wall_height must be above height_map.obstacle_min_height')
    if not p.classifier.stairs_check:
        warnings.append('classifier.stairs_check is off: the first stair step can trigger this '
                        'node. Disable it near the stairs (~/enable false).')
    need(p.trigger.lookahead >= p.align.standoff + 0.2,
         'trigger.lookahead must be at least align.standoff + 0.2 m')
    need(p.crossing.no_contact_distance > p.align.standoff + 0.1,
         'crossing.no_contact_distance must exceed align.standoff + 0.1 m (the walk in)')
    need(p.align.lane_depth > p.align.entry_depth, 'align.lane_depth must exceed entry_depth')
    need(p.crossing.merge_gap >= 0.0, 'crossing.merge_gap must be >= 0')
    if p.align.standoff < 0.25:
        warnings.append(f'align.standoff {p.align.standoff:.2f} m: turning and the gait '
                        'switch can put a front foot on the edge this close (0.35 advised)')
    if p.crossing.planner_after_mid and p.crossing.planner_max_wz > 0.25:
        warnings.append('crossing.planner_max_wz > 0.25 rad/s: turning on the terrain in '
                        'H-Step is the most likely way to fall')
    need(p.trigger.debounce_ticks >= 1, 'trigger.debounce_ticks must be >= 1')
    need(p.trigger.miss_ticks >= 0, 'trigger.miss_ticks must be >= 0')
    need(50.0 <= p.classifier.region_height_percentile <= 100.0,
         'classifier.region_height_percentile must be in 50..100')
    need(p.classifier.fringe_cells >= 0, 'classifier.fringe_cells must be >= 0')
    need(0.0 < p.classifier.stairs_flat_share <= 1.0, 'classifier.stairs_flat_share in (0, 1]')
    need(p.classifier.stairs_level_tol > 0.0, 'classifier.stairs_level_tol must be > 0')
    need(p.classifier.stairs_min_platform_cells >= 1,
         'classifier.stairs_min_platform_cells must be >= 1')
    need(p.classifier.min_interior_cells >= 1, 'classifier.min_interior_cells must be >= 1')
    need(p.height_map.memory_s >= 0.0, 'height_map.memory_s must be >= 0')
    need(p.height_map.memory_radius > 0.0, 'height_map.memory_radius must be > 0')
    need(p.align.max_shift > 0.0, 'align.max_shift must be > 0')
    need(p.crossing.wall_min_cells >= 1, 'crossing.wall_min_cells must be >= 1')
    need(p.crossing.wall_core_half_width > 0.0, 'crossing.wall_core_half_width must be > 0')
    need(p.crossing.side_clearance >= 0.0, 'crossing.side_clearance must be >= 0')
    need(p.align.converge_factor >= 1.0, 'align.converge_factor must be >= 1')
    need(p.align.converge_time > p.align.settle_time,
         'align.converge_time must be longer than align.settle_time')
    need(p.ground.relevel_count >= 2, 'ground.relevel_count must be >= 2')
    need(p.ground.relevel_tolerance > 0.0, 'ground.relevel_tolerance must be > 0')
    need(p.ground.relevel_radius > 0.0, 'ground.relevel_radius must be > 0')
    need(0.0 < p.ground.relevel_share_hint <= 1.0, 'ground.relevel_share_hint must be in (0, 1]')
    need(0.0 < p.ground.relevel_share <= 1.0, 'ground.relevel_share in (0, 1]')
    need(p.ground.floor_min_cells >= p.ground.min_cells,
         'ground.floor_min_cells must be >= ground.min_cells')
    need(0.0 < p.crossing.wall_stop_distance < p.crossing.wall_lookahead,
         'crossing.wall_stop_distance must be > 0 and < crossing.wall_lookahead')
    need(p.crossing.stuck_time > 0.0 and p.crossing.stuck_distance > 0.0,
         'crossing.stuck_time and stuck_distance must be > 0')
    need(p.crossing.blocked_timeout > 0.0, 'crossing.blocked_timeout must be > 0')
    need(p.safety.max_roll_deg >= 0.0 and p.safety.max_pitch_deg >= 0.0,
         'safety.max_roll_deg / max_pitch_deg must be >= 0 (0 = off)')
    need(p.safety.tilt_window > 0.0, 'safety.tilt_window must be > 0')
    if p.safety.max_roll_deg == 0.0 or p.safety.max_pitch_deg == 0.0:
        warnings.append('safety.max_roll_deg / max_pitch_deg is 0: the tip-over abort is off')
    if p.height_map.memory_s == 0.0:
        warnings.append('height_map.memory_s is 0: cells under the robot are forgotten after '
                        'about 20 s, and the exit check can pass on unknown ground')
    if not p.crossing.planner_when_blocked and not p.crossing.planner_after_mid:
        warnings.append('crossing.planner_when_blocked and planner_after_mid are both false: '
                        'the robot cannot turn on the terrain (a wall ahead means waiting, '
                        'then ABORTED)')
    need(p.trigger.pending_hold_s >= 0.0, 'trigger.pending_hold_s must be >= 0')
    need(1 <= p.trigger.feet_on_uneven_min <= 4, 'trigger.feet_on_uneven_min in 1..4')
    need(p.align.pos_tolerance > 0 and p.align.yaw_tolerance_deg > 0,
         'align tolerances must be > 0')
    need(p.crossing.max_vx <= p.safety.max_vx, 'crossing.max_vx exceeds safety.max_vx')
    need(p.trigger.lookahead + p.robot.body_length < 3.0,
         "trigger.lookahead too long for the mapper's 6 x 6 m window")
    need(p.gait.send_times >= 1, 'gait.send_times must be >= 1')
    need(p.gait.send_gap >= 0.0, 'gait.send_gap must be >= 0')
    need(p.safety.odom_jump_max > 0.0, 'safety.odom_jump_max must be > 0')
    need(p.safety.odom_bad_n >= 2, 'safety.odom_bad_n must be >= 2')
    need(p.safety.odom_release_s >= 0.0, 'safety.odom_release_s must be >= 0')
    need(p.safety.odom_release_max_m > 0.0, 'safety.odom_release_max_m must be > 0')

    try:
        flat = parse_code(p.gait.flat_code)
        if flat == 0:
            errors.append('gait.flat_code is 0x0')
    except ValueError as e:
        errors.append(f'gait.flat_code: {e}')
    try:
        rugged = parse_code(p.gait.rugged_code)
        if rugged == 0:
            warnings.append('gait.rugged_code is 0x0. Crossing is blocked unless node.dry_run '
                            'is true (RUG general is 0x21010401, H-Step 0x21010407).')
    except ValueError as e:
        errors.append(f'gait.rugged_code: {e}')
    sending = (p.gait.send_times - 1) * p.gait.send_gap
    if p.gait.settle_time < sending + 1.0:
        warnings.append(f'gait.settle_time {p.gait.settle_time} s: the code is still being '
                        f'sent for {sending:.1f} s after the switch; allow about 1.5 s more')
    if p.gait.flat_settle_time < sending + 0.5:
        warnings.append(f'gait.flat_settle_time {p.gait.flat_settle_time} s: the code is still '
                        f'being sent for {sending:.1f} s after the switch; allow 0.5 s more')

    if not p.node.dry_run and p.node.step_mode is False:
        warnings.append('dry_run is false and step_mode is false: the robot will '
                        'act without confirmation. Use step_mode for first runs.')
    touch = p.robot.foot_radius + 1.5 * MAPPER_RESOLUTION + p.align.pos_tolerance
    if p.align.standoff < touch - 1e-9:
        warnings.append(
            f'align.standoff ({p.align.standoff:.2f} m) < foot radius + 1.5 cells + '
            f'pos_tolerance ({touch:.2f} m): the staging pose itself can read as a foot on '
            'uneven cells, so APPROACH ends early by "overshoot"')
    slow = []
    if p.align.min_lin_cmd < ROBOT_MIN_SIDEWAYS:
        slow.append(f'align.min_lin_cmd {p.align.min_lin_cmd}')
    if p.align.min_ang_cmd < ROBOT_MIN_TURN:
        slow.append(f'align.min_ang_cmd {p.align.min_ang_cmd}')
    if p.crossing.straight_speed < ROBOT_MIN_FORWARD:
        slow.append(f'crossing.straight_speed {p.crossing.straight_speed}')
    if slow:
        warnings.append('below the smallest commands Robot 3 was seen to obey (0.05 m/s '
                        'sideways, 0.10 m/s forward, 0.2 rad/s turning): ' + ', '.join(slow)
                        + '. Smaller ones may not move it, and APPROACH would time out.')
    if p.exit_check.imu_mean_tol_deg < 2.0:
        warnings.append('exit_check.imu_mean_tol_deg < 2 deg: trotting noise may block exit')
    return errors, warnings


def rugged_code_configured(p: Params) -> bool:
    try:
        return parse_code(p.gait.rugged_code) != 0
    except ValueError:
        return False
