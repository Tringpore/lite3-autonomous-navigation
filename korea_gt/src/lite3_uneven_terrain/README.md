# lite3_uneven_terrain

Uneven terrain supervisor for the Lite3, as a package of the `korea_gt` workspace. It
crosses the course's rough-ground modules (block field, crossed ramps, slotted ladder frame,
up to about 15 cm) and leaves the stairs to `lite3_climb`.

It does six things:
1. Spots rough ground in the planner's direction of travel: blocks, wedges, slots and
   trenches (below the floor too), up to about 24 cm.
2. Squares the robot up to it and moves onto the best lane, 0.35 m out.
3. Stops, switches to the rugged gait (RUG general `0x21010401`), then walks straight across.
4. Stops for walls on the terrain and lets the planner turn the robot there (the course
   turns 90 degrees on the ladder).
5. Treats back-to-back modules as one zone.
6. Switches back to the flat gait once the rear feet are past the zone and the body is level.

It aborts (zero speed, manual mode) if the body tips past 30 deg roll or 35 deg pitch, if it
walks 8 s on the terrain without moving 8 cm, or if it waits 10 s at an obstacle with no
planner, or with one that only pushes into it (a planner commanding a stop is in control).

On flat ground it passes the planner's commands straight through. With no planner it
publishes nothing, so `climb_routine` and `descend_routine` can drive.

## Changes for lite3_tiles (8 Nov)

The tile executor (`lite3_tiles`) now runs this node inside its own process
(`tiles.launch.py`, `in_process:=true`) and drives its timing; run alone, it behaves as before.
Each change below came from a simulated or real failure:

- **`keep_rugged`** (`sm.keep_rugged`, service `~/keep_rugged`, default off): after a zone, hold
  the rugged gait in a new state **RUGGED_HOLD** instead of switching to flat, pass the planner
  through, and cross the next module straight away (no approach, no gait switches). The tile
  executor sets it when another module is at most 2 flat tiles ahead on its route: only it knows
  the route. It saves about 10-15 s per module.
- **First floor estimate below the feet can be ignored** (`ground.max_below_feet`, 0 = off by
  default; `lite3_tiles`' `tiles.launch.py` sets 0.05 m, its runs start on the floor). With walls
  hiding the course and the start tile's floor too close to see, the only flat level in view was
  the slot bottoms of a slotted ladder ahead (-0.10 m): it became the floor and every flat tile
  read uneven. Launched standing on the floor, the floor is at the feet. Later estimates are
  unchanged (on a module the floor is below the feet; `max_jump` guards them).
- **Blocked at an obstacle with a planner commanding a stop: no abort.** The executor stands
  still facing a wall to look or take a curtain photo; that aborted after 10 s. The abort is
  kept for no planner, or a planner pushing into the obstacle (as the comment always said).
- `tick()`: one control tick for a host that drives the timing.

## How it fits into korea_gt

```
korea_gt_bringup stack.launch.py
  lite3_launcher (FAST-LIO + odom_relay) ──/odom──────────────────────┐
  lite3_elevation_mapper ──/elevation_mapper/elevation_map (GridMap)──┤
course bridge ──/imu/data──────────────────────────────────────────────┤
planner (Nav2 or a test publisher) ──/cmd_vel_nav──────────────────────┼─> uneven_terrain_node
                                                                       │     ├─> /cmd_vel
                                                                       │     └─> /simple_cmd
```

| Needed | Comes from (korea_gt) | Was, before |
| --- | --- | --- |
| Height map | `lite3_elevation_mapper` GridMap: lidar + depth **image**, 0.9 quantile top surface, Kalman variance | own map from `/cloud_registered` + `/camera/depth/points` (the depth cloud overloads the course bridge) |
| GridMap decoding | `lite3_step_detector.node.msg_to_grid` | n/a |
| Pose | `/odom` from `lite3_launcher`'s odom_relay: `odom -> base_link`, level at start | `/Odometry` + LiDAR mount + gravity alignment |
| Odometry jumps | `lite3_climb.descent.OdomFilter` (5 cm jumps ignored, 10 in a row = ran away) | own jump check that cleared the map |
| Gait / mode codes | `lite3_climb.climb_test.SIMPLE_QOS` (reliable + transient local), `MANUAL_CODE`; rugged gait RUG general `0x21010401` (`gait.rugged_code`; H-Step `0x21010407` is the alternative) | default QoS, which the course bridge drops |
| IMU roll / pitch | `lite3_climb.climb_test.tilt_from_imu` | own quaternion reader |
| Preflight | `lite3_climb preflight` runs first, then the checks only this node needs | everything duplicated |
| Launch | `stack:=true` includes `korea_gt_bringup stack.launch.py` | own camera TF |

## The logic

```
FLAT ──(rough ground in the corridor, 3 ticks, planner driving)──> APPROACH
FLAT ──(a foot already on rough cells, planner driving)──────────> SWITCH_TO_RUGGED
FLAT ──(body tilted 4 deg on unmapped ground, planner driving)───> SWITCH_TO_RUGGED
APPROACH ──(square, on the lane, 0.35 m out, settled 0.5 s)──────> SWITCH_TO_RUGGED
APPROACH ──(terrain no longer seen)──────────────────────────────> FLAT     (false alarm)
APPROACH ──(20 s timeout / no feasible entry)────────────────────> ABORTED  (manual mode)
SWITCH_TO_RUGGED ──(2.5 s and roll/pitch rate RMS < 25 dps)──────> CROSSING
CROSSING ──(obstacle 0.2 m ahead: no forward; planner steers)────> CROSSING
CROSSING ──(rear feet past the zone, nothing within 1 m ahead)───> EXIT_CONFIRM
CROSSING ──(stuck 8 s / blocked 10 s with nothing turning)───────> ABORTED  (manual mode)
any, while driving ──(roll > 30 deg or pitch > 35 deg)───────────> ABORTED  (manual mode)
EXIT_CONFIRM ──(still clear + IMU level vs standing, 1.2 s)──────> SWITCH_TO_FLAT
EXIT_CONFIRM ──(rough cells under or ahead of the feet again)────> CROSSING
SWITCH_TO_FLAT ──(2.5 s)─────────────────────────────────────────> FLAT
```

Step by step, on the three course modules (block field, crossed ramps, slotted ladder frame):

1. **Detect.** Rough ground within 1.2 m of the leading feet, in the planner's direction of
   travel.
2. **Square up.** Fit the near edge (RANSAC) and turn to face it, so the direction of
   motion is perpendicular to the edge and both front feet meet it together.
3. **Pick the lane.** Each candidate lane (±0.25 m around the module centre, and never
   more than 0.45 m sideways from the robot's own line) is scored over the whole module, as
   deep as the module is (at most 1.4 m), along both foot tracks:
   - first step: the worst |height − current foot height| in the first 15 cm, which is
     "the cells closest to where the feet are now"
   - the worst step along either track
   - unmapped cells on the tracks
   - distance from the module centre
   - clearance: a lane passing within 10 cm of a wall pays for it (an inflation cost, as
     in dddmr_navigation's perception layer)

   The module centre is taken only within reach of the robot's line: back-to-back modules
   can be one region 2.7 m wide whose middle is behind a wall (the course in the manual_1
   bag). Lanes whose body corridor touches a wall are rejected. If no lane beats the centre by
   2 cm, the centre is used. The slotted ladder always gets the centre, because its slots
   run the full width. A locked lane is only replaced by one at least 2 cm better, so the
   target does not flip-flop during the approach.
4. **Stop 0.35 m out, switch to the rugged gait standing still.** Within 6 cm / 5 deg of the staging
   pose for 0.5 s, or within twice that for 3 s (the standing dog sways 3 to 4 cm). In step
   mode the request stays up while it is that close. At 0.35 m, not 0.10 m: turning on
   the spot swings the front feet forward by up to about 6 cm, and the gait switch marches
   in place. The code is sent 3 times, 0.5 s apart, like `climb_routine`; then the node
   waits for the body to settle.
5. **Walk in and across, straight.** At 0.15 m/s, holding the entry heading and the lane
   (sideways correction only, to stay off the walls). The planner is ignored on the
   terrain, with two exceptions, both capped at 0.15 rad/s of turn:
   - **an obstacle ahead** (3 or more solid cells: walls, too-tall cells, deep holes) within
     0.2 m of the front feet and in front of the body (within 18.5 cm of the centre line): no further forward
     (posts beside the body only make it sidestep away); a fresh planner command steers for the rest of the zone
     (`crossing.planner_when_blocked`, on). Without a planner the robot waits, then
     aborts after 10 s.
   - with `crossing.planner_after_mid: true` (off), once all four feet are past the entry
     edge and the body is past the middle of the zone.

   When the planner steers, the lane line moves with the robot; if it goes silent, the
   robot goes straight on along the heading it chose.
6. **One zone for back-to-back modules.** If eligible rough cells start within 1 m ahead of
   the front feet, the robot stays rugged. Blocks, ramps and ladder in a row mean one
   switch in and one switch out.
7. **Exit.** Geometry first: the rear feet (base − 0.1745 m − foot radius) must be 6 cm past
   the zone's far edge on the lane, measured with the map and `/odom`, and all four feet
   must be on mapped flat cells. Then the IMU confirms: mean roll and pitch within 3°
   **of the standing attitude** (so a mounting offset does not count), with a standard
   deviation within 1.5°, over 1.2 s. The tolerance is 3°, not 2°: H-Step rocks the body
   2 to 3° on flat floor, and the ladder frame and block tops are level while the robot is
   still on them, so level alone never decides the exit. On the manual_1 bag 94% of the
   1.2 s windows walking on flat floor passed, and 0 to 13% on the modules.

   The map forgets cells after about 20 s unseen, and the cells under the robot are never
   seen. The node keeps a **terrain memory** (`height_map.memory_s`, 120 s, within 1 m of
   the robot): a cell the map no longer knows keeps its last class, so standing on a
   module (step mode, turning on the spot) does not turn the ground under the feet into
   'unknown', which the exit check could pass on.
8. **Back to flat** standing still, then the planner gets control again.

How the mapper is used (`map_input.py`, `terrain_classifier.py`). All three layers of
`lite3_elevation_mapper`'s GridMap are read:
- **elevation:** cell heights, for the classifier, the lane scores and the foot height.
- **variance:** which cells are known. A standard deviation of at most 0.05 m keeps about
  20 s of memory for the cells under the feet.
- **step:** the classifier's local step feature. Next to walls and unmapped cells it is
  recomputed from the masked map, so a wall does not make the floor beside it look rough.
  If a message has no step layer, it is computed with the mapper's own
  `ElevationGrid.step_height`.

Floor height: the flat level nearest the feet (base z − nominal base height) within 1.2 m
of the robot, among levels of at least 100 cells so that a module top the robot stands on
is not taken (heights in 2 cm bins, at least 30 cells), not the median of all flat cells
(standing in front of a module, its top was most of the cells in view) and not the lowest
level (the course stands on a platform; the lab floor beside it is 13 to 17 cm lower). A
"floor" more than 5 cm above the feet is refused.

Classification:
- A cell is uneven when its step is over 4 cm, its roughness over 2 cm, its height off the
  floor over 5 cm (above or below: the ladder's slots are 10 cm below the floor), or its
  slope over 15°. A cell 25 cm or more above the floor, or 30 cm or more below it (a hole,
  a drop), is an obstacle.
- Regions under 12 cells are noise.
- A region's height is the 95th percentile of its **interior** (cells at least one cell
  from any obstacle or unknown cell), not its highest cell: the highest cell is almost
  always the foot of a wall the mapper only partly saw (21 to 25 cm on the manual_1 bag,
  module interiors at most 12 cm). Regions over 24 cm are left alone.
- Stairs are left to `lite3_climb`. A region is stairs when it touches a raised platform
  that is tread-sized (obstacle cells under 42 cm, 5 x 5 cells after erosion, at least 8
  cells) **and** it is itself one flat raised step (half its interior within ±1.5 cm of
  one level, 6 cm or more up). Blocks, wedges and slots are not flat steps; bits of wall
  are not treads.
- Feet read `uneven` (eligible region), `rough` (too high, not stairs: still forces
  H-Step), `obstacle` (stairs, obstacle cells), `flat` or `unknown`.

Safety: on ABORTED, and on Ctrl+C while driving, the node sends zero speed and manual mode
(`lite3_manual`'s code). In auto mode the handheld remote does not stop the robot. The
tip-over guard (mean roll / pitch over 0.3 s, against the standing attitude) only acts
while this node drives: with no planner in FLAT, `climb_routine` may be on the stairs at
25 degrees.

## Run it (robot-pc)

Every terminal:
```bash
source ~/ros2_ws/install/setup.bash && source ~/lite3_ws/install/setup.bash && source ~/korea_gt/install/setup.bash
```

```bash
# robot standing still on level floor, in front of the terrain
ros2 launch lite3_uneven_terrain uneven_terrain.launch.py stack:=true           # stack + node, dry run
ros2 run lite3_uneven_terrain preflight_check --ros-args --params-file \
    $(ros2 pkg prefix lite3_uneven_terrain)/share/lite3_uneven_terrain/config/uneven_terrain.yaml
ros2 topic pub -r 10 /cmd_vel_nav geometry_msgs/msg/Twist "{linear: {x: 0.15}}"   # test planner
ros2 topic echo /uneven_terrain_node/state
```
Live, pausing at every transition: `dry_run:=false step_mode:=true`, then `lite3_auto`, and
`ros2 service call /uneven_terrain_node/continue std_srvs/srv/Trigger` at each step.

Services: `~/continue`, `~/reset` (back to FLAT via the flat gait; also clears an odometry
runaway and the terrain memory, since a restarted stack starts a new odom frame),
`~/status`, `~/enable` (false: pure pass-through).
Debug: `~/state`, `~/debug` (JSON), `~/class_map` (OccupancyGrid in `odom`), `~/markers`,
`~/cmd_vel_preview`, `~/gait_preview`. The height map itself is the mapper's GridMap.

## Tests

```bash
cd ~/korea_gt && colcon build --symlink-install --packages-select lite3_uneven_terrain
source install/setup.bash
cd src/lite3_uneven_terrain && python3 -m pytest test -q
```
The simulated runs build the map with `lite3_elevation_mapper.grid.ElevationGrid`, the
mapper's own code. They cover:
- the original test patch
- the real crossed-ramps box from the wedge_still bag (`test_bag_wedge_still.py`)
- the three course modules (`test_course_modules.py`): blocks, crossed ramps, slotted ladder,
  and all three back to back as one rugged zone
- an IMU mounting offset, and the optional planner handoff after the middle
- walking up to the lab stairs: stays FLAT
- sideways onto unmapped ground
- the planner going silent
- the modules **as measured** on 6 Nov (`test_robustness_sim.py`): the slot ladder over
  the rungs and along the slots, two block fields, the crossed wedges
- the **course layout of the manual_1 bag**: approach corridor, the ladder, the back wall,
  a 90 degree turn on the ladder, the wedges and the blocks: one rugged zone, no wall touched
- **unknown terrain**: 8 random modules of the same difficulty (block grids, wedges,
  trenches, bumps, stepping stones in any direction, −10 to +13 cm), and two entered at
  20 degrees and 35 cm off centre

`test_robustness_units.py` checks each robustness rule on its own (wall feet, slots below
the floor, stairs signatures, floor level and level changes, deep holes, memory, wall stop,
solid walls and planner turn, stuck, tip-over, gait settle, lane clearance and shift).
`test_bag_manual_1.py` and `test_bag_manual_2.py` replay maps and IMU from the two manual
runs. `test_integration.py` checks the parts that tie into
korea_gt.

## Checked against a real bag (wedge_still, 5 Nov)

The crossed-ramps box, robot standing in manual mode about 0.9 m in front of it. The bag was
replayed offline through the mapper's own fusion code and this pipeline
(`test/test_bag_wedge_still.py`, data in `test/data/`). It found and fixed:

| Found | Effect | Fix |
| --- | --- | --- |
| Floor estimate took the box top (+0.096 m) for the floor (−0.079 m) | every region "too high": the box never triggered | floor = lowest flat level; a floor above the feet is refused |
| Box peaks at 0.217 m (high end of a slab) | over the 0.20 m `max_region_height`: never triggered | limit 0.24 m (obstacles stay at 0.25 m) |
| `/imu/data` header stamps are robot uptime (~600 s), not wall time | none for the node: it stamps IMU on arrival | noted; don't use IMU header stamps |

With the fixes: floor −0.079 m (step detector: −0.082 m), approach triggered at 1.3 s, entry
square to the box (edge 3° off, snapped), centre lane, body clear of both walls. A
closed-loop simulated crossing of the measured box completes: rugged whenever a foot is on
it, flat only once the rear feet are past the far edge.

Measured box: front lip 18 to 21 cm over most of the width (11 to 12 cm on a strip
narrower than the feet), slabs 9 to 21 cm, walls 0.85 m apart. The 20 cm lip is above the
lab stairs' 14 cm risers, the tallest step tested on the robot so far: test the first
step in step mode and watch it.

Topic timing in the bag: `/odom` 10 Hz (largest gap 171 ms, timeout 300 ms), `/imu/data`
157 Hz (largest gap 57 ms), Livox 10 Hz, depth image 30 Hz. Only 2 of 549 clouds lacked TF.

## Checked against the first two live bags (terrain_1 and terrain_2, 5 Nov)

Run 1: the dog never moved (IMU and odometry flat while `/cmd_vel` was 0.15 to 0.19 m/s), so
APPROACH timed out. That is the robot or the bridge, not this node: check that it walks on a plain
`/cmd_vel` in auto mode first. Run 2 (step mode) stayed FLAT while the dog walked onto the box in the
flat gait and flipped. Replaying the recorded maps through the pipeline found three causes:

| Found | Effect | Fix |
| --- | --- | --- |
| The module's far wall (3 to 4 cells thick, seen low) passed the 3 x 3 platform test | the box was flagged "stairs" on 65 to 95% of the maps, so it was often not eligible | `classifier.stairs_platform_cells` 3 -> 5 (a 20 cm tread still counts); hits on 93 to 95% of maps, no stairs flags |
| One tick without terrain restarted the debounce | a flickering trigger took 15 s to fire, and the walk-in never stopped in time | `trigger.miss_ticks` 10: only 10 misses in a row restart it |
| In step mode a withdrawn trigger let the planner pass straight through | the dog walked on while "holding" | `trigger.pending_hold_s` 2 s of zero speed in FLAT |

The height limits (`obstacle_min_height` 0.25, `max_region_height` 0.24) were tried at 0.30 and 0.28
and made no difference on these bags, so they are unchanged. Re-check the lab stairs in step mode
after the 5 x 5 platform change: the stairs check is what keeps this node off them.

## Checked against the manual run (manual_1, 6 Nov)

The dog was walked by hand from the approach corridor onto the slotted ladder, turned on
it, walked over the crossed wedges and the block field (turning on each), and back. The
modules as measured: ladder rungs 5 cm, flush with the platform the course stands on,
slots 17 cm wide and 10 cm deep; blocks 12 x 12 cm, 1 to 10 cm; four 46 x 46 cm wedges at
15 degrees, 13 cm. The bag (`/odom`, `/imu/data`, the mapper's GridMap) was replayed through
the pipeline; maps and IMU excerpts are in `test/data/manual_1_maps.npz`.

| Found | Effect | Fix |
| --- | --- | --- |
| Every module's highest cell was the foot of a partly seen wall (21 to 25 cm; interiors at most 12 cm) | modules flipped to 'too high'; feet on the blocks read 'obstacle' 99% of the time, ladder 56%, wedges 37% | region height = 95th percentile of the interior; feet now read 'uneven' 97 to 99% of the time on all three |
| Small flat blocks of wall (1 to 12 cells after the 5 x 5 erosion) touched the whole course | once the heights were fixed, the course was 'stairs' on every map | stairs = tread-sized platform **and** a flat raised step; 0% stairs flags, the lab stairs still flagged |
| The course stands on a platform; the lab floor is 13 to 17 cm lower | the 'lowest level' floor could make the whole platform uneven | floor = the level nearest the feet |
| The course turns 90 degrees on the ladder, back wall straight ahead | the crossing walked straight on, into the wall | obstacle stop on the terrain, planner steers; lanes within 0.45 m of the robot's line |
| The map forgets the cells under the robot after ~20 s | standing on a module, the feet read 'unknown'; the exit could pass | terrain memory, 120 s within 1 m |
| Nothing stopped a walk that made no progress, or a tip-over | a stuck or falling robot kept walking | stuck (8 s / 8 cm) and tilt (30 / 35 deg) aborts |
| Roll / pitch peaked at 10 / 18 deg (0.4 s means), body rates while walking 10 to 65 dps | | limits above; gait settle on roll/pitch rate RMS, not the peak of all axes |

The IMU exit check tells flat walking from the modules (94% vs 0 to 13% of windows level).
`/imu/data` angular velocity is rad/s.

## Replayed end to end (manual_2, 6 Nov)

The second manual run: the ladder, wedges and blocks walked over twice, turning on each,
then down off the course platform onto the lab floor (about 10 cm lower). The whole bag
was fed through the pipeline the way `uneven_terrain_node` feeds it (odometry to pose,
`/imu/data` through `lite3_climb`'s tilt reader, the GridMap through `msg_to_grid`, a tick
every 50 ms on the bag's receive times), three ways: no planner, the dog's own motion as
the planner, and step mode with every transition confirmed. Checked on every one of the
2441 ticks: no exception, every command finite and inside the safety limits, nothing
moving during a gait switch, an abort or while waiting for `~/continue`, valid gait
requests, the debug JSON serialisable, and nothing published while idle. All held, and
manual_1 passes the same replay. Feet on the modules read 'uneven' 88 to 100% of the
time (the wedges' low ends are floor height).

| Found | Effect | Fix |
| --- | --- | --- |
| Stepping off the platform, the 10 cm lower lab floor was over `ground.max_jump` | the floor never followed: the lab floor stayed 'uneven' | a new level under the feet, with 80% of the known cells within 0.6 m smooth and on it, becomes the floor after 10 maps; the ladder's slot bottoms (rungs between them) do not |
| Single tall cells and floor cells flagged only for a steep edge, in the walk's path | the crossing stopped for 'walls' over the wedges and blocks | only solid cells (tall, deep or remembered) count, and at least `crossing.wall_min_cells` (3) of them |

Still stopping, correctly: clusters of 3 to 4 cells 34 to 50 cm tall inside the course,
moving with the dog (the operator walking beside it), and the back wall. Keep people
out of the course on autonomous runs. The test-only parts of this replay, with the
dog not following the node's commands, are not judged (approach re-plans, the exit).

## Live runs that stalled (terrain_3, terrain_4, terrain_5, 6 Nov, step mode)

All three stood still and aborted.

| Run | What happened | Cause | Fix |
| --- | --- | --- | --- |
| terrain_4, terrain_5 | APPROACH, 20 s, then ABORTED (approach timed out) | standing at the staging pose the reported position wanders 3 to 4 cm (sway + FAST-LIO) and each 0.05 m/s correction overshoots; the step-mode request `APPROACH -> SWITCH_TO_RUGGED` was up for 0.5 to 1 s and withdrawn again, six times; every `~/continue` (1 to 2 s to start from the shell) found nothing pending | tolerances 6 cm / 5 deg (were 3 cm / 3 deg); a requested switch stays up while the robot is within twice the tolerances; within twice the tolerances for 3 s also switches. Replayed on the recorded poses: switches on the first `~/continue`, 3.4 to 4 s in |
| terrain_3 | switched to H-Step, then CROSSING stopped for an 'obstacle 0.10 m ahead', ABORTED after 10 s | the doorway into the ladder area: posts 18 to 26 cm either side of the centre line, inside the wall scan (body + 3 cm). The forward-only test planner cannot turn away | only solid cells in front of the body itself (within 18.5 cm of the centre line, not body + 3 cm + half a cell) are a wall ahead; posts beside the body make it sidestep toward the side with more room (centres it in a doorway) |

## Known limits

- Measure the modules before the first live run. A region taller than 24 cm
  (`classifier.max_region_height`), or any cell 25 cm or more above the floor
  (`height_map.obstacle_min_height`), makes that region "not ours" or an obstacle.
- H-Step plans no footholds. The lane choice keeps the feet off the worst blocks, but each
  footfall lands where the stride puts it.
- On the terrain the robot only turns when an obstacle stops it (or after the middle with
  `crossing.planner_after_mid`). A course that turns in the open, with no wall to stop
  at, goes straight on until the terrain ends. Test turns in step mode first.
- The gait code is not acknowledged (the course `transfer` publishes no gait state). Watch the robot during the settle.
- A person walking across the path can become the target of a plan. Keep the path clear.
- Stuck detection only sees odometry: a foot caught in a slot while the body still moves
  is not 'stuck'. Use step mode for the first runs.
- A large raised platform the robot climbs onto while CROSSING (bigger than the 1 m merge gap) stays
  'uneven' until the robot is back in FLAT and the floor is re-estimated: the robot stays
  in H-Step on it. Safe, but slow.
- The simulated robot tilts its body with the foot heights (no leg compensation); the
  real dog stayed within 10 deg roll / 18 deg pitch on the modules.
- `flat_code` `0x21010300` is in the official list but has not been tried on Robot 3.
- `node.imu_rate_units`: rad/s, confirmed on the manual_1 bag (1 rad/s read while turning
  57 deg/s).
