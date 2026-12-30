# `unified`: what was merged and how it was tested (night of 14-15 Nov)

Branch `unified` (local, not pushed; worktree `lite3_terrain_unified`). Nothing of it has run
on the robot yet. Plan: `docs/PLAN_unified.md`; vision scaffold: `docs/INTEGRATION_vision.md`.

## 1. What is in it

| Part | From | Default |
|---|---|---|
| Tile code as robot-tested all week | `tiles_test` 277f801 | on |
| SideCross (turn at the flat tile's centre, sidestep 25 cm into the module, walk off on the tile line) | `side_centre` (L5f-L5i on the robot) | **off** (`side_cross:=true`) |
| Planner may turn on a module entered from flat (only with side_cross) | `side_centre` 652c50e | off with it |
| Far walls beside a module from 1.6 m (was 1.3), **solid walls only** | 10b0acc + d865243 | on |
| `side_min_gap`: sideways only through an opening mapped at least this wide (executor and planner) | 7d7b0aa, 8a46836 | 0 (= course 2) |
| After SideCross: keep the rugged gait, leave the module with a CROSS whatever the map says | 2862213 | with side_cross |
| Course-2 replica in the simulator (`tools/sim_course2.py`, `LITE3_SIDE_CROSS=1`) | from `sideways_auto` | tool |
| Behaviour tree TilesCourse (explore exit, IMU check, abort retry) | `tiles_bt` ff003f9 | used when bt_runner runs |
| Photo stop (`photo ID S`, flat tiles between steps only) + PhotosOnNewTiles + ReportFindings + fake scene node | `sideways_auto` c29b631, e015dcd | used by the tree |
| `~/halt` in our terrain node (+ nothing passes through once ABORTED) | ported from `terrain_tuning` a8e90aa | service |
| Style fixes (alignment.py C408, a docstring) | — | — |

**Not in it:** the teammate's terrain node and sideways crossing (`terrain_tuning`, Plan B of
`sideways_auto`), the vision branches (`scene`, `scene-tiles`).

## 2. Results

**Unit / integration suites (unified):** lite3_tiles 206 passed (3 skipped); lite3_uneven_terrain
313 passed + flake8/pep257 after the style fixes; new tests for halt (8), side_min_gap, partial
far walls, Mission's rugged request.

**Tree:** `lite3_bt` builds on the laptop (Jazzy, scratch workspace); `tiles_course_check.py`
13/13 twice (exited, explored, failed, abort_retry, abort_twice, no_reset, wait_grid, refused,
halt, photos, no_photos, findings); `tiles_course_sim.py` with the fake scene node 3/3 SUCCESS
(seeds 3, 7, 7 in process): 4-6 photo holds per course, each with its trigger, findings CSV
written.

**Far walls against 80 robot bags** (the executor's own grid from /tiles/markers, old 1.3 m vs
new): plain 1.6 m read 16 false walls (mostly course 2's blocks far side (1, 1)-(1, 2), 31-77 %
blocked, which the robot then walked through: L1b, L4i, L4n, L4p, L5b). Solid-only: 5 left, all in
runs with lost odometry (L4f, L5b) or old bags without the executor's grid (turn_ladder_7/12);
79 real far walls seen earlier, the ladder end (1, 0)-(2, 0) in 32 bags.

**Random courses** (`sim_random.py`, ok = goal reached / >= 95 % explored, no wall contact, no abort):

| Run | tiles_test | unified |
|---|---|---|
| 100 seeds, explore, stairs | 73 | 74 |
| 100 seeds, goal, stairs | 69 | 76 |
| 50 seeds, explore, no stairs | 43 | 43 |
| 50 seeds, goal, no stairs | 46 | 46 |
| 50 seeds, explore, stairs, start error 0.15 m / 8 deg | 29 | 28 |
| 100 + 100, side_cross on, min_gap 0 (unified only) | — | 32 / 36 |
| ... min_gap 0.75 (executor only) | — | 56 / 60 |
| ... min_gap 0.75, planner too, CROSS off the module after SideCross | — | 63 / 77 |

No aborts anywhere; false open / false wall counts about equal. Per-course wins/losses
(stairs, 200 runs): 15 / 7. Losses looked at: seed 46 (contact in all unified variants): the far
wall of module (0, -1) is now seen from the start tile, so the plan turns left on it and the
lane bias (15 cm) moves the node's lane into the start doorway post (every lane there touched
obstacles; the bias picked the one nearer the post). Seed 7's contact (tree sim) happens in
every version, tiles_test included.

**side_cross on everywhere** is bad in the simulator: wall contact in 114 of 166 runs that used
it (15 of 166 with it off). Re-running 12 courses: 923 of 1701 contact ticks in SideCross's
sidestep and settle, none in its turn: the simulator's rigid 0.61 m box side-on through its
0.56 m doorways. With `side_min_gap` 0.75 the contact left SideCross but stayed in the WALK /
CROSS after it (the planner still turned on modules behind narrow doorways, where the executor
then did not go sideways): planner fixed (8a46836). Runs that use SideCross: contact in 25 of
122 (7 on the same courses with it off); goal 77 vs 76 off, explore 63 vs 74 off.

**Course-2 replica** (`sim_course2.py`, seeds 1-2, goal / explore, with and without a 0.56 m
doorway onto the ladder): side_cross off: 8/8 no contact, the turn on the ladder as before.
side_cross on, goal: SIDE -> CROSS to (1, 2), no turn on the ladder, 73-78 s (80 s off), no
contact without the doorway, 75 ticks with it (the box against the post; the robot went
through in L5f-L5i). That run first showed the flat gait switched on the ladder after the
sidestep (the map read the blocks flat): fixed (2862213). Explore never chose SideCross
(open item 2).

**On the robot:** side_cross only for course 2's ladder (`goal 1 1`, L5f-L5i); off otherwise.

## 3. Open

1. **Lane bias through a doorway** (seed 46): when no lane is clear the bias should not pull
   further toward an obstacle. Proposed: ignore lane_bias when no lane is feasible. But course
   2's ladder also logs "best entry corridor touches obstacle cells" and the bias worked there
   (L4y): needs a robot run before changing.
2. `explore exit` choosing SideCross on course 2 (planner + far walls now allow it; not run).
3. Goal mode: a CROSS held 0.5 m short counts as arrived (L5j/L5k).
4. ~20 s of looks at the start (L5b/L5e).
5. Robot checks before `unified` goes on the robot (PLAN_unified.md): `explore exit` (defaults),
   `goal 1 1` with side_cross, LAB_bt_tiles B0-B2.
