# From "two drivers" to "one tile at a time": what changed on 6–8 Nov, and why

This is a plain-language summary of everything done around the uneven-terrain tests on 6 Nov and
the laptop work on 7–8 Nov (8 Nov: §5.7). It covers:
- what was found on the robot;
- what changed in the terrain teammate's code;
- the new **tile-by-tile navigation** (`lite3_tiles`);
- how it all ties back to what the course asks for.

Details live in the linked files; this page is the overview.

![The sample course: slotted ladder (top), crossed wedges (middle), block field (bottom), stairs (right)](photos/sample_course_2026-11-05/3_top_blocks_ramps_slats.jpg)

*The sample course (5 Nov): 1 x 1 m OSB modules with ~0.6 m walls. Top to bottom: the slotted
ladder, the crossed wedges, the block field. The aluminium stairs are on the right.*

## 1. What the course asks for, and what that means for the software

| The course (HANDOFF §1, PLAN_navigation) | What the robot must therefore do |
|---|---|
| A **random combination** of terrain modules and steps; **layout not known in advance** | Find its way by itself. Nothing can be hard-coded to one layout |
| Modules are **1 x 1 m tiles** with ~0.6 m walls; the course **turns** (e.g. 90 deg on the ladder) | Know which way is open, and turn in tight spaces |
| Difficult terrain (blocks, wedges, slats, ladder) and stairs last | Cross each module in the right gait, then get back to normal walking |
| Vision tasks (e.g. "fire" zones, survivors, QR) | Stop and look at the right moments, without the look holding up driving |
| **As fast as possible**, fully autonomous | No human steering; recover from slips without a reset |

## 2. What the terrain teammate built, and how it fits

The teammate's **`uneven_terrain_node`** (branch `mark_terrain`) is the part that actually gets
the robot over a module. It:
- **spots rough ground** ahead in the height map;
- **squares up** to the module's edge and picks the best line across;
- switches to the **rugged gait**, standing still;
- **walks straight across**;
- switches back to the **flat gait** once the rear feet are past.

It also aborts safely if the robot tips, gets stuck, or is blocked.

On 6 Nov it did all of that on the robot, up to the **ladder corner**. That's where the problem
showed up. The node only knows "straight on". **Nothing in the stack decided "the course turns
left here".** Nav2 was supposed to be the planner, but on terrain the node ignores Nav2, and
outside terrain the two compete for the robot. The corner turn needed a hand-made test script.

![Before / after](docs/figures/architecture.png)

The fix is **not** to change the teammate's node. It is to put a **decision layer above it** that
treats the course as what it is, a grid of 1 m tiles:
- **look** at the next tile;
- **decide** what it is (flat, a module, blocked, unseen) and which of its sides are walls;
- **pick the routine:** WALK across a flat tile, TURN at a tile centre, or CROSS a module. CROSS
  hands over to the teammate's node, unchanged.

## 3. What we found on the robot (6 Nov), in simple terms

| Run | What happened | Why | What changed |
|---|---|---|---|
| ladder_1 | The node never reacted to the ladder | T1 was started while the robot was **lying down**. The node takes "floor" from the robot's height at start, so the real floor looked like a 29 cm wall | **Start T1 with the robot standing on a course tile.** It's in every lab sheet now |
| preflight | IMU at 8 Hz instead of 200 | The depth image went through the course bridge and overloaded it | Launch with **`depth_relay:=true`**: our relay reads the camera directly |
| later | Every topic at 0 Hz now and then | The robot body itself stopped sending data to the System Computer (seen in its `robot` window) | A **full power cycle**. The new `tiles_preflight` spots it in 5 s |
| ladder_3 | Gait switched where the robot stood, off-centre, blocked by a doorway post | The node saw "feet already on terrain": the doorway walls are right beside the start tile, and the cells under the body are stale | Start in the **middle of the tile before** the module. The tile map never judges the tile under the robot |
| — | Rugged gait not taking effect | `0x21010401` (rugged general) was untested over `/simple_cmd` | **Tested by hand: it works.** Node default changed from H-Step to rugged general |
| ladder_4 | Approach, gait switch and crossing all worked; stopped at the ladder's end wall | That's the course turning; the test planner only knew "straight" | A test planner that turns |
| ladder_5 | Turned 0.2 m from the wall and hit it | Stopping 0.2 m before a wall leaves no room for a 0.66 m-wide turning circle | The node now **stops 0.4 m before a wall** on terrain |
| ladder_6 | The turn swung **45 deg the wrong way** in under a second, and the rear corner touched the outside wall | The feet dropped into the ladder's slots mid-turn, and the robot was too near the outside wall | **Phased turn:** 3 steps of 30 deg, settle on the IMU, sidestep away from the wall, and **stop after a slip** until the body stops moving |

![ladder_6: walk-on after the stop, and the slip during the turn](docs/figures/ladder6_overshoot_slip.png)

*Left: after "stop", the rugged gait keeps walking (8–16 cm in ladder_4/5/6; only ~2 cm in the
flat gait on flat floor). That's why the wall stop moved to 0.4 m. Right: a single continuous
turn on the slots; the IMU shows a 45 deg swing the wrong way.*

## 4. Changes to the terrain teammate's code (branch `mark_terrain`)

All small, all keeping the node's logic as it was:
1. **Rugged gait = rugged general** (`0x21010401`) instead of H-Step. Tested on the robot by hand.
2. **Wall stop 0.2 → 0.4 m** on terrain, to leave room to turn on the spot. Their simulator tests
   still pass (294).
3. **`tools/turn_test_planner.py`:** a stand-in planner for tests. It goes straight, does a phased
   90 deg turn at the wall using the **IMU heading** (the odometry jumped during the slip),
   **sidesteps** away from the outside wall, and **stops after a slip** until still, tilted or not.
4. **Pass-through keeps the class map live (7 Nov).** With `~/enable` false, the node used to stop
   classifying the height map too. Now it keeps classifying, so the tile map stays current while
   the executor has the node in pass-through. One new test; their suite still passes.
5. **Keep the rugged gait between modules (8 Nov).** A new switch, `keep_rugged` (off by
   default, so the node alone behaves as before), and a new state, **RUGGED_HOLD**: after a
   module the node holds the rugged gait, lets the planner drive, and crosses the next module
   straight away. Only the executor knows the route, so it sets the switch.
6. **The first floor estimate can't be below the feet (8 Nov).** With walls blocking the view,
   the only flat surface in view at the start was the bottom of a slotted ladder's slots, 10 cm
   down. It became "the floor", and every flat tile read uneven. Launched standing on the floor,
   the floor is at the feet; later estimates are unchanged. It is a setting
   (`ground.max_below_feet`), off by default (their tests start on a module), set to 0.05 m
   by `tiles.launch.py`.
7. **No abort while a planner holds the robot still at a wall (8 Nov).** The node aborted after
   10 s at an obstacle "with nothing turning it away", even while the executor stood still on
   purpose to take a photo. It now aborts only with no planner, or one pushing into the
   obstacle, which is what its own comment said.
8. **`tick()`** so the tile executor can run the node inside its own process (§5.7).
9. **A large first floor correction needs enough floor (13 Nov).** A new setting,
   `ground.wide_min_cells` (0 = off, the default): a first floor estimate more than 5 cm from
   the feet needs at least that many cells. `tiles.launch.py` sets 200, together with
   `max_above_feet` / `max_below_feet` 0.10 (the robot's real standing height read 0.29-0.40 m
   on 11-12 Nov, so 5 cm refused the real floor). Facing the ladder, 104-128 cells of its top had
   been taken for the floor; the real floor came from 290-390 cells.

Each has a test; their suite passes (302; two old style warnings, in `alignment.py` and
`tools/turn_test_planner.py`, remain).

## 5. The new part: tile-by-tile navigation (`korea_gt/src/lite3_tiles`, branch `mark_terrain`)

### 5.1 The tile map
The robot's start pose defines a grid of 1 m tiles: tile (0, 0), i ahead, j to the left. From the
teammate's **class map** (flat / uneven / obstacle cells), each tile in view gets:
- a **kind**: flat, uneven, blocked or unseen;
- each of its **four edges**: wall, open or unseen.

This is the replay of the real ladder_6 bag:

![Tile map from ladder_6](korea_gt/src/lite3_tiles/doc/ladder_6_tiles.png)

*Green: the start tile, with the doorway ahead open. Orange: the ladder corner and the module
run, with walls ahead and to the right and open to the left. Red: beyond the end wall. Blue: the
robot's path.*

**Why it matters:** "at the ladder, turn left" now comes out of the map, for any layout. It
isn't hard-coded and doesn't need a person. Two lessons from the real data are built in:
- **A tile is only "blocked" if its centre is blocked.** The approach is a 0.6 m passage inside a
  tile.
- **A gap of 0.30 m in the map counts as an opening.** The map draws walls thicker than they are:
  the 0.56 m doorway shows as 0.36–0.48 m.

### 5.2 The planner
It finds the cheapest route over tiles, as **forward / turn left / turn right** steps:
- entering a tile costs 1 (flat), 3 (module), 5 (stairs) or 4 (unseen);
- **turning costs 4x more on a module than on flat**, so it turns on flat ground when it can
  (because of the ladder_6 slip);
- **exploration** picks the cheapest unseen tile next.

### 5.3 The routines
- **WALK:** tile centre to tile centre. It holds the heading on the IMU, corrects sideways onto
  the tile line, stops a little early for the walk-on, then nudges.
- **TURN:** 1 phase on flat; 3 phases on a module. It **re-centres on the tile** before turning
  and after each phase (sideways and fore/aft). This replaced fixed 8 cm sidesteps, which pushed
  a robot that was already centred into the inside wall. If the body never reads still, each
  settle gives up waiting after 3 s.
- **WALK through a doorway:** the tile map records where the gap in each edge is. WALK aims
  through the gap's middle, then goes back to the tile line.
- **CROSS:** hands the module to the teammate's node. It sends "straight on" and lets the node
  approach, switch gait and cross. It is done when the node stops at a wall (the course turns
  there) or is back to flat.
- **All of them:** on a **slip** (body rates far above normal walking), stop stepping, wait until
  the body stops moving, then carry on.

![The phased turn recovering from a slip (fake robot)](docs/figures/turn_phases.png)

### 5.4 The executor, end to end
Plan, run the first step's routine, re-plan with the map that has grown, repeat. **Run against
the teammate's own simulator** of the L-shaped course, it goes:
1. CROSS onto the ladder: approach, gait switch, cross, stop 0.4 m before the end wall;
2. TURN left in 3 phases;
3. CROSS the wedges and blocks as **one** rugged zone;
4. back to flat, WALK onto the next tile.

It **arrives on 5 of 5 random seeds in 52–56 s, with no wall contact**.

![The executor in the terrain teammate's simulator](docs/figures/sim_l_course.png)

Safety rules that came out of testing:
- **Never walk through an unseen edge** if part of a wall is visible along it: plan round
  ("suspect", from the simulator).
- **Give up after 2 steps in a row into tiles it still can't see.** If the map stops updating,
  don't wander blind.
- **Hold still if the pose or IMU stops for 0.5 s.**
- **A virtual wall behind the start tile**, because the lidar never sees behind. The robot
  starts at the course entrance, facing in.
- **The terrain node is only active for CROSS steps** (and while it is mid-crossing). Otherwise
  it is in pass-through, using its own `~/enable`. Left active, it crossed any module it saw
  ahead, on the route or not.
- **A CROSS held up before its target tile**:
  - it first steps sideways to the doorway's middle;
  - if it is still held, the edge becomes suspect (avoided if there is another way);
  - the second time, the edge is closed.
- **The executor tracks the tile the robot is really on.** The terrain node can carry it a tile
  further than planned.

### 5.5 Random courses (7 Nov): does it work on layouts it has never seen?
The course layout isn't known in advance, so the whole chain was run on **50 random courses**:
- a random maze of 1 m tiles, 5 x 4;
- walls, loops, 0.56 m doorways;
- the teammate's modules (block field, crossed wedges, slotted ladder, random terrain) on about a
  third of the tiles, in random orientations.

Each course was run twice:
- **goal mode:** walk to the farthest tile;
- **explore mode:** see every tile.

It all runs in the teammate's simulator: their terrain node's logic, the height map and our
executor. The runs are scored against the true course (wall contact, terrain-node aborts,
coverage, and how often the tile map got a tile or an edge wrong).

![Runs OK after each round of fixes](docs/figures/random_batches.png)

Each batch found something, fixed it with a test, and the next batch checked the fix:

| Found | Fix |
|---|---|
| The executor lost track of the tile: the terrain node carried the robot a tile further | Take the tile from the robot's pose after every step |
| CROSS re-sent forever when the node was stopped short; the node aborted | Fail the step, mark the edge suspect, re-plan |
| Turns on modules hit the inside wall (the fixed sidesteps) | Re-centre on the tile instead |
| Robots clipped doorway posts walking through off-centre doorways | Aim through the doorway's middle |
| Doorways beside the start tile read as walls: the floor between the posts is out of view | An unseen gap long enough to be a doorway stays "unknown", not "wall" |
| Turns waited forever for "still" on the modules; the node aborted after 10 s | Settle waits at most 3 s |
| **The terrain node crossed modules that weren't on the route** (it reacts to any rough ground ahead) | The executor puts it in pass-through except for CROSS steps |
| Exploration walked blind indefinitely if the map stopped updating | The blind-step count carries over between goals; a blind failure stops the mission |

**After the fixes (batch 5):**
- **goal mode:** 50 / 50 arrive, 46 with no wall contact, median 186 s;
- **explore mode:** 49 / 50 explore the whole course, 44 with no wall contact, median 221 s;
- **no terrain-node aborts.**

![A random course explored (simulator)](docs/figures/random_explore_38.png)

*Random course 38: 12 modules, explored in 235 s, no wall contact.*

What's left, and whose:
- **Brief wall contact in 9 of 100 runs**, all **while the terrain node is in control during
  CROSS**. It picks its lane for the best footing up to 0.45 m sideways, and near a doorway that
  can clip a post. Its own log warns about it ("best entry corridor touches obstacle cells;
  approaching anyway"). **For the terrain teammate:** when an entry corridor isn't free, prefer
  the doorway's middle, or don't shift sideways.
- **The simulator's lidar sees through walls** (no occlusion), so exploration "sees" tiles it
  hasn't been near. Fixed on 8 Nov (§5.7): walls now block the view.
- **One explore run hit the time limit** at 95 % coverage.

**Through ROS:** the same random courses were also run through the full chain, all over real ROS
topics:
- a bridge node plays the robot and the terrain node;
- the real `tile_executor` node;
- `bt_runner` with the **ExploreTiles** tree.

On all 5 courses tried (3, 7, 12, 21, 33), the tree finished with SUCCESS and the courses were
explored with no wall contact, in 3–6 minutes of real time each (`tools/run_ros_random.py`).

### 5.6 On the robot: the ROS node, the launch, the tree
- `ros2 launch lite3_tiles tiles.launch.py` starts the teammate's stack and node, plus the
  `tile_executor`.
- Commands: `goal I J`, `explore`, `stop`, `regrid`. RViz shows the tile map
  (`/tiles/markers`).
- The **behaviour tree** gets two new boxes, **GoToTile** and **ExploreTiles**
  (`trees/tiles_demo.xml`, `tiles_explore.xml`). Groot2 shows which routine is running for each
  tile and the terrain node's state. Halting the tree stops the executor.
- **`ros2 run lite3_tiles tiles_preflight`** checks in 5 s everything the run needs: IMU rate,
  odometry, class map, terrain node, executor, who listens to `/cmd_vel_nav`, and the gait code.

### 5.7 8 Nov: one process, the rugged gait kept, grid snap, curtains, walls that block the view

**One process instead of two drivers.** The tile executor and the terrain node used to talk by
topics and services: speed requests, "pass-through on / off", "blocked", "steering". Most
bugs of 7 Nov were in that hand-over. Now `tile_executor` runs the terrain node **inside its own
process** (`tiles.launch.py`, the default). Every 50 ms it:
1. reads the node's state and class map directly;
2. decides the next speed request;
3. hands over the request, pass-through and `keep_rugged`;
4. ticks the node.

It's the same order the simulators use, so the robot runs what was tested. The terrain node
keeps its name, topics and services (`~/continue`, `~/reset`, `~/state`), so the lab commands
don't change. `one_process:=false` is the old setup.

**The rugged gait kept between modules.** Module, one flat tile, module: before, the node
switched to flat and back (exit check, two gait switches, a new approach, about 10–15 s). Now,
if the route reaches another module within 2 flat tiles, the robot stays rugged, walks the
flat tile in the rugged gait, and goes straight into the next module.

**Grid snap.** The tile grid used to come from the start pose, so a start 20 cm off the
centre put every edge check 20 cm off. Now the walls in view are fitted to a 1 m grid (a small
search over angle and shift, plain numpy) and the grid moves onto them: at the start, and
between steps if odometry has drifted. A start up to ~30 cm and ~10 deg off is fine.

**Curtains.** The lidar sees a curtain as a wall, so a curtain on the only way would end the
run. The scene teammate's model recognises curtains, but it isn't run on a stream (CPU, and
the course bridge). The executor asks for **one photo** only when it matters:
- after a step, if walls bordering tiles not yet visited are in view and haven't been checked;
- when it can't see the tile ahead (something hides it);
- before giving up: it walks to the nearest unchecked wall, faces it, and asks.

A detection (a bearing in the picture) is pinned to a wall by following that bearing through
the tile map. It stops at the first edge that could hide a curtain, and only counts if that
edge is one of the walls the photo was taken for. Looser rules let a detection open a real wall
behind the curtain, and the simulated robot walked out of the course through it.

A curtain becomes a passable edge. The robot walks through it slowly, with the terrain node in
pass-through (it would stop at the "wall") and the tile map frozen. Coming out, the executor
asks our elevation mapper to forget the cells within 0.9 m (`/elevation_mapper/clear`, new): the
fabric the sensors saw beside the body would otherwise stay in the height map as walls that
aren't there. The same clear runs if the terrain node holds the robot mid-crossing on flat
ground for 3 s (junk at its feet); a real wall is back in the next scan. What the model must do is
in `lite3_tiles/curtains.py` (a `std_srvs/Trigger` service `/curtain_detector/check`, answering
the curtain's bearing and a confidence).

**Map freeze.** The tile map stops taking new readings while they can't be trusted:
- under a curtain;
- on the stairs;
- with the body tilted more than 12 deg, or rocking.

Only the tile map freezes; the terrain node keeps its own live map.

**Walls now block the simulated sensors' view.** The simulator used to return every point in
range, through walls. Now a point is kept only if no wall is nearer along its bearing. This
found three real problems, all fixed:
- the floor estimate taking the ladder's slot bottoms as the floor (§4, item 6);
- the robot shuttling between two tiles while an outer wall, seen edge-on, flipped between
  wall and opening;
- after a curtain, junk left in the height map closing the course off. Now a tile the robot
  stood on is never "blocked", and an edge it walked through is never a wall.

Loop guards added along the way:
- a CROSS ignores a "blocked" flag left over from the step before;
- crossing a module that is the goal counts as reaching it (the node never stops on a module);
- at most 30 steps per goal.

**Random-course results (8 Nov), and they are worse than 7 Nov.** 50 courses with walls blocking
the view, about 2 curtains each (p 0.1 per wall), start up to 15 cm / 5 deg off the tile centre:

| | 7 Nov (no curtains, see-through walls) | 8 Nov |
|---|---|---|
| Goal OK (arrived, no contact) | 46 / 50 | **31 / 50** (36 arrived) |
| Explore OK | 44 / 50 | **18 / 50** (26 explored; 41 cover 95 %+ of the tiles) |
| Terrain node aborts | 0 | 0 |
| Curtains found (goal / explore) | - | 45 / 102, 76 / 102 |
| Real walls taken for curtains (goal / explore) | - | 3, 18 |
| Median time (goal / explore) | - | 230 s, 826 s |

Open problems (not fixed):
- **Explore shuttles.** Most explore runs that time out cross the same module back and forth
  (course 36: ten times between (0,-1) and (3,-1)). Fixed 9 Nov, see below.
- **Wall contact in 20 explore runs**, mostly walking through a real wall marked as a curtain.
  One cause is fixed since then (a curtain already walked through let a detection "pass" to the
  wall behind it); see the rerun below: 11 runs with contact left.
- **28 false walls in goal mode**, not looked into.
- One terrain-node APPROACH abort, "no entry plan could be made" (course 17), for the teammate.
- **Keeping the rugged gait between modules saved nothing measurable** (median 208 s vs 204 s
  over the 36 courses that arrived both ways). It is kept: it is no slower and it skips a gait
  switch on the robot.

**Rerun on the committed code (9 Nov, same 50 courses and settings):**

| | 8 Nov batch | 9 Nov rerun |
|---|---|---|
| Goal OK | 31 / 50 | 31 / 50 |
| Explore OK | 18 / 50 | **26 / 50** (13 of the 24 failures run out of time) |
| Runs with wall contact (goal / explore) | 6 / 20 | 4 / 11 |
| Real walls taken for curtains (goal / explore) | 3 / 18 | 1 / 3 |
| Curtains found (goal / explore) | 45, 76 of 102 | 45, 78 of 102 |
| Median time (goal / explore) | 230 s, 826 s | 230 s, 995 s |
| Terrain node aborts | 0 | 0 |

Goal failures are now mostly curtains never found (no wall is ever photographed from the side
the robot needs); explore failures are mostly the shuttling above, then running out of time.

**The explore shuttle, found and fixed (9 Nov).** Two causes, both a plan the robot could not
carry out:
- *A curtain the camera never checked.* From (3, 2) the robot faced a curtain 1.5 m away, but
  an open doorway stood in between, onto a tile not yet visited, and the 'in view' rule stopped
  at that doorway. Unconfirmed, the curtain read as a wall from some headings and as a 0.4 m
  hole from others; each flip changed the plan (cost 5.5 vs 49.5) and the robot turned back.
  Now the camera's ray passes an open edge where it crosses floor the lidar saw (never an edge
  once seen as a solid wall: that is a curtain read open), and a solid wall opens only after
  the opening is seen for 5 s without a break (`tiles.py`, `curtains.py`).
- *Turns planned on a module.* The planner put a turn on a module with the way on ahead open;
  the terrain node never stops there, so the robot overshot to one side, re-planned the same
  turn, overshot to the other (10 minutes on course 36). Now a turn on uneven ground is planned
  only where the node stops (a wall or impassable tile ahead) or where the robot already
  stands (`planner.py`). The L-course's ladder-corner turn still works.

| | 9 Nov rerun | With both fixes |
|---|---|---|
| Goal OK | 31 / 50 | **35 / 50** (40 arrived) |
| Explore OK | 26 / 50 | **34 / 50** (48 explored) |
| Runs with wall contact (goal / explore) | 4 / 11 | 5 / 11 |
| Real walls taken for curtains (goal / explore) | 1 / 3 | 0 / 3 |
| Curtains found (goal / explore) | 45, 78 of 102 | **68, 95** of 102 |
| Median time (goal / explore) | 230 s, 995 s | 238 s, **595 s** |
| Terrain node aborts | 0 | 0 |

Left: wall contact in 11 explore runs is now the main explore failure (not looked into); tile
kind errors went up (26 in explore, from 0), not looked into; goal failures are 8 FAILED and 2
out of time.

**ROS chain, 9 Nov** (one process, `bt_runner` explore tree, curtains 0.1, courses 3 / 7 / 12):
none finished: the tree's own `ExploreTiles timeout_s="900"` (`lite3_bt/trees/tiles_explore.xml`)
ends the run at 900 s, before the fixes above (explore then took a median 995 s); rerun with a
30 min runner limit, same. No terrain node aborts, no crash; course 12 no
longer gets stuck mid-crossing. Course 7 touched a wall (192 ticks, then 79 in the rerun, at t = 591 s
near (1.73, -0.20)); `sim_sensor_bridge.py` now logs each contact's time and pose.

Earlier, through ROS, in one process with `bt_runner` (8 Nov code, curtains 0.1): course 3 explored, tree
SUCCESS; course 7 tree SUCCESS; course 12 aborted stuck mid-crossing in curtain junk (since then the
executor clears the height map when the node holds a crossing for 3 s; not re-run). The
one-process ROS test (`test_ros_inprocess.py`, course 12 'goal 3 0') passes.

### 5.8 11-13 Nov: course 2 on the robot, then the stairs mid-course

**On the robot (course 2, 12 Nov), all passed by the end of the session:** preflight, the live
tile map, walk one tile onto the centre, a crooked start (both ways), the ladder straight on,
ladder corner then slope tile then flat tile (two 3-phase turns on modules, no slip), and
**explore on its own** (all 4 tiles, every wall and opening right, no back and forth; 108 s,
then 96 s). The tested terrain node is pinned in `~/ws_tiles`, so the tile tests don't pick up
the teammate's work in progress.

**What the robot showed, and the fix for each (all on `tiles_test`):**

| Seen | Cause | Fix |
|---|---|---|
| Flat tile ahead read as a module | Robot 10 cm off-centre: a neighbouring ladder's edge and the first ~15 cm the camera sees fell in the tile | The module test uses the tile's middle 0.6 m; the grid snap waits for the first map and copes with walls drawn thick |
| The whole flat floor read uneven (T10) | The node's floor guess was 6 cm off (real standing height 0.29 m, nominal 0.345 m) and it refused any correction over 5 cm | Corrections up to 10 cm in the tile launch (a large first one needs 200 cells, §4.9); goals wait for the floor from the map (at most 15 s) |
| Tile ahead flickered flat / uneven | The far wall's foot is drawn as an uneven fringe | Uneven cells within 12 cm of a wall don't count |
| Stopped ~10 cm past the tile centre | Course 2 tiles are 93.5 cm inside, walls drawn thick away from the robot | Tile centres from the wall faces, 46.75 cm behind each (`face_half`) |
| Crossed off-centre | CROSS handed over to the terrain node wherever the robot stood | CROSS centres and squares up on its tile first, node in pass-through |
| Grid heading flipped -11 / -5 deg standing still; once +8.5 deg wrong at the start | Walls in view fitted many headings almost equally well | Start snap turns only on walls seen both ways; later turns only when clearly better (+0.08) |
| Turns on modules took 33-37 s | 3 s settles that never read still; re-centring asked to move into a wall the node held | 1.5 s settle; no forward re-centring at a held wall (now 14-24 s) |
| `continue` prompts during explore | step mode on by default | off by default (`step_mode:=true` to get it back) |
| 3-phase turn on a flat tile | the tile read uneven (a flat tile 6 cm lower) | in the flat gait, turns are 1 phase |
| Turned to look at a start-tile side wall first (~15 s) | the sides of the robot's own tile are always unseen | unseen sides of the robot's own tile cost +2 in the plan |
| Stopped 10-20 cm short after a module, aborted 10 s after `arrived` | the node still CROSSING, held at the wall, then nothing commanding it | on flat ground: 'finish the crossing' (node to FLAT, flat gait), then a walk to the centre; idle: a steady stop command |

**Stairs mid-course (13 Nov, laptop only).** The step detector's view (`/stairs_status`, from
`lite3_climb`'s `climb_action_server`) marks the stairs tile (from a riser 0.3-2.0 m ahead, three
views in a row, one block per stairs). The planner crosses stairs straight through in their
direction only. A **CLIMB** step lines up on the tile before them (riser 0.62-1.6 m ahead, the
climb's start range), puts the terrain node in pass-through, freezes the map and calls
`/climb_stairs` (climb and descend); afterwards it clears the height map round the robot and
re-fits the grid. A climb that stops on the floor closes that way; one that may have left the
robot on the stairs, or CROSSED without the robot past them, stops the run. Checked on the 10
recorded climbs of 3-4 Nov (the stairs tile marked before every climb), with a stand-in
`/climb_stairs` through ROS, and on random simulated courses with a stairs block.

**`explore exit`**: explore, but stop (`EXITED`) once out of the maze: flat floor and no walls
within 1.5 m, after at least one goal.

**Also:** `map` = `odom` (static transform) for the scene teammate's `cv_findings`.

### 5.9 13 Nov, course 2 with the stairs (runs L1 to L4g), and the fixes

Course 2 with the stairs off the dead-end tile (1, 2). None of the runs reached the stairs; each
showed something new. All fixes are on `tiles_test` and have run on the laptop only.

| Run | Seen | Cause | Fix |
|---|---|---|---|
| L1 | The ladder marked as stairs; the climb backed up into the wall and the body pitched 19 deg | One riser-like edge was enough; the climb always backs up to its start distance | Stairs need **3 risers in a row, at least 8 cm each** (they always come as 3); a climb with no room behind starts from where it stands (`wall_behind`, `lite3_climb`: no approach, no retries) |
| L1b | The stairs never recognised | Only ever seen from the side; the step detector needs to look along them | Each tile keeps whether it was **seen head-on**; a module or blocked tile seen only from the side counts as unexplored, and explore turns to face it (a "stairs look", at most 12 per run, none once stairs are found, only from flat ground) |
| L4 | Stepping off the ladder refused, the edge closed, then a look tried to cross back over the ladder | The terrain node reads the next module's edge as a wall; looks were planned over modules | Looks route over flat tiles only; on the **only way on**, the third refusal becomes a **slow push-through** (at most 0.40 m at 0.08 m/s, terrain node in pass-through, stops at 25 deg tilt) |
| L4b, L4c | Stayed near the start | A far wall reading beside a module (often the module's own side) closed the way | A wall beside a module counts only when seen from within **1.3 m** |
| L4f | FAST-LIO lost the position turning on the ladder | (turning on the slots; the teammate's sideways crossing avoids it, §5.10) | none yet: stop and relaunch |
| L4g | Three refusals stepping off the ladder | As L4 | As L4 (push-through) |
| all | Flat turns slow | 1-phase turns at a low rate | Flat turns at 0.8 rad/s, slowing over the last 25 deg |

A fix in the terrain node itself (a step onto the next module is no wall, `crossing.wall_min_height`)
was tried and is **off**: at 0.35 m the simulated robot walked into 0.30 m blocks and tipped over
(14 aborts), and on the old bags it dropped real walls. Write-up for the teammate:
`docs/TERRAIN_NODE_WALL_FIX.md`.

### 5.10 14 Nov: the teammate's `terrain_tuning` (sideways ladder crossing), trial merge

The teammate's branch crosses a slotted ladder sideways, so the robot never turns on the slots.
It was trial-merged into `tiles_test` on a local branch (one conflict, resolved) and run
overnight against `tiles_test` on the same random courses. Plans: `docs/PLAN_test_terrain_tuning.md`
(robot test of his node alone) and `docs/PLAN_merge_terrain_tuning.md` (the merge, with the
results).

![tiles_test vs the trial merge](docs/figures/overnight_merge.png)

**Result:** with his sideways crossing **off** and his "step round an obstacle" **off**
(`crossing.side_mode: off`, `crossing.dodge_max: 0`), the merge does as well as `tiles_test`
(explore 74 vs 75 OK of 100, goal 68 vs 69) and brings his safety additions (true robot size,
slip stop, `~/halt`). With the step-round on, the robot leaves modules off its line and our TURN
backs it into walls (38 runs with contact instead of 10). With the sideways crossing on, the
simulated robot tipped over crossing sideways (35 aborts in 400 runs); that needs the robot test
first. Recommendation: merge with both off (Plan A); the sideways crossing only after it works
on the robot.

## 6. How it maps to the course requirements

| Requirement | Covered by |
|---|---|
| Unknown, random layout | Tile map built live from the sensors; planner and exploration work on whatever the map shows |
| 1 m tiles, walls, turns | Tile grid, wall and opening per edge; TURN at tile centres, phased on modules |
| Cross each module in the right gait | The teammate's node, unchanged, called by CROSS; rugged general gait |
| Stairs (last, or mid-course) | CLIMB step: stairs tiles from the step detector, `lite3_climb`'s `/climb_stairs` (works on the robot, 3 Nov) called by the executor (§5.8); robot test pending |
| Vision tasks | LOOK slot: GoToTile then LookHere in `tiles_demo.xml`; the scene teammate's node answers on `/findings` |
| Autonomous, recover without a reset | Slip stop-and-settle, re-plan after every step, HOLD on stale data, blind-walk guard |
| Fast | Straight runs of module tiles are one CROSS (one gait switch); the rugged gait kept between modules up to 2 flat tiles apart; turns placed on flat ground where possible |
| Curtains | One camera photo when a wall that matters is unchecked; a curtain is a passable edge, walked through slowly with the map frozen |
| Start anywhere on the first tile | Grid snap onto the walls |

## 7. How it was tested before the lab (so lab time is for the robot)

| Level | What | Result |
|---|---|---|
| Unit tests | Tile map, planner, routines (fake robot with the lag, deadband, walk-on and slips from the bags), executor | all pass |
| Real bags | Tile map and plans replayed from ladder_4/5/6 | ladder corner read correctly in all three |
| Teammate's simulator | Executor + their node on the L-course, 5 seeds | arrives every time, no wall contact |
| Random courses | 50 random tile courses x goal / explore, in the teammate's simulator | goal 50/50 arrive (46 no contact), explore 49/50 (44 no contact), 0 aborts |
| Random courses, 8–9 Nov | Same, walls block the view, curtains, start off-centre (§5.7) | 9 Nov, with the shuttle fixes: goal 35/50 OK, explore 34/50 OK, 0 aborts |
| Random courses, 13 Nov | As 9 Nov (curtains, start off-centre), with the 12-13 Nov fixes | explore 34/50 OK (49 explored, median 536 s), goal 32/50 OK (38 arrived, median 206 s), **0 aborts**; the rest mostly wall contact |
| Random courses with stairs, 13 Nov | A stairs block on 49 of 50 courses (`--stairs 1.0`), a simulated climb | explore 22/50 OK (43 explored), stairs marked on 28/49, 21 climbs, all CROSSED; goal 22/50; 1 abort each (a CROSS onto the stairs, fixed in b92d218) |
| Random courses with stairs, 13 Nov evening | As above, with the §5.9 fixes | explore 38/50 OK, goal 36/50 OK; 1 abort (explore, stuck walking off the landing) |
| Random courses, 14 Nov overnight | 200 courses with stairs, explore and goal; 100 without stairs; 100 with curtains | stairs: explore 149/200 OK, goal 147/200, 3 aborts in 400 runs; no stairs: 81/100; curtains: 51/100 (most of the rest is wall contact) |
| Random courses through ROS, 9 Nov | One process + `bt_runner`, curtains, 3 courses (before the shuttle fixes) | none finished in the tree's 900 s; no aborts; 1 with wall contact |
| Random courses through ROS | Bridge + `tile_executor` + `bt_runner` (ExploreTiles), 5 courses | 5/5 explored, tree SUCCESS, no contact |
| ROS, laptop | The node over real topics against a fake robot: arrive, stop service, bad commands, IMU silent (HOLD), goal behind walls, blind walk, repeated commands, preflight | all pass |
| Behaviour tree | The real `bt_runner` with GoToTile driving the executor; Ctrl-C stops it; no executor fails cleanly | all pass |
| Humble container | `ros:humble`: builds all eight packages (incl. the C++ tree) and runs every test above (8 Nov: incl. the one-process ROS test) | **116 pass** (laptop, Jazzy: 113 + 3 skipped); the terrain package 304 on Humble |
| Style | The teammate's flake8 / pep257 checks | pass |

Problems these tests caught **before** the lab:
- the tree box failing on its first tick (start-up race);
- the IMU check failing before the first IMU message;
- a corridor wall walked through when unseen;
- a blind walk with no end;
- a turn re-settling on its old target;
- commands that could be lost at start.

## 8. Not verified yet (the next lab)
`LAB_tiles.md` has the commands and pass criteria (L1-L5).
- Everything from 13 Nov on the robot: the clean ending after a module, 'sides last', the floor
  check, `explore exit`.
- **The stairs through the executor**: marking from the real step detector on a tile course,
  lining up at 0.62 m on a real start tile, the hand-over to `/climb_stairs`, the grid re-fit
  after the descent. Also the stairs block's length in tiles (`stairs_tiles`, 1 assumed).
- The low flat tiles (6 cm below the normal ones) read as modules when the floor is the normal
  height (and the other way round). A looser height limit (8 cm) was tried on the 12 Nov bags
  and turned a real uneven area flat, so not used; a level-plane check is the next idea.
- Wall contact in the random simulated courses (the main reason the remaining runs fail).
- The §5.9 fixes on the robot: stairs looks (head-on), the `wall_behind` climb, the slow
  push-through off the ladder, the 1.3 m module walls, the faster flat turns (`LAB_tiles.md` L4i).
- Blocks (never driven on the robot), a bigger course and odometry drift over a long run.
- The teammate's sideways ladder crossing on the robot (`docs/PLAN_test_terrain_tuning.md`), and
  then the merge (§5.10).
- The behaviour tree on robot-pc (`behaviortree_cpp`), the scene teammate's photos and
  `/findings`, the curtain detector.

## 9. Corrections to earlier numbers
- **The ladder_6 slip was 45 deg**, not 27 deg. 27 came from samples 0.5 s apart; the full-rate
  IMU shows 45.
- **Walk-on after a stop:** 8–16 cm in the rugged gait on the modules, but only ~2 cm in the flat
  gait on flat floor. The earlier "10–14 cm" mixed the two, and in ladder_6 the wall-distance drop
  was partly the slip swinging the robot. WALK (flat only) now allows 2 cm.

## 10. Where everything is

| What | Where |
|---|---|
| Tile map, planner, routines, executor, node, preflight, launch | `korea_gt/src/lite3_tiles/` (`README.md` inside) |
| Tree boxes and trees | `korea_gt/src/lite3_bt/` (`tile_nodes.*`, `trees/tiles_*.xml`) |
| The terrain node changes | `korea_gt/src/lite3_uneven_terrain/` on branch `mark_terrain` (local worktree `lite3_terrain`) |
| Curtains, map freeze | `korea_gt/src/lite3_tiles/lite3_tiles/curtains.py` |
| Grid snap | `korea_gt/src/lite3_tiles/lite3_tiles/grid_fit.py` |
| The robot's topics, simulated (one-process test) | `korea_gt/src/lite3_tiles/tools/sim_sensor_bridge.py` |
| Random-course simulation | `korea_gt/src/lite3_tiles/tools/sim_random.py` (`--seeds 0-49 --mode goal explore --curtains 0.1 --start-error 0.15 5`), `run_ros_random.py` (through ROS) |
| These figures | `docs/figures/`, made by `korea_gt/src/lite3_tiles/tools/make_readme_figures.py` |
