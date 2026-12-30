# lite3_tiles

The course as 1 x 1 m tiles (plan: `PLAN_tiles.md` at the repo root). Items 1-3 of that plan: the
**tile grid**, the **tile map**, the **tile planner** and the **WALK / TURN routines**, all pure
Python and tested on the laptop. The executor (a ROS node) comes next.

- **Tile grid:** the robot starts at a tile centre, facing along the tiles; that pose is tile
  (0, 0), +i ahead, +j to the left.
- **Tile map:** from the terrain node's class map (`/uneven_terrain_node/class_map`: unknown /
  flat / uneven / obstacle cells), each tile in view (within 3 m) gets a kind (`flat`, `uneven`,
  `blocked`, `unknown`), and each tile edge a state (`wall`, `open`, `unknown`).
  - `blocked` only if the tile's centre (0.5 x 0.5 m) is obstacle. A passage narrower than the
    tile, with walls inside it, is still passable.
  - `open` if a free stretch of at least 0.30 m runs along the edge. The map draws walls thicker
    than they are: the 0.56 m doorway into the ladder area maps 0.36-0.48 m wide.
  - The tile under the robot is never re-classified, because the sensors can't see under the
    body.

- **Closed edges:** `close_edge` sets a wall the map never changes. The start tile is a room
  (the organisers, 16 Nov: walls left, right and behind, the only way out is ahead, never a
  survivor or QR code), so with `start_room:=true` (default) its left, right and back edges are
  fixed **virtual walls** (in the tile map only): no stairs looks or turns at the start, the
  first step is ahead onto (1, 0). With `start_room:=false`, `close_behind:=true` (default)
  closes only the edge behind, as before: the lidar never sees behind the robot, so that side
  would stay `unknown`, and exploration would turn round and go back first (ladder_4).
  `tiles_from_bag.py --open-behind` replays a bag without it. sim_random builds every course
  with a 3-walled start room (`--open-start`: the old courses, only the back closed).
  Found stairs get fixed walls on both sides (the module's rails); the edges along the climb
  stay the way in and out.
- **Rooms** (`rooms.py`, `rooms:=true`): a tile other than the start with three walls and one
  way in, read so for 3 s, is a room (`[ROOM]` in the log, `room` on `/tiles/markers`, `rooms`
  in `~/status` with `pos`, the organisers' arena x / y, 1.02 m per cell). An edge
  the robot walked through and a stairs edge along the climb are never walls; the way in must
  join tiles reachable from the start; the course so far must fit `arena` (default `3x5`,
  either way round). Kept once found (props later close the way in on the map); dropped only
  if a second way in turns up or the robot stood on it as terrain. 89 bags replayed: course
  2's room behind the blocks (0, 1) found in all six 16 Nov runs, 20-51 s in.
- **Room photos** (`room_looks:=true`, exploring only): each room once, from its way-in tile
  (flat, or a module: stopped on it in the rugged gait; none from stairs or a blocked tile).
  No turn to face the room first and none back at the end (18 Nov): from the heading it
  arrived with, the nearest view first and one way round: arrived side-on, the near 45 deg
  view, the centre (its back wall), the far 45 deg view; facing the room, centre, left, right.
  Centred on the way in first if more than 0.15 m off. `room_photo_s` (1 s) still each, one
  `/scene/trigger` per photo (`reason: room_entered`, `view: centre/left/right`, `room`,
  `room_pos`, `tile`, `pose`). The next forward step turns square first if the robot faces
  more than 20 deg off its heading (`ExecParams.square_up_deg`). A tile reading as a room but
  not yet for 3 s (a candidate) stops a crossing onto its way in too; the robot waits there
  up to the rest of the 3 s (+1 s) for it to confirm, then takes the photos or carries on.
- **Lab knobs** (tiles.launch.py, defaults = the values used so far; 18 Nov timing review):
  `module_turn_phases` (2; 1 = a 90 deg module turn in one phase, ~5 s a run),
  `room_photo_s` (1.0 s, not below: the vision takes the photo 0.7 s in),
  `side_gait_s` (3.0 s still after the rugged code before the sidestep; 2.5 to try),
  `side_settle_max` (2.0 s at most for the body to calm after it; 1.5 to try),
  `terrain_speed` (1.0; 0.7-1.6, the speeds on uneven terrain). Non-default values are logged
  at the start (`lab knobs: ...`, `terrain_speed x...`).
- **Tile planner** (`planner.py`): A* over (tile, heading) with three actions: forward, left,
  right. Costs:
  - per tile entered: flat 1, uneven 3, stairs 5, unknown 2, blocked never;
  - an unseen edge: +0.5;
  - a turn: 0.5 on flat, 2 on uneven. It turns on flat ground when it can, because the ladder's
    slots swung the body 45 deg the wrong way in ladder_6.

  `frontier_goal` picks the cheapest unseen tile to explore next.

- **Routines** (`routines.py`): step-by-step controllers that the executor calls at ~20 Hz.
  - **WALK**: tile centre to tile centre along the grid axis, with the heading held and sideways
    corrections onto the tile line. It stops ~2 cm early (the walk-on after a stop in the flat
    gait, ladder_1 odometry), then nudges if still off. Ends within 8 cm along, 5 cm sideways
    and 4 deg.
  - **TURN**: to a grid heading in 1-3 phases, settling on the IMU after each and correcting if
    more than 5 deg off. Optional sidesteps towards the turn side.
  - **Both**: on a slip (0.2 s mean body rates over 80 deg/s yaw or 110 deg/s roll/pitch), stop
    stepping, wait until the body stops moving (at least 2 s; tilted is fine), then carry on.
    Commands respect the gait's deadband (0.05 m/s, 0.2 rad/s).
- **Step -> routine** (`steps.py`):
  - forward onto flat or unknown -> WALK;
  - forward onto uneven -> CROSS (the terrain node, wired in by the executor);
  - a turn on flat -> TURN in 1 phase;
  - a turn on uneven -> TURN in 3 phases with 8 cm sidesteps (the ladder corner).
- **Fake robot** (`fake_robot.py`) for the tests, using numbers from the 6 Nov bags: 0.3 s lag,
  the gait deadband, ~0.1 m walk-on after a stop, sideways drift, heading wander, and scheduled
  slips (ladder_6: up to 45 deg the wrong way, 200 deg/s).

Code: `lite3_tiles/*.py` (pure Python + numpy, no ROS).
Tests: `python3 -m pytest test -q`.

## Replay a bag (laptop)

```bash
source /opt/ros/jazzy/setup.bash
python3 tools/tiles_from_bag.py ~/bags/ladder_6 --png /tmp/ladder_6_tiles.png [--at 20 40] [--goal 1 2]
```

The bag needs `/odom` and `/uneven_terrain_node/class_map` (the `ladder_*` bags of 6 Nov have
both). The script prints each tile's kind and walls, and saves a picture:
- class map underneath;
- tiles tinted green (flat), orange (uneven) or red (blocked);
- edges in red (wall) or green (open);
- the robot's path in blue.

## Results on the 6 Nov ladder bags (`doc/ladder_*_tiles.png`)

All three runs started on the tile before the ladder and give the same picture:

| Tile | Kind | Walls |
|---|---|---|
| (0, 0) start | flat (the start tile itself is never classified while standing on it) | left and right walls; **ahead open** (the doorway) |
| (1, 0) ladder corner | uneven | **wall ahead and on the right, open on the left** |
| (1, 1), (1, 2) | uneven (the course carries on to the left) | |
| (2, *) | blocked (beyond the end wall) | |

So the tile map alone says "at the ladder, turn left". The planner agrees: from the start to
tile (1, 2), it plans **forward onto the ladder, turn left on the corner tile, forward, forward**
(ladder_5, ladder_6). Exploration from the start heads the same way. The grid also lines up with the real walls,
starting from the robot's first pose.

On the fake robot, the ladder-corner route runs as planned:
- WALK onto the ladder;
- TURN left in 3 phases, including a 27 deg slip that it stops for (the real ladder_6 slip was 45 deg);
- WALK, WALK.

It ends 5 cm from the target tile's centre, in 47 s (`test/test_steps.py`). 51 tests in all.

Not yet checked:
- Tiles seen only from far away can get an edge wrong. In ladder_4, the edge between (1, 1) and
  (1, 2) read `wall`; ladder_6 saw it from closer and read `open`. On ladder_4's map, the plan to
  (1, 2) therefore goes round through unseen tiles. Its first three steps are still right
  (forward, left, forward), and the executor re-plans after every step from a closer view.
- Whether the grid stays aligned over a whole run with slam_toolbox (lab test T2).
- WALK and TURN on the real robot: the gains, the walk-on distance and the slip thresholds come
  from the bags, not from running these routines (lab tests T2, T4).

## Items 4-7 (7 Nov): executor, ROS node, tree, preflight, lab sheet

- `executor.py`: plan, run the first step's routine, re-plan. CROSS hands module tiles to the
  terrain node. Unseen edges with a wall in view are planned round. It gives up after 2 blind steps.
- `tile_executor_node.py` (`ros2 run lite3_tiles tile_executor`), `launch/tiles.launch.py`,
  `preflight.py` (`tiles_preflight`).
- `lite3_bt`: GoToTile / ExploreTiles boxes, `trees/tiles_demo.xml`, `trees/tiles_explore.xml`.
- `tools/sim_l_course.py`: the executor in the terrain teammate's simulator.
  `tools/make_readme_figures.py`: the figures of `README_tiles.md` (repo root).
- Tests:
  - `test_executor.py`, `test_sim_terrain.py` (skipped without `lite3_uneven_terrain`);
  - `test_ros_node.py` (real ROS topics, fake robot);
  - `test_bt_tiles.py` (`bt_runner`, skipped if not built);
  - `test_flake8.py` / `test_pep257.py`.
- The overview, with why it matters: `README_tiles.md`. The lab sheet: `LAB_tiles.md`.

## Random courses (7 Nov)

- `tools/sim_random.py`: random 1 m tile mazes in the terrain teammate's simulator, goal and
  explore missions end to end, scored against the true course. Usage:
  `python3 tools/sim_random.py --seeds 0-49 --mode goal explore --jobs 20 --out /tmp/rnd`.
  Writes `results.jsonl` (one line per run), plus a picture and log per failure. `--show N`
  runs one course and always draws it.
- `tools/run_ros_random.py`: the same courses through ROS, with `sim_ros_bridge.py` (robot +
  terrain node), the `tile_executor` node and `bt_runner` (ExploreTiles). Needs `lite3_bt` built
  and sourced.
- `mission.py`: goal / explore on top of the executor, shared by the node and the simulators.
- Results after five rounds of fixes, 50 courses:
  - goal: 50 / 50 arrive (46 with no wall contact);
  - explore: 49 / 50 (44 with no wall contact);
  - no terrain-node aborts;
  - through ROS + the tree: 5 / 5 explored.

  All the fixes and the remaining contact (the terrain node's lane choice at doorways) are in
  `README_tiles.md` §5.5 (repo root).

## 8 Nov: one process, rugged hold, grid snap, curtains, map freeze, line of sight

- **One process** (`tile_executor_node.py`, `in_process:=true`, the default in
  `tiles.launch.py`): the terrain node runs inside `tile_executor`; every tick reads its state
  and class map directly, steps the executor, hands over the speed request, `~/enable` and
  `keep_rugged`, then ticks it. Same order as the simulators; no topic or service in between.
  `one_process:=false` is the 7 Nov two-process setup.
- **Rugged gait between modules** (`executor.rugged_soon`, `ExecParams.rugged_bridge` 2): another
  module within 2 flat tiles on the route keeps the terrain node in RUGGED_HOLD; WALK uses the
  rugged gait's walk-on (`rugged_carry`).
- **Grid snap** (`grid_fit.py`, numpy only): fits the 1 m wall grid to the obstacle cells; the
  start pose need not be centred or square (up to 35 cm / 10 deg). At the start (map rebuilt) and
  between steps when odometry drifted.
- **Curtains** (`curtains.py`): one photo when unchecked walls bordering unvisited tiles are in
  view, when LOOK can't see the next tile, and before giving up (Mission walks to the nearest
  unchecked wall and faces it). A curtain edge is passable (cost +2), walked through slowly with
  the terrain node in pass-through. The detector contract (`/curtain_detector/check`) is in the
  module doc.
- **Map freeze** (`curtains.MapFreeze`): no tile map updates through a curtain, on stairs, or with
  the body tilted > 12 deg / rocking > 90 deg/s; what was mapped before is kept 3 s after.
  Out from under a curtain (or held mid-crossing by junk at the feet for 3 s), the height map
  is cleared within 0.9 m (`/elevation_mapper/clear`, lite3_elevation_mapper) and the terrain
  node's cell memory reset.
- **Curtain detections** are pinned along their bearing to the first edge that could hide a
  curtain, and only to a wall the photo was taken for (a looser rule opened a real wall).
- **Map rules from the junk a curtain leaves:** a tile the robot stood on is never `blocked`, an
  edge it walked through is never a wall (`TileMap.passed`), and a CROSS may push through such
  an edge (or a curtain) with the terrain node in pass-through.
- **Loop guards:** a CROSS ignores a 'blocked' flag left from the step before (first 0.5 s);
  tiles a CROSS went over count as visited (crossing a goal module = arrived); 30 steps per goal.
- **Simulator** (`tools/sim_random.py`): walls block the sensors' view (`add_occlusion`), curtains
  (`--curtains P`, fabric junk over the sensors, a fake detector), off-centre starts
  (`--start-error M DEG`), `--rugged-bridge 0` / `--no-snap` / `--no-occlusion` for comparisons.
  `tools/sim_sensor_bridge.py` + `run_ros_random.py --in-process`: the robot's one-process setup
  against raw sensor topics (odometry, IMU, GridMap), with the tree.
