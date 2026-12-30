# lite3_bt: the stairs routine as a behaviour tree, watched in Groot2

The climbing routine, the step detector and the elevation mapper stay exactly as they are (Python).
This package adds a **behaviour tree** (BehaviorTree.CPP v4) on top that decides *when* to climb,
and streams its state live to **Groot2**, where you can also edit it.

```
elevation_mapper ──► step_detector ──/step_detector/detection──► climb_action_server ──/stairs_status──┐
                                                                  (lite3_climb, Python)                  │
                                                                     ▲  /climb_stairs action             ▼
                                                                     └──────────────────────────── bt_runner (this package) ──► Groot2
```

| Piece | What it does |
|---|---|
| `lite3_interfaces` | `ClimbStairs.action` (goal: descend, align, dry run, speeds, drop min; result: outcome + reason; feedback: stage, pitch, roll, progress) and `StairsStatus.msg` |
| `lite3_climb climb_action_server` | One goal = one `climb_routine` run (all its safety stops). No `go` prompt, no keyboard: **cancelling the goal is the stop button** (stop + manual mode). One goal at a time. Also publishes `/stairs_status` |
| `lite3_bt bt_runner` | Loads a tree, ticks it 10 times a second, streams it to Groot2 on port 1667. **Ctrl-C halts the tree, which cancels a running climb** |
| `trees/cross_stairs.xml` | IMU rate ok? → wait for the stairs → climb and descend |

## The tree's boxes

| Box | Kind | Succeeds when |
|---|---|---|
| `IMUHealthy` | condition | `/imu/data` arrives at `min_hz` or more (default 120; the course bridge throttles it when overloaded) |
| `StairsAhead` | condition | the step detector sees a climbable riser 0.6–2.0 m ahead |
| `WaitForStairs` | action | the same, seen 3 times in a row (fails after `timeout_s`) |
| `ClimbStairs` | action | the climb ends `CROSSED` (or `CLIMBED` without descend); otherwise fails, with `outcome` and `reason` on its output ports |

The speeds, `align`, `descend` and `drop_min` are set on the `ClimbStairs` box in the tree file (or
in Groot2's editor). `{dry_run}` and `{imu_min_hz}` come from `bt_runner`'s parameters.

## Try it on the laptop (no robot)

Three terminals, each sourced (`source /opt/ros/jazzy/setup.bash`, a workspace with
`transfer_interfaces`, `~/korea_gt/install/setup.bash`):

1. Pretend robot + stairs + the action server (domain 98, never the robot):
   ```bash
   python3 ~/korea_gt/src/lite3_bt/test/fake_world.py
   ```
2. The tree:
   ```bash
   ROS_DOMAIN_ID=98 ros2 run lite3_bt bt_runner --ros-args -p imu_min_hz:=50.0
   ```
3. Groot2: `~/Groot2/bin/groot2` → **Monitor** → address `localhost`, port `1667` → **Connect**.
   Each box turns yellow (running), green (success) or red (failure) as the tree runs.

To change the tree: Groot2 → **Editor** → open `~/korea_gt/src/lite3_bt/trees/cross_stairs.xml`,
edit, save, and run `bt_runner` again (with `--symlink-install` the installed copy is the same file).

## On the robot (robot-pc, Humble)

1. **BehaviorTree.CPP v4 must be installed in the robot-pc container** (`ros-humble-behaviortree-cpp`).
   Check with `ros2 pkg prefix behaviortree_cpp`; installing it needs `sudo apt install`.
2. Copy and build `lite3_interfaces`, `lite3_climb`, `lite3_bt` (`colcon build --symlink-install`).
3. Stack as usual (`stack.launch.py`, depth relay on by default), preflight, `lite3_auto`, `lite3_manual` ready
   in another terminal, spotter.
4. `ros2 run lite3_climb climb_action_server` in one terminal (it records a light bag of each goal,
   `~/bt_<date>_<time>`; `-p record_bag:=false` turns that off), then
   `ros2 run lite3_bt bt_runner --ros-args -p dry_run:=true` first (nothing moves), then without
   `dry_run`.
5. Groot2 on the laptop: Monitor → robot-pc's address (`192.0.2.76` wired, `198.51.100.76` Wi-Fi),
   port 1667.

**Stopping:** Ctrl-C on `bt_runner` cancels the climb (stop + manual mode). `lite3_manual` in its own
terminal stays the emergency stop, as always.

## The tile course: `trees/tiles_course.xml` (13 Nov)

The tile executor (`lite3_tiles tile_executor`, `tiles.launch.py` on the robot) drives the robot
tile by tile, stairs included (a CLIMB step calls `/climb_stairs` itself). This tree is the
mission layer on top and never drives tile by tile; the executor works the same without it
(lab commands on `/tile_executor/command`).

```
IMU rate ok? -> tile grid? -> explore exit (photos beside it) -> findings list -> flat gait
                                 | terrain node ABORTED for 2 s: stop
                                 +-> /uneven_terrain_node/reset -> wait 3 s -> tile grid? -> explore exit again (once)
```

| Box | Kind | Succeeds when |
|---|---|---|
| `WaitForTileGrid` | action | the executor's status says `ready` (tile grid set; in process, a floor height from the map). Fails after `timeout_s` (60); `why` = what it waits for |
| `ExploreTiles` | action | `exit="true"`: sends `explore exit`, SUCCESS on EXITED or EXPLORED; `exit="false"`: `explore`, SUCCESS on EXPLORED. FAILURE on FAILED / STOPPED / refused / timeout (`timeout_s`, the tree uses `{explore_timeout_s}`, default 1800 s) or the terrain node ABORTED for `abort_s` (then `aborted` = true and it sends `stop`) |
| `GoToTile` | action | ARRIVED (same failures and outputs) |
| `CallTrigger` | action | a `std_srvs/Trigger` service answers success (here the terrain node's `~/reset`) |

On the blackboard (Groot2, Monitor): `routine` (WALK / TURN / CROSS / CLIMB / CHECK), `tile`,
`terrain` (the terrain node's state), `executor_status`, `explore_error`, `terrain_aborted`,
`not_ready`, `reset_message`. The bt_runner log also has one line per step
(`explore tiles: CLIMB from (2, 0), terrain node FLAT`).

Two variants in the file: `TilesCourse` (default, `explore exit`) and `TilesCourseExplore`
(plain `explore`, `-p main_tree:=TilesCourseExplore`).

**Photos and findings (14 Nov, the scene teammate's contract, `TEAM_INTERFACES.md` 3.2).** Both
are subtrees (`PhotosWhileExploring`, `CollectFindings`) and never fail the course.

| Box | Kind | What it does |
|---|---|---|
| `PhotosOnNewTiles` | action, runs beside `ExploreTiles` | On a tile the executor reaches that is `spacing` tiles (default 2, Manhattan) or more from every photo so far, not during a CROSS / CLIMB: sends `photo ID S` to the executor. The executor holds the robot still S s (`photo_s`, default 1.0, max 3) at the next step boundary **only on a flat tile with the terrain node out of its rugged states** (`lite3_tiles/photo.py`); otherwise `skipped`, and the tree asks again on a later tile. While the executor's status says `photo_state: holding`, one `/scene/trigger` `{"reason": "frontier", "pose": [x, y, yaw], "frame": "map", "tile": [i, j]}`. `photo_s:=0` turns photos off |
| `ReportFindings` | action, after the exploring | `/findings` is subscribed from the moment `bt_runner` starts. Keeps confidence >= 0.6, merges repeats (same `id`; no id: same kind + label; the most confident report wins), logs the list and writes `~/findings_<date>_<time>.csv` (id, kind, label, x, y, position_known, sigma, confidence, reports, source, photo, evidence) |

Why the executor decides where to stop: the tree only knows the tile from the status, and a stop
in the middle of a step (or on a module) would undo the executor's line-up. The photo stop costs
about 1 s per photo on flat tiles only; with spacing 2 that is roughly one stop every two tiles.

The scene node itself is the teammate's. Until it exists, `test/fake_teammates.py --scene`
answers each trigger with a made-up `/findings` (`room: shop`, 0.8) after 2 s, and logs it.

### Run it on the laptop (simulated course, no robot)

```bash
source /opt/ros/jazzy/setup.bash
source <ti_ws>/install/setup.bash            # transfer_interfaces
source ~/korea_gt/install/setup.bash          # this workspace, built
python3 ~/korea_gt/src/lite3_bt/test/tiles_course_sim.py --seeds 3 7          # explore exit
python3 ~/korea_gt/src/lite3_bt/test/tiles_course_sim.py --seeds 3 --main-tree TilesCourseExplore
python3 ~/korea_gt/src/lite3_bt/test/tiles_course_sim.py --seeds 7 --in-process   # robot setup
```

Each run: `lite3_tiles/tools/sim_ros_bridge.py` (or `sim_sensor_bridge.py` with the terrain node in
process), `tile_executor`, `bt_runner` with this tree (dry run, its own ROS domain; Groot2 port
1700 + 2 x domain). It prints one JSON line per run (`ok`, the tree's exit code, the executor's
last status, wall contact) and where the logs are.

### On the robot (robot-pc, Humble)

1. Check BehaviorTree.CPP v4 is there: `ros2 pkg prefix behaviortree_cpp` (else
   `sudo apt install ros-humble-behaviortree-cpp`), and `ros2 pkg prefix std_srvs`.
2. Build: `colcon build --symlink-install --packages-select lite3_interfaces lite3_climb lite3_bt lite3_tiles`.
   A quick check that the tree loads without moving anything (no executor running: it waits for
   the IMU / the grid and then fails):
   `ros2 run lite3_bt bt_runner --ros-args -p tree:=$(ros2 pkg prefix lite3_bt)/share/lite3_bt/trees/tiles_course.xml -p dry_run:=true`
3. The usual stack and `tiles.launch.py` (tile executor + terrain node in process), preflight,
   `lite3_auto`, `lite3_manual` in its own terminal, spotter. `climb_action_server` for the stairs.
4. `ros2 run lite3_bt bt_runner --ros-args -p tree:=$(ros2 pkg prefix lite3_bt)/share/lite3_bt/trees/tiles_course.xml`
   (`-p main_tree:=TilesCourseExplore` for plain explore). Groot2: Monitor, robot-pc, port 1667.

**Stopping:** Ctrl-C on `bt_runner` halts the tree: `ExploreTiles` sends `stop` (and the
executor cancels a running climb). `lite3_manual` stays the emergency stop.

**After an abort** the terrain node also sent manual mode (`safety.manual_on_abort`): the tree
resets it and explores again 3 s later, but the robot walks only once `lite3_auto` is sent again.

### Tests

- `test/tiles_course_check.py` (domain 94, ~3 min): the tree against a fake tile executor:
  exited, explored, exit_explored, failed, abort_retry, abort_twice, no_reset, wait_grid,
  refused, halt, photos (holds and triggers only on flat tiles, spacing 2), no_photos
  (`photo_s` 0), findings (one below 0.6 dropped, repeats merged, CSV).
- `lite3_tiles/test/test_photo.py` and `test_ros_node.py::test_photo_stop_*`: the executor's
  photo stop (flat tiles and step boundaries only; zero speed while it holds).
- `test/tiles_course_sim.py`: the real executor on simulated courses (above). 13 Nov: seeds 3, 7
  (explore exit), 7 in process, 3 plain explore: all SUCCESS, the executor EXPLORED, 57-59 steps,
  no terrain-node abort, 10-11 min each. The random courses are closed mazes (no open floor
  outside), so explore exit ends EXPLORED there; EXITED is covered by the fake executor above and
  `lite3_tiles/test/test_mission.py`.
- `lite3_tiles/test/test_bt_tiles.py`: `GoToTile` driving the real executor node.

## Tests

- `lite3_climb/test/action_fake_check.py` (domain 97): the action server against the pretend robot:
  status, crossed, climbed, cancel, busy, tip.
- `lite3_bt/test/bt_fake_check.py` (domain 98): the whole chain (pretend robot + action server +
  `bt_runner`): crossed (and Groot2's port open), no stairs, IMU too slow, Ctrl-C mid-climb.
