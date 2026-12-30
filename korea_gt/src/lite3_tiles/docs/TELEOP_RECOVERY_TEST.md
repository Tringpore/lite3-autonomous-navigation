# Teleop recovery test: stop, drive by hand, resume on the same tile map

For a teammate who knows the robot and the lab, but not the code. The competition lets us stop a
robot that is stuck, drive it by hand (at a penalty) and hand it back to autonomy. This guide
tests two things:

1. **The robot keeps its tile map across the recovery.** Tiles, walls, rooms already
   photographed, curtains already checked and stairs already found or climbed must all still
   be there after the resume.
2. **The robot continues from the NEW tile it was driven to.** If you drive it two tiles on
   and turn it, the resumed run must start from that tile and heading. It must explore onward
   from there with the old map. It must not drive back to where it was stopped, and it must not
   redo rooms it has finished.

The code is in `lite3_tiles/tile_executor_node.py` (`_start`, `_resume_prep`,
`_driven_by_hand`, the IDLE branch of `_step`) and `lite3_tiles/mission.py` (`Mission(...,
resume=, teleop_path=)`, `_carry`, `_walked_by_hand`, `resume_pose`, `resume_flat`,
`resume_terrain`). The bench tests are `test/test_resume.py` and `tools/sim_resume.py`. This
guide is the robot test those cannot do.

---

## 1. What "keeps its tile map" means

### How a recovery works

| You do | What the code does |
|---|---|
| `Ctrl-c` in the TREE pane | `bt_runner` halts the tree. Its explore action sends `stop` to `tile_executor`, so the robot stands still with zero speed. **T1 keeps running**: the tile map, the room finder and the module identifier all live in T1's `tile_executor` process and are untouched. The vision and detector windows keep running too. |
| `lite3_manual`, drive with the remote | `tile_executor` is IDLE, but it keeps the old mission in memory. While the robot moves it records every tile the robot stands well inside, in order (`idle_path`; only tiles where the robot is within 0.35 m of the centre on both axes, and only while the odometry is good). After 0.15 m or 15 deg of movement it logs that the robot is being driven by hand, and the terrain node stops sending gait codes. **The map keeps updating while you drive**: new tiles and walls the camera sees are added. |
| `lite3_auto`, then `Up` + `Enter` in TREE | A new `bt_runner` sends `explore exit` again. `tile_executor` sees that a stopped mission exists. It takes the robot's **current** tile and heading from the odometry, sets the terrain node for that tile (flat gait on floor, rugged gait elsewhere), then builds the new mission with `Mission(..., resume=<stopped mission>, teleop_path=<tiles driven over>)`. |

### What survives (kept)

These belong to the run, not to one mission (the TileMap in `tile_executor`). They are never
reset by a stop:
- tiles and their kinds (flat, uneven, blocked)
- edges: walls, open edges and curtains
- module labels (ladder, blocks, ramps, roller)
- the stairs found
- the rooms found
- the tile grid itself

The mission's memory is handed over to the new mission (`Mission.RESUME_KEEP`, mission.py:225):
- `room_done`: rooms photographed. A room is never photographed twice.
- `tried`, `curtain_rounds`, `pending_curtains`, `exit_curtains`, `rechecked`: walls already
  checked for curtains, and curtains found.
- `stairs_climbs`, `stairs_called`, `looked`, `n_looks`: stairs looks taken.
- `done_steps`: this includes `CLIMB->...`, which is the record that the stairs were climbed.
- `tile_path`: the tiles stood on. The tiles you drove over by hand are added.
- `start_tile` and `start_ahead`: the real start, not the resume tile.
- `goals`: the count of goals so far.
- `t_start`: the deadline clock, which runs from the first start, not from the resume.
- `junction_done`, `peeked`, `kind_votes`, `level_tiles`, `ladder_skips`, `floor_checked`, and
  the last-resort look counters.

### What is deliberately fresh

These are listed in `Mission.RESUME_FRESH`:
- **Where the robot is** (`tile`, `heading`): taken from where it stands now.
- **The goal under way**: a new one is chosen from the new tile.
- **The goals given up** (`skip`): these are kept only if the robot is still on the tile where
  it stopped. From another tile they may be reachable now.
- **Anything half-done when you stopped**: a room photo set, a stairs look, junction looks, a
  curtain round, a look into a maybe-room. Its mark is taken back so it is **done again
  whole** (`_undo_under_way`, mission.py:401).
- **The robot-down watch, the step under way, the exit-mode "outside" counter.**
- **The tree's own explore timeout**: this restarts at 1800 s, but the mission's deadline
  clock does not restart.

### The log lines to look for (exact strings)

T1 log `~/t1_<RUN>.log`, in this order:

```
stopped (stop command)                                       # at Ctrl-c
stopped and moving: driven by hand; the terrain node passes through until the next command (it resumes from where the robot is then, the map kept)
                                                             # once, when you move it >= 0.15 m or 15 deg
RESUME: on (i, j) facing <ahead|left|behind|right> (stopped on (a, b) facing <dir>: moved by hand), NN cm from the centre, +NN deg off square; the map and the run so far kept
        ... or ... RESUME: on (i, j) facing <dir> (where it stopped), NN cm from the centre, ...
RESUME: far off the tile centre or square: it re-centres on the first walk / turn (better: near the centre, square)
                                                             # only if > 30 cm off the centre or > 25 deg off square
RESUME: on the floor, the flat gait code sent                # resumed on a floor tile, after a hand drive
terrain node <STATE> at the resume, on the floor: ...        # the terrain node was mid-crossing: reset to FLAT
RESUME: (i, j) is not floor on the map (a module or a low tile): better resumed on a flat tile, the feet off modules
RESUME: (i, j) is not floor under the feet (a foot on or by a module): ...
RESUME: ON THE LADDER (i, j): stop and drive it off by hand onto a flat tile     # (or STAIRS / ROLLER): error
[MISSION] resume: moved by hand from (a, b) to (i, j) over (x, y), facing <dir>; kept: N room(s) photographed, M wall(s) checked, G goal(s) so far, T tile(s) stood on; the clock from S s; K edge(s) driven over by hand kept open; not finished, to do again: ...
        ... or ... [MISSION] resume: still on (i, j), facing <dir>; kept: ..., Z goal(s) given up; ...
EXPLORE: from (i, j) facing <dir> to (gi, gj)                # the first goal of the resumed run
```

Other lines that matter:
- `[ODOM] the odometry filter latched during the hand drive: reset, the pose taken from here`
  means you drove too fast for the odometry filter. Record it.
- `RESUME: the odometry is bad now: from (a, b), where the stopped mission was` is a **FAIL
  sign** if you moved the robot: it resumes from the old tile, not the new one. See Known gaps
  G1.
- `room photo: /scene/trigger {..."room": [i, j]...}` appears once per room photo set. The same
  room after the resume (unless it was listed under `not finished, to do again`) is a FAIL.

BT log `~/bt_<RUN>.log`. Both tree runs go into the same file, appended:

```
stopping: halting the tree
explore tiles: halted, sent stop
...
explore tiles: sent "explore exit"          # the resume's command
```

The `key lines` pane only shows lines with `stopped` and `EXPLORE`, not the `RESUME` lines. Use
the watch window in section 2.6.

### Where to see it in RViz (`/tiles/markers`, `/tiles/decision`)

- **`tiles` cubes**:
  - green: flat
  - orange: uneven
  - red: blocked
  - grey: unknown
  - pale: not seen head-on yet
- **`modules` labels**: `ladder N`, `blocks`, `ramps`, `roller` (the roller is purple, with its
  pipe drawn as a line).
- **`rooms` labels**: yellow `room`.
- **`edges` lines**: red is a wall, green is open. Curtain and unknown edges are not drawn, so
  a gap there is normal.
- **`/tiles/decision`**: the goal and why it was chosen, the plan, the step now, and the rooms.

PASS in RViz: the screenshot just after the resume shows the same cubes, labels, rooms and wall
lines as the one just before `Ctrl-c`. The only allowed differences are tiles newly seen during
the hand drive and the edges you drove over turning green. The robot's arrow sits on the tile
you drove it to.

---

## 2. Setup (full commands, as the team runs them)

Run names: **use `RS1`, `RS2`, ...** for these tests ("resume"). `R1`-`R6x` already exist in
the laptop's `~/bags`, and fetching a run whose name is already there would copy into the old
folder. Replace `RS1` in every command below with the run you are doing.

### 2.1 Laptop: deploy the commit under test

`<COMMIT>` is the commit you were asked to test (for example the `review_fixes` head).

```bash
cd ~/Documents/30_119_Intelligent_Robotics/lite3_project_bundle/.claude/worktrees/agent-ab39590de4a4ca8b2 && REPO=$PWD bash laptop_tools/run/deploy.sh <COMMIT>
```

The md5 check: every file on the robot must match the commit.

```bash
cd ~/v1_code/korea_gt/src && find lite3_tiles lite3_uneven_terrain lite3_interfaces lite3_climb lite3_bt lite3_course -type f | sort | xargs md5sum | ssh robot 'cd ~/ws_tiles/src && md5sum -c --quiet' && echo "all files match"
```

### 2.2 Laptop: RViz

```bash
bash ~/Documents/30_119_Intelligent_Robotics/lite3_project_bundle/.claude/worktrees/agent-ab39590de4a4ca8b2/laptop_tools/run/rviz.sh
```

Keep the lidar points and camera images off in RViz, because they load the bridge and slow the
IMU.

### 2.3 Robot: place it, then start the run

Place the robot on the start tile, centred and square, facing the exit side of the start
(the same as every F-run).

On the robot (`ssh robot`). `<GROUP_PIN>` is the team's group pin. Or leave `<GROUP_PIN>`
out and `start_run.sh` asks for it without echoing it. Use the day's mission words after
`--mission`.

```bash
bash ~/ws_tiles/src/lite3_tiles/tools/run/start_run.sh RS1 <GROUP_PIN> --stairs-ai --post --arena 5x3 --launch "terrain_speed:=1.6 module_turn_phases:=1 mapper_cloud:=/cloud_registered_body roller_dash_gap:=2.0 roller_dash_pause:=0.0 start_room:=false" --tasks ~/tasks_V6.json --mission "find where food is available" --force
```

### 2.4 The panes, in order

The tmux session `run`, window `nav`:
- **STOP**: dark red, top left
- **TREE**: below STOP
- **T1 launch**: right, top
- **preflight + bag**
- **key lines**

The windows `vision` and `detector` are tabs at the bottom (`Ctrl-b n` for the next one).

1. **STOP pane**: Enter (`lite3_auto`), then type `lite3_manual` and leave it **un-entered**.
2. **preflight + bag pane**: every row `ok`, IMU near 200 Hz, then Enter to start the bag.
3. **`detector` window**: wait for the `ready: call ...` line.
4. **`vision` window**: the reporter pane title reads `task_reporter (POSTING)`.
5. **TREE pane**: Enter. The run starts.

### 2.5 The recovery itself (used by every test case below)

1. **TREE pane: `Ctrl-c`.** Wait for the shell prompt to come back (`stopping: halting the
   tree`). The robot stands still. Never `stop_run.sh` for this: it ends T1 and the map is
   lost.
2. **STOP pane: press Enter** on the typed `lite3_manual`. The robot is in manual mode and the
   handheld remote drives it.
3. Wait about 2 s, then **drive with the remote** as the test case says. Drive slowly (walking
   pace, no fast spins), along tile centre lines, never diagonally across a tile corner. Never
   back over a ladder's slats. Never leave it on the stairs, a ladder or the roller.
4. Stand it still where the test case says, then wait 2 s.
5. **STOP pane: type `lite3_auto`, Enter.** Then type `lite3_manual` again and leave it
   un-entered.
6. **TREE pane: `Up`.** Check that the line is the `ros2 run lite3_bt bt_runner ...` command,
   then **Enter**.
7. Watch the RESUME lines (2.6) and RViz.

### 2.6 A watch window for the resume lines (robot, inside the session)

In the session: `Ctrl-b c` (a new window), then:

```bash
tail -F ~/t1_RS1.log | grep --line-buffered -aE "stopped \(|driven by hand|RESUME|\[MISSION\] resume|EXPLORE: from|\[ODOM\]|room photo: /scene/trigger|not finished|CLIMB"
```

Go back to the `nav` window with `Ctrl-b p`. The window closes with the session at the end.

### 2.7 Stop the run (robot, a second shell outside tmux)

```bash
unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH CMAKE_PREFIX_PATH && source ~/.bashrc && source ~/ros2_ws/install/setup.bash && source ~/lite3_ws/install/setup.bash && source ~/korea_gt/install/setup.bash && source ~/ws_tiles/install/setup.bash && export ROS_DOMAIN_ID=6
```

```bash
bash ~/ws_tiles/src/lite3_tiles/tools/run/stop_run.sh
```

### 2.8 Fetch (laptop)

```bash
bash ~/Documents/30_119_Intelligent_Robotics/lite3_project_bundle/.claude/worktrees/agent-ab39590de4a4ca8b2/laptop_tools/run/fetch.sh RS1
```

---

## 3. Test plan

### Which tests go in which run

A run can hold several recoveries; a resume of a resume is supported. Keep it to 2-3 per run so
the logs stay readable. Suggested grouping:

| Run | Tests |
|---|---|
| RS1 | T1, T2, T3 (near the start, flat floor) |
| RS2 | T4, T7 |
| RS3 | T5, T6 |
| RS4 | T8 (+ T8b if wanted), T11 |
| RS5 | T9, T10 |
| RS6 | T12 |

T13 is checked from the logs of every run with two or more resumes.

### Recording and the lab layout

Write down for every test:
- the wall-clock time of the `Ctrl-c`
- the tile and heading where it stopped
- where you drove it, and the tile and heading where you left it (seen from the start: `i`
  ahead, `j` to the left, 1 m tiles; headings are named relative to the start's facing: ahead,
  left, behind, right)
- an RViz screenshot just before `Ctrl-c`
- an RViz screenshot about 5 s after the `RESUME` line

Lab layout for the examples (it moves a little between runs, so use the real tiles):
- start (0, 0): a low flat tile
- (1, 0): a high flat tile
- (1, 1): a slope (ramps)
- the stairs (2, -1), climbed from (1, -1) up to the landing (3, -1)
- the scene room (4, -1)
- rooms at (0, 1), (0, -1) and (2, 1)

### What every test checks (common PASS)

Every test below must also meet these:
- **P1 Position.** The `RESUME: on (i, j) facing <dir>` line names the tile and heading where
  **you left it**, not where it stopped. When you moved it, it says `moved by hand`.
- **P2 Map kept.** The RViz map after the resume equals the one before, apart from new tiles
  seen during the drive and the driven edges turning green.
- **P3 Memory kept.** In `[MISSION] resume: ... kept: N room(s) photographed, M wall(s)
  checked, G goal(s) so far`, N and M are at least the counts before the stop. Compare them
  with the rooms you saw photographed.
- **P4 Onward, from here.** `EXPLORE: from (i, j)` names the new tile. The robot then explores
  onward from there. It does not first drive back to the tile where it stopped, unless that
  tile really is the nearest unexplored way on. It does not go back to the start or redo
  finished rooms.
- **P5 No wall walks.** It does not walk into walls or stand facing one, and does not turn on a
  ladder.
- **P6 Gait right.** On a floor tile you see `RESUME: on the floor, the flat gait code sent`.
  It walks off in the flat gait.

FAIL when any of these breaks. Also FAIL if it restarts the exploration as if new (for example
it goes back to the start tile and rereads walls that were known), or photographs a finished
room again.

---

### T1. Pause in place (no drive)

- **Setup:** on a flat tile mid-course, between steps (for example on (1, 0) just after a
  walk).
- **Steps:**
  1. `Ctrl-c` in TREE.
  2. Leave it in auto mode. No `lite3_manual`, no remote.
  3. Wait 10 s.
  4. `Up` + `Enter` in TREE.
- **Watch:** there must be no `driven by hand` line. Expect `RESUME: on (1, 0) facing ...
  (where it stopped)` and `[MISSION] resume: still on (1, 0) ... Z goal(s) given up`. No
  `flat gait code sent` line is expected here, because a node that was not moved is left as it
  was.
- **PASS:** P1-P5. It goes on to the same next goal it would have chosen anyway.

### T2. Same tile, nudged by hand

- **Setup:** on a flat tile.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Move it about 20 cm sideways and turn it about 20 deg, staying on the same tile.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `stopped and moving: driven by hand ...` appears once. Then `RESUME: on <same
  tile> ... (where it stopped), ~20 cm from the centre, ~20 deg off square` and `[MISSION]
  resume: still on ...`, then `RESUME: on the floor, the flat gait code sent`.
- **PASS:** P1-P6. Its first walk or turn re-centres and squares it on the tile.

### T3. One tile forward on flat floor (FAST-LIO fine)

- **Setup:** on a flat tile whose tile ahead is flat, open and already on the map (green cube).
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive slowly straight ahead 1 m to the centre of the next tile, square.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:**
  - No `[ODOM]` line during the drive.
  - `RESUME: on (i+1, j) facing ahead (stopped on (i, j) facing ahead: moved by hand), <10 cm
    ..., <10 deg off square`.
  - `[MISSION] resume: moved by hand from (i, j) to (i+1, j)`, possibly with `1 edge(s) driven
    over by hand kept open`.
  - `EXPLORE: from (i+1, j)`.
- **PASS:** P1-P6. The edge you drove over is green. In RViz, the robot arrow sits on (i+1, j).
- **Record:** any `[ODOM] the odometry filter latched during the hand drive` line. That means
  the drive was too fast for the odometry filter, and you should drive slower next time.

### T4. Two tiles and a turn (L-shaped drive, new heading)

- **Setup:** a flat tile with two open flat tiles in an L (for example one ahead, then one to
  the left of that).
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive 1 m ahead to the tile centre.
  4. Turn 90 deg left on the spot.
  5. Drive 1 m to the next tile centre.
  6. Leave it facing the new direction (left).
  7. `lite3_auto`.
  8. `Up` + `Enter`.
- **Watch:** `RESUME: on (i+1, j+1) facing left (stopped on (i, j) facing ahead: moved by
  hand)` and `[MISSION] resume: moved by hand from (i, j) to (i+1, j+1) over (i+1, j)`.
- **PASS:** P1-P6. The heading is `left`, not the stopped heading. Both driven edges are green.
  It does not turn back and retrace to (i, j) first.

### T5. Onto a different branch of the course

- **Setup:** a point where the course branches: for example stopped on one side of the high
  tile, with an open, already-mapped branch on the other side two or three tiles away (all
  floor, no modules on the way).
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive along the tile centre lines through open edges into the other branch, two or three
     tiles away.
  4. Stop centred and square.
  5. `lite3_auto`.
  6. `Up` + `Enter`.
- **Watch:** `[MISSION] resume: moved by hand from A to B over ...` lists the tiles you passed.
  `EXPLORE: from B ... to (goal)`: write down the goal.
- **PASS:** P1-P6. The first goal is an unexplored tile reachable from B (on that branch, or the
  nearest frontier from B). It does not drive back to A. If it does go back towards A, write
  down the goal and why (the `/tiles/decision` text in RViz). It is only a FAIL if a closer
  unexplored tile was open from B.

### T6. Onto a tile not yet seen by the map

- **Setup:** a flat tile next to the robot that is **grey (unknown)** in RViz, or not drawn
  yet, with the edge to it open in reality.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive 1 m straight onto its centre, square.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:**
  - Does the cube turn green during the drive (the camera reading it on the way)?
  - Is the RESUME tile the new one?
  - Expected if it is still unknown at the resume (G3, fixed 23 Nov in `6c1f19d`): it counts
    as floor unless the feet are on terrain, so `RESUME: on the floor, the flat gait code sent`
    and it walks off in the **flat gait**. If it goes to RUGGED_HOLD instead, note it: the
    terrain node saw uneven ground round the feet.
- **PASS:** P1, P2, P4, P5. The tile ends up marked visited, it explores on from there, and it
  does not walk back. Record which gait it used (flat or rugged) and how long until it was flat
  again.

### T7. Off-centre and turned (30-45 deg)

- **Setup:** a flat tile, after a one-tile drive (as in T3).
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive one tile on.
  4. Leave it about 25 cm off the centre (sideways) and turned about 35 deg off the tile axis.
  5. `lite3_auto`.
  6. `Up` + `Enter`.
  7. Repeat once at about 40-44 deg if time allows.
- **Watch:** `RESUME: ... NN cm from the centre, +NN deg off square` with the numbers you set,
  and `RESUME: far off the tile centre or square: it re-centres on the first walk / turn` (it
  logs this when > 30 cm or > 25 deg). The heading named is the nearest tile axis to the way
  the robot faces.
- **PASS:**
  - P1: the heading is the axis it is nearest to.
  - P2-P6.
  - Its first turn squares it and its first walk re-centres it.
  - No wall contact.
- **Record:** near 45 deg the heading can go either way (Known gaps G5). Write down which axis
  it chose and whether the first move was sensible.

### T8. Drive off a module back onto the floor

- **Setup:** stop it while it is on or at the edge of **blocks or ramps**. Not the ladder, not
  the roller, not the stairs. The floor tile past the module must be open.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive **forward** off the module onto the next floor tile centre. (Never back over a
     ladder's slats. Off forward or sideways only.)
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `terrain node <STATE> at the resume, on the floor: ...` (reset to FLAT) and
  `RESUME: on the floor, the flat gait code sent`. The module keeps its label in RViz.
- **PASS:** P1-P6. It does not try to cross the module it was driven off again, unless it is the
  only way on. The module tile stays labelled.

### T8b (optional). Resume while standing on blocks or ramps

- **Setup:** as T8.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Nudge it a few cm, staying on the module tile.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `RESUME: (i, j) is not floor on the map (a module ...)`, the `RUGGED_HOLD, the
  rugged gait code sent` line, and then the executor's `resumed on (i, j) off the floor (the
  rugged gait): keep it`.
- **PASS:** it crosses off the module in the rugged gait, and never switches to the flat gait
  with its feet on the module.

### T9. After a room's photos were taken

- **Setup:** let the run photograph a room completely. You will see `room photo:
  /scene/trigger` with that room, and the `vision` window shows `room_entered` for it. Stop on
  the tile after it has moved on.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive one tile on (as T3).
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `kept: N room(s) photographed` where N includes this room. No new `room photo:
  /scene/trigger` for that room for the rest of the run.
- **PASS:** P1-P6, and the room is not photographed again.

### T10. Stopped in the middle of a room's photos

- **Setup:** `Ctrl-c` while it is taking a room's photos (after the first `room photo` line of
  the set, while it is still turning or holding for the camera).
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Leave it on the tile or nudge it slightly.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `[MISSION] resume: ... not finished, to do again: room (i, j)'s photos`.
- **PASS:** it takes that room's photo set again, **whole**, once. No other room is
  photographed twice.

### T11. After a curtain was checked

- **Setup:** let the run do a curtain check on a wall. The `key lines` pane shows `curtain`
  lines, and the detector log shows the check. Stop after it has moved on from that check.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Drive one tile on.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `kept: ... M wall(s) checked` where M includes that wall. The wall's line in RViz
  is unchanged (a curtain edge is not drawn). That wall is not checked again.
- **PASS:** P1-P6. No second curtain check of the same wall. A curtain it found is still
  crossed or kept for the exit as before.

### T12. On the landing after the stairs climb

- **Setup:** let the AI climb finish by itself and Exit AI on the landing (3, -1). The T1 log
  shows the `CLIMB` lines and the Exit AI. Stop on the landing, before it walks on.
- **Steps:**
  1. `Ctrl-c`.
  2. `lite3_manual`.
  3. Nudge it on the landing only. Do not drive it back near the stairs edge.
  4. `lite3_auto`.
  5. `Up` + `Enter`.
- **Watch:** `RESUME: on (3, -1) ...`, then `RESUME: on the floor, the flat gait code sent`.
  The stairs are still drawn and the climb is kept (`done_steps` carry the `CLIMB->` step).
- **PASS:** P1-P6. It does **not** turn back down the stairs, and does not go back to the
  stairs' foot to climb again. It goes on to the scene room and the exit.
- **Do not** test a resume part-way up the stairs. Driving it over the stairs by hand is now
  counted as a climb (G4, fixed 23 Nov), but keep that out of this test: it is T12b below.

### T12b (optional). Stairs driven over by hand

- **Setup:** only if an AI climb fails and you drive it the rest of the way to the landing.
- **Watch:** `[MISSION] resume: the stairs (i, j) driven over by hand: counted as climbed`.
- **PASS:** it does not head back down to the stairs' foot, and goes on to the scene room and the
  exit.

### T13. Two resumes in one run (checked from any run with two or more stops)

- **Watch:** the second `[MISSION] resume` line keeps everything the first one had. The room
  and wall counts never go down, and `T tile(s) stood on` keeps growing. The start tile is
  still the real start: the run does not treat the first resume tile as its start, for example
  it adds no virtual walls there.
- **PASS:** P1-P6 for each resume.

---

## 4. Results

### Results table (copy and fill in, one row per recovery)

| Test | Run | Time (Ctrl-c) | Stopped on (tile, heading) | Driven to (tile, heading, cm off, deg off) | RESUME line: tile / heading logged | `[MISSION] resume` kept (rooms / walls / goals / tiles) | Map kept (y/n) | No re-photo / re-check (y/n) | Went on from the new tile (y/n), first goal | Gait after resume | PASS / FAIL | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | RS1 | | | | | | | | | | | |
| T2 | RS1 | | | | | | | | | | | |
| T3 | RS1 | | | | | | | | | | | |
| (off-plan, R1) | RS2 | 1795495834 (stop) | (2, 0), ahead | (1, 0) the ladder, behind, 15 cm, -1 deg | (1, 0) / behind, `moved by hand` | 1 / 1 / 1 / 3 | not checked | y (no room finished yet) | y, (1, -1) | rugged (RUGGED_HOLD; `ON THE LADDER` error) | no verdict: resumed on the ladder, outside the plan | It went on despite the ladder error (see the RS2 notes). Room count 1 with no room photographed yet. |
| T4 (partial, R2) | RS2 | 1795495918 (stop) | (1, -1), behind | (1, 1) the slope over (1, 0), ahead, 10 cm, -3 deg | (1, 1) / ahead, `over (1, 0)`, 1 edge kept open | 2 / 1 / 1 / 5 | not checked | y, (0, -1) not re-photographed | y, (1, 1): room photos there | rugged | P1-P5 PASS; P6 not exercised | Straight two tiles and a 180 deg turn, not the L; over the ladder; resumed on the slope. `lite3_auto` sent 11 s before. Ran 57 s, then the first stall. |
| T7 | RS2 | | | | | | | | | | | not done in RS2 |
| T10 (set-up, R3) | RS2 | 1795496032 (NOT RESPONDING, no Ctrl-c) | (1, 1), behind, during room (2, 1)'s photos (left, centre taken) | not moved; (1, 1), ahead, 18 cm, +1 deg | (1, 1) / ahead | 3 / 1 / 1 / 5, `to do again: room (2, 1)'s photos` | not checked | y | y, (1, 1): (2, 1)'s photos again | rugged | retake cut off by the second stall | The legs did not step for 6 s after the resume, nor during the turn at 1795496055-059: second NOT RESPONDING. `lite3_auto` sent 10 s before the resume. |
| T10 / T2-like (R4) | RS2 | 1795496059 (NOT RESPONDING), then driven by hand | (1, 1), ahead | (1, 1) the slope, right, 15 cm, +2 deg (1 edge driven over and back) | (1, 1) / right, `moved by hand` | 3 / 1 / 1 / 6, `to do again: room (2, 1)'s photos` | not checked | y, (0, -1) and (0, 1) not re-photographed | y, (1, 1): room (1, 2), then (2, 1) | rugged | **T10 PASS**: (2, 1) left, centre, right once, then `photos done` | No `lite3_auto` after the abort's MANUAL, yet it followed /cmd_vel at once. T2 itself wants a flat tile. The run then ended FAILURE: a sideways module crossing tilted 32 deg (not the resume). |
| T5 | RS3 | | | | | | | | | | | |
| T6 | RS3 | | | | | | | | | | | |
| T8 | RS4 | | | | | | | | | | | |
| T11 | RS4 | | | | | | | | | | | |
| T9 | RS5 | | | | | | | | | | | |
| T10 | RS5 | | | | | | | | | | | |
| T12 | RS6 | | | | | | | | | | | |
| T13 | all | | | | | | | | | | | |
| T13 | RS2 | 4 resumes | | | | rooms 1 → 2 → 3 → 3, walls 1 → 1 → 1 → 1, tiles 3 → 5 → 5 → 6 | not checked | y | y | | **PASS** | Counts never went down; the clock kept from 1795495670; the start's virtual walls set only at launch. |

**RS2 notes (24 Nov).**
- **P6 never exercised:** all four resumes were on (1, 0) (the ladder) or (1, 1) (the slope). T1, T2, T3 and T7 still need a flat tile away from modules.
- **R1 resumed on the ladder:** after `RESUME: ON THE LADDER (1, 0): stop and drive it off by hand` it explored on anyway. Decide whether that error should stop the run.
- **P3 room count one high:** `kept: N room(s) photographed` runs one above the `photos done` lines (1 at R1 before any room photo). Possibly room (2, -1), listed as to do again. Check before calling P3 a pass.
- **Not responding:** R3's failure and the stall before it are on the robot side, not the resume. The legs stood still while turns were commanded. The mode codes seen on `/simple_cmd` did not predict which resumes worked (R1 and R4 worked with MANUAL last; R3 failed 10 s after `lite3_auto`). Record `/simple_cmd` on domain 63 next run to see which codes reach the robot.

### After each run

Fetch it (section 2.8). Then on the laptop, pull out the resume lines:

```bash
grep -aE "stopped \(|driven by hand|RESUME|\[MISSION\] resume|EXPLORE: from|\[ODOM\]|room photo: /scene/trigger|not finished" ~/bags/t1_RS1.log
```

```bash
grep -aE "stopping: halting the tree|halted, sent stop|sent \"explore|tree finished" ~/bags/bt_RS1.log
```

Count each room's photo sets. Any room listed twice must be one that was `not finished, to do
again`:

```bash
grep -a "room photo: /scene/trigger" ~/bags/t1_RS1.log | grep -o '"room": \[[-0-9, ]*\]' | sort | uniq -c
```

### Map before and after, from the bag (laptop)

Take two times from the T1 log: the `[1795...]` stamp on `stopped (stop command)` (T_STOP), and
the stamp on the `RESUME:` line plus 5 s (T_AFTER). This prints every tile's kind, module and
four edges, before and after, and marks what changed:

```bash
source /opt/ros/jazzy/setup.bash && python3 - ~/bags/tiles_RS1 T_STOP T_AFTER <<'EOF'
import json, sys, rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import String
bag, t_stop, t_after = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
r.set_filter(rosbag2_py.StorageFilter(topics=['/tiles']))
snap = {}
while r.has_next():
    _, data, t = r.read_next()
    for name, at in (('before', t_stop), ('after', t_after)):
        if t / 1e9 <= at:
            snap[name] = json.loads(deserialize_message(data, String).data)
def table(s):
    return {(d['i'], d['j']): (d['kind'], d.get('module', ''), tuple(sorted(d['walls'].items())))
            for d in s}
b, a = table(snap['before']), table(snap['after'])
for t in sorted(set(b) | set(a)):
    print(t, 'before', b.get(t), '| after', a.get(t), '' if b.get(t) == a.get(t) else '  <-- changed')
EOF
```

Replace `T_STOP` and `T_AFTER` with the two numbers. The `<-- changed` rows should only be
tiles seen during the drive, or edges you drove over (now `open`).

### What to send back

- `~/bags/t1_RSn.log` and `~/bags/bt_RSn.log` for every run
- the bag folder `~/bags/tiles_RSn/`
- the detector log `~/bags/detector_RSn.log` and the vision log `~/bags/vision_RSn.log` (for
  T9-T11)
- the RViz screenshots from before and after each recovery
- the filled-in results table, with the wall-clock times of each `Ctrl-c`

---

## 5. Known risks, limits and gaps (from the code)

### Safety notes

- **In auto mode the handheld remote does NOT stop the robot.** Keep `lite3_manual` typed and
  un-entered in the STOP pane at all times. Retype it right after every `lite3_auto`. Enter on
  it is the emergency stop.
- `Ctrl-c` in TREE stops the planner, but not the terrain node's own walking in every state.
  If the robot keeps moving after `Ctrl-c`, press Enter on `lite3_manual` at once.
- If you `Ctrl-c` during the AI stairs climb, the executor sends Exit AI. Do not plan a test
  there.
- **Never `stop_run.sh` during a recovery.** It closes T1, which loses the map, and closes the
  bag.
- Never send `regrid` to `tile_executor` during these tests. It builds a new empty tile map
  (tile_executor_node.py:803).
- If you press `Up` + `Enter` while the robot is still in manual mode (you forgot
  `lite3_auto`), the robot does not move. The mission then fails with `ROBOT NOT RESPONDING`.
  Enter `lite3_auto`, then `Up` + `Enter` again. That is just another resume, and the map is
  still kept.

### Limits that are by design

- A move counts as "by hand" only after 0.15 m or 15 deg, measured from where the robot stood
  1.5 s after the stop (tile_executor_node.py:992-1017). A smaller nudge is a pause: the terrain
  node is left in the state it was in (`resume_terrain` with by_hand False, mission.py:177-214).
- Only tiles the robot was **well inside** (within 0.35 m of the centre on both axes) are
  recorded in the hand path, and only while the odometry is good (tile_executor_node.py:1590-1596,
  `hand_tile` mission.py:117-129).
- Edges are opened as "walked over" only between neighbouring recorded tiles in a straight line.
  The first pair may be up to 3 tiles in a line (mission.py:441-470). A diagonal corner cut, or a
  jump in the odometry, opens nothing, so a wall misread there stays a wall. **Drive along the
  tile centre lines.** Fixed and virtual walls are never opened.
- The goals given up (`skip`) are forgotten when the robot was moved to another tile
  (mission.py:367). This is on purpose: they may be reachable from there.

### Known gaps (for the main session to fix)

**G1. Odometry bad at the moment of `Up` + `Enter`: it resumes from the OLD tile.**
`tile_executor_node.py:875-880`: if the odometry filter is latched bad when the command comes,
`tile, heading = prev.tile, prev.heading` (the stopped mission's), and the hand path is dropped
(`hand = []` at :956). If you had driven it elsewhere, the new mission plans from the wrong
tile, with a risk of a wall walk. The log says `RESUME: the odometry is bad now: from (a, b),
where the stopped mission was`. The hand-drive filter reset at :1601-1608 lowers the risk, but
only when the watchdog is in `OK`.
Smallest fix: when `prev` exists, the robot was driven by hand, and the odometry is bad,
refuse the command with an error ("odometry bad after a hand drive: wait for it, then Up +
Enter"). Do not start from `prev.tile`.

**G2. No FAST-LIO watchdog while stopped.**
The IDLE branch of `_step` returns at tile_executor_node.py:1634-1635, before
`self._watch_odom(now)` at :1636. A FAST-LIO loss during the hand drive is not restarted or
re-anchored until after the resume. The map keeps updating while idle (`tm.update` at :1580).
It is frozen only while the filter reads bad (`MapFreeze.odom_bad`, curtains.py:714), so a
slow drift can draw onto the map. The resume tile then comes from a pose that may be off.
Fix sketch: run `self._watch_odom(now)` in the IDLE branch too (hold nothing, but let it
restart and re-anchor), or at least refuse the resume while `watchdog.state != 'OK'`.

**G3. FIXED (23 Nov, `6c1f19d`). A floor tile the map has not read yet.**
It used to resume in the rugged gait. Now `resume_flat` counts a tile not read yet with no
module on it as floor, unless the feet are on terrain. Check it with T6.

**G4. FIXED (23 Nov, `6c1f19d`). Stairs crossed by hand.**
They used to be not counted as climbed, so from the landing it could head back down. Now
`_carry` adds a `CLIMB->` step when the hand path crosses the stairs, and logs `[MISSION]
resume: the stairs (i, j) driven over by hand: counted as climbed`. Check it with T12b.

**G5. Heading near 45 deg is a coin toss.**
`_here` and `resume_pose` (tile_executor_node.py:824-830, mission.py:100-114) round to the
nearest 90 deg. At about 45 deg the resumed heading can be the "other" axis. The first turn then
squares it to that axis, and this may make it turn the long way. It warns above 25 deg (:1038-1040).
This is fine if the operator leaves it roughly square (within 20 deg). T7 measures it.

**G6. The resume itself does not check how far the robot was driven.**
Nothing compares the hand path with what the map allows: a long drive is accepted as long as
each recorded step is a neighbour. If the odometry drifted during a long drive (G2), the
resume tile is simply wrong, and the only signs are the RESUME line and RViz. **Check the
RESUME tile against where the robot really stands before trusting the run.** If it is wrong,
`Ctrl-c` again, drive it to a tile centre whose position you are sure of, and resume again.

### Already covered by the bench tests (no need to repeat on the robot)

`test/test_resume.py` covers:
- every Mission attribute sorted into RESUME_KEEP or RESUME_FRESH
- resume where the robot stands (moved or in place)
- the goals and the deadline clock going on
- edges driven by hand opened, and diagonals or jumps opening nothing
- half-done looks and room photos redone, and finished rooms kept
- `resume_pose`, `hand_tile`, `resume_flat` and `resume_terrain`
- a resume of a resume
- a stopped goal resumed as explore
- virtual and fixed walls kept closed
- exit curtains kept
- the steps done kept

`tools/sim_resume.py` runs the cases pause, hand1, hand2, mod, skew, back and twice on random
3 x 5 courses.

What only the robot can show: the odometry during a real hand drive, the gait codes under the
remote, the terrain node's state after a real stop, the vision and detector side staying up,
and the `Up` + `Enter` workflow itself.
