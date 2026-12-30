# Curtain detector (`curtain_detect` branch)

The camera check that tells the tile executor which "walls" are really curtains it can walk
through. Package: `lite3_tiles`. Node: `ros2 run lite3_tiles curtain_detector <model>`.

Status (21 Nov): unit-tested (22 tests) and replayed on the `drive1` bag. On 20 Nov it was run on
robot-pc from `~/ws_tiles` with the stack up, and answered service calls made by hand (bags
`curtain1`–`curtain4`). **On 21 Nov (run C11) the executor triggered it on the robot for the
first time:** it found the curtain, marked the edge passable, and walked through it to the goal
(§7). In C14, with the range check (§5.1), it reached a goal through a curtain one tile further
on: the curtain was rejected from too far away, checked again from the tile before it, and
crossed. In C15 it found and crossed the curtain on a longer route through the maze (ramps, ladder,
curtain); C15 and C16 then stopped on the ladder and an obstacle, not on the curtain. It has not
been used in an explore run yet. No launch file or run script starts it: you
run it by hand (§5).

---

## 1. The problem it solves

The course has fabric curtains hanging in some doorways. To the lidar a curtain is a wall, so the
tile map marks that edge as blocked. If the curtain is on the only way forward, the run ends with
"no way" or an early EXPLORED.

The executor already has a plan for this (`lite3_tiles/curtains.py`): after a step, it picks the
walls in the camera's view that it hasn't checked yet, stands still, and asks one question —
"is any of these a curtain, and in which direction?" Any wall the answer points at becomes a
**curtain edge**: passable, crossed slowly, map frozen while under the fabric.

What was missing was a good answer to that question. This branch provides it:

| | old `curtain_service` | new `curtain_detector` |
|---|---|---|
| pictures per call | 1 | 3 (taken *after* the call) |
| false alarms | one bad frame = a fake curtain | must be seen in 2 of 3 frames |
| bearing measured from | the camera lens | the **body centre** (what the executor's ray uses) |
| camera pitch (20° down) | ignored | corrected |
| distance to the curtain | none | `range_m` from depth |
| QR code / survivor | no | flags in the same answer |

Both offer the **same service name**: run one or the other, never both.

---

## 2. How it works

```
  tile_executor ──Trigger──▶ /curtain_detector/check
                                   │
             1. subscribe colour + depth (only now)
             2. keep 3 colour frames, 0.1 s apart, + depth frames
             3. unsubscribe (the course bridge stays light)
             4. per frame: YOLO11n-seg ─▶ curtain outlines
                           depth pixels ─▶ 3-D ─▶ inside the outline? ─▶ range + body bearing
             5. merge the 3 frames: same bearing (±6°) in ≥2 frames = one curtain
                                   │
  tile_executor ◀──JSON in response.message
```

**Step by step**

1. **Nothing runs between calls.** A 30 Hz colour stream through the course bridge once slowed
   `/imu/data` enough for FAST-LIO to lose track (17 Nov). So the node subscribes to the
   pictures only for the length of a call (about 0.4 s), then drops them. `--persistent` keeps
   them open if you want to trade bridge load for speed.
2. **Grab.** It waits up to `--max-wait` (2 s) for `--frames` (3) colour frames at least
   `--frame-gap` (0.1 s) apart, then at most `--sync-slop` (0.15 s) more for a depth frame at or
   after the last colour frame. A dead depth topic therefore costs 0.15 s, not 2 s.
3. **Model.** Each colour frame goes through the YOLO11n-seg model (classes `curtain`,
   `qr code`, `survivor`), exported to OpenVINO. The image size is read from the export's
   `metadata.yaml`.
4. **Bearing.** From the curtain's middle pixel and the colour camera's `camera_info`
   (fx, cx), corrected for the 20° nose-down pitch: `atan2((cx-u)/fx, cos 20°)`. Positive =
   left. Before `camera_info` arrives it falls back to a 69.5° field of view and says so in a
   `warning`.
5. **Range (curtains only).** The depth image and colour image are different cameras (the relay
   is 320×240 with a ~81° view; colour is 640×480, ~70°), so their pixels don't line up. For each
   valid depth pixel (0.15–8 m) the detector:
   - turns it into a 3-D point using the **depth** camera's intrinsics,
   - shifts it by `--depth-to-color-xyz` (default 0 — ignores the few-cm gap),
   - projects it into the **colour** image and keeps it only if it lands inside the curtain's
     outline (shrunk a little so the edges don't catch the wall behind),
   - rotates it by the 20° pitch and moves it from the lens to the body centre
     (lens at x 0.252, y −0.001, z 0.074 m in `base_link`).

   The **range** is the 20th percentile of those horizontal distances (the near face of the
   fabric, not the wall behind it). The **body bearing** is the direction of the points within
   0.15 m of that range. Fewer than 30 points = no range. About 1 ms per curtain.
6. **Vote.** Detections of the same kind whose bearings are within `--cluster-deg` (6°) are one
   object. It counts only if it appears in at least `--votes` (2) of the frames *asked for* — if
   frames are lost on the bridge the bar does not drop.
7. **Answer.** `bearing_deg` is the body bearing when depth gave one, else the camera bearing.
   A curtain without a bearing is never sent (the executor would throw the whole answer away).

---

## 3. Inputs

### Topics it subscribes to

| topic | type | when | used for |
|---|---|---|---|
| `/camera/color/image_raw/compressed` | `sensor_msgs/CompressedImage` | during a call | the pictures the model sees |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | at start, closed once read | colour fx, cx, fy, cy → bearings |
| `/camera/depth_relay/image_raw` | `sensor_msgs/Image` (16UC1 or 32FC1) | during a call | range and body bearing |
| `/camera/depth_relay/camera_info` | `sensor_msgs/CameraInfo` | at start, closed once read | depth intrinsics, to match depth to colour |
| `/imu/data` | `sensor_msgs/Imu` | only with `--imu-guard` | if the IMU drops below 120 Hz, take 2 frames instead of 3 |

All with sensor-data (best-effort) QoS. The depth relay is started by
`korea_gt_bringup`'s `stack.launch.py` / `tiles.launch.py` (`depth_relay:=true`, the default):
**start one of them first**, or the answer carries `depth_error` and no range. The detector
deliberately does **not** read raw `/camera/depth/image_raw` — pulling raw depth over the course
bridge starves the IMU.

### Files it reads

| file | what |
|---|---|
| the model folder (first argument), e.g. `~/models/v3/best_openvino_model` (the INT8 480 px export, called `int8_480` before 20 Nov) | OpenVINO export or a `.pt`; `metadata.yaml` gives class names and image size |

Another export (for example the teammate's FP32 640 px one) needs no code or option change: pass
its folder instead. The image size comes from its `metadata.yaml`. Only a class whose name
contains `curtain` counts as a curtain, so check the class names in `metadata.yaml` when you get a
new model. FP32 at 640 px is slower per frame than INT8 at 480 px: watch `timing_ms` in the
answer. The executor waits 4 s at most per call.

### Code it depends on

| module | role |
|---|---|
| `lite3_tiles/curtain_core.py` | everything without ROS: model, bearings, depth projection, voting, the JSON answer |
| `lite3_tiles/survivor_live.py` | the ROS node (`curtain_detector` entry point in `setup.py`) |
| `lite3_tiles/curtain_model.py` | a `load()`/`detect()` plug-in so the old `curtain_service` can use the same model (one frame, no depth) |
| Python: `ultralytics`, `openvino`, `opencv`, `numpy` | must be importable on robot-pc. They are installed in a venv there, so start the node through the venv's Python (§5) |

### Geometry assumed (command-line options, change if the mount changes)

| option | default | source |
|---|---|---|
| `--cam-xyz` | 0.252 −0.001 0.074 m | `base_link → camera_link`, HANDOFF.md |
| `--cam-pitch-deg` | 20 (nose-down) | HANDOFF.md, measured 26 Oct |
| `--depth-to-color-xyz` | 0 0 0 | real value is in `/tf_static` (colour → depth optical frame) |

---

## 4. Outputs

### The service it offers

`/curtain_detector/check` — `std_srvs/Trigger`. One call at a time; a second call while busy gets
`success: false, "busy"`.

`response.success` is true when the pictures arrived and were processed (even if no curtain was
seen). `response.message` is JSON:

```json
{"ok": true, "frames": 3, "frames_asked": 3, "depth": true,
 "detections": [{"bearing_deg": 2.8, "confidence": 0.91,
                 "bearing_cam_deg": 3.2, "bearing_min_deg": -8.1, "bearing_max_deg": 14.0,
                 "range_m": 2.09, "depth_m": 1.84, "bearing_body_deg": 2.8, "votes": 3}],
 "curtain":  {"detected": true,  "count": 1},
 "qr_code":  {"detected": true,  "count": 1, "texts": ["..."]},
 "survivor": {"detected": false, "count": 0},
 "timing_ms": {"grab": 410, "infer": 96, "total": 520}}
```

Possible extra keys: `depth_error` (no depth intrinsics / no depth frame / wrong encoding),
`warning` (no colour `camera_info` yet), `imu_hz` (with `--imu-guard`).

### Who uses it

| consumer | package | what it reads |
|---|---|---|
| `tile_executor_node._curtain_check` | `lite3_tiles` | **only** `detections[].bearing_deg`, `confidence` and `range_m` (since 21 Nov; `null` or missing = no range); everything else is ignored |
| → `CheckCurtain.apply` (`curtains.py`) | `lite3_tiles` | drops `confidence < 0.5`, casts a ray from the robot's `/odom` pose along the bearing, and marks the first wall it hits as a curtain **if** that wall was one of the walls asked about **and**, when the detection has a range, the ray meets that wall within `range_tol` (0.35 m) of it |
| → `TileMap.set_curtain` | `lite3_tiles` | that edge becomes passable; the planner and the BT tree (`lite3_bt`) then route through it |

The executor gives up after `timeout_s` (4 s) with no answer: the walls stay walls. The service
name is the executor's `curtain_service` parameter (default `/curtain_detector/check`).

Since 21 Nov, `range_m` checks that the curtain is on the wall the executor thinks it is. In C12
(§7.3), a curtain 1.0–1.18 m off to the right was pinned by bearing alone to an unread edge
0.52 m straight ahead. The QR and survivor flags are **not consumed yet**; they're there for
later (e.g. reporting QR text).

### Other outputs

- Log line per call: frames, time, each curtain's bearing / range / confidence, QR, survivor.
- `--debug-save`: annotated pictures saved under `--save` (default `~/survivor_test`).
- It **never publishes anything that moves the robot** (no `/cmd_vel`).

---

## 5. Running it

On robot-pc, with the stack running (`ros2 launch korea_gt_bringup stack.launch.py` or the tiles
launch), and **without** `curtain_service`.

`ros2 run lite3_tiles curtain_detector ...` **fails** with `ModuleNotFoundError: No module named
'ultralytics'`, even with the venv activated. The installed entry point's first line is
`#!/usr/bin/python3`, so it always runs the system Python. Run the module with the venv's Python
instead (20 Nov):

```bash
source /opt/ros/humble/setup.bash && source ~/ws_tiles/install/setup.bash
export ROS_DOMAIN_ID=6
source ~/<venv>/bin/activate          # the venv holding ultralytics + openvino
python3 -m lite3_tiles.survivor_live ~/models/v3/best_openvino_model --cores 0-3 --nice 10 \
    --debug-save --save ~/survivor_<run> 2>&1 | tee ~/detector_<run>.log
ros2 service call /curtain_detector/check std_srvs/srv/Trigger      # by hand, to check
```

Source ROS and the workspace before you activate the venv, so `rclpy` and `lite3_tiles` are both
found. `--cores` / `--nice` keep the model off the cores the control stack needs. `--debug-save`
writes one annotated picture per frame, which is cheap and is the quickest way to see what the
model saw.

Other modes of the same program:

- `--stream --hz 2`: bench harness, checks the newest frame twice a second and publishes the
  annotated picture on `/survivor_test/image/compressed`. Don't run it alongside the service.
- `--images FOLDER [--depth-images DIR] [--json] [--bench]`: pictures from disk, no ROS (laptop).

Recording a bag for range testing on the laptop (start the stack first so the relay exists):

```bash
ros2 bag record -o ~/curtain_straight_1 /camera/color/image_raw/compressed \
  /camera/color/camera_info /camera/depth_relay/image_raw /camera/depth_relay/camera_info \
  /camera/depth/camera_info /tf /tf_static /imu/data /leg_odom /odom \
  /us_publisher/ultrasound_distance
```

Closing a test: stop the bag first (wait for `metadata.yaml` in the bag folder), then the call
loop, the detector and the stack last. Then make sure nothing you started is still running
(next section) before anyone starts a tile run, because `start_run.sh` launches its own stack.

### 5.1 When the tile executor calls it

The executor (`tile_executor_node`, parameter `curtain_checks`, default true) turns curtain checks
on **only if `/curtain_detector/check` is ready when the mission command arrives**. If it isn't,
T1 logs `no curtain detector (/curtain_detector/check): curtains ...` and the checks stay off **for
the whole mission**, even if the detector starts later. Restarting the detector mid-run does not
help: restart the run.

With checks on, it calls at four moments:

| moment | where | how often |
|---|---|---|
| after each step, between steps | `executor._check_curtains` | once per tile and heading |
| LOOK: the next tile is still unseen after `look_s` (2 s) | `executor.py` LOOK | once per edge |
| the mission has no way on | `mission._look_for_curtain` | once per wall |
| room photos | `mission.py` room photo | with each photo |

It calls only if at least one wall qualifies (`curtains.candidate_walls`). A wall qualifies when
**all** of these hold:

- it is a wall, or unknown with `blocked` ≥ 0.1 (`min_blocked`);
- it is not fixed (set by hand: the start tile's back walls, stair sides, `curtain_last`) and has
  not been checked before;
- at least one of its two tiles is unvisited, and both are flat (`flat_only`);
- its middle is 0.3–2.5 m from the robot (`range_m`) and within ±35° of the heading (`fov_deg`);
- nothing on the map stands between the robot and it.

One check: the robot stands still for 0.5 s (`settle_s`), calls, and waits at most 4 s
(`timeout_s`). Detections under 0.5 confidence (`min_conf`) are dropped. Each remaining bearing is
cast as a ray from the `/odom` pose, and the first wall it hits becomes a curtain if that wall was
one of those asked about and, when the detection has a range, the ray meets the wall within
0.35 m of it (`range_tol`, 21 Nov). Otherwise T1 logs `curtain at ... deg, ... m: the wall asked
about that way, ..., is ... m away: not it`. A curtain further on is checked again from closer,
because its wall wasn't asked about. All the walls asked about are then marked checked for good, so a miss
is not retried from the same place. Curtains are crossed at 0.10 m/s (`speed`). Constants:
`CurtainParams` in `curtains.py`.

T1 log lines to look for: `photo for N wall(s): curtain?` (a call), `edge (...): curtain (0.91),
passable`, `N wall(s) checked: no curtain`, `curtain at +12 deg: no wall there` (a bearing that
missed every wall asked about), `[MISSION] no way on: check wall ...`, `curtain detector failed`.

```bash
grep -nE 'no curtain detector|curtain|photo for|no way on' ~/t1_<RUN>.log
```

### 5.2 In a tile run (`start_run.sh`)

`start_run.sh` does **not** start the detector, and `stop_run.sh` does not stop it. Order:

1. `start_run.sh V<N> ...` without `--curtain` (its default `none` leaves the curtains to the
   detector; `--curtain i,j:i,j` marks an exit curtain by hand instead).
2. Once T1 shows "tile grid set", start the detector in a second ssh shell (§5 commands, no
   `--stream`, `--persistent` or `--imu-guard`).
3. Before Enter in TREE: `ros2 service list | grep curtain_detector`, and `/imu/data` still
   ≥ 120 Hz.
4. Enter in TREE, then check T1 does **not** say `no curtain detector`.
5. After `stop_run.sh`, Ctrl-C the detector. `fetch.sh` does not copy `~/detector_<RUN>.log` or
   `~/survivor_<RUN>/`: scp them yourself.

### 5.3 Testing the triggers without the robot

The ROS sim chain runs the real `tile_executor` and `bt_runner` against a simulated course whose
bridge also serves a **fake** `/curtain_detector/check` (`sim_random.curtain_detect`: curtains in a
35° / 3 m view, confidence 0.9). Any machine with ROS 2 Humble and the workspace built (with
`lite3_bt` and its sibling packages); each seed runs in its own ROS domain (120 and up), so it
does not touch the robot's domain 6:

```bash
cd ~/ws_tiles/src/lite3_tiles      # or the BT workspace
python3 -m pytest test/test_curtains.py test/test_mission.py test/test_rooms.py -k curtain -q
python3 tools/run_ros_random.py --seeds 3 7 --curtains 0.5 --tmp ~/sim_curtain
python3 tools/run_ros_random.py --seeds 3 --curtains 0.5 --in-process --tmp ~/sim_curtain_ip
grep -nE 'no curtain detector|photo for|curtain|no way on' ~/sim_curtain/exec_*.log
```

The pytest line checks the trigger rules (seconds). A sim run takes 5–15 min. Look for
`photo for N wall(s)` before each curtain and `edge ...: curtain, passable` after it, and make
sure `no curtain detector` is absent. This tests when the executor calls and what it does with
the answer, but not the model.

To test the **real** detector without the stack, replay a recorded bag in a private domain, so
the course bridge carries nothing:

```bash
export ROS_DOMAIN_ID=42
ros2 bag play ~/curtain1 --loop &        # bag first: the detector reads camera_info at start
python3 -m lite3_tiles.survivor_live ~/models/v3/best_openvino_model --debug-save --save ~/replay1
ros2 service call /curtain_detector/check std_srvs/srv/Trigger
```

To have the **real executor call the real detector** (21 Nov), pass `--real-detector` to
`run_ros_random.py`. The sim bridge then serves no fake detector (`--no-fake-detector` in
`sim_ros_bridge.py` / `sim_sensor_bridge.py`). Use one seed, in one domain (`--domain`,
default 120). Play only the bag's camera topics: the bag's `/odom`, `/imu/data` and `/tf` would
fight the simulator's. Start the bag and the detector first. The runner waits up to 60 s for the
service and stops if it never appears, because the executor turns checks on only if the service
is up at the mission command.

```bash
export ROS_DOMAIN_ID=120
ros2 bag play ~/curtain1 --loop --topics /camera/color/image_raw/compressed \
    /camera/color/camera_info /camera/depth_relay/image_raw /camera/depth_relay/camera_info &
python3 -m lite3_tiles.survivor_live ~/models/v3/best_openvino_model --debug-save \
    --save ~/sim_real_det_pics 2>&1 | tee ~/sim_real_det_detector.log &
python3 tools/run_ros_random.py --seeds 3 --curtains 0 --real-detector --tmp ~/sim_real_det
grep -nE 'no curtain detector|photo for|curtain' ~/sim_real_det/exec_3.log
```

The answers describe the **bag's** scene, not the simulated course. So this checks the call, its
timing within the executor's 4 s, and that the executor can read the answer, not where curtains
are. Each executor `photo for` line should match a detector log line (`N frames, ms | ...`).
There should be no `curtain detector failed` and no `answer unreadable`.

With a bag that shows a curtain, the executor marks whichever simulated wall the bearing hits as
a curtain, and the simulated robot may push into it, so expect wall contact in the report.
A bag with no curtain (`curtain4`) tests the "no curtain" path cleanly.

### 5.4 Troubleshooting

**No call although a curtain came into view.**
0. Look for `refused` in T1's log. Since 21 Nov, a mission doesn't start while the depth camera
   is silent (§5.6), and a refused command never reaches the curtain check.
1. Look for `no curtain detector` in T1's log. This is the likeliest cause: the detector was
   not ready when the mission command arrived.
2. Look for `photo for` lines near the time. If there are none, no wall qualified (§5.1). The
   usual reasons are that the curtain's edge is further than 2.5 m, more than 35° off the
   heading, already checked, between two visited tiles, or next to a tile that isn't flat. Check
   with `tools/tiles_from_bag.py <bag> --at <t>` or an RViz replay.
3. If there was a call: the detector log line for it (`N frames, ms | curtain ...`),
   `frames` against `frames_asked`, `ok: false`, and the `--debug-save` pictures.

**Curtains seen but not detected.** Check the debug pictures, the class names in
`metadata.yaml`, and the framing (20° nose-down pitch). For diagnosis only, try `--conf 0.2
--votes 1`.

**`/imu/data` slows down (below 120 Hz; normally ~190).** The detector subscribes to pictures only
during a call, and closes its `camera_info` subscriptions once read. It never publishes
`/cmd_vel`. Only `--stream`, `--persistent` and `--imu-guard` keep subscriptions open, so leave
them out in runs. More likely causes are things left running by earlier tests: a second
`stack.launch.py` / `tiles.launch.py`, `ros2 bag record`, RViz, or a teammate's vision nodes.
Each subscriber adds a copy on the course bridge.

```bash
ps -eo pid,lstart,args | grep -E 'stack.launch|tiles.launch|survivor_live|ros2 bag|rviz' | grep -v grep
kill -INT <pid>          # by PID, only your own: everyone uses the same account, so no pkill
ROS_DOMAIN_ID=63 ros2 topic hz /imu/data     # the robot's own domain, behind the bridge
```

If the IMU is also slow in domain 63, the cause is not the bridge: power-cycle the robot (the NUC
button, never `sudo shutdown`). For an A/B test, measure `/imu/data` with the detector off, then
idle, then called every 5 s.

### 5.5 After merging main (21 Nov)

Main (up to `115e9ae`) changed nothing in `survivor_live.py`, `curtain_core.py` or `curtains.py`.
The executor still turns checks on only if the service is ready at the mission command. The
detector is affected by what changed around it:

- **The colour camera starts cold at every call.** `scene_node` now reads the colour camera only
  around a photo (`camera_on_demand`, `f0930dc`), so between photos nothing reads it across the
  course bridge, and the bridge has to link up again at each call (`scene_node` allows 1.5 s for
  that). The detector waits at most `--max-wait` (2 s) for its 3 frames. Check `frames` against
  `frames_asked` and `timing_ms.grab` in the call logs. If grab nears 2000 ms or frames are
  short, use `--max-wait 3`. Don't go higher: the executor gives up 4 s after the 0.5 s settle.
  The depth relay is read in the robot's domain by our own node, so depth never crosses the
  bridge.
- **Run bags no longer hold what the detector saw.** The run bag is light by default
  (`preflight_bag.sh`: no colour camera, depth images, camera_info, lidar cloud or
  `/joint_states`). For a run, `--debug-save` (`~/survivor_<RUN>/`) is the only record of the
  detector's view, so keep it on. `start_run.sh --full-bag` records the camera again, but that
  starved the IMU in V5–V12 and V16–V17: use it only for short tests. The bag replay in §5.3
  needs the `curtain1`–`curtain4` bags, not run bags.
- **Room photos: two colour readers for a moment.** At a room photo, `scene_node` and the
  detector (the room-photo curtain check) both read the colour camera, so it crosses the bridge
  twice for a second or two (`room_photo_s` is now 2.5 s whenever vision runs). If `/imu/data`
  dips only at room photos, this is the reason.
- **New pauses and moves near curtains, none of which call the detector:**
  - **Door look** (`room_door_look_s`, default 3 s): before entering a bumpy tile that isn't a
    known ladder or ramps, the robot stands in its doorway for up to 3 s. The curtain check, if
    any, comes before it.
  - **Ladder moves:** `ladder_step_off` (on) and `ladder_arc` apply to identified ladders only.
    `ladder_arc` was off at this merge and is on since the `ladder_arc` merge (§5.6). Curtain
    checks need two flat tiles, so the two don't overlap.
- **FAST-LIO restart is on by default in `start_run.sh`** (`--no-fastlio-restart` turns it off).
  `CheckCurtain` doesn't pause on jumping odometry (`odom_bad`). If FAST-LIO jumps or restarts
  during the settle or the call, the bearing is cast from a wrong pose. The usual result is
  `curtain at ... no wall there`, and that wall is marked checked for good. If a curtain is
  missed, look for `odometry jumping` near the `photo for` line in T1's log.
- **Start order is the same.** `start_run.sh` has new flags (`--full-bag`, `--stairs-ai`,
  `--no-fastlio-restart`) but still doesn't start the detector (§5.2). Don't start a run while
  the preflight pane shows `/imu/data` under ~150 Hz.

### 5.6 After merging `ladder_arc` (21 Nov, `6853581`)

This merge (59 commits) also leaves `survivor_live.py` and `curtain_core.py` unchanged, and keeps
the simulator's `--no-fake-detector` / `--real-detector` flags. The changes that matter for
curtains:

**Before a test**

- **The depth camera must be live before a mission starts** (`require_depth`, default true,
  V42). `tile_executor` refuses `goal` / `explore` unless `/camera/depth_relay/camera_info`
  arrived within the last 2 s. T1 then logs `goal refused: ... the depth camera silent`. A
  refused command never reaches the curtain check (no `CHECK`, no `no curtain detector`), so
  look for `refused` first. With the stack up, the depth relay provides the topic: check
  `depth_relay: in 30.0 Hz` in T1. The simulator bridges now publish it too.
- **`ladder_arc` is on by default.** It's ladder-only and doesn't overlap with curtain checks
  (flat tiles only).
- **More looks, so more checks.** New looks turn the robot to new headings: junction looks
  (`junction_look`, on), the look back along unseen openings after the arc, the look round, and
  up to 3 last-resort stairs looks before a dead end. Each new tile and heading can trigger one
  curtain check. That's good for finding curtains, but each call reads the colour camera
  across the course bridge for a moment, so watch `/imu/data` in runs with many looks.
- **Only a hand-marked exit curtain ends the run.** "Through the exit curtain: stop" applies to
  `--curtain` / `curtain_last` only. A curtain found by the detector is crossed and the run goes
  on. With `finish_inside` (on), it stops once it's outside the arena with the inside explored.
  With `--goal`, the run stops on arrival as usual.

**During a run (what to look for in the log)**

- **A FAST-LIO rollback can undo a curtain** (`92d6e7e`). The rollback restores the tile map's
  edges from a snapshot taken before the trouble, so a curtain marked during or just before it
  goes back to an unchecked wall. The executor won't check again from the same tile and
  heading, but the mission's "no way on" check (`_look_for_curtain`) asks about unchecked walls
  before a dead end is declared. A rollback line, then later `[MISSION] no way on: check wall
  ... for a curtain`, is this recovery. It also undoes a check made while odometry was jumping
  (§5.5).
- **Doubted walls get a second look** (V50). Walls read in the protect window after an odometry
  height jump are doubted, and the mission re-reads them once (`_recheck_doubtful`) before
  declaring the run explored. This comes after the "no way on" curtain check, and doesn't reset
  a wall already checked for a curtain.
- **The rugged gait is kept on a module** (gait audit, finding 4). A new command that finds the
  robot on a module in the rugged gait keeps it through an early curtain check or face turn.
  Before, it could switch to the flat gait with the feet on the module. Curtain checks are
  between flat tiles, so this is rare.

**No effect on the detector:** vision nodes now read depth only around photos, and room photos
hold 3.0 s with the body camera (the depth relay is local, not on the bridge; nothing with
`--no-vision`). `fetch.sh` now copies only the named run's files, but still not the
detector's (copy `~/detector_<RUN>.log` and `~/survivor_<RUN>/` yourself). Other new defaults
(`low_floor`, `climb_found_stairs`, `side_settle_max` 1.2 s) aren't about curtains.

---

## 6. Known limits and to-do

- **Triggered by the executor on the robot once** (C11, §7), with a short goal only. Still to
  do: repeat runs, the no-curtain test, the other trigger cases, and an explore run (§7.7).
  Tape-measure the range at 1.0 / 1.5 / 2.0 m from the `curtain1` bag.
- `ros2 run lite3_tiles curtain_detector` can't see the venv (system-Python shebang). Use
  `python3 -m lite3_tiles.survivor_live` (§5) until the entry point is fixed, or install the
  packages for the system Python.
- `CheckCurtain` doesn't hold on jumping odometry (§5.5). It could wait while `odom_bad` is
  set, as the pushes and the arc do.
- `--depth-to-color-xyz` is 0: read the real colour→depth offset from `/tf_static` (~3 px error
  at 2 m without it).
- One curtain is often detected as 2–3 panels. Panels more than 6° apart come back as separate
  detections; the executor handles that (each points at the same wall or is ignored).
- Model score threshold is 0.45 but the executor only trusts ≥ 0.5: detections between the two
  are sent and then dropped.
- Speed on the laptop: ~32 ms per frame, ~100 ms per call after warm-up (first call ~0.5 s).
  On robot-pc: 300–650 ms per call (grab 300–500 ms, inference 100–200 ms), with a few grabs of
  1.2–1.4 s when the camera link starts cold (§7).

---

## 7. Robot results

### 7.1 C11 (21 Nov): the first walk through a curtain triggered by the executor

**Set-up.** `start_run.sh C11 --no-vision --goal 1,0` (light bag), deploy of the `ladder_arc`
merge plus the `start_run.sh` path fix. The detector ran in a window of the run session with
`--max-wait 3 --debug-save`. The curtain hung across the far edge of the start tile, with the
robot at the tile centre, facing it.

**Timeline (from the bag `tiles_C11`, 32 s):**

| t (s) | what happened | evidence |
|---|---|---|
| 3.3 | `goal 1 0` arrives; the executor goes straight to CHECK | `/tile_executor/status`: `routine: CHECK` |
| 3.3–4.6 | 0.5 s still, then 3 frames in 655 ms | detector: `curtain -8.5 deg 0.58 m (0.896), 14.95 deg 0.61 m (0.847)` |
| 4.7–14.9 | WALK to (1, 0): ~1.0 m in 10 s, ~0.10 m/s (the curtain speed) | `/odom` x −0.04 → +1.05 |
| 14.9 | ARRIVED at (1, 0) | status `ARRIVED`, `tile [1, 0]` |

**Detector.** Both curtain panels were found in all 3 frames (confidence 0.85–0.91, steady). The
ranges of 0.58–0.61 m fit a curtain on the tile edge about half a tile ahead. The bearings
(−8.5° and +15°) are well inside ±35°. The `--debug-save` pictures show clean outlines on both
panels. The detector was called once, as expected.

**IMU and odometry.** `/imu/data` averaged 190 Hz. The lowest was 160–171 Hz at 10–11 s, while
the robot was under the curtain; `/odom` had its longest gap (0.23 s) at the same time.
That's above the 120 Hz limit, and FAST-LIO didn't jump (height steady). The fabric over the
lidar probably slowed FAST-LIO for a moment.

### 7.2 Open points from C11

1. **The robot moved ~20 cm to the right during the walk** (`/odom` y 0.00 → −0.19 in the
   first 2.5 s, then steady). A curtain walk aims at the middle of that edge, so the grid's
   tile centres were probably ~20 cm off the start pose (earlier runs logged `[GRID] start:
   grid moved 13 cm ...`). To check: T1's `[GRID]` line, and where the curtain hangs on the edge.
2. **After arriving, the terrain node switched to the rugged gait while standing**
   (`SWITCH_TO_RUGGED` at 15.0 s, then `CROSSING` to the end of the bag; the body 6 cm lower,
   which fits the rugged stance). Its map then held 2,172 obstacle and 963 uneven cells:
   probably fabric left in the height map, which the clear after a curtain should remove. It's
   harmless when standing, but the next step of a longer run would start in the wrong gait. To
   check in T1's log: the freeze (`through a curtain`), `through the curtain: terrain node back
   on`, and `height map cleared within 0.9 m`. **Explained by C14 (§7.4):** the terrain node is
   turned back on at arrival, a second before the height map is cleared.

### 7.3 C12 (21 Nov): `--goal 1,1`, failed (two separate causes)

**1. The robot never moved, so the robot-down watch stopped the mission.** CHECK, then `WALK
forward -> (1, 0)`. For 4 s, `/cmd_vel` held `vx +0.099, wz +0.200`, but `/odom` didn't change
(x −0.025, heading 0.0° throughout). The robot-down watch (from the `ladder_arc` merge) read
that as lying down: `ROBOT DOWN: turning at 0.20 rad/s for 4.0 s, the heading moved 0.0 deg`,
then `mission FAILED`. The robot was almost certainly not in auto mode: `stop_run.sh` runs
`lite3_manual` at the end of each run, so `lite3_auto` must be entered again in the STOP pane
before every run. Not a curtain fault; the watch did the safe thing.

**2. The detection was pinned to the wrong wall** (fixed 21 Nov, `range_tol`). The detector was
right: two panels on the **right**, `-17.33 deg 1.18 m` and `-23.09 deg 1.0 m` (the debug
picture shows open floor straight ahead and the curtain on the right side). But the only wall
asked about was the unread edge straight ahead, (0, 0)–(1, 0), about 0.5 m away. The real
curtain, on the side of tile (1, 0), counted as hidden behind that edge. The −17° ray crossed
the near edge first, so by bearing alone it became the "curtain": `edge ((0, 0), (1, 0)):
curtain (0.90), passable`, then `curtain at -23 deg: no wall there`. An open edge would have
been slow-walked with the map frozen, and the real curtain left as a wall. With the fix, the ray
meets that edge at 0.52 m against a measured 1.18 m, so it's rejected (`... is 0.52 m away: not
it`). Neither wall is marked checked, so a wrong range is never final: the near edge can be
asked about again from another pose, and the real curtain is checked again from closer. The
unit test `test_a_curtain_further_off_is_not_pinned_to_a_nearer_wall` replays this geometry. C11
(0.51–0.52 m against 0.58–0.61 m) still passes (`test_a_curtain_at_the_range_of_its_wall_is_pinned_to_it`).

**Also seen:** `/imu/data` averaged 155 Hz (190 in C11), with single seconds at 85–133 Hz, and
the depth relay's input was ~20 Hz instead of 30: the course bridge was busier. Tile (1, −2),
two tiles away, flipped between flat, uneven and blocked about once a second (map noise,
not about curtains).

**C13** (same day, `--goal 2,0`, curtain straight ahead beyond tile (1, 0)) failed the same two
ways: the robot didn't move (robot-down watch again), and the detection (1.37–1.39 m) was pinned
to the edge 0.5 m ahead. The range fix had been committed but not yet deployed. No bag.

### 7.4 C14 (21 Nov): `--goal 2,0` through a curtain one tile on, with the range fix

**Set-up.** As C13: `start_run.sh C14 --no-vision --goal 2,0`, the curtain hanging straight ahead
across the far edge of tile (1, 0), the robot at the centre of the start tile, `lite3_auto`
entered, detector with `--max-wait 3 --debug-save`, deploy with the range fix (`6f74e65`).

**Result: the goal was reached by the intended route.** T1 and the bag `tiles_C14` (44 s):

| t after the goal (s) | what happened | evidence |
|---|---|---|
| 0–1.4 | From (0, 0), the curtain was measured at 1.39–1.44 m; the edge asked about, (0, 0)–(1, 0), was 0.49–0.53 m away | `curtain at -12 deg, 1.39 m: the wall asked about that way, ((0, 0), (1, 0)), is 0.49 m away: not it` (both panels) |
| 1.5 | No plan through the wall (1, 0)–(2, 0); the mission's recovery | `no way from (0, 0) to (2, 0)`, then `[MISSION] no way on: check wall ((1, 0), (2, 0)) for a curtain from (1, 0)` |
| 1.5–2.6 | The new executor asked about the near edge again from the same spot, same answer (not marked checked, by design) | a second `not it` pair; detector call 2 |
| 2.6–8.6 | Normal walk to (1, 0): 0.96 m in 5.9 s, **0.16 m/s** | `/odom`; `WALK forward -> (1, 0)` |
| 8.8–9.9 | From (1, 0), the curtain was measured at 0.49–0.51 m | `edge ((1, 0), (2, 0)): curtain (0.91), passable` |
| 10.0–21.1 | Curtain walk, map frozen: 1.01 m in 10.5 s, **0.10 m/s** | `/odom`; `[MAP] frozen: WALK (through a curtain)` |
| 21.2 | Arrived; height map cleared 1 s later | `arrived at (2, 0)`, `height map cleared within 0.9 m of the robot (a curtain)` |

**Detector.** 3 calls, 463–833 ms each, all 3 frames. Far views: two panels at −11.6° / +7.3°,
1.39–1.44 m (confidence 0.85–0.92), and the survivor poster on the left (0.75–0.83). Close view
from (1, 0): +13.9° / −6.8°, 0.49–0.51 m (0.82–0.91).

**IMU.** `/imu/data` averaged 193 Hz; the slowest single second was 156 Hz. The robot moved this
time, which confirms that auto mode was the C12 / C13 problem.

**Open points from C14:**

1. **The rugged gait after arrival (C11 point 2) has its cause.** At arrival the terrain node is
   turned back on (`535.63`), sees fabric still in the height map under the robot (`[FLAT ->
   SWITCH_TO_RUGGED] 1 foot/feet already on uneven terrain (obstacle,obstacle,uneven,obstacle)`)
   and switches to the rugged gait; the clear that removes the fabric runs a second later
   (`536.63`). Fix: clear the height map first, then hand back to the terrain node
   (`tile_executor_node`). Not done yet.
2. **A rejected wall is asked about again at once from the same spot.** When the mission starts
   its "check from (1, 0)" executor, that executor's once-per-tile-and-heading memory is new, so
   it asks about the doubted near edge again (1.1 s, one more call, same answer). Harmless; a
   follow-up could remember doubted walls per pose across executors.

### 7.5 C15 (21 Nov): `--goal -1,-1` through the maze, curtain crossed, stopped before the goal

**Route:** (0, 0) → ramps (1, 0) → turn on the ramps → ladder (1, 1) → turn on the slats →
curtain check → (0, 1) → through the curtain → (−1, 1) → towards (−1, 0). Range-check build
(`6f74e65`). T1 and detector logs; no bag.

**Curtain: worked.**

- **Check from the ladder** (facing (0, 1) and (−1, 1)): `curtain -3.58 deg 0.9 m (0.907), 20.97
  deg 1.09 m (0.882)`, then `edge ((-1, 1), (0, 1)): curtain (0.91), passable` (the range check
  accepted it; the second panel `no wall there`).
- **Check from (0, 1)** at the wall (0, 2)–(0, 3): `curtain no | qr True | survivor True`, then
  `1 wall(s) checked: no curtain`. This is the first robot run of the no-curtain case.
- **Crossing:** `WALK forward -> (-1, 1)` with `[MAP] frozen: WALK (through a curtain)`, about
  14 s for one tile, `arrived at (-1, 1)`, then `height map cleared within 0.9 m of the robot
  (a curtain)`.

**How it ended.** On the next step, (−1, 1) towards (−1, 0): `ROBOT DOWN: turning at 0.20 rad/s
for 4.0 s, the heading moved 0.0 deg ... mission FAILED`. Just before, the step detector reported
`up +19.0 cm HIDDEN somewhere before 0.39 m`; just after, the odometry rose 16–18 cm in 0.5 s.
That fits the robot going down against an obstacle there and being stood up again (to confirm
with whoever watched the run). Not related to the curtain.

**The ladder turn.** Turning on the slats the robot slipped hard: `TURN SLIP (yaw 93 dps, roll
50, pitch 25)`. It slipped again during the curtain check itself, while standing for the photo:
`CHECK SLIP (yaw 80 dps, roll 13, pitch 22)`. The check measured the curtain at 0.9 m, and the
next crossing started `+0.44 m` from the centre of (0, 1). So the slips had probably carried the
robot about 0.6 m off the ladder, which is why getting off it was quick in C15 (compare C16).

### 7.6 C16 (21 Nov): the same goal after the `scene_understanding` merge, stuck on the ladder

Same route and goal as C15, deploy of the merge (`747c605` + the `start_run.sh` fix). Bag
`tiles_C16` (67 s): `/imu/data` averaged 195 Hz, slowest second 177 Hz.

| t (epoch …4xx s) | what happened | evidence |
|---|---|---|
| 437.7 | CROSS onto the ladder (1, 1) | T1 |
| 442.5 | Turn on the slats: `no sidestep onto (0, 1) ((0, 1) is not flat floor (unknown)) and no way straight back: turning on the slats, carefully` | T1 |
| 453.2 | `TURN SLIP (yaw 35 dps, roll 118, pitch 25)`; the body drops 15 cm (z −0.13 → −0.28 m) and stays there | T1, bag `/odom` |
| 459.3 | Curtain check from the ladder: `-6.98 deg 1.54 m (0.874)`, the edge (−1, 1)–(0, 1) 1.56 m away (robot at x +1.06): accepted, `curtain (0.87), passable` | detector, T1, bag |
| 460.4–468.5 | CROSS to (0, 1): `/cmd_vel` up to 0.15 m/s for 8 s, but x, y and heading don't change at all | bag |
| 468.5 | `[CROSSING -> ABORTED] stuck on the terrain: moved less than 8 cm in 8 s of walking`, then manual mode | T1 |

**Curtain: correct again** (measured 1.54 m against 1.56 m to the edge). **The failure** is the
robot stuck on the ladder after the slip, most likely with a foot between the slats (the body
15 cm lower, no movement under command). Meanwhile the step detector kept reporting `wall +30 cm
HIDDEN somewhere before 0.43 m; down -14.6 cm at 0.59 m`. The terrain node gave up as designed.
**Not the merge:** `scene_understanding` changed only vision, reporting and run-script files. The
new `start_run.sh` launched normally, and the detector, the range check and the planning behaved
as in C14.

**Open points from C15 / C16:**

1. **Turning on the ladder is the main risk in this route** (for the ladder code's owners:
   `ladder_step_off`, `ladder_arc`). The robot can't sidestep off because (0, 1) is still unread
   when it gets there, so it turns on the slats, and it slipped every time (C15 twice, C16 with
   roll 118 dps and a stuck foot). Until that's fixed, test curtains on a route without a turn on
   the ladder.
2. **No curtain check while standing on a module** (proposed). In C15 the robot slipped during the
   0.5 s it stood still on the ladder for the photo. Deferring the check until the robot is back
   on a flat tile would avoid that. A small change in `executor._check_curtains`; not done yet.

### 7.7 Next tests

| # | test | command / set-up | pass | result |
|---|---|---|---|---|
| 1 | Repeat C11 (2–3 times) | as C11 | same detections, slow walk, ARRIVED | |
| 2 | No curtain: a solid wall in the same place | `--goal 1,0`, curtain pulled aside | `1 wall(s) checked: no curtain`; no walk into the wall | seen in C15 (a wall at (0, 2)–(0, 3): `no curtain`); the dedicated set-up still to run |
| 3 | Check after a step | start one tile back, `--goal 2,0` | CHECK after the first step, then the crossing | **pass** (C14: check from (1, 0) after the walk, then crossed to (2, 0)) |
| 4 | Off to the side | curtain 25–30° off the heading | still checked; past 35° not | |
| 5 | LOOK | curtain hides the next tile | `CHECK: edge ... ahead hides the next tile` | |
| 6 | Curtain not on the way | curtain on a side wall | a check, no crossing | |
| 7 | Short explore run | curtain in the course, no `--curtain` | found and crossed; IMU ≥ 150 Hz in preflight | |
| 8 | C12 again, with the range fix | `--goal 1,1`, curtain on the right side of tile (1, 0) as in C12; `lite3_auto` entered | `... m away: not it` from (0, 0); no curtain on the edge ahead; a normal-speed WALK to (1, 0) | the range rejection itself passed in C14 (curtain straight ahead); the side set-up still to run |

Record per run: T1's log, `~/detector_<RUN>.log`, `~/survivor_<RUN>/` and the bag. `fetch.sh`
copies only the bag and the t1 / bt logs.
