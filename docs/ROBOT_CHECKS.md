# Robot checks still to do (branch `ladder_detect`)

Code on GitHub: `bd0472c` (18 Nov). Nothing since D1 has run on the robot. One test at a time
in the lab; the full commands come from the session. Spotter by for every run, with
`lite3_manual` typed in T3 (not entered).

| # | Check | What to look for | Status |
|---|---|---|---|
| 1 | **D2**: the D1 curtain course again, defaults, `curtain_last:='0,1:-1,1'`. Colour camera (`/camera/color/image_raw/compressed`) in the bag; network cable routed away from the robot; robot placed on the start tile's centre | Off the ladder (1, 1) onto the floor tile (0, 1), through the curtain, no wall contact; the code builds on the robot (Humble) | to do |
| 2 | **A push walking back over a ladder** (fix 1, `bd0472c`): never tried on the robot. The first time it happens, the spotter is ready with `lite3_manual` | Log: `finish the step` (on over the edge) or `walk back to where the push started`, then `back where the push started`; it walks straight back at 0.06 m/s, doesn't slip or catch a slat; the tilt stops (`roll`, `pitch` in the log) fire only when they should | to do |
| 3 | **Lab settings run**: `terrain_speed` 1.3, `module_turn_phases` 1, `side_gait_s` 2.5, `side_settle_max` 1.5 | Same course result as with the defaults, faster | to do |
| 4 | **FAST-LIO restart** (`fastlio_restart:=true`): the read-only checks, then FR0-FR2 in `docs/LAB_fastlio_restart.md` | As in that doc | to do |
| 5 | **Vision** (`lite3_course`, `docs/LAB_vision.md`): `vision.launch.py` instead of `fake_teammates.py --scene`, room looks on. First: OpenCV in the container, the VLM server's `/health` from robot-pc | Per room: 3 photos answered (`~/scene_log`), `/findings` at the room's centre, `~/task_reports.jsonl` with each task's `pos` the room's cell; IMU still ~190 Hz | 19 Nov evening (`~/ws_bt`, standing still): the scoring server answers the team (practice: accepted with per-field evaluation and score; a bad scene_type rejected, HTTP 422); vision.launch.py with a hand room trigger sent its reports to the server (`docs/LAB_vision.md`, "On the robot, 19 Nov evening"). 20 Nov: `LAB_vision.md` test plan stage 2 (whole chain standing, real VLM and scoring server, `post:=true`) all passed, including best guesses replaced by real reports, hand-sent `send_report`s beside the reporter, and the body camera with the IMU held. Still to do: stage 3, vision on a real run with navigation |
| 6 | **AI stairs** (`stairs_ai:=true`): AI0-AI2 in `docs/LAB_ai_stairs.md` | 19 Nov: AI0 ok (unlocked; crouch ~1.5 s; `enter_s` 1.5). AI1 / AI1c: /cmd_vel ignored in AI; the official guide: no navigation (auto) mode in the AI state, speed only from the joystick axis codes (not on the allowed list); in AI1c Exit AI did not take effect. Still to try (AI1d): auto set before Enter AI, then /cmd_vel; send AI codes 3x | open |
| 7 | **Course 2, ramp then ladder** (20 Nov V14-V17; `ladder_step_off`, on by default; `docs/LAB_course2_ladder.md`): the robot crosses the ramp (1, 0), turns left on it, walks onto the ladder (1, 1) | `SIDEOFF sideways left onto (0, 1), still facing left`, never `TURN ... -> (1, 1)`; the sidestep off the slats with no foot caught; `odometry jumping (FAST-LIO): holding still` only while FAST-LIO jumps | to do |
| 8 | **The mapper on FAST-LIO's own scan** (`--launch "mapper_cloud:=/cloud_registered_body"`, off by default; saves one lidar copy over the course bridge, ~4.4 MB/s). Robot standing, then a short drive over a module | `ros2 topic info -v /cloud_registered_body` lists `elevation_mapper` as a subscriber and `/livox/points` has none; `tf2_echo livox_frame body` gives (0.011, 0.023, -0.044); the height map in RViz looks as with `/livox/points` (walls, the floor level, module heights; no 4 cm step between lidar and depth camera); `/imu/data` holds near 200 Hz | to do |
| 9 | **The arc over the ladder** (branch `ladder_arc`, `ladder_arc:=true`, off by default): ARC0-ARC4 in `docs/LAB_ladder_arc.md` (watch only, 0.10 m/s, full speed, the right turn, case D) | `ARC over ...`, `round in X s`, no wall contact, no foot left in a slot; time against K1 (SideCross) | to do |
| 10 | **Back off a ladder, then the arc** (on by default; course 2 replica: a blocks tile beside the ladder) and **the arc on by default** (`ladder_arc:=false` to switch off) | On a ladder with a module (not flat floor) beside it, or after a failed sidestep: `BACKOFF straight back onto ...`, no turn on the slats, then `ARC over ...` from the flat tile; never more than one back-off per ladder | to do |
| 11 | **Look back after the arc** (`look_back_s` 2.5; course 3, V31's room (0, 1)) | After `[ARC] round in ...`, on the arc's end tile (not a ladder): `the edge to (i, j) not read yet: LOOK ...`, a turn on the module, still 2.5 s; a room beside the end tile confirmed and photographed from there before going on | to do |
| 12 | **Rugged gait on an unmapped tile after the arc / a sidestep** (V31: flat gait on the blocks) | After the arc onto a tile the map has not read: `not mapped yet (after the ladder): keep the rugged gait`, no `RUGGED_HOLD -> SWITCH_TO_FLAT` there | to do |
| 13 | **Flat walking at the crossing speed** (`terrain_speed` scales it: 1.6 -> 0.24 m/s) | T1's `terrain_speed` line shows `flat walk 0.24 m/s`; WALK steps stop on the tile centres (within ~8 cm), no wall contact in doorways | to do |
| 14 | **AI climb walks on when FAST-LIO is lost** (20 Nov V29/V31; AIStairs blind walk, the watchdog neither holds nor restarts during an AI climb). Course 3's stairs with `--stairs-ai`, the light bag recorded | If the odometry jumps in the walk: `odometry lost (FAST-LIO): walking on by the IMU`, then `on the landing (-1, 2) by the body: tilted then level ...`, Exit AI on the landing, `the AI climb crossed to (-1, 2) while FAST-LIO was lost: re-anchoring on ...`, the restart, the mission on from the landing; no climb started again from (1, 2). Without a loss: as before (`on the landing ... from its centre`) | to do |
| 15 | **Junction looks and finishing the inside** (branch `ladder_arc`, `junction_look`, `finish_inside`, both on by default; `docs/LAB_explore.md`). A course with a T junction: a room down one side, the exit down the other, `explore exit` | At the junction: `junction at (i, j): 2 ways not read yet, looking ...` (or `... is a junction: stop and look`), a turn to each side, still 2.5 s each, no turn on a ladder; the room photographed before the exit; if the exit is taken first: `back in first (finish_inside ...)` or `... is outside the course: ... inside first`, then `back out of the course, on (i, j): stop` or `out of the course at ... (finish_inside)`. T1 at the start: `junction_look on, finish_inside on (arena 3x5)`. With `--launch "junction_look:=false finish_inside:=false"`: as before | to do |
| 16 | **The 21 Nov speed-ups** (branch `speedups3`; any course 3 run with `--stairs-ai`) | Before the climb: `RUGGED_HOLD -> SWITCH_TO_FLAT -> FLAT` within ~2-3 s of `the tile before the stairs is flat floor` (was 8-12 s), then Enter AI. In front of the first module: one wait, at most ~4 s (no LOOK + face wait + kind wait + door look in a row); no door look on a low tile (`[KIND] ... flat`) or on a tile with a way on. Module turns: `heading fixed` then the next phase, the re-centring only when over 12 cm off. The stairs look turn: `stairs (i, j) marked, facing them: the turn ends here`. No `odometry jumping ... holding still` on a single ignored update; after a hold, a SIDEOFF or WALK carries on (not timed out). A BACKOFF that fails: `could not back off the ladder: stop` (spotter) | to do |
| 17 | **Per-run vision files + fetch** (branch `vision_fixes`, 21 Nov V50/V52): any vision run, then `fetch.sh <RUN>` while the next run is already open | On the robot during the run: `~/scene_log_<RUN>/`, `~/findings_<RUN>.csv` (rows appear as cvf logs findings, and are there after a stop), `~/task_reports_<RUN>.jsonl`; the three node logs' first lines name them. `fetch.sh` prints one `copied` line per item, deletes only those, leaves the open run's files alone, and refuses the open run itself | to do |
| 18 | **cv_findings depth on demand** (`depth_on_demand` true by default): a room look and a photo outside a room (or a QR code read outside its room) | cvf: `depth only around photos`; items outside the room still placed by depth (`known=True`, not at the robot's pose); `ros2 topic info -v /camera/depth_relay/image_raw` lists cv_findings only around photos; IMU unchanged. If items outside rooms come out `known=False`: cv_findings with `-p depth_on_demand:=false` | to do |
| 19 | **Two survivors in one room** (V52's room (0, 1): a person on each side wall) | cvf: `survivor_cell0_1` and `survivor_cell0_1_2`; with a second survivor task (`"exclude": [the first]`) both reported at the room's cell | to do |
| 20 | **Exit AI at the odometry's landing** (batch 1, `odom_exit_deg` 10): course 3's stairs with `--stairs-ai` | `on the landing ... the body tilted, now N deg` (N under 10) and Exit AI there; no `waiting for the body` with the body already under 10 deg; the robot stops within ~10 cm of the landing's centre, not 40 cm on |
| 21 | **A tile read as a ladder once is not kept as a ladder** (batch 1, V58's curtain tile): any run past a tile `[KIND]` once called a ladder, then flat | No `on a ladder` rule (BackOff / no turn) on that tile once its votes are mostly flat; a real ladder still gets them |
| 22 | **Curtains from the YOLO detector** (`curtain_detect` + `curtain_yolo`): the detector started by hand (`python3 -m lite3_tiles.survivor_live <model> ...` from its venv, `docs/CURTAIN_DETECT.md` §5) before T1's mission | T1 status `curtain_detector: up`; one check per candidate, `range_m` within 0.35 m of the wall; `StandBack 0.25 m` before a targeted check; a curtain walked through at 0.18 m/s (at least 0.35 of 0.40 m made good), else back off, retry once, then a wall; no check while on a module |
| 23 | **Suspect edge re-look** (batch 2): an edge in the lidar's near blind ring the plan walks into | `edge ... suspect and the plan walks into it: 0.25 m back ...` (0.12 m with a wall behind), a LOOK, one curtain photo; then a wall that reopens if read open later; never a blind walk into it |
| 24 | **Stop on a module, then turn** (batch 2, `Cross.stop_on`, `module_stop_cost` 8): blocks / ramps / props with the way on to the side | The CROSS stops on the module (`stop on (i, j)`), a turn there in the rugged gait, then on; never on a ladder or the stairs. Before an unseen or possible-room tile past a ladder: a stop on the ladder, then BackOff, no turn on the slats |
| 25 | **Robot not responding** (batch 2): start a mission with auto mode off (do not enter `lite3_auto`) | `ROBOT NOT RESPONDING ... is auto mode on (lite3_auto)?`, `fail_reason not responding`; not `ROBOT DOWN` |
| 26 | **Time budget** (batch 2, `--launch "deadline_s:=300"`, off by default) | T1: `deadline 300 s`; after it `[MISSION] deadline: ... s gone ... no more exploring`, the room photos still in reach, then `deadline: out through ...` |
| 27 | **Dead-end explore goal and room photos from modules** (batch 2) | A goal seen as a dead end from its way in: a ~3 s stand there, photos, not entered. Room photos from blocks / ramps / props also check the walls in view for curtains (never from a ladder) |
| 28 | **Low tile next to a module** (batch 2; course 3's ~13 cm tile) | No pass-through push between the low tile and the module; the edge closed only after 5 refusals |
| 29 | **Turning towards the stairs** (batch 2) | The turn finishes; no `reads as a wall now` from the riser, no repeated turns, no `loop` give-up |
| 30 | **Stop, teleop, resume on the same map** (22 Nov, `resume_teleop`; the competition's teleop at a penalty): mid-course, `Ctrl-c` in TREE; `lite3_manual`, drive it by hand one or two tiles on to a flat tile, near the centre and square; `lite3_auto`; then `Up` + `Enter` in TREE (never `stop_run.sh`: it closes T1 and its map) | T1: `stopped and moving: driven by hand; the terrain node passes through` while driven (no gait codes under the remote); at the new command `RESUME: on (i, j) facing ... (stopped on ...: moved by hand)` and `[MISSION] resume: moved by hand from ... kept: N room(s) photographed ...`; on the floor `the flat gait code sent`; the walk / turn re-centres; no room photographed twice (a set cut short is taken again whole); `bt_<RUN>.log` holds both tree runs. Also once in place (stop, `Up` + `Enter` without moving): `still on (i, j)` |

Before fast-forwarding `main` to `ladder_detect`: a clean run (1) and the vision run (5). The
vision code is in (`lite3_course` from `cv-report`, 18 Nov); the teammates' Groot2 tree split
(`bt_for_groot2`) and `lite3_frontier_tiles` (`mark_terrain+ariel_explore`) are not.

Not built (18 Nov, D1 wall contacts): fix 2, centre fore / aft before a turn on a ladder; fix 3,
a forward correction when the rear is close to the wall behind the start. Only fix 1 was built.

## Open issues found in the lab, 19 Nov (not fixed yet)

- **One-shot mode codes can be lost.** `lite3_auto` / `lite3_manual` (aliases, `--once`) can vanish
  before the course bridge's link is up (HANDOFF 27 Oct). V5 (first try): `lite3_auto` from the STOP
  pane never took effect, the robot stood in manual and ignored every speed command. Workaround: send
  them 3x / 5x (`ros2 topic pub -t 3 -r 3 ...`, emergency `-t 5 -r 5`) and check in domain 63
  (`ROS_DOMAIN_ID=63 ros2 topic echo /simple_cmd`); after a real switch to auto the robot takes two
  steps in place. The run scripts still type the one-shot aliases.
- **FAST-LIO run-away with no stop** (V5, second try, bag `~/bags/tiles_V5`): 25 s in, stepping
  sideways over the ladder (1, 0), the odometry jumped 0.85 m in 0.5 s and ran away to -546 m. SIDE
  kept stepping sideways on that pose for 13 s until its 25 s limit, then a "TURN square" began; stopped
  by hand at 53 s. Nothing holds the robot when the odometry is impossible (the terrain node's odom
  filter only keeps the rugged gait; the FAST-LIO restart, `fastlio_restart`, is off and untested: FR0-FR2).
  Proposed (not built): hold still in every routine when the pose moves faster than ~1 m/s.
- **Robot left in AI** after AI1c (Exit AI not taken): V4 ignored every speed command. Exit AI 3x
  before any run after AI tests.
- **Climb start too close (V6), not to fix for now.** V6 reached the stairs (0, 2) from (1, 2) and
  lined up 0.37 m from the first riser; /climb_stairs needs 0.40-1.40 m and gave up (V1 gave up on 0 clear
  detections). The user, 19 Nov: no fix; the stairs will be crossed in the AI gait once AI mode can be
  driven (row 6), and the robot will walk on in it.
- **Second QR code not read (V6).** Of the room's two codes only `J` (beside the poster on the right
  wall) decodes, at 36-41 px wide (OpenCV's limit ~37 px; WeChat's decoder no better). The other (on the
  left partition's poster) is seen nearly edge-on from the doorway, ~1.5 m away, ~15-20 px: never readable
  in 451 frames of the bag. Options: the competition's 10-15 cm codes; the robot body's 1280x720 stream
  (`rtsp://192.0.2.120:8554/test`, Haikal's cv_tools.sh); one more photo facing the wall when the VLM
  says `qr_code_visible` but nothing decodes.
- **Body camera stream starved the robot's data (V9).** The first body camera reader kept the RTSP
  stream open for the whole room look (~35 s, through the turns). The moment it opened, `/imu/data`
  fell from ~170 Hz to 6-12 Hz and the lidar and `/odom` slowed too; FAST-LIO lost its position in the
  next turn and the robot never left the doorway tile (1, 1). Changed (not yet run on the robot): one
  short grab per room photo (open, ~1 s of frames, the last saved as `scene_log/<HHMMSS>_body_<view>.jpg`,
  closed within 2.3 s) with the robot holding 2.5 s per photo; `start_run.sh --no-body-camera` turns it
  off. 20 Nov, standing still (`LAB_vision.md` stage 2.3): the short grabs ran at each photo and
  `/imu/data` stayed above ~170 Hz throughout. Still to see during a real room look with turns
  (stage 3): watch `/imu/data` in the bag around each room photo.
- **scene_node is silent on two failures** (19 Nov evening, standing still: the first hand trigger got no
  response, the second worked). It logs nothing when a trigger arrives and nothing on `no_image` (no
  camera frame within its age limit); only `/scene/result` shows them. `docs/LAB_vision.md`.
- **FAST-LIO lost in most runs since 17 Nov: the course bridge starved by what the runs read (20 Nov).**
  In 52 bags (14-20 Nov): the 20 runs of 14-16 Nov recorded the height map only, kept `/imu/data` at
  190-200 Hz and never lost FAST-LIO. From 17 Nov the run bag also recorded the colour camera (30 Hz)
  and later `/livox/points`, and `scene_node` read the colour camera all the time: the IMU fell to
  6-60 Hz around every loss (F3-F5, C1, C4, C6, V5, V7, V9, V11, V12; ARC2c had no vision, only the
  bag, and averaged 51 Hz). On 20 Nov the light-bag AI tests and S1 kept 190-198 Hz minutes before V11
  dropped to 16 Hz. Changed (not yet run on the robot): the run bag is light (`preflight_bag.sh`; no
  colour camera, no lidar cloud; `start_run.sh --full-bag` for both), `scene_node` subscribes to the
  colour camera only around a photo (`camera_on_demand`, released 2.5 s after the last trigger; the
  robot holds 2.5 s per room photo), and `cv_findings` reads `/camera/color/camera_info` once. Also
  seen: 1.0 and 1.5 m/s in AI lost FAST-LIO (keep 0.6). Watch `/imu/data` in the preflight pane:
  under ~150 Hz, don't start.

