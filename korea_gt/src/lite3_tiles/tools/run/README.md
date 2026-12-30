# Run scripts (robot)

These scripts reach the robot with the code (laptop `deploy.sh`) at `<workspace>/src/lite3_tiles/tools/run/`.
They need bash and tmux 3.1 or newer (Ubuntu 22.04 has 3.2a).

**Workspace: `RUN_WS`** (default `~/ws_tiles`). The workspace every pane sources last, so the run uses the
code built there. `ws_bt`, `~/ws_bt` or `/home/user/ws_bt` all work. Set it for each new shell, or put
`export RUN_WS=~/ws_bt` in `~/.bashrc`. `deploy.sh` on the laptop takes the same `RUN_WS`. (`RUN_ENV`
still replaces the whole source line if given; the workspace checks then still check `RUN_WS`.)

## Start a run

    ssh robot
    RUN_WS=~/ws_bt bash ~/ws_bt/src/lite3_tiles/tools/run/start_run.sh V3 --mission "the day's task words"

Leave out the pin and the script asks for it without echoing it. Options: `--curtain i,j:i,j` (default
none), `--tasks FILE` (default ~/tasks.json), `--post` (task_reporter really POSTs; the default is a dry
run), `--no-guess` / `--guess-after S` (task_reporter's best-guess reports for tasks with no finding: on
by default, from 30 s; `docs/LAB_vision.md`), `--no-vision`, `--no-detector` (no curtain detector window: curtains read as walls; default on, ~/cvenv, ~/models/v3/best_openvino_model, its files ~/detector_<RUN>.log and ~/survivor_<RUN>/, fetched by fetch.sh), `--no-body-camera` (QR codes from the colour camera only), `--force`, `--detach`,
`--dry-run` (runs the checks and prints every pane command).

The checks run first, one line each, `ok` or `FAIL` with the reason. If any check fails, the session does
not open. `--force` overrides every check except these: the `lite3_manual` alias, and a session `run`
that is already open.

| check | ok when |
|---|---|
| lite3_manual alias | `type lite3_manual` is one line ending in `--once'` (V2 broke on `--oncealias ...`) |
| lite3_auto alias | the same |
| tmux | 3.1 or newer; no session `run` open yet |
| teammate vision | no tmux session `cv`; `ros2 node list` shows no scene_node, cv_findings, task_reporter or people_detector |
| earlier tile run | no tile_executor or bt_runner node running |
| `<RUN_WS>` built | install/setup.bash exists (also prints the deployed commit from `<RUN_WS>/DEPLOYED`) |
| lite3_bt from `<RUN_WS>` | with the panes' source line, `ros2 pkg prefix lite3_bt` is `<RUN_WS>/install/lite3_bt` (20 Nov: an older lite3_bt in `~/ws_tiles` or `~/korea_gt` failed with `Node not recognized: WaitForTileGrid`) |
| bt_runner up to date | the built `bt_runner` contains every box name `src/lite3_bt/src/bt_runner.cpp` registers (else: older than its source, rebuild `lite3_bt`) |
| QR decoder | the venv (`~/tiles_venv`, else `~/haikal_venv`) has zxing-cpp; else OpenCV with a QR decoder (no QUIRC line) |
| body camera | a note only: `rtsp://192.0.2.120:8554/test` gives a frame. `--no-body-camera`: off. With it on, scene_node opens the camera for one short grab (~1-2 s) at each room photo and closes it, and T1 gets `room_photo_s:=2.5` so the robot stands still meanwhile (19 Nov V9: a stream left open slowed the IMU to 6-12 Hz and FAST-LIO got lost) |
| VLM server | `curl http://198.51.100.141:8000/health` returns `"status":"ok"` |
| tasks file | it exists and is valid JSON |
| free disk | at least 5 GB free in ~ (`RUN_MIN_FREE_GB=2` for a short run; whole GB) |
| run name unused | no `~/tiles_<RUN>` (ros2 bag record fails on an existing folder), no `~/*_<RUN>.log` and no `~/scene_log_<RUN>`, `~/findings_<RUN>.csv`, `~/task_reports_<RUN>.jsonl` |

The vision checks (OpenCV, VLM, tasks) are skipped with `--no-vision`.

## The tmux session `run`

Mouse is on, so you can click a pane or a tab. Pane titles are shown along the top border.
Keys: `Ctrl-b n` goes to the next window, `Ctrl-b d` detaches, and `tmux attach -t run` reattaches.

Window **nav**:

| pane | what it does |
|---|---|
| **STOP** (top left, red) | `lite3_auto` is typed but not entered. Press Enter, then type `lite3_manual` and leave it un-entered. In an emergency, click here and press Enter. |
| TREE (below STOP) | the bt_runner command (`tiles_course.xml`, logs to `~/bt_<RUN>.log`) is typed but not entered. **Enter here starts the run.** |
| T1 launch | `tiles.launch.py stairs_ai:=false curtain_last:=...`, logs to `~/t1_<RUN>.log` |
| preflight + bag | Waits for "start virtual walls" / "tile grid set" in the T1 log (30 s at most), then runs `tiles_preflight`. If `/imu/data` is ok, Enter starts `ros2 bag record -o ~/tiles_<RUN>` (all the old T5 topics); `r` + Enter runs the preflight again. |
| key lines | the old T8 filter of the T1 log |

Window **vision** (2x2):

| pane | what it does |
|---|---|
| scene_node | runs in `~/tiles_venv` (else `~/haikal_venv`) using our code from ~/ws_tiles; logs to `~/vision_<RUN>.log` |
| cv_findings | logs to `~/cvf_<RUN>.log` |
| task_reporter | dry run unless `--post`; logs to `~/rep_<RUN>.log` |
| vision watch | the old T9 filter of the three vision logs |

Each vision node gets `-p run:='<RUN>'` and writes only the run's own files (21 Nov V50: a fetch of the
last run deleted the shared `~/scene_log` as the next one started). `fetch.sh <RUN>` takes those.

The pin reaches the panes through the tmux session environment, which lives only in memory. The typed
commands contain only `${GROUP_PIN:?...}`, so the pin is never written to shell history, a log name or
any file.

## Stop a run

From a second ssh shell, or from a new tmux window (`Ctrl-b c`):

    bash ~/ws_bt/src/lite3_tiles/tools/run/stop_run.sh     # any workspace's copy

The script sends Ctrl-C in this order:
1. the tree
2. scene_node, cv_findings and task_reporter
3. the bag: it waits until `ros2 bag record` has exited and `~/tiles_<RUN>/metadata.yaml` exists (3 min at most)
4. T1
5. the log tails

Last of all, it clears the STOP pane's line, runs `lite3_manual` there (skip that with `--no-manual`) and
closes the session. If the bag did not close, the session stays open so you can look at it. `-y` skips the
confirmation question.

Then fetch the run on the laptop: `bash laptop_tools/run/fetch.sh V3`.

## Curtain detector (curtain_detect branch, 21 Nov)

Neither script starts or stops `/curtain_detector/check`. Start it by hand in a second ssh shell
once T1 shows "tile grid set", and **before** Enter in TREE. The executor only turns curtain
checks on if the service is ready when the mission command arrives. Otherwise T1 logs
`no curtain detector` and the checks stay off for the whole run. Run it with the venv's Python;
`ros2 run` uses the system Python and fails on `ultralytics`. Leave out `--curtain` (default
`none`) so the curtains are left to the detector. After `stop_run.sh`, Ctrl-C the detector and
copy `~/detector_<RUN>.log` and `~/survivor_<RUN>/` yourself (`fetch.sh` doesn't). Commands,
trigger rules and troubleshooting: `docs/CURTAIN_DETECT.md` §5 in the repo.

## Files

- `start_run.sh`: the checks, then the session.
- `preflight_bag.sh`: the "preflight + bag" pane.
- `stop_run.sh`: the stop order.

Testing without the robot uses these environment variables: `RUN_ENV` (the source line), `RUN_SKIP_REMOTE_CHECKS=1`,
`RUN_TMUX_SOCKET` (`tmux -L`), `RUN_SESSION`, `RUN_PANE_SHELL`, `RUN_VENV`, `RUN_VLM_URL`, `RUN_MIN_FREE_GB`
and `RUN_BAG_WAIT`.

## ~/tiles_venv (once, on the robot; 19 Nov)

scene_node's Python: the system's (OpenCV 4.5.4 with FFMPEG for the body camera's stream) plus zxing-cpp,
which reads our QR codes far better than OpenCV (`lite3_course/qr.py`). Needs internet (PyPI):

    python3 -m venv --system-site-packages ~/tiles_venv && ~/tiles_venv/bin/pip install zxing-cpp
    ~/tiles_venv/bin/python -c "import cv2, zxingcpp; print(cv2.__version__, 'zxing ok')"

start_run.sh uses it when it exists (`RUN_VENV` overrides).
