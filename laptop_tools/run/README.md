# Run scripts (laptop)

Run these from the repo root (`~/Documents/30_119_Intelligent_Robotics/lite3_terrain_unified`). They use
`ssh robot`; set the env `ROBOT` to use another host.

## deploy.sh: put a commit on the robot

    bash laptop_tools/run/deploy.sh <commit>
    RUN_WS=ws_bt bash laptop_tools/run/deploy.sh <commit>   # into ~/ws_bt instead of ~/ws_tiles

1. It refuses if `<commit>` is not a commit in the repo.
2. It empties `~/v1_code` (`rm -rf "${HOME:?}/v1_code"`) and runs `git archive` of the six packages
   (lite3_tiles, lite3_uneven_terrain, lite3_interfaces, lite3_climb, lite3_bt, lite3_course) into it.
3. It copies them with `scp -r` into `robot:~/<RUN_WS>/src/` (`RUN_WS` default `ws_tiles`). As before, the copy merges over what is
   already there.
4. It runs `colcon build --symlink-install --packages-select ...` on the robot and prints the summary.
   The full output goes to `~/v1_code/build.log`; if the build fails, the script shows its tail.
5. It writes the commit to `robot:~/<RUN_WS>/DEPLOYED`, which `start_run.sh` prints.

The robot run scripts (`korea_gt/src/lite3_tiles/tools/run/`) travel with the commit. Commit them before
you deploy; the script warns if the commit lacks them.

## fetch.sh: get a run off the robot

    bash laptop_tools/run/fetch.sh V3
    bash laptop_tools/run/fetch.sh V4 --no-vision    # a --no-vision run: only the bag, t1 and bt logs

The commands are the same as before:
1. It refuses a run that is still open on the robot (tmux session `run` with that run name): stop_run.sh first.
2. It copies `~/tiles_<RUN>` and the t1, bt, vision, cvf and rep logs to `~/bags/`. Whatever is missing
   (a run without a bag, V50) is said and skipped; the rest is still copied.
3. It copies the run's own vision files to `~/bags/vision_<RUN>/`: `~/scene_log_<RUN>/` as `scene_log/`,
   `~/task_reports_<RUN>.jsonl` as `task_reports.jsonl`, `~/findings_<RUN>.csv` (cv_findings, written
   on every finding) and the `findings_<date>_<time>.csv` that `bt_<RUN>.log` says bt_runner wrote.
   An old-style run (shared `~/scene_log`, `~/task_reports.jsonl`) is still taken, unless another run
   is open on the robot.
4. It deletes on the robot exactly what it copied, and nothing of other runs (21 Nov V50: a fetch
   deleted the next run's photo folder). A copy that failed stays there: run fetch again.
5. It prints the robot's free disk.

Test without the robot: `bash laptop_tools/run/test_fetch.sh` (fake ssh / scp / tmux).

It does not copy the curtain detector's files (started by hand, `docs/CURTAIN_DETECT.md` §5.2):

    scp -r robot:~/detector_V3.log robot:~/survivor_V3 ~/bags/

## rviz.sh: watch a live run

    bash laptop_tools/run/rviz.sh                   # wired network, ROS_DOMAIN_ID 6
    ROS_DOMAIN_ID=7 bash laptop_tools/run/rviz.sh   # another domain

It sources Jazzy and opens `laptop_tools/rviz/tiles_run.rviz` (Fixed Frame `odom`, a view from above
the course). It works from any folder.

On: a 0.5 m grid, TF axes (only `base_link` has a name; the camera colour/depth/optical frames and
`lidar_init` are hidden), the last 100 `/odom` poses as arrows, the terrain class map
(`/uneven_terrain_node/class_map`), and the markers of `/tiles/markers`, `/findings/markers`,
`/uneven_terrain_node/markers` and `/step_detector/markers`.

Off: the lidar points (`/livox/points`) and the elevation GridMap (`/elevation_mapper/elevation_map`,
~270 KB at 10 Hz). The lidar points come through the course's domain bridge, and every extra subscriber
to a bridged topic makes the bridge send one more copy. Heavy RViz subscriptions have slowed the robot's
IMU from ~200 Hz to ~15 Hz and broken FAST-LIO. Keep them off during a run; turn one on only for a short
look. There is no camera image display: the laptop has no compressed image transport for RViz.
The Views panel has a second view, "Top down (whole course)".

## A whole run

    RUN_WS=ws_bt bash laptop_tools/run/deploy.sh <commit>          # laptop
    ssh robot                                                   # robot:
    RUN_WS=~/ws_bt bash ~/ws_bt/src/lite3_tiles/tools/run/start_run.sh V3 --mission "..."
    #   STOP pane: Enter (lite3_auto), type lite3_manual, leave it
    #   preflight pane: Enter starts the bag once /imu/data is ok
    #   TREE pane: Enter starts the run
    bash ~/ws_bt/src/lite3_tiles/tools/run/stop_run.sh             # robot, a second ssh shell
    bash laptop_tools/run/fetch.sh V3                              # laptop
