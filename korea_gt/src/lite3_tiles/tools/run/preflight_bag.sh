#!/usr/bin/env bash
# The "preflight + bag" pane of start_run.sh (old T2 + T5); the ROS environment is already sourced.
#
#   bash preflight_bag.sh V3          # a light bag (no colour camera, no lidar cloud)
#   bash preflight_bag.sh V3 full     # with them (loads the course bridge)
#
# 1. waits for the tile grid in ~/t1_V3.log ("start virtual walls" / "tile grid set"), at most 30 s
# 2. runs tiles_preflight (5 s); again on r + Enter
# 3. on Enter (only offered when /imu/data is ok; "bag" + Enter starts it anyway) records ~/tiles_V3.
#    The recorder replaces this script (exec), so stop_run.sh's Ctrl-C reaches it directly and the
#    bag is closed properly (metadata.yaml). No tee on the recorder: a dead pipe could kill it mid-write.

set -u
RUN=${1:-}
[[ $RUN =~ ^[A-Za-z0-9_]+$ ]] || { echo "usage: $0 <RUN> [full]  (letters, digits, _)"; exit 2; }
LOG="$HOME/t1_$RUN.log"
BAG="$HOME/tiles_$RUN"
WAIT=${PREFLIGHT_WAIT:-30}
# A light bag (20 Nov): no colour camera and no lidar cloud. Those come through the course bridge,
# and since the bag recorded them (17 Nov on) the robot's IMU fell from ~200 Hz to 6-60 Hz in most
# runs and FAST-LIO got lost (V5-V12, ARC2*); the light-bag runs (14-16 Nov, the AI tests and S1 on
# 20 Nov) kept 190-200 Hz and never lost it. The depth relay is read from the robot's domain by our
# own node (not the bridge). Room photos are in ~/scene_log anyway.
# Slimmer still (20 Nov evening, V16/V17/FR1: the IMU fell to 6-20 Hz within ~5 s of the bag
# starting, FR1 with no tree running; V18, no depth images in the bag: 134-205 Hz all run): as the
# 14-16 Nov bags (height map, no depth images, no /joint_states), which kept 190-200 Hz in all 20
# runs. /joint_states (200 Hz) comes through the course bridge like the IMU; the depth relay's
# images are ~1.5 MB/s more to write.
# `bash preflight_bag.sh RUN full` (start_run.sh --full-bag) records all of them.
TOPICS=(/odom /imu/data /elevation_mapper/elevation_map /cmd_vel /cmd_vel_nav /simple_cmd
    /uneven_terrain_node/state /uneven_terrain_node/debug /uneven_terrain_node/class_map
    /tile_executor/status /tile_executor/command /tiles /tiles/markers /tiles/decision /tiles/cost
    /stairs_status
    /step_detector/detection /climb_stairs/_action/feedback /climb_stairs/_action/status
    /scene/trigger /scene/result /scene/qr /findings /findings/markers /tf /tf_static)
if [ "${2:-}" = full ]; then
    TOPICS+=(/livox/points /camera/color/image_raw/compressed /camera/color/camera_info
        /camera/depth_relay/image_raw /camera/depth_relay/camera_info /joint_states)
    echo "FULL bag: the colour camera, the lidar cloud, depth images and /joint_states too (they load the course bridge: watch /imu/data)"
fi

echo "waiting for the tile grid in ~/t1_$RUN.log (at most $WAIT s) ..."
found=0
for ((i = 0; i < WAIT * 2; i++)); do
    if grep -qE "start virtual walls|tile grid set" "$LOG" 2>/dev/null; then found=1; break; fi
    sleep 0.5
done
if [ $found = 1 ]; then
    echo "tile grid set after $((i / 2)) s; 3 s for the terrain map, then the preflight"
    sleep 3
else
    echo "no tile grid line after $WAIT s (T1 up? /odom, /imu/data?): preflight anyway"
fi

while :; do
    out=$(ros2 run lite3_tiles tiles_preflight 2>&1)
    printf '%s\n' "$out"
    if printf '%s\n' "$out" | grep -qE '^ *ok +/imu/data'; then
        read -r -p ">>> /imu/data ok. Enter = start the bag ~/tiles_$RUN, r + Enter = preflight again: " a
        case "$a" in r|R) continue ;; esac
    else
        echo ">>> /imu/data is NOT ok: do not start the run (course bridge? power cycle if 0 Hz)"
        read -r -p ">>> Enter = preflight again, bag + Enter = start the bag anyway: " a
        [ "$a" = bag ] || continue
    fi
    break
done

# 23 Nov: with the IMU relay up (the preflight checked /imu/data_full), the bag records the
# relayed IMUs, not the course bridge's copies (a reader of those makes the bridge carry them)
if printf '%s\n' "$out" | grep -q '/imu/data_full'; then
    TOPICS=("${TOPICS[@]/#\/imu\/data/\/imu\/data_full}" /livox/imu_full)
fi
if [ -e "$BAG" ]; then
    echo "~/tiles_$RUN exists already: ros2 bag record would fail. Not recording."
    exit 1
fi
echo "recording ~/tiles_$RUN (${#TOPICS[@]} topics). Stop it with stop_run.sh, or Ctrl-C here only after"
echo "the tree and the vision nodes have stopped."
exec ros2 bag record -o "$BAG" "${TOPICS[@]}"
