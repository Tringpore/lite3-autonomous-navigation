#!/usr/bin/env bash
# Full stairs run (climb, then straight on down) with the settings below, so you only type a label.
# It records a light bag of the run itself (~/<label>), started before and stopped after the run.
#
#   bash ~/korea_gt/src/lite3_climb/scripts/full_run.sh full_pre5
#   bash ~/korea_gt/src/lite3_climb/scripts/full_run.sh full_pre6 --top-speed 0.15   # later flags win
#   bash ~/korea_gt/src/lite3_climb/scripts/full_run.sh check_1 --check-only         # climb, judge the drop, don't go down
#   BAG=0 bash ~/korea_gt/src/lite3_climb/scripts/full_run.sh test_1                 # no bag
#
# Edit the values here (they are the "config"). Source ROS / ~/lite3_ws / ~/korea_gt first, as usual.
# Enter / Ctrl-C stop the robot exactly as before; the bag is closed properly afterwards either way.

SPEED=0.15          # m/s walking up to the stairs
STEP_SPEED=0.25     # m/s from 0.35 m before the first riser
TOP_SPEED=0.10      # m/s from 0.30 m past the riser (less coasting to the far edge)
DOWN_SPEED=0.10     # m/s down the far side
DROP_MIN=0.06       # m: smallest drop at the feet that counts as a staircase down (code default 0.18;
                    # the course lands on a raised module floor, read ~9 cm on 3 Nov)
FLAGS="--align --descend"
# Light bag: no /livox/points or depth image (they load the course bridge, 29 Oct)
BAG_TOPICS="/joint_states /imu/data /livox/imu /odom /tf /tf_static /cmd_vel /simple_cmd /step_detector/detection /stairs_status /camera/color/image_raw/compressed"

LABEL="$1"
if [ -z "$LABEL" ]; then
    echo "usage: $0 <label> [extra climb_routine flags]"
    exit 1
fi
shift

BAG_PID=""
if [ "${BAG:-1}" != "0" ]; then
    BAG_DIR="$HOME/$LABEL"
    [ -e "$BAG_DIR" ] && BAG_DIR="$HOME/${LABEL}_$(date +%H%M%S)"     # never overwrite an earlier bag
    # its own process group, so Ctrl-C on the run doesn't cut the bag off mid-write: stopped below.
    # env --default-signal=INT: bash starts background jobs with Ctrl-C ignored, and the recorder only
    # writes metadata.yaml when it gets Ctrl-C (Humble's ignores the TERM fallback below)
    setsid env --default-signal=INT ros2 bag record -o "$BAG_DIR" $BAG_TOPICS > "$HOME/.full_run_bag.log" 2>&1 &
    BAG_PID=$!
    echo "recording $BAG_DIR (log ~/.full_run_bag.log)"
    sleep 3                                       # let it subscribe before anything moves
fi

stop_bag() {
    [ -z "$BAG_PID" ] && return
    kill -INT -- "-$BAG_PID" 2>/dev/null
    for _ in $(seq 1 50); do kill -0 "$BAG_PID" 2>/dev/null || break; sleep 0.2; done
    kill -0 "$BAG_PID" 2>/dev/null && kill -TERM -- "-$BAG_PID" 2>/dev/null
    echo "bag closed: $BAG_DIR"
    BAG_PID=""
}
# Ctrl-C reaches climb_routine (it stops the robot and sends manual mode); this shell just waits for it
# and then closes the bag. A trap (not ignoring INT) keeps the default Ctrl-C for the child.
trap 'true' INT
trap 'stop_bag' EXIT

echo "climb_routine --speed $SPEED --step-speed $STEP_SPEED --top-speed $TOP_SPEED --down-speed $DOWN_SPEED $FLAGS --drop-min $DROP_MIN --label $LABEL $*"
ros2 run lite3_climb climb_routine \
    --speed "$SPEED" --step-speed "$STEP_SPEED" --top-speed "$TOP_SPEED" --down-speed "$DOWN_SPEED" \
    --drop-min "$DROP_MIN" $FLAGS --label "$LABEL" "$@"
