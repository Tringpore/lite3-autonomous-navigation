#!/usr/bin/env bash
# Replay a robot bag on the laptop and watch it in RViz: FAST-LIO path, TF frames, front camera.
#
#   bash ~/Documents/30_119_Intelligent_Robotics/lite3_project_bundle/laptop_tools/replay_bag.sh ~/bags/bt_run_1
#   bash .../replay_bag.sh ~/bags/bt_run_1 --rate 0.5 --start-offset 30     # extra args go to `ros2 bag play`
#   bash .../replay_bag.sh ~/bags/course_teleop_2 --map    # + our elevation mapper run live on the bag,
#                                                          #   shown as a height map (needs /livox/points + depth)
#
# Runs on ROS_DOMAIN_ID 77, discovery kept to this laptop, so nothing mixes with the live robot.
# The bag plays once (looping makes the clock jump back, and RViz and the mapper then ignore every
# transform as 'data from the past'); RViz keeps the last picture. Close RViz or Ctrl-C to stop. To pause, from another terminal:
#   ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ros2 service call /rosbag2_player/toggle_paused rosbag2_interfaces/srv/TogglePaused
# (no `set -u`: the ROS setup scripts use unset variables)
BAG="${1:?usage: replay_bag.sh <bag folder> [--map] [ros2 bag play options]}"
shift
MAP=0
args=()
for a in "$@"; do
    if [ "$a" = "--map" ]; then MAP=1; else args+=("$a"); fi
done
HERE="$(cd "$(dirname "$0")" && pwd)"

export ROS_DOMAIN_ID=77 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
source /opt/ros/jazzy/setup.bash
# message types of /simple_cmd (robot) and /stairs_status (ours), so every topic can be played
[ -f "$HERE/ti_ws/install/setup.bash" ] && source "$HERE/ti_ws/install/setup.bash"
for ws in "$HOME/korea_gt/install" "$HERE/../../lite3_groot2/korea_gt/install"; do
    [ -f "$ws/setup.bash" ] && source "$ws/setup.bash"
done

pids=()
# Each background program runs in its own process group (setsid), so stopping the group also stops
# what `ros2 run` / `ros2 bag play` started under it. SIGTERM: background jobs ignore SIGINT.
cleanup() { for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT

setsid python3 "$HERE/decompress_image.py" &          # compressed camera -> /camera/color/image_replay
pids+=($!)
RVIZ="$HERE/bag_replay.rviz"
if [ "$MAP" = 1 ]; then
    # The bag's depth: the relay's half-size image (every pixel) or the raw one (every 3rd pixel).
    if grep -q "name: /camera/depth_relay/image_raw" "$BAG/metadata.yaml"; then
        depth=(-p depth_image_topic:=/camera/depth_relay/image_raw -p depth_info_topic:=/camera/depth_relay/camera_info -p depth_stride:=1)
    else
        depth=(-p depth_image_topic:=/camera/depth/image_raw -p depth_info_topic:=/camera/depth/camera_info -p depth_stride:=3)
    fi
    params="$(ros2 pkg prefix lite3_elevation_mapper)/share/lite3_elevation_mapper/config/params.yaml"
    setsid ros2 run lite3_elevation_mapper elevation_mapper --ros-args -r __node:=elevation_mapper \
        --params-file "$params" -p use_sim_time:=true "${depth[@]}" &
    pids+=($!)
    setsid python3 "$HERE/height_cloud.py" &    # the map as a height-coloured cloud for RViz
    pids+=($!)
    RVIZ="$HERE/bag_replay_map.rviz"
fi
setsid ros2 bag play "$BAG" --clock "${args[@]}" &
pids+=($!)
sleep 1
rviz2 -d "$RVIZ" --ros-args -p use_sim_time:=true
