#!/usr/bin/env bash
# Build a slam_toolbox map from a bag that has /scan and /tf (odom -> base_link), e.g. course_teleop_2.
#   bash bag_to_map.sh ~/bags/course_teleop_2 [seconds to play] [out name]
# Plays the bag on ROS_DOMAIN_ID 92 (never the robot) with sim time, runs slam_toolbox with
# config/slam_course.yaml, saves <out>.pgm/.yaml next to the bag. Needs slam_toolbox + nav2_map_server.
set -e
BAG="$1"; SECS="${2:-0}"; OUT="${3:-$(dirname "$BAG")/$(basename "$BAG")_map}"
[ -d "$BAG" ] || { echo "usage: $0 <bag dir> [seconds] [out]"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
export ROS_DOMAIN_ID=92
ros2 run slam_toolbox async_slam_toolbox_node --ros-args --params-file "$HERE/../config/slam_course.yaml" \
    -p use_sim_time:=true > /tmp/bag_to_map_slam.log 2>&1 &
SLAM=$!
trap 'kill -INT $SLAM 2>/dev/null' EXIT
sleep 3
# Jazzy's slam_toolbox is a lifecycle node (starts unconfigured); Humble's is not.
if ros2 lifecycle get /slam_toolbox >/dev/null 2>&1; then
    ros2 lifecycle set /slam_toolbox configure && ros2 lifecycle set /slam_toolbox activate
fi
PLAY=(ros2 bag play "$BAG" --clock --topics /scan /tf /tf_static /odom)
[ "$SECS" != "0" ] && PLAY+=(--playback-duration "$SECS")
"${PLAY[@]}"
sleep 3
ros2 run nav2_map_server map_saver_cli -f "$OUT" --ros-args -p use_sim_time:=true -p save_map_timeout:=10.0
echo "map: $OUT.pgm / $OUT.yaml (slam log /tmp/bag_to_map_slam.log)"
