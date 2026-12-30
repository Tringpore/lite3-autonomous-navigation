#!/usr/bin/env bash
# Laptop: watch a live tile-course run in RViz (wired network, robot topics in ROS_DOMAIN_ID 6).
#
#   bash laptop_tools/run/rviz.sh                    # from any folder
#   ROS_DOMAIN_ID=7 bash laptop_tools/run/rviz.sh    # another domain
#
# Opens laptop_tools/rviz/tiles_run.rviz, Fixed Frame odom. On: grid, TF, /odom trail, the terrain
# class map, /tiles/markers, /tiles/decision (goal and why, plan, step now, rooms), /findings/markers,
# /uneven_terrain_node/markers, /step_detector/markers. Off: the tile cost map /tiles/cost (tick it),
# the elevation GridMap (~270 KB at 10 Hz) and the lidar points.
# A past run: ROS_DOMAIN_ID=42 python3 korea_gt/src/lite3_tiles/tools/decision_replay.py ~/bags/tiles_V61
# with this script on the same ROS_DOMAIN_ID=42.
# Bridge load: every extra subscriber to a bridged topic (lidar points, camera images) makes the
# course's domain bridge send one more copy. Heavy ones from RViz have slowed the robot's IMU from
# ~200 Hz to ~15 Hz and broken FAST-LIO. Keep them off during a run; turn one on only for a short look.
# Close RViz to stop. Extra args go to rviz2.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$HERE/../rviz/tiles_run.rviz"
[ -f "$CONFIG" ] || { echo "rviz.sh: no config at $CONFIG"; exit 1; }

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-6}
# the ROS setup script uses unset variables, so `set -u` comes after it
source /opt/ros/jazzy/setup.bash
set -u
echo "rviz2 on ROS_DOMAIN_ID=$ROS_DOMAIN_ID with $CONFIG"
exec rviz2 -d "$CONFIG" "$@"
