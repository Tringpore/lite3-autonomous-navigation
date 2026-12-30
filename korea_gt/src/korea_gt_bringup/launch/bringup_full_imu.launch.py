"""Replacement for `lite3_launcher lite3_bringup.launch.py` that feeds FAST-LIO the full-rate IMU.

Starts:
  * our domain bridge: /livox/imu from domain 63 -> /livox/imu_full in domain 6 (~200 Hz)
  * the course's FAST-LIO launch, pointed at our config (imu_topic = /livox/imu_full)
  * the course's odom_relay (odom -> base_link TF and /odom), unchanged
It leaves out pointcloud_to_laserscan (/scan), which only Nav2 needs.

Usage (robot-pc, robot standing still on level ground):
  ros2 launch korea_gt_bringup bringup_full_imu.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    config_dir = os.path.join(get_package_share_directory('korea_gt_bringup'), 'config')
    course_base = os.path.join(
        get_package_share_directory('lite3_launcher'), 'launch', 'include', 'Base')
    return LaunchDescription([
        Node(
            package='domain_bridge',
            executable='domain_bridge',
            name='g6_imu_bridge',
            arguments=[os.path.join(config_dir, 'imu_bridge.yaml')],
            output='screen',
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(course_base, 'fast_lio.launch.py')),
            launch_arguments={'config_path': config_dir,
                              'config_file': 'fastlio_mid360_fullimu.yaml'}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(course_base, 'odom_relay.launch.py'))),
    ])
