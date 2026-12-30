"""
FAST-LIO as tiles.launch.py starts it with fastlio_restart:=true: restartable (respawn).

Instead of the course bringup (lite3_launcher include/lite3_bringup.launch.py: fast_lio +
odom_relay + pointcloud_to_laserscan), this starts the same FAST-LIO node directly, with
respawn=True, so tile_executor's watchdog (odom_watchdog.py) can restart it by sending SIGINT
to the fastlio_mapping process; plus the course's odom_relay (odom -> base_link, /odom),
unchanged. pointcloud_to_laserscan (/scan) is left out: only Nav2 used it.

NOT VERIFIED ON THE ROBOT (17 Nov, unreachable). Before the first run, check read-only on robot-pc
(docs/LAB_fastlio_restart.md): which package / executable / node name / config / remappings the
course's fast_lio.launch.py uses, and set the arguments below to match.

  fastlio_package     fast_lio
  fastlio_executable  fastlio_mapping
  fastlio_config      lite3_launcher's config/mid360.yaml (the course's; korea_gt_bringup's
                      fastlio_mid360_fullimu.yaml is a copy with imu_topic /livox/imu_full)
  fastlio_odom        the topic odom_relay reads (/fastlio/odometry in the T1 logs:
                      'relaying /fastlio/odometry -> /odom'); FAST-LIO publishes /Odometry
"""

import os

from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _course_share(*parts):
    try:
        return os.path.join(get_package_share_directory('lite3_launcher'), *parts)
    except PackageNotFoundError:            # (not on the laptop: only the description)
        return os.path.join('lite3_launcher_not_found', *parts)


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('fastlio_package', default_value='fast_lio'),
        DeclareLaunchArgument('fastlio_executable', default_value='fastlio_mapping'),
        DeclareLaunchArgument('fastlio_config',
                              default_value=_course_share('config', 'mid360.yaml')),
        DeclareLaunchArgument('fastlio_odom', default_value='/fastlio/odometry',
                              description='FAST-LIO /Odometry remapped here (odom_relay input)'),
        Node(package=LaunchConfiguration('fastlio_package'),
             executable=LaunchConfiguration('fastlio_executable'),
             name='laser_mapping', output='screen', emulate_tty=True,
             parameters=[LaunchConfiguration('fastlio_config')],
             remappings=[('/Odometry', LaunchConfiguration('fastlio_odom'))],
             respawn=True, respawn_delay=1.0),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(
            _course_share('launch', 'include', 'Base', 'odom_relay.launch.py'))),
    ])
