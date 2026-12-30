"""Our navigation launch for the robot (ROS 2 Humble, robot-pc). Replaces T1's
`ros2 launch lite3_launcher lite3.launch.py slam:=True`:

  * the course's bringup (FAST-LIO, odom relay, /scan) and twist_mux, unchanged (included);
  * the course's slam_toolbox + Nav2 launch, unchanged, but with OUR parameter file
    (config/nav2_lite3.yaml: speed caps, narrower inflation, Groot off, keepout filter);
  * the terrain keepout mask: terrain_mask (height map -> /terrain/keepout_mask) and Nav2's
    costmap_filter_info_server that points the costmaps' keepout filter at it.
  * no joystick node (the handheld remote drives in manual mode without /cmd_vel).

  ros2 launch korea_gt_bringup nav.launch.py                      # SLAM + Nav2 + terrain mask
  ros2 launch korea_gt_bringup nav.launch.py terrain_mask:=false  # no terrain mask (filter idles)
  ros2 launch korea_gt_bringup nav.launch.py bringup:=false       # FAST-LIO etc. already running

Then T4 as usual: `ros2 launch korea_gt_bringup stack.launch.py fastlio:=false` (the height map
the terrain mask reads comes from that stack's elevation mapper).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    here = get_package_share_directory('korea_gt_bringup')
    course = get_package_share_directory('lite3_launcher')
    params = LaunchConfiguration('params_file')

    def include(path, condition=None, **launch_args):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(course, 'launch', *path)),
            condition=condition, launch_arguments={k: v for k, v in launch_args.items()}.items())

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=os.path.join(here, 'config', 'nav2_lite3.yaml')),
        DeclareLaunchArgument('bringup', default_value='true',
                              description='start the course bringup (FAST-LIO, odom relay, /scan)'),
        DeclareLaunchArgument('slam', default_value='True', description='slam_toolbox (else AMCL on map:=)'),
        DeclareLaunchArgument('map', default_value=os.path.join(course, 'maps', 'map.yaml')),
        DeclareLaunchArgument('terrain_mask', default_value='true'),

        include(['include', 'lite3_bringup.launch.py'], IfCondition(LaunchConfiguration('bringup'))),
        include(['include', 'Base', 'twist_mux.launch.py']),
        include(['include', 'lite3_navigation.launch.py'], slam=LaunchConfiguration('slam'),
                map=LaunchConfiguration('map'), params_file=params),

        # Tells the costmaps' keepout filters where the mask is (/terrain/keepout_mask).
        Node(package='nav2_map_server', executable='costmap_filter_info_server',
             name='costmap_filter_info_server', output='screen', parameters=[params]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_filters', output='screen',
             parameters=[{'autostart': True, 'node_names': ['costmap_filter_info_server']}]),
        Node(package='korea_gt_bringup', executable='terrain_mask', name='terrain_mask', output='screen',
             parameters=[os.path.join(here, 'config', 'terrain_mask.yaml')],
             condition=IfCondition(LaunchConfiguration('terrain_mask'))),
    ])
