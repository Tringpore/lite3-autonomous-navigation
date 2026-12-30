"""LAPTOP-only Nav2 practice (ROS 2 Jazzy): a saved map, Nav2, and nav2_loopback_sim as the robot.

The sim takes /cmd_vel, moves a pretend base_link (odom -> base_link, map -> odom) and ray-casts
/scan from the map, so Nav2 goals, costmaps and the mission tree can be tried without the robot.
No legs, no slip, no ramps: it shows planning / corridor / inflation problems, not gait ones.

  ros2 launch korea_gt_bringup nav_practice.launch.py              # sample-course map from course_teleop_2 (specks removed)
  ros2 launch korea_gt_bringup nav_practice.launch.py map:=/path/map.yaml x:=0 y:=0 yaw:=0 rviz:=false
  ros2 launch korea_gt_bringup nav_practice.launch.py keepout:=none   # without the terrain keep-out mask

Uses ROS_DOMAIN_ID from the shell: pick one that is not 6 / 63 (the robot), e.g. export ROS_DOMAIN_ID=94.
RViz: "2D Goal Pose" sends a Nav2 goal. Start pose = where the map's recording started (0, 0, 0).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    here = get_package_share_directory('korea_gt_bringup')
    nav2 = get_package_share_directory('nav2_bringup')
    params = LaunchConfiguration('params_file')
    map_yaml = LaunchConfiguration('map')
    x, y, yaw = LaunchConfiguration('x'), LaunchConfiguration('y'), LaunchConfiguration('yaw')

    args = [
        DeclareLaunchArgument('map', default_value=os.path.join(here, 'maps', 'course_teleop_2_clean.yaml')),
        DeclareLaunchArgument('params_file', default_value=os.path.join(here, 'config', 'nav2_practice_jazzy.yaml')),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='rad'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('keepout', default_value=os.path.join(here, 'maps', 'course_teleop_2_keepout.yaml'),
                              description='terrain keep-out mask (as terrain_mask would publish it); none = no mask'),
    ]

    map_server = Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
                      parameters=[params, {'yaml_filename': map_yaml, 'use_sim_time': True}])
    has_keepout = IfCondition(PythonExpression(["'", LaunchConfiguration('keepout'), "' not in ('', 'none')"]))
    # The terrain mask: on the robot terrain_mask publishes /terrain/keepout_mask live; here a saved
    # one (test/terrain_mask_bag.py --save-mask) is served on that topic, plus the filter info server.
    keepout = [
        Node(package='nav2_map_server', executable='map_server', name='keepout_mask_server', output='screen',
             parameters=[params, {'yaml_filename': LaunchConfiguration('keepout'), 'use_sim_time': True}],
             condition=has_keepout),
        Node(package='nav2_map_server', executable='costmap_filter_info_server', name='costmap_filter_info_server',
             output='screen', parameters=[params], condition=has_keepout),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_keepout',
             output='screen', condition=has_keepout,
             parameters=[{'use_sim_time': True, 'autostart': True,
                          'node_names': ['keepout_mask_server', 'costmap_filter_info_server']}]),
    ]
    map_lifecycle = Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
                         name='lifecycle_manager_map_server', output='screen',
                         parameters=[{'use_sim_time': True, 'autostart': True, 'node_names': ['map_server']}])
    # The sim asks map_server for the map once at start (5 s wait): start it a little later.
    sim = TimerAction(period=3.0, actions=[Node(
        package='nav2_loopback_sim', executable='loopback_simulator', name='loopback_simulator',
        output='screen', parameters=[params])])
    # The sim does nothing until it gets an initial pose (it then publishes map -> odom).
    quat_z = PythonExpression(['__import__("math").sin(', yaw, ' / 2)'])
    quat_w = PythonExpression(['__import__("math").cos(', yaw, ' / 2)'])
    initial_pose = TimerAction(period=7.0, actions=[ExecuteProcess(cmd=[
        'ros2', 'topic', 'pub', '--once', '--keep-alive', '1', '/initialpose',
        'geometry_msgs/msg/PoseWithCovarianceStamped',
        ['{header: {frame_id: map}, pose: {pose: {position: {x: ', x, ', y: ', y,
         '}, orientation: {z: ', quat_z, ', w: ', quat_w, '}}}}']], output='screen')])
    navigation = TimerAction(period=8.0, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2, 'launch', 'navigation_launch.py')),
        launch_arguments={'use_sim_time': 'True', 'params_file': params, 'autostart': 'True',
                          'use_composition': 'False'}.items())])
    rviz = Node(package='rviz2', executable='rviz2', output='screen', condition=IfCondition(LaunchConfiguration('rviz')),
                arguments=['-d', os.path.join(nav2, 'rviz', 'nav2_default_view.rviz')],
                parameters=[{'use_sim_time': True}])

    return LaunchDescription(args + keepout + [map_server, map_lifecycle, sim, initial_pose, navigation, rviz])
