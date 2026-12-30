"""
Launch the uneven terrain supervisor on top of the korea_gt stack.

    ros2 launch lite3_uneven_terrain uneven_terrain.launch.py stack:=true   # stack + node, dry
    ros2 launch lite3_uneven_terrain uneven_terrain.launch.py               # stack already up
    ros2 launch lite3_uneven_terrain uneven_terrain.launch.py dry_run:=false step_mode:=true

stack:=true includes korea_gt_bringup stack.launch.py (FAST-LIO, then after 5 s
the elevation mapper and the step detector). Start it with the robot standing
still on level floor: odom is base_link's pose at start, assumed level.
depth_relay:=true is passed on to it (the depth image read straight from the
robot's domain, around the course bridge).

dry_run and step_mode given here override the YAML. A planner must publish on
/cmd_vel_nav (topics.cmd_in); with nothing there the node stays idle and
publishes nothing, so lite3_climb's routines can drive.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory('lite3_uneven_terrain'),
                                  'config', 'uneven_terrain.yaml')
    params_file = LaunchConfiguration('params_file')
    dry_run = LaunchConfiguration('dry_run')
    step_mode = LaunchConfiguration('step_mode')
    log_level = LaunchConfiguration('log_level')
    stack = LaunchConfiguration('stack')

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='YAML with all lite3_uneven_terrain parameters'),
        DeclareLaunchArgument('dry_run', default_value='true',
                              description='true: compute everything, command nothing'),
        DeclareLaunchArgument('step_mode', default_value='false',
                              description='true: wait for ~/continue before each transition'),
        DeclareLaunchArgument('log_level', default_value='info'),
        DeclareLaunchArgument('stack', default_value='false',
                              description='true: also start korea_gt_bringup stack.launch.py'),
        DeclareLaunchArgument('depth_relay', default_value='false',
                              description='stack:=true only: passed to stack.launch.py'),
        DeclareLaunchArgument('delay', default_value='5.0',
                              description='stack:=true only: s before the mapper starts'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('korea_gt_bringup'), 'launch', 'stack.launch.py'])),
            launch_arguments={'depth_relay': LaunchConfiguration('depth_relay'),
                              'delay': LaunchConfiguration('delay')}.items(),
            condition=IfCondition(stack)),
        LogInfo(msg=['[lite3_uneven_terrain] dry_run=', dry_run, ' step_mode=', step_mode,
                     ' stack=', stack, ' params=', params_file]),
        Node(
            package='lite3_uneven_terrain',
            executable='uneven_terrain_node',
            name='uneven_terrain_node',
            output='screen',
            emulate_tty=True,
            parameters=[
                params_file,
                {'node.dry_run': ParameterValue(dry_run, value_type=bool),
                 'node.step_mode': ParameterValue(step_mode, value_type=bool)},
            ],
            ros_arguments=['--log-level', log_level],
        ),
    ])
