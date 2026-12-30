"""Everything the course runner needs, in one go (robot-pc). Adds to the working stack, doesn't change it:
  1. korea_gt_bringup stack.launch.py: FAST-LIO, then (after `delay` s) the mapper and step detector.
     START IT WITH THE ROBOT STANDING STILL ON LEVEL FLOOR.
  2. after `delay` + 2 s: traversability (walk / step / blocked from the map).

  ros2 launch lite3_course course_stack.launch.py
  ros2 launch lite3_course course_stack.launch.py fastlio:=false

Then, in another terminal: ros2 run lite3_course course_runner --course-length <m> --dry-run
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('lite3_course'), 'config', 'params.yaml')
    stack = os.path.join(get_package_share_directory('korea_gt_bringup'), 'launch', 'stack.launch.py')
    delay = LaunchConfiguration('delay')
    return LaunchDescription([
        DeclareLaunchArgument('fastlio', default_value='true', description='start FAST-LIO (false = running)'),
        DeclareLaunchArgument('delay', default_value='5.0', description='s before the mapper/detector'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(stack),
                                 launch_arguments={'fastlio': LaunchConfiguration('fastlio'),
                                                   'delay': delay}.items()),
        TimerAction(period=PythonExpression([delay, ' + 2.0']), actions=[
            Node(package='lite3_course', executable='traversability', name='traversability',
                 parameters=[params], output='screen'),
        ]),
    ])
