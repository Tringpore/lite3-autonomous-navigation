"""The whole perception stack in one go (robot-pc):
  1. the course's FAST-LIO bringup (lite3_launcher lite3_bringup.launch.py: fast_lio + odom_relay +
     pointcloud_to_scan) -> odom -> base_link. START IT WITH THE ROBOT STANDING STILL ON LEVEL FLOOR:
     odom is base_link's pose at start, robot assumed level.
  2. after `delay` s (FAST-LIO publishing first): the elevation mapper and the step detector.

  ros2 launch korea_gt_bringup stack.launch.py                 # all three
  ros2 launch korea_gt_bringup stack.launch.py fastlio:=false  # FAST-LIO already running
  ros2 launch korea_gt_bringup stack.launch.py delay:=8.0
  ros2 launch korea_gt_bringup stack.launch.py depth_relay:=false  # depth through the course bridge (old way)

depth_relay (default true since 5 Nov: IMU 170-200 Hz in every run with it, 17-79 Hz without on 3 Nov) starts korea_gt_bringup depth_relay, which reads the depth image straight from
the robot's domain 63 (read only) at 10 Hz, half size, and republishes it here as
/camera/depth_relay/*; the mapper then reads that (every pixel of it), so the course bridge no longer carries the depth image (3 Nov: with it,
every bridged topic, the IMU included, dropped to 17-79 Hz).

Ctrl-C stops all of them. Needs ~/ros2_ws (lite3_launcher) and ~/korea_gt sourced.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, TimerAction
import os

from ament_index_python.packages import get_package_share_directory
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def include(package, launch_file, **kwargs):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(package), 'launch', launch_file])),
        **kwargs)


def generate_launch_description():
    fastlio = LaunchConfiguration('fastlio')
    delay = LaunchConfiguration('delay')
    relay = LaunchConfiguration('depth_relay')
    mapper_params = os.path.join(get_package_share_directory('lite3_elevation_mapper'), 'config', 'params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('depth_relay', default_value='true',
                              description='read the depth image from domain 63 at 10 Hz instead of through '
                                          'the course bridge'),
        DeclareLaunchArgument('relay_domain', default_value='63', description="the robot's domain (relay reads it)"),
        Node(package='korea_gt_bringup', executable='depth_relay', name='depth_relay', output='screen',
             arguments=['--src-domain', LaunchConfiguration('relay_domain')], condition=IfCondition(relay)),
        DeclareLaunchArgument('fastlio', default_value='true',
                              description='start the course FAST-LIO bringup (false = already running)'),
        DeclareLaunchArgument('delay', default_value='5.0',
                              description='s to wait before the mapper and step detector'),
        LogInfo(msg='korea_gt stack: FAST-LIO first (robot must stand still on level floor), '
                    'then the mapper and step detector.', condition=IfCondition(fastlio)),
        include('lite3_launcher', 'include/lite3_bringup.launch.py', condition=IfCondition(fastlio)),  # launch/include/ on robot-pc
        TimerAction(period=delay, actions=[
            include('lite3_elevation_mapper', 'elevation_mapper.launch.py', condition=UnlessCondition(relay)),
            Node(package='lite3_elevation_mapper', executable='elevation_mapper', name='elevation_mapper',
                 output='screen', condition=IfCondition(relay),
                 parameters=[mapper_params, {'depth_image_topic': '/camera/depth_relay/image_raw',
                                             'depth_info_topic': '/camera/depth_relay/camera_info',
                                             'depth_stride': 1}]),   # half-size image: every pixel
            include('lite3_step_detector', 'step_detector.launch.py'),
        ]),
    ])
