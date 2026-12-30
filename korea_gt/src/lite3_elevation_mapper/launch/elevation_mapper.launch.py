import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(
        get_package_share_directory('lite3_elevation_mapper'), 'config', 'params.yaml')
    return LaunchDescription([
        Node(
            package='lite3_elevation_mapper',
            executable='elevation_mapper',
            name='elevation_mapper',
            parameters=[params],
            output='screen',
        ),
    ])
