"""
Uneven terrain supervisor for the Lite3, built on the korea_gt stack.

Pure-logic modules (no ROS imports, unit tested with pytest):
    common, params, geometry, map_input, terrain_classifier, alignment,
    imu_monitor, state_machine, pipeline

ROS 2 executables (thin wrappers around the pure logic):
    uneven_terrain_node, preflight_check

From korea_gt it uses: lite3_elevation_mapper's GridMap (the height map),
lite3_launcher's /odom, lite3_step_detector's GridMap decoder, and from
lite3_climb the odometry jump filter, the /simple_cmd QoS, the manual-mode
code, the IMU tilt reader and the preflight check.
"""

__version__ = '0.2.0'
