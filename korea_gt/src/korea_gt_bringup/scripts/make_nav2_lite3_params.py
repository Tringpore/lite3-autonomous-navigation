"""Makes config/nav2_lite3.yaml (our Nav2 params for the robot, Humble) from the course's
lite3_launcher/config/nav2_params.yaml (copy in lite3_nav/notes/):
  python3 make_nav2_lite3_params.py ../../../notes/lite3_launcher/config/nav2_params.yaml ../config/nav2_lite3.yaml"""
import sys, yaml
src, out = sys.argv[1], sys.argv[2]
p = yaml.safe_load(open(src))
bt = p['bt_navigator']['ros__parameters']
bt['enable_groot_monitoring'] = False          # its ZMQ ports 1666/1667 clash with bt_runner's Groot2 port
m = p['controller_server']['ros__parameters']['FollowPath']
m.update(vx_max=0.30, vx_min=0.0, vy_max=0.0, wz_max=0.8, ax_max=1.0, ax_min=-1.0, az_max=1.5)
KEEP = {'plugin': 'nav2_costmap_2d::KeepoutFilter', 'enabled': True, 'filter_info_topic': '/costmap_filter_info'}
for cm in ('local_costmap', 'global_costmap'):
    r = p[cm][cm]['ros__parameters']
    r['inflation_layer']['inflation_radius'] = 0.55
    r['inflation_layer']['cost_scaling_factor'] = 4.0
    r['filters'] = ['keepout_filter']
    r['keepout_filter'] = dict(KEEP)
p['velocity_smoother'] = {'ros__parameters': {
    'use_sim_time': False, 'smoothing_frequency': 20.0, 'scale_velocities': False,
    'feedback': 'OPEN_LOOP', 'max_velocity': [0.30, 0.0, 0.8], 'min_velocity': [0.0, 0.0, -0.8],
    'max_accel': [1.0, 0.0, 1.5], 'max_decel': [-1.0, 0.0, -1.5], 'odom_topic': 'odom',
    'odom_duration': 0.1, 'deadband_velocity': [0.0, 0.0, 0.0], 'velocity_timeout': 1.0}}
p['behavior_server'] = {'ros__parameters': {
    'use_sim_time': False, 'costmap_topic': 'local_costmap/costmap_raw',
    'footprint_topic': 'local_costmap/published_footprint', 'cycle_frequency': 10.0,
    'behavior_plugins': ['spin', 'backup', 'drive_on_heading', 'wait'],
    'spin': {'plugin': 'nav2_behaviors/Spin'}, 'backup': {'plugin': 'nav2_behaviors/BackUp'},
    'drive_on_heading': {'plugin': 'nav2_behaviors/DriveOnHeading'}, 'wait': {'plugin': 'nav2_behaviors/Wait'},
    'global_frame': 'odom', 'robot_base_frame': 'base_link', 'transform_tolerance': 0.1,
    'simulate_ahead_time': 2.0, 'max_rotational_vel': 0.8, 'min_rotational_vel': 0.3, 'rotational_acc_lim': 1.5}}
p.pop('recoveries_server', None)               # Galactic name; Humble runs behavior_server
p['costmap_filter_info_server'] = {'ros__parameters': {
    'use_sim_time': False, 'type': 0, 'filter_info_topic': '/costmap_filter_info',
    'mask_topic': '/terrain/keepout_mask', 'base': 0.0, 'multiplier': 1.0}}
hdr = """# Lite3 Nav2 + slam_toolbox parameters (ROS 2 Humble, robot), used by korea_gt_bringup nav.launch.py.
# Made from lite3_launcher/config/nav2_params.yaml (copy in lite3_nav/notes/) with these changes:
#   - bt_navigator: Groot monitoring off (its ports 1666/1667 clash with our bt_runner's Groot2 on 1667)
#   - MPPI: vx 0..0.30 m/s (no reversing: nothing looks behind), wz 0.8 rad/s, gentler accelerations
#     (6 Nov: the course params drove 0.5 m/s, 1.26 rad/s and reversed at -0.2 m/s)
#   - velocity_smoother: same caps (was the Humble default, 0.5 m/s / 2.5 rad/s)
#   - behavior_server: spin / back-up limits 0.8 rad/s (BackUp itself stays Nav2's short, slow move)
#   - inflation 0.55 m with cost scaling 4 in BOTH costmaps (local was 1.0 m: too wide for 1 m corridors)
#   - keepout filter in both costmaps, fed by terrain_mask (/terrain/keepout_mask) through
#     costmap_filter_info_server: terrain the 2D /scan can't see (blocks, slats, ramps, stairs)
#     becomes lethal for planning
# Unchanged: frames, /scan sources, footprint, planner (allow_unknown: true, for exploration),
# slam_toolbox section (mapping, scan matching off).
"""
open(out, 'w').write(hdr + yaml.safe_dump(p, sort_keys=False, default_flow_style=False, width=110))
