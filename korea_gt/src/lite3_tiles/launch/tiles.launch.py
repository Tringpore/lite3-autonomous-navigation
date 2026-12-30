"""
Tile-by-tile run: the korea_gt stack, and the tile executor with the terrain node inside it.

    ros2 launch lite3_tiles tiles.launch.py                       # live, no pauses
    ros2 launch lite3_tiles tiles.launch.py step_mode:=true       # live, hold before each
                                                                  # gait change (~/continue)
    ros2 launch lite3_tiles tiles.launch.py one_process:=false    # the terrain node in its own
                                                                  # process (talking by topics)
    ros2 launch lite3_tiles tiles.launch.py terrain:=false        # executor only (stack and
                                                                  # terrain node already up)

Starts korea_gt_bringup's stack.launch.py (FAST-LIO, the elevation mapper, the step detector;
depth_relay:=true: the depth image around the course bridge) and tile_executor. With
one_process (default), tile_executor runs the terrain teammate's uneven_terrain_node inside
itself (in_process:=true): one control loop drives both, with the terrain node's own
parameters (its uneven_terrain.yaml) and its own topics and services (~/continue, ~/reset,
~/state, ~/class_map), so the lab commands do not change. Nav2 is not started.
Start it with the robot standing on a tile centre, facing along the tiles: that pose is
tile (0, 0). Then: ros2 topic pub -t 3 -r 2 /tile_executor/command std_msgs/msg/String
"{data: 'goal 1 2'}"   (or 'explore', 'stop').
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    terrain = LaunchConfiguration('terrain')
    one = LaunchConfiguration('one_process')
    terrain_params = os.path.join(get_package_share_directory('lite3_uneven_terrain'),
                                  'config', 'uneven_terrain.yaml')
    close_behind = ParameterValue(LaunchConfiguration('close_behind'), value_type=bool)
    start_room = ParameterValue(LaunchConfiguration('start_room'), value_type=bool)
    rooms = {'stairs_ai': ParameterValue(LaunchConfiguration('stairs_ai'), value_type=bool),
             'rooms': ParameterValue(LaunchConfiguration('rooms'), value_type=bool),
             'room_looks': ParameterValue(LaunchConfiguration('room_looks'), value_type=bool),
             'arena': ParameterValue(LaunchConfiguration('arena'), value_type=str),
             'curtain_last': ParameterValue(LaunchConfiguration('curtain_last'),
                                            value_type=str),
             'terrain_speed': ParameterValue(LaunchConfiguration('terrain_speed'),
                                             value_type=float),
             'module_turn_phases': ParameterValue(LaunchConfiguration('module_turn_phases'),
                                                  value_type=int),
             'room_photo_s': ParameterValue(LaunchConfiguration('room_photo_s'),
                                            value_type=float),
             'room_door_look_s': ParameterValue(LaunchConfiguration('room_door_look_s'),
                                                value_type=float),
             'junction_look': ParameterValue(LaunchConfiguration('junction_look'),
                                             value_type=bool),
             'finish_inside': ParameterValue(LaunchConfiguration('finish_inside'),
                                             value_type=bool),
             'climb_found_stairs': ParameterValue(LaunchConfiguration('climb_found_stairs'),
                                                  value_type=bool),
             'room_photos_on_ladder': ParameterValue(
                 LaunchConfiguration('room_photos_on_ladder'), value_type=bool),
             'deadline_s': ParameterValue(LaunchConfiguration('deadline_s'), value_type=float),
             'side_gait_s': ParameterValue(LaunchConfiguration('side_gait_s'), value_type=float),
             'side_settle_max': ParameterValue(LaunchConfiguration('side_settle_max'),
                                               value_type=float),
             # the arc over a ladder and round the turn after it (19 Nov; lite3_tiles arc.py)
             'ladder_arc': ParameterValue(LaunchConfiguration('ladder_arc'), value_type=bool),
             'ladder_side_always': ParameterValue(LaunchConfiguration('ladder_side_always'),
                                                  value_type=bool),
             'side_speed': ParameterValue(LaunchConfiguration('side_speed'), value_type=float),
             'arc_from_module': ParameterValue(LaunchConfiguration('arc_from_module'),
                                               value_type=bool),
             # 21 Nov: the course's low floor (executor.py level_hint, stop_on_low_goal)
             'low_floor': ParameterValue(LaunchConfiguration('low_floor'), value_type=bool),
             'arc_speed': ParameterValue(LaunchConfiguration('arc_speed'), value_type=float),
             'arc_radius': ParameterValue(LaunchConfiguration('arc_radius'), value_type=float),
             'arc_offset': ParameterValue(LaunchConfiguration('arc_offset'), value_type=float),
             'arc_gait': ParameterValue(LaunchConfiguration('arc_gait'), value_type=str),
             'arc_door_lineup': ParameterValue(LaunchConfiguration('arc_door_lineup'),
                                               value_type=bool),
             # 20 Nov V14-V17: never turn on the ladder's slats (lite3_tiles executor.py)
             'ladder_peek': ParameterValue(LaunchConfiguration('ladder_peek'), value_type=bool),
             'ladder_peek_s': ParameterValue(LaunchConfiguration('ladder_peek_s'),
                                             value_type=float),
             'ladder_turn_by_level': ParameterValue(LaunchConfiguration('ladder_turn_by_level'),
                                                    value_type=bool),
             'ladder_step_off': ParameterValue(LaunchConfiguration('ladder_step_off'),
                                               value_type=bool),
             'side_from_module': ParameterValue(LaunchConfiguration('side_from_module'),
                                                value_type=bool),
             # 22 Nov, the roller (docs/PLAN_roller.md): off by default
             'roller_detect': ParameterValue(LaunchConfiguration('roller_detect'),
                                             value_type=bool),
             'roller_strategy': ParameterValue(LaunchConfiguration('roller_strategy'),
                                               value_type=str),
             'roller_speed': ParameterValue(LaunchConfiguration('roller_speed'),
                                            value_type=float),
             'roller_speed_all_modules': ParameterValue(
                 LaunchConfiguration('roller_speed_all_modules'), value_type=bool),
             'roller_overrun': ParameterValue(LaunchConfiguration('roller_overrun'),
                                              value_type=float),
             'roller_dash': ParameterValue(LaunchConfiguration('roller_dash'), value_type=bool),
             'roller_dash_gap': ParameterValue(LaunchConfiguration('roller_dash_gap'),
                                               value_type=float),
             'roller_dash_pause': ParameterValue(LaunchConfiguration('roller_dash_pause'),
                                                 value_type=float)}
    side_cross = ParameterValue(LaunchConfiguration('side_cross'), value_type=bool)
    side_into = ParameterValue(LaunchConfiguration('side_into'), value_type=float)
    side_min_gap = ParameterValue(LaunchConfiguration('side_min_gap'), value_type=float)
    ladder_detect = ParameterValue(LaunchConfiguration('ladder_detect'), value_type=bool)
    side_cases = ParameterValue(LaunchConfiguration('side_cases'), value_type=str)
    restart = LaunchConfiguration('fastlio_restart')
    both = PythonExpression(["'", terrain, "' == 'true' and '", one, "' == 'true'"])
    separate = PythonExpression(["'", terrain, "' == 'true' and '", one, "' != 'true'"])
    return LaunchDescription([
        DeclareLaunchArgument('terrain', default_value='true',
                              description='also start the stack and the terrain node'),
        DeclareLaunchArgument('one_process', default_value='true',
                              description='terrain node inside tile_executor (one control '
                                          'loop); false: its own process, by topics'),
        DeclareLaunchArgument('dry_run', default_value='false'),
        # Off by default (12 Nov): explore runs the course by itself. step_mode:=true holds the
        # robot before every gait change until ~/continue, for a first try on a new module.
        DeclareLaunchArgument('step_mode', default_value='false'),
        DeclareLaunchArgument('depth_relay', default_value='true'),
        # 20 Nov: the lidar crosses the course bridge twice, FAST-LIO's /livox/lidar and the
        # mapper's /livox/points (~4.4 MB/s each). '/cloud_registered_body': the mapper reads
        # FAST-LIO's own undistorted scan instead (made on robot-pc, nothing over the bridge;
        # every 3rd point, nothing within 0.5 m, none while FAST-LIO is lost). Its frame 'body'
        # is FAST-LIO's IMU frame, which odom_relay treats as livox_frame; the static
        # livox_frame -> body below (-extrinsic_T of the course mid360.yaml) puts its points
        # exactly where /livox/points put them, so lidar and depth camera still agree.
        DeclareLaunchArgument('mapper_cloud', default_value='/livox/points',
                              description="the elevation mapper's lidar cloud: /livox/points "
                                          '(over the course bridge) or /cloud_registered_body '
                                          "(FAST-LIO's, local; not yet checked on the robot)"),
        DeclareLaunchArgument('body_xyz', default_value='0.011 0.02329 -0.04412',
                              description='with mapper_cloud /cloud_registered_body: FAST-LIO '
                                          "'body' (IMU) in livox_frame, m (-extrinsic_T)"),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='livox_frame_to_body', output='log',
             arguments=['--x', PythonExpression(["'", LaunchConfiguration('body_xyz'),
                                                 "'.split()[0]"]),
                        '--y', PythonExpression(["'", LaunchConfiguration('body_xyz'),
                                                 "'.split()[1]"]),
                        '--z', PythonExpression(["'", LaunchConfiguration('body_xyz'),
                                                 "'.split()[2]"]),
                        '--frame-id', 'livox_frame', '--child-frame-id', 'body'],
             condition=IfCondition(PythonExpression(
                 ["'", LaunchConfiguration('mapper_cloud'), "' != '/livox/points'"]))),
        DeclareLaunchArgument('start_room', default_value='true',
                              description='start tile is a room: virtual walls left, right '
                                          'and behind; the only way out is ahead'),
        DeclareLaunchArgument('stairs_ai', default_value='false',
                              description='the stairs in the AI gait (Enter AI 1 cell before, '
                                          'Exit AI 1 cell after); off until it is unlocked'),
        DeclareLaunchArgument('module_turn_phases', default_value='1',
                              description='a 90 deg turn on a module (any: ladder, blocks, '
                                          'slopes) in this many phases (each settled and '
                                          're-centred); 1 since 21 Nov (was 2)'),
        DeclareLaunchArgument('room_photo_s', default_value='1.0',
                              description='standing still per room photo, s; at least 1.0 '
                                          '(the vision takes the photo 0.7 s in)'),
        DeclareLaunchArgument('junction_look', default_value='true',
                              description='exploring: at a junction (two or more unread ways '
                                          'into tiles not visited) turn to each side and stand '
                                          'still before choosing (20 Nov); false: off'),
        DeclareLaunchArgument('finish_inside', default_value='true',
                              description="'explore exit': out of the maze (or the next goal "
                                          'outside the course) with unseen tiles left inside '
                                          'the arena: back in to finish them, then exit (20 '
                                          'Nov); false: stop as soon as out'),
        DeclareLaunchArgument('room_photos_on_ladder', default_value='true',
                              description='room photos from a way in identified as a ladder '
                                          '(turns on the slats for the views; 21 Nov); false: '
                                          'no photos from a ladder'),
        DeclareLaunchArgument('deadline_s', default_value='0.0',
                              description='the time budget (22 Nov): after this many s of the '
                                          'mission no more exploring; the room photos in '
                                          'reach, then the way out; 0: off'),
        DeclareLaunchArgument('climb_found_stairs', default_value='true',
                              description='exploring: stairs found but never climbed (both '
                                          'ends seen another way) are climbed once before the '
                                          'run ends (21 Nov); false: off'),
        DeclareLaunchArgument('room_door_look_s', default_value='3.0',
                              description='before crossing into a bumpy tile not identified as '
                                          'a ladder or ramps: stand in its way in this long, s, '
                                          'for its walls (a room full of props, 20 Nov M8); 0: '
                                          'off'),
        DeclareLaunchArgument('side_gait_s', default_value='2.0',
                              description='SideCross / the arc: standing still after the rugged '
                                          'gait code, s (20 Nov bags: settled ~2.0 s; was 3.0; '
                                          'at least 2.0)'),
        DeclareLaunchArgument('side_settle_max', default_value='1.2',
                              description='SideCross / the step-off: waiting for the body to '
                                          'calm after the sidestep, at most, s (was 2.0)'),
        DeclareLaunchArgument('terrain_speed', default_value='1.0',
                              description='one factor for the speeds on uneven terrain '
                                          '(crossing, sidestep, module turns), 0.7-1.6; '
                                          '1.0 = as before'),
        DeclareLaunchArgument('curtain_last', default_value='none',
                              description='the exit curtain by hand, i,j:i,j (start-tile '
                                          'coordinates): a wall until nothing is left to '
                                          'explore, then walked through slowly; stops beyond'),
        DeclareLaunchArgument('rooms', default_value='true',
                              description='find rooms (three walls, one way in) on the map'),
        DeclareLaunchArgument('room_looks', default_value='true',
                              description='exploring: three photos of each room from its way '
                                          'in (/scene/trigger)'),
        DeclareLaunchArgument('arena', default_value='3x5',
                              description="the course in tiles, either way round ('' : no "
                                          'limit)'),
        DeclareLaunchArgument('close_behind', default_value='true',
                              description='virtual wall behind the start tile (used when '
                                          'start_room:=false)'),
        # The scene teammate's cv_findings places finds in 'map' (slam_toolbox's frame). The
        # tile runs work in 'odom' and start no slam_toolbox: map = odom, so finds share the
        # tile grid's coordinates. map_tf:=false if slam_toolbox runs alongside.
        DeclareLaunchArgument('map_tf', default_value='true',
                              description='publish a static map -> odom identity transform'),
        # FAST-LIO restart (17 Nov, the user; odom_watchdog.py), off by default: FAST-LIO from
        # fastlio_restartable.launch.py (respawn) instead of the course bringup, the watchdog in
        # tile_executor, and map -> odom from tile_executor (the re-anchors) instead of the
        # static identity. Check docs/LAB_fastlio_restart.md on the robot first.
        DeclareLaunchArgument('fastlio_restart', default_value='false',
                              description='restart FAST-LIO when it stays lost, re-anchor the '
                                          'tile map (needs one_process)'),
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='map_equals_odom', output='log',
             arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
             condition=IfCondition(PythonExpression(
                 ["'", LaunchConfiguration('map_tf'), "' == 'true' and '", restart,
                  "' != 'true'"]))),
        # 23 Nov (the lab): the course bridge delivered the IMUs at 15-150 Hz under our load while
        # the System Computer had 200 Hz. imu_relay reads /livox/imu and /imu/data straight from
        # domain 63 and republishes them as /livox/imu_full, /imu/data_full; every reader below
        # (FAST-LIO, odom_relay, the climb server, tile_executor with the terrain node) is
        # remapped onto them, so the bridge carries no IMU for us. Unscoped, as the mapper's
        # remap below (the stack's TimerAction). Before the remaps: the relay keeps its names.
        DeclareLaunchArgument('imu_relay', default_value='true',
                              description='read the IMUs from domain 63 directly (imu_relay) '
                                          'and remap /livox/imu, /imu/data to the relayed '
                                          'copies; false: the course bridge as before'),
        Node(package='lite3_tiles', executable='imu_relay', name='imu_relay', output='screen',
             emulate_tty=True, condition=IfCondition(LaunchConfiguration('imu_relay'))),
        SetRemap(src='/livox/imu', dst='/livox/imu_full',
                 condition=IfCondition(LaunchConfiguration('imu_relay'))),
        SetRemap(src='/imu/data', dst='/imu/data_full',
                 condition=IfCondition(LaunchConfiguration('imu_relay'))),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('lite3_tiles'), 'launch', 'fastlio_restartable.launch.py'])),
            condition=IfCondition(PythonExpression(
                ["'", restart, "' == 'true' and '", terrain, "' == 'true' and '", one,
                 "' == 'true'"]))),
        DeclareLaunchArgument('stairs', default_value='true',
                              description="stairs mid-course: lite3_climb's climb_action_server "
                                          '(/climb_stairs, /stairs_status) for CLIMB steps'),
        DeclareLaunchArgument('side_cross', default_value='true',
                              description='one module then a turn on it: turn at the flat '
                                          'tile centre, cross it sideways (SideCross). On by '
                                          'default since 16 Nov (K1, K2, K5 with ladder_detect)'),
        # 19 Nov, the user: the curved approach (docs/LAB_ladder_arc.md). On by default since
        # 20 Nov (the user; V24: round in 8.2 s on course 3).
        DeclareLaunchArgument('arc_from_module', default_value='true',
                              description='the arc also from a module tile in front of the '
                                          'ladder (course 2: the slopes), not from a ladder or '
                                          'the stairs; on by default since 21 Nov (the user: '
                                          'always the arc; V59 crossed so); false: from a flat '
                                          'tile only'),
        # 22 Nov F16, the user (teleop): head-on onto the ladder stuck at its frame; sideways
        # onto it and sideways off it, straight over too
        DeclareLaunchArgument('ladder_side_always', default_value='true',
                              description='always sideways onto an identified ladder (SideCross) '
                                          'and sideways off it (SideOff), straight over too; no '
                                          'arc, no head-on crossing onto a ladder'),
        DeclareLaunchArgument('side_speed', default_value='0.25',
                              description='m/s of the sidestep onto / off a ladder (SideCross, '
                                          'SideOff); 0: terrain_speed x 0.10 as before (22 Nov, '
                                          'the user: 0.25)'),
        DeclareLaunchArgument('ladder_arc', default_value='true',
                              description='an identified ladder with a 90 deg turn after it: '
                                          'line up to the turn side, then one curve over its '
                                          'corner onto the next tile (ArcCross) instead of '
                                          'SideCross; needs ladder_detect and one_process'),
        # 21 Nov: most of the course on the low floor, 13 cm below the start tile.
        DeclareLaunchArgument('low_floor', default_value='true',
                              description='level near the centre of a tile identified as flat: '
                                          'the terrain node takes its floor as the new level '
                                          'with relevel_share_hint of the cells around (not '
                                          '0.8), and a CROSS onto a low flat tile stops on it; '
                                          'needs ladder_detect and one_process'),
        DeclareLaunchArgument('relevel_share_hint', default_value='0.55',
                              description='the share of the cells around on the new level '
                                          'the relevel needs on a flat tile (low_floor)'),
        DeclareLaunchArgument('arc_speed', default_value='0.20',
                              description='ArcCross: forward speed, m/s (at most 0.25; on the '
                                          'curve at most 0.35 rad/s x arc_radius)'),
        DeclareLaunchArgument('arc_radius', default_value='0.55',
                              description='ArcCross: the radius of the quarter circle, m'),
        DeclareLaunchArgument('arc_offset', default_value='0.08',
                              description='ArcCross: line up this far (m) to the turn side of '
                                          "the flat tile's centre line first"),
        DeclareLaunchArgument('arc_gait', default_value='rugged',
                              description="ArcCross: 'rugged' (the gait code standing before "
                                          "the curve) or 'flat' (at its end)"),
        DeclareLaunchArgument('arc_door_lineup', default_value='false',
                              description='ArcCross: through a doorway into the ladder (mapped '
                                          'gap < 0.75 m), line up within its gap, not '
                                          'arc_offset into its post'),
        DeclareLaunchArgument('ladder_peek', default_value='true',
                              description='before an identified ladder with its far edge or a '
                                          'side not read: look from the front of the tile '
                                          'before it, then 45 deg towards an unread side'),
        DeclareLaunchArgument('ladder_peek_s', default_value='2.5',
                              description='the ladder look: still this long (s) per view'),
        DeclareLaunchArgument('ladder_turn_by_level', default_value='true',
                              description='a ladder turn with a possible room beside it: no '
                                          'arc, the turn on the higher of the tile before / '
                                          'after the ladder'),
        DeclareLaunchArgument('ladder_step_off', default_value='true',
                              description='on an identified ladder with a 90 deg turn next: '
                                          'sidestep off it onto the next tile, heading kept, '
                                          'never turning on the slats (20 Nov V14-V17)'),
        DeclareLaunchArgument('side_from_module', default_value='false',
                              description='SideCross from a module tile too (course 2: the '
                                          'ramp before the ladder); off: in the simulator the '
                                          'sidestep down onto the slats tilted 30 deg'),
        DeclareLaunchArgument('roller_detect', default_value='true',
                              description='the roller (22 Nov, docs/PLAN_roller.md; needs '
                                          'ladder_detect): kind roller in [KIND], no turn on '
                                          'it (on by default since 22 Nov); off: as before'),
        DeclareLaunchArgument('roller_strategy', default_value='forward',
                              description="roller_detect: over a roller 'forward' (CROSS, "
                                          "rugged gait), 'side_in' (SideCross: turn before it, "
                                          "sideways over) or 'side_off' (CROSS, then SideOff "
                                          'toward the turn)'),
        DeclareLaunchArgument('roller_speed', default_value='0.45',
                              description="the terrain node's forward speed (m/s) over a "
                                          'roller (with roller_dash: from the stop before the '
                                          'pipe on); 0: as any module'),
        DeclareLaunchArgument('roller_dash', default_value='true',
                              description='over a roller: the usual terrain speed to '
                                          'roller_dash_gap before the pipe, still '
                                          'roller_dash_pause s, then roller_speed; false: '
                                          'roller_speed all the way'),
        DeclareLaunchArgument('roller_dash_gap', default_value='0.10',
                              description='roller_dash: stop with the front feet this far '
                                          '(m) from the pipe'),
        DeclareLaunchArgument('roller_dash_pause', default_value='1.0',
                              description='roller_dash: stand still this long (s) before the '
                                          'dash'),
        DeclareLaunchArgument('roller_speed_all_modules', default_value='false',
                              description='lab test: roller_speed on every module crossing '
                                          '(while the roller is not identified yet)'),
        DeclareLaunchArgument('roller_overrun', default_value='0.45',
                              description='the fast roller crossing ends at the latest with '
                                          "the body's centre this far (m) past the far edge "
                                          'of its last tile: stop, rugged gait held (22 Nov '
                                          'R6c: 1.5 m overshoot); 0: off'),
        DeclareLaunchArgument('side_into', default_value='0.25',
                              description="SideCross: the body's centre this far (m) past "
                                          "the module's near edge, then forward"),
        DeclareLaunchArgument('side_min_gap', default_value='0.0',
                              description='SideCross only through an opening mapped at least '
                                          'this wide (m); 0: any (course 2)'),
        DeclareLaunchArgument('ladder_detect', default_value='true',
                              description='module kinds from the height map ([KIND] lines, '
                                          'RViz labels); with side_cross: sideways only onto '
                                          'an identified ladder, as side_cases'),
        DeclareLaunchArgument('side_cases', default_value='CD',
                              description="ladder_detect: SideCross cases, 'C' entering across "
                                          "the slots (course 2), 'CD' also along them (16 Nov "
                                          'K5, the default)'),
        DeclareLaunchArgument('stairs_tiles', default_value='1',
                              description='tiles one stairs block covers'),
        # No bag of its own (and no 2 s wait for it per climb): the T5 bag records the climb's
        # topics too (14 Nov).
        Node(package='lite3_climb', executable='climb_action_server', output='screen',
             emulate_tty=True, parameters=[{'record_bag': False}],
             condition=IfCondition(LaunchConfiguration('stairs'))),
        # one process: the stack, and tile_executor with the terrain node inside
        # (mapper_cloud: the stack's elevation mapper subscribes to /livox/points by its
        # params.yaml; the remap points it elsewhere without changing korea_gt_bringup, which
        # deploy.sh does not copy to the robot). Not in a scoped GroupAction: the stack starts
        # the mapper from a TimerAction, which fires after the group's scope is gone ('launch
        # configuration delay does not exist', 20 Nov M2: no mapper at all). Unscoped, the
        # remap also reaches the nodes below; none of them uses /livox/points.
        SetRemap(src='/livox/points', dst=LaunchConfiguration('mapper_cloud')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('korea_gt_bringup'), 'launch', 'stack.launch.py'])),
            launch_arguments={'depth_relay': LaunchConfiguration('depth_relay'),
                              # with the restart, FAST-LIO comes from fastlio_restartable
                              'fastlio': PythonExpression(
                                  ["'false' if '", restart, "' == 'true' else 'true'"])}.items(),
            condition=IfCondition(both)),
        # No `name=`: it would rename both nodes of the process. The terrain node's YAML is
        # keyed '/**' and the dict below applies to both; each node reads only its own names.
        Node(package='lite3_tiles', executable='tile_executor',
             output='screen', emulate_tty=True,
             parameters=[terrain_params,
                         {'in_process': True, 'close_behind': close_behind,
                          'fastlio_restart': ParameterValue(restart, value_type=bool),
                          'map_tf': ParameterValue(PythonExpression(
                              ["'", LaunchConfiguration('map_tf'), "' == 'true' and '",
                               restart, "' == 'true'"]), value_type=bool),
                          'start_room': start_room, **rooms,
                          'side_cross': side_cross, 'side_into': side_into,
                          'side_min_gap': side_min_gap,
                          'ladder_detect': ladder_detect, 'side_cases': side_cases,
                          'stairs': ParameterValue(LaunchConfiguration('stairs'),
                                                   value_type=bool),
                          'stairs_tiles': ParameterValue(LaunchConfiguration('stairs_tiles'),
                                                         value_type=int),
                          # The floor starts at base z - nominal base height (0.345 m), but
                          # the robot's real standing height read 0.395 m on 11 Nov and
                          # 0.297 m on 12 Nov. With the default 5 cm limits the map's floor
                          # estimate (+6 cm, 12 Nov T10) was refused for good, the flat floor
                          # read 6 cm high, i.e. uneven, and a flat tile became a CROSS. Module
                          # tops (blocks +23 cm) are still refused.
                          # (22 Nov: from the feet at guess_base_height 0.30 since the review,
                          # not 0.345: real heights 0.25-0.39 m fit -0.06..+0.09; a 10 cm base
                          # board under the 0.30 m feet is +0.10, refused)
                          # (22 Nov F3: 0.04 from 0.32 m: a mix of the floor and a raised
                          # roller base 10 cm high read +5 cm over the 0.30 m feet and became the
                          # floor, implied height 0.254 m; F1 0.243, R6u 0.247, R6x 0.269. The
                          # real standing height read 0.32-0.33 m in R6v, F3, F1's replays.)
                          'ground.max_above_feet': 0.04,
                          'ground.max_below_feet': 0.10,
                          # ... but a first estimate over 5 cm off needs 200 cells: 104-128
                          # cells of a ladder top were taken for the floor (12 Nov, T6-T9).
                          'ground.wide_min_cells': 200,
                          # 22 Nov: the floor guess until the map gives it, from the real
                          # standing height (0.29-0.31 m in V40-V61, R6-R6g; R6j's 0.345 guess
                          # read the raised roller's pipe 4 cm too tall: its tile blocked)
                          'ground.guess_base_height': 0.32,
                          # 21 Nov: the low floor's relevel on a known flat tile (low_floor)
                          'ground.relevel_share_hint': ParameterValue(
                              LaunchConfiguration('relevel_share_hint'), value_type=float),
                          'node.dry_run': ParameterValue(LaunchConfiguration('dry_run'),
                                                         value_type=bool),
                          'node.step_mode': ParameterValue(LaunchConfiguration('step_mode'),
                                                           value_type=bool)}],
             condition=IfCondition(both)),
        # separate processes (the 7 Nov setup)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('lite3_uneven_terrain'), 'launch',
                 'uneven_terrain.launch.py'])),
            launch_arguments={'stack': 'true',
                              'depth_relay': LaunchConfiguration('depth_relay'),
                              'dry_run': LaunchConfiguration('dry_run'),
                              'step_mode': LaunchConfiguration('step_mode')}.items(),
            condition=IfCondition(separate)),
        Node(package='lite3_tiles', executable='tile_executor', name='tile_executor',
             output='screen', emulate_tty=True,
             parameters=[{'close_behind': close_behind, 'start_room': start_room, **rooms,
                          'side_cross': side_cross, 'side_into': side_into,
                          'side_min_gap': side_min_gap,
                          'ladder_detect': ladder_detect, 'side_cases': side_cases,
                          'stairs': ParameterValue(LaunchConfiguration('stairs'),
                                                   value_type=bool),
                          'stairs_tiles': ParameterValue(LaunchConfiguration('stairs_tiles'),
                                                         value_type=int)}],
             condition=UnlessCondition(both)),
    ])
