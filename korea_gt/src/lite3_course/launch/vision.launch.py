"""The vision side beside the tile stack (18 Nov): scene_node, cv_findings, task_reporter.

  ros2 launch lite3_course vision.launch.py mission:="<the day's task words>" \
      group_id:=group06_XXXX tasks_file:=~/tasks.json [post:=true] [people:=true] [run:=V53]

Replaces lite3_bt/test/fake_teammates.py --scene (the stand-in). Run it next to tiles.launch.py
and bt_runner: tile_executor's room photos (/scene/trigger: room, room_xy, view) -> scene_node
(photo, VLM, QR) -> /scene/result, /scene/qr -> cv_findings -> /findings (each thing in its room's
cell) -> bt_runner's ReportFindings (CSV) and task_reporter (the scoring server's task_report).

task_reporter is a DRY RUN unless post:=true: it logs and writes ~/task_reports.jsonl only.
run:=V53 (21 Nov V50 / V52): the run's own files, ~/scene_log_V53/, ~/findings_V53.csv,
~/task_reports_V53.jsonl (lite3_course/run_files.py), which fetch.sh V53 takes; without it the old names.
group_id (group##_XXXX, the pin) has no default and must not go in the repo. people_detector is off
by default: it needs ultralytics on the robot, and with trigger:=true its photos come while the
robot walks (blurred, no room); survivors are only in rooms, which the room photos cover.
Looks only: none of these publish /cmd_vel or /simple_cmd.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as C
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def S(name):
    """A launch argument as a string parameter (an empty one too, on Humble as on Jazzy)."""
    return ParameterValue(C(name), value_type=str)


def generate_launch_description():
    args = [
        DeclareLaunchArgument('mission', default_value='',
                              description="the day's task text, appended to the VLM prompt"),
        DeclareLaunchArgument('server', default_value='http://198.51.100.141:8000',
                              description='the course VLM server'),
        DeclareLaunchArgument('group', default_value='group06', description='VLM group id'),
        DeclareLaunchArgument('run', default_value='',
                              description="the run's name: its own vision files (run_files.py)"),
        DeclareLaunchArgument('save_dir', default_value='',
                              description="every photo + answer (report evidence); '' = "
                                          '~/scene_log_<run>, or ~/scene_log without a run'),
        DeclareLaunchArgument('body_camera_url', default_value='rtsp://192.0.2.120:8554/test',
                              description="the robot body's camera, read for QR codes during room "
                                          "looks (none : off)"),
        DeclareLaunchArgument('capture_delay', default_value='0.7',
                              description='s after a trigger before the frame is taken (the '
                                          'robot holds room_photo_s, at least 1.0 s)'),
        DeclareLaunchArgument('group_id', default_value='',
                              description='scoring: group##_XXXX (the pin; not in the repo)'),
        DeclareLaunchArgument('tasks_file', default_value='',
                              description='scoring: the tasks as JSON (config/tasks.example.json)'),
        DeclareLaunchArgument('post', default_value='false',
                              description='scoring: really POST (false: dry run, log only)'),
        DeclareLaunchArgument('score_url', default_value='http://198.51.100.141:8001/task_report',
                              description='scoring server'),
        DeclareLaunchArgument('min_conf', default_value='0.6',
                              description='scoring: lowest confidence reported'),
        DeclareLaunchArgument('guess', default_value='true',
                              description='scoring: best-guess reports for tasks with no finding'),
        DeclareLaunchArgument('guess_after_s', default_value='30.0',
                              description='scoring: first best guesses this long after the start'),
        DeclareLaunchArgument('people', default_value='false',
                              description='YOLO people_detector (needs ultralytics)'),
        DeclareLaunchArgument('people_trigger', default_value='false',
                              description='people_detector also asks for photos (robot moving)'),
    ]
    scene = Node(package='lite3_course', executable='scene_node', name='scene_node', output='screen',
                 parameters=[{'mission': S('mission'), 'server': S('server'), 'group': S('group'),
                              'run': S('run'), 'save_dir': S('save_dir'), 'body_camera_url': S('body_camera_url'),
                              'capture_delay': ParameterValue(C('capture_delay'), value_type=float)}])
    findings = Node(package='lite3_course', executable='cv_findings', name='cv_findings',
                    output='screen', parameters=[{'run': S('run'), 'photo_dir': S('save_dir')}])
    reporter = Node(package='lite3_course', executable='task_reporter', name='task_reporter',
                    output='screen',
                    parameters=[{'group_id': S('group_id'), 'tasks_file': S('tasks_file'), 'run': S('run'),
                                 'server_url': S('score_url'),
                                 'post': ParameterValue(C('post'), value_type=bool),
                                 'min_conf': ParameterValue(C('min_conf'), value_type=float),
                                 'guess': ParameterValue(C('guess'), value_type=bool),
                                 'guess_after_s': ParameterValue(C('guess_after_s'), value_type=float)}])
    people = Node(package='lite3_course', executable='people_detector', name='people_detector',
                  output='screen', condition=IfCondition(C('people')),
                  parameters=[{'trigger': ParameterValue(C('people_trigger'), value_type=bool)}])
    return LaunchDescription(args + [scene, findings, reporter, people])
