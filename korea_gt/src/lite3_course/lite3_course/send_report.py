"""Send ONE task report to the scoring server by hand and print its verdict (no ROS needed).

For checking the link and the reply format before a run, in practice mode. Every submission counts:
the latest valid one per task id replaces the earlier ones, so never use this during a scored run.

  ros2 run lite3_course send_report --example M01 --dry-run          # print the payload, send nothing
  ros2 run lite3_course send_report --example M01                    # the booklet's M01 example
  ros2 run lite3_course send_report --task M02 --type hazard --scene kitchen --label high_voltage --cell 4 2
  ros2 run lite3_course send_report --task M04 --type qr --scene kitchen --message "My friend is in the market."
  ros2 run lite3_course send_report --example M01 --scene corridor --raw   # a deliberate rejection

The group ID (group##_XXXX) is asked for without echo, or taken from $GROUP_PIN (as start_run.sh);
it is never printed (shown as group##_****). Exit code: 0 accepted, 1 rejected, 2 not recorded
(network error / unreadable reply), 3 invalid payload (not sent).
Also runs without ROS: python3 -m lite3_course.send_report ... (from korea_gt/src/lite3_course).
"""
import argparse
import getpass
import json
import os
import sys

from lite3_course import arena, report

DEFAULT_URL = 'http://198.51.100.141:8001/task_report'

# The booklet's "Example JSON by mission" (group_id filled in at run time).
EXAMPLES = {
    'M01': {'task_type': 'object', 'scene_type': 'clinic', 'label': 'medical_kit', 'pos': [3.06, 2.04], 'message': ''},
    'M02': {'task_type': 'hazard', 'scene_type': 'kitchen', 'label': 'high_voltage', 'pos': [4.08, 2.04], 'message': ''},
    'M03': {'task_type': 'survivor', 'scene_type': 'kitchen', 'label': '', 'pos': [2.04, 3.06], 'message': ''},
    'M04': {'task_type': 'qr', 'scene_type': 'kitchen', 'label': '', 'pos': None,
            'message': 'My friend is in the market.'},
    'M05': {'task_type': 'survivor', 'scene_type': 'market', 'label': '', 'pos': [3.06, 3.06], 'message': ''},
}


def masked(group_id):
    return group_id.split('_')[0] + '_****' if '_' in group_id else '****'


def build(a, group_id):
    """The payload from the arguments: an --example, then any field given on the command line."""
    tid = a.task or a.example
    p = dict(EXAMPLES[a.example]) if a.example else {'task_type': '', 'scene_type': '', 'label': '',
                                                       'pos': None, 'message': ''}
    for key, val in (('task_type', a.type), ('scene_type', a.scene), ('label', a.label), ('message', a.message)):
        if val is not None:
            p[key] = val
    if a.pos is not None:
        p['pos'] = [float(a.pos[0]), float(a.pos[1])]
    if a.cell is not None:
        p['pos'] = [round(a.cell[0] * arena.CELL, 2), round(a.cell[1] * arena.CELL, 2)]
    if a.null_pos:
        p['pos'] = None
    return {'group_id': group_id, 'task_id': tid, **p}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Send one task report to the scoring server.')
    ap.add_argument('--example', choices=sorted(EXAMPLES), help="start from the booklet's example for this task")
    ap.add_argument('--task', help='task_id (M01-M05); default: the --example id')
    ap.add_argument('--type', choices=report.TASK_TYPES, help='task_type')
    ap.add_argument('--scene', help='scene_type')
    ap.add_argument('--label', help='label (object / hazard)')
    ap.add_argument('--pos', nargs=2, type=float, metavar=('X', 'Y'), help='pos in metres')
    ap.add_argument('--cell', nargs=2, type=int, metavar=('I', 'J'), help='pos as arena cell (I*1.02, J*1.02)')
    ap.add_argument('--null-pos', action='store_true', help='pos null')
    ap.add_argument('--message', help='QR message')
    ap.add_argument('--url', default=DEFAULT_URL, help=f'scoring server (default {DEFAULT_URL})')
    ap.add_argument('--dry-run', action='store_true', help='print the payload, send nothing')
    ap.add_argument('--raw', action='store_true', help='send even if our own check finds it invalid')
    a = ap.parse_args(argv)
    if not (a.task or a.example):
        ap.error('give --example or --task')

    group_id = os.environ.get('GROUP_PIN', '').strip()
    if not group_id and not a.dry_run:
        group_id = getpass.getpass('group ID (group##_XXXX, not echoed): ').strip()
    p = build(a, group_id or 'group00_XXXX')
    shown = dict(p, group_id=masked(p['group_id']))
    print('payload:', json.dumps(shown))

    problems = report.validate(p)
    if problems:
        print('our check:', '; '.join(problems))
    if a.dry_run:
        print('dry run: nothing sent')
        return 3 if problems else 0
    if problems and not a.raw:
        print('not sent (invalid; --raw sends it anyway to see the server reject it)')
        return 3

    status, text = report.post(p, a.url, timeout=5.0)
    print('reply:', text.replace(group_id, masked(group_id)) if group_id else text)
    if status == report.ACCEPTED:
        print('ACCEPTED')
        return 0
    if status == report.REJECTED:
        print('REJECTED:', report.reply_reason(text))
        return 1
    print('NOT RECORDED (network error or a reply that is not {"status": "accepted"})')
    return 2


if __name__ == '__main__':
    sys.exit(main())
