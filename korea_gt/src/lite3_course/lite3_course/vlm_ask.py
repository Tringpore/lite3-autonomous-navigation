"""Talk to the VLM server from the command line (no ROS needed): health check, or one photo.

  ros2 run lite3_course vlm_ask --health
  ros2 run lite3_course vlm_ask --image photo.jpg                 # the scene prompt
  ros2 run lite3_course vlm_ask --image photo.jpg --prompt "Describe this scene."
  ros2 run lite3_course vlm_ask --image photo.jpg --mission "find the first-aid room"
  ros2 run lite3_course vlm_ask --image a.jpg b.jpg c.jpg         # one after another, never at once

The photo is shrunk to fit 1024 x 768 first. Prints the server's answer and the checked fields.
"""
import argparse
import json
import sys

from lite3_course import prompts
from lite3_course.vlm import DEFAULT_ENDPOINT, DEFAULT_GROUP, DEFAULT_SERVER, VLMClient, to_jpeg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--server', default=DEFAULT_SERVER)
    ap.add_argument('--group', default=DEFAULT_GROUP)
    ap.add_argument('--endpoint', default=DEFAULT_ENDPOINT, help='POST path (client.py uses /analyze)')
    ap.add_argument('--health', action='store_true')
    ap.add_argument('--image', nargs='*', default=[])
    ap.add_argument('--prompt', default='')
    ap.add_argument('--mission', default='')
    ap.add_argument('--timeout', type=float, default=15.0)
    a = ap.parse_args([x for x in sys.argv[1:] if not x.startswith('--ros-args')])
    c = VLMClient(a.server, a.group, a.endpoint, timeout=a.timeout)
    if a.health or not a.image:
        print(json.dumps(c.health()))
    import cv2
    for path in a.image:
        img = cv2.imread(path)
        if img is None:
            print(f'{path}: cannot read')
            continue
        r = c.ask(to_jpeg(img), a.prompt or prompts.scene_prompt(a.mission))
        print(f'== {path}: {"ok" if r["ok"] else "FAILED"} in {r["seconds"]:.2f} s')
        if not r['ok']:
            print('  ', r['error'])
            continue
        print(r['result'])
        if not a.prompt:
            clean = prompts.check(r['data'])
            print('checked:', json.dumps(clean), '| room reportable:', prompts.reportable_room(clean))


if __name__ == '__main__':
    main()
