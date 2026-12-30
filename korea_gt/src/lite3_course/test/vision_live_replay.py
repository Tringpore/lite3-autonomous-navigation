"""A recorded course run through the vision with the REAL servers: the VLM, and with --post the scoring
server (practice mode). "Test 4 while moving" without robot time: the bag's camera, depth, TF, odometry
and the tile executor's own room triggers (/scene/trigger, 3 per room look) are played into scene_node,
cv_findings and task_reporter, which ask the VLM and report each task as its finding appears.

  source ROS + the workspace (e.g. ~/ws_bt/install/setup.bash), then
  read -rs GROUP_PIN; export GROUP_PIN          # group##_XXXX, not shown, never printed
  python3 vision_live_replay.py ~/tiles_V6 --tasks ~/tasks.json [--mission "..."] [--post]
        [--start S] [--duration S] [--every S] [--domain 46] [--out DIR]

The bag: one recorded by start_run.sh (~/tiles_<RUN>: it has the colour camera, the depth relay, /tf,
/tf_static, /odom and /scene/trigger). Its recorded /scene/result and /findings are NOT played: the
nodes make their own. Without --post task_reporter is a dry run (reports logged, nothing sent). With
--post every report is a real submission: only the latest valid one per task counts, so only in
practice. The nodes run on their own ROS_DOMAIN_ID (--domain, default 46; never 6 or 63, the robot's),
so this can run on robot-pc next to nothing or beside a parked robot without touching it. The body camera
is off (its stream is the robot's live view, not the bag's). scene_node runs in ~/tiles_venv (else
~/haikal_venv, else this python) as in start_run.sh, so QR codes are read with zxing-cpp where it is.

Prints the photos asked / answered, the findings by kind, then per task the last report, how it was
sent (accepted / rejected / dry run / error) and, in practice mode, the server's evaluation and score.
Everything stays in --out (default ~/replay_<bag>_<time>): the photos and VLM answers (scene_log/), the
three nodes' logs and task_reports.jsonl (which holds the group ID: keep it private).
"""
import argparse
import getpass
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time

GROUP_RE = re.compile(r'^group\d{2}_[A-Za-z0-9]{4}$')
NL = chr(10)
TOPICS = ['/camera/color/image_raw/compressed', '/camera/color/camera_info', '/camera/depth_relay/image_raw',
          '/camera/depth_relay/camera_info', '/tf', '/odom', '/tile_executor/status']
DEFAULT_VLM = 'http://198.51.100.141:8000'
DEFAULT_SCORE = 'http://198.51.100.141:8001/task_report'


def bag_info(bag):
    """(the bag's /tf_static transforms, its length in s, the topics in it)."""
    from rclpy.serialization import deserialize_message
    from tf2_msgs.msg import TFMessage
    dbs = [f for f in os.listdir(bag) if f.endswith('.db3')]
    if not dbs:
        raise SystemExit(f'{bag}: no .db3 file (a ros2 bag folder recorded on Humble?)')
    c = sqlite3.connect(os.path.join(bag, dbs[0]))
    tid = dict(c.execute('select name, id from topics'))
    statics = []
    for (d,) in c.execute('select data from messages where topic_id=?', (tid.get('/tf_static', -1),)):
        statics += deserialize_message(d, TFMessage).transforms
    lo, hi = c.execute('select min(timestamp), max(timestamp) from messages').fetchone()
    n_trig = c.execute('select count(*) from messages where topic_id=?', (tid.get('/scene/trigger', -1),)).fetchone()[0]
    return statics, (hi - lo) / 1e9, set(tid), n_trig


def masked(text, pin):
    return text.replace(pin, pin.split('_')[0] + '_****') if pin else text


def stop(procs):
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
    end = time.monotonic() + 10
    for p in procs:
        try:
            p.wait(max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bag')
    ap.add_argument('--tasks', required=True, help='the tasks file (as ~/tasks.json)')
    ap.add_argument('--mission', default='', help="the task words, appended to the VLM prompt")
    ap.add_argument('--post', action='store_true', help='really POST to the scoring server (practice only)')
    ap.add_argument('--vlm', default=DEFAULT_VLM)
    ap.add_argument('--score-url', default=DEFAULT_SCORE)
    ap.add_argument('--start', type=float, default=0.0, help='skip the first S s of the bag')
    ap.add_argument('--duration', type=float, default=0.0, help='play only S s')
    ap.add_argument('--every', type=float, default=0.0,
                    help='also a photo every S s with no room (0: only the bag\'s own room triggers)')
    ap.add_argument('--guess-after', type=float, default=30.0, help='task_reporter guess_after_s; <0: no guesses')
    ap.add_argument('--domain', type=int, default=46)
    ap.add_argument('--drain', type=float, default=90.0, help='s to wait after the bag for the VLM queue')
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    if a.domain in (6, 63) or not 0 <= a.domain <= 101:
        raise SystemExit(f'--domain {a.domain}: not 6 or 63 (the robot), 0-101')
    bag = os.path.abspath(os.path.expanduser(a.bag))
    tasks = os.path.abspath(os.path.expanduser(a.tasks))
    json.load(open(tasks))                                  # a bad tasks file fails here, not mid-replay
    pin = os.environ.get('GROUP_PIN', '').strip() or getpass.getpass('group ID (group##_XXXX, not echoed): ').strip()
    if not GROUP_RE.match(pin):
        raise SystemExit('the group ID must look like group##_XXXX (the VLM needs it too)')
    os.environ['ROS_DOMAIN_ID'] = str(a.domain)

    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from lite3_interfaces.msg import Finding
    from tf2_ros import StaticTransformBroadcaster

    statics, dur, topics_in, n_trig = bag_info(bag)
    play_s = max(0.0, dur - a.start)
    if a.duration:
        play_s = min(play_s, a.duration)
    missing = [t for t in ('/camera/color/image_raw/compressed', '/tf') if t not in topics_in]
    if missing:
        raise SystemExit(f'{bag}: no {missing} in the bag: nothing to see')
    out = os.path.abspath(os.path.expanduser(
        a.out or f'~/replay_{os.path.basename(bag.rstrip("/"))}_{time.strftime("%H%M%S")}'))
    os.makedirs(os.path.join(out, 'scene_log'), exist_ok=True)
    venv = next((v for v in (os.path.expanduser('~/tiles_venv'), os.path.expanduser('~/haikal_venv'))
                 if os.access(os.path.join(v, 'bin', 'python'), os.X_OK)), None)
    py = os.path.join(venv, 'bin', 'python') if venv else sys.executable
    print(f'bag {os.path.basename(bag)}: {dur:.0f} s, playing {play_s:.0f} s from {a.start:.0f} s; '
          f'{n_trig} room triggers in it{"" if "/scene/trigger" in topics_in else " (none: use --every)"}')
    print(f'domain {a.domain}; VLM {a.vlm}; reports: {"POSTED to " + a.score_url if a.post else "dry run"}; '
          f'scene_node python {py}; out {out}')

    env = dict(os.environ)
    logs = {n: open(os.path.join(out, f'{n}.log'), 'w') for n in ('scene_node', 'cv_findings', 'task_reporter')}
    guess = ['-p', 'guess:=false'] if a.guess_after < 0 else ['-p', f'guess_after_s:={float(a.guess_after)}']
    cmds = {
        'scene_node': [py, '-c', 'from lite3_course.scene_node import main; main()', '--ros-args',
                       '-p', f'group:={pin}', '-p', f'server:={a.vlm}', '-p', f'save_dir:={out}/scene_log',
                       # (23 Nov: the query log in --out too, so run_log <out> reads the replay)
                       '-p', f'query_log:={out}/vlm_queries.jsonl',
                       '-p', 'body_camera_url:=none',
                       # the bag plays the camera all the time and there is no course bridge here: read it
                       # all the time (on the robot, camera_on_demand keeps the bridge light)
                       '-p', 'camera_on_demand:=false']
                      # a YAML string, as start_run.sh: "find X: in the clinic" must not parse as a mapping
                      + (['-p', "mission:='" + a.mission.replace("'", "''") + "'"] if a.mission else []),
        'cv_findings': ['ros2', 'run', 'lite3_course', 'cv_findings', '--ros-args',
                        '-p', f'photo_dir:={out}/scene_log'],
        'task_reporter': ['ros2', 'run', 'lite3_course', 'task_reporter', '--ros-args',
                          '-p', f'group_id:={pin}', '-p', f'tasks_file:={tasks}', '-p', f'server_url:={a.score_url}',
                          '-p', f'post:={"true" if a.post else "false"}',
                          '-p', f'out_file:={out}/task_reports.jsonl'] + guess,
    }
    names = list(cmds)

    def dead():
        return [nm for nm, pr in zip(names, procs) if pr.poll() is not None]

    def tails(which, k=15):
        out_ = []
        for nm in which:
            try:
                logs[nm].flush()
                lines = open(os.path.join(out, f'{nm}.log'), errors='replace').read().splitlines()
            except OSError:
                lines = []
            out_.append(f'--- {nm}.log (last {k} lines) ---' + NL + NL.join(masked(x, pin) for x in lines[-k:]))
        return NL.join(out_)

    procs = [subprocess.Popen(c, stdout=logs[n], stderr=subprocess.STDOUT, env=env, start_new_session=True)
             for n, c in cmds.items()]

    rclpy.init()
    n = Node('live_replay_probe')
    results, finds = [], []
    trig = n.create_publisher(String, '/scene/trigger', 10)
    n.create_subscription(String, '/scene/result', lambda m: results.append(json.loads(m.data)), 10)
    n.create_subscription(Finding, '/findings', finds.append, 50)
    static = StaticTransformBroadcaster(n)

    def spin(secs, cond=lambda: False):
        end = time.monotonic() + secs
        while time.monotonic() < end and not cond():
            rclpy.spin_once(n, timeout_sec=0.05)
        return cond()

    play = None
    try:
        # (23 Nov: scene_node itself - the only publisher of /scene/result; cv_findings subscribes to
        # /scene/trigger too, so 'a trigger subscriber' passed with scene_node dead and 0 photos came)
        up = spin(30.0, lambda: n.count_publishers('/scene/result') > 0 and n.count_publishers('/findings') > 0
                  and not dead())
        if not up or dead():
            why = ', '.join(dead()) + ' stopped' if dead() else 'scene_node / cv_findings not publishing'
            raise SystemExit(f'the vision nodes did not come up in 30 s ({why}):' + NL
                             + tails(dead() or list(cmds)))
        static.sendTransform(statics)
        spin(1.0)
        topics = [t for t in TOPICS if t in topics_in] + (['/scene/trigger'] if '/scene/trigger' in topics_in else [])
        # (23 Nov, robot-pc: no --playback-duration - not in Humble's ros2 bag play, which then exited at once,
        # silently: no frames, no triggers, 0 photos. The length is ended here instead, and play's output
        # kept in bag_play.log)
        cmd = ['ros2', 'bag', 'play', bag, '--topics'] + topics
        if a.start > 0:
            cmd[4:4] = ['--start-offset', str(a.start)]
        play_log = open(os.path.join(out, 'bag_play.log'), 'w')
        play = subprocess.Popen(cmd, stdout=play_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        spin(2.0)
        if play.poll() is not None:
            play_log.flush()
            raise SystemExit(f'ros2 bag play stopped at once (exit {play.returncode}): {" ".join(cmd)}' + NL
                             + open(os.path.join(out, 'bag_play.log'), errors='replace').read()[-1500:])
        t0, sent, last = time.monotonic(), 0, -1
        while play.poll() is None and time.monotonic() - t0 < play_s:
            if dead():
                raise SystemExit(f'{", ".join(dead())} stopped during the replay:' + NL + tails(dead()))
            el = time.monotonic() - t0
            if a.every > 0 and el >= 3.0 + sent * a.every and el < play_s - 2:
                trig.publish(String(data=json.dumps({'reason': 'manual'})))
                sent += 1
            if int(el) // 15 != last:
                last = int(el) // 15
                ok = sum(1 for r in results if r.get('ok'))
                print(f'  {el:5.0f} s: {len(results)} results ({ok} answered), {len(finds)} findings', flush=True)
            spin(0.2)
        stop([play])                                  # the chosen length played (or the bag ended)
        queued = lambda: [r for r in results if r.get('status') == 'queued']      # noqa: E731
        answered = lambda: [r for r in results if r.get('ok')]                     # noqa: E731
        print(f'bag done; waiting up to {a.drain:.0f} s for the VLM to answer the queued photos', flush=True)
        spin(a.drain, lambda: len(answered()) >= len(queued()))
        tail_s = max(4.0, a.guess_after + 4.0 - (time.monotonic() - t0)) if a.guess_after >= 0 else 4.0
        if any((r.get('trigger') or {}).get('view') in ('left', 'right') for r in results):
            # (23 Nov: a room seen only from its side views is named once its centre photo has had no answer
            # for cv_findings' centre_wait_s, 25 s; the replay ended before that and reported only guesses)
            tail_s = max(tail_s, 25.0 + 6.0)
            print(f'side views of a room: waiting {tail_s:.0f} s more (a room named from them after 25 s)',
                  flush=True)
        spin(tail_s)
    finally:
        if play is not None:
            stop([play])
        stop(procs)
        n.destroy_node()
        rclpy.try_shutdown()
        for f in logs.values():
            f.close()

    # ---- summary
    kinds = {}
    for f in finds:
        kinds.setdefault(f.kind, set()).add(f.id)
    print(f'\nphotos: {len([r for r in results if r.get("status") == "queued"])} queued, '
          f'{len([r for r in results if r.get("ok")])} answered, '
          f'{len([r for r in results if r.get("status") == "no_image"])} no_image')
    print('findings:', ', '.join(f'{k} {len(v)}' for k, v in sorted(kinds.items())) or 'none')
    path = os.path.join(out, 'task_reports.jsonl')
    last = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                d = json.loads(line)
                last[d['payload']['task_id']] = d
    print('reports (the last one per task is what counts):' if last else 'reports: none')
    for tid in sorted(last):
        d = last[tid]
        p = {k: v for k, v in d['payload'].items() if k != 'group_id'}
        guess_s = f' GUESS ({d["info"]["guess"]})' if d['info'].get('guess') else ''
        line = f'  {tid}{guess_s}: {json.dumps(p)} -> {d.get("posted")}'
        try:
            r = json.loads(re.sub(r'^HTTP \d{3}: ', '', d.get('reply') or ''))
            if isinstance(r, dict) and 'evaluation' in r:
                line += f'  evaluation {r["evaluation"]} score {r.get("score")}/{r.get("max_score")}'
            elif isinstance(r, dict) and r.get('reason'):
                line += f'  reason {r["reason"]}'
        except ValueError:
            pass
        print(masked(line, pin))
    died = sum(open(os.path.join(out, f'{x}.log')).read().count('Traceback') for x in cmds)
    print(f'logs and photos: {out}' + (f'  ({died} tracebacks in the logs)' if died else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
