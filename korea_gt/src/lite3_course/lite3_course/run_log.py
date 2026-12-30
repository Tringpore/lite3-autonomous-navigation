"""Read a run's vision logs together: what was asked of the VLM, what came back, and every mission task
report sent to the scoring server with the server's reply (23 Nov). No ROS needed.

  python3 -m lite3_course.run_log V3                 # on the robot: ~/vlm_queries_V3.jsonl, ~/task_reports_V3.jsonl
  python3 -m lite3_course.run_log ~/bags/vision_V3   # on the laptop, after fetch.sh
  python3 -m lite3_course.run_log V3 --timeline      # also every event in time order
  python3 -m lite3_course.run_log --queries FILE --reports FILE   # any two files

The files (written during the run, one JSON object per line, flushed each line):
  vlm_queries_<RUN>.jsonl   scene_node: start, trigger, photo (queued), query (each send to the VLM:
                            attempt, outcome ok / busy / down / bad / retry, seconds, error), answered
                            (room type, survivors, hazard, objects), no_image, dropped
  task_reports_<RUN>.jsonl  task_reporter: every report sent (payload, posted = accepted / rejected /
                            error / dry run, the server's reply with the practice evaluation / score)
  scene_log_<RUN>/          the photos and each answered query's full answer (<name>.json)
The group ID is printed as group##_**** (the reports file itself holds the pin: keep it private).
"""
import argparse
import json
import os
import re
import sys
import time


def read_jsonl(path):
    """The records of a JSON-lines file ([] if it is missing); a bad line is skipped and counted."""
    out, bad = [], 0
    if not path or not os.path.exists(path):
        return out, bad
    with open(path, errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(d, dict):
                out.append(d)
            else:
                bad += 1
    return out, bad


def paths_for(where, home=None):
    """(queries, reports) for a run name (the robot's ~ files) or a fetched folder (vision_<RUN>)."""
    home = home or os.path.expanduser('~')
    if os.path.isdir(os.path.expanduser(where)):
        d = os.path.expanduser(where)
        run = os.path.basename(os.path.normpath(d)).replace('vision_', '', 1)
        q = next((p for p in (os.path.join(d, 'vlm_queries.jsonl'), os.path.join(d, f'vlm_queries_{run}.jsonl'))
                  if os.path.exists(p)), os.path.join(d, 'vlm_queries.jsonl'))
        r = next((p for p in (os.path.join(d, 'task_reports.jsonl'), os.path.join(d, f'task_reports_{run}.jsonl'))
                  if os.path.exists(p)), os.path.join(d, 'task_reports.jsonl'))
        return q, r
    return (os.path.join(home, f'vlm_queries_{where}.jsonl'), os.path.join(home, f'task_reports_{where}.jsonl'))


def mask(text):
    """group06_AB12 -> group06_****, anywhere in a string."""
    return re.sub(r'(group\d{2})_[A-Za-z0-9]{4}', r'\1_****', str(text))


def _hms(t):
    return time.strftime('%H:%M:%S', time.localtime(t)) if isinstance(t, (int, float)) else '--:--:--'


def _where(d):
    room = d.get('room')
    w = f'room {tuple(room) if isinstance(room, list) else room} {d.get("view") or ""}'.strip() \
        if room is not None else str(d.get('reason') or '')
    return w


def reply_of(d):
    """The server's reply in a task report record as a dict ({} if none / unreadable)."""
    text = re.sub(r'^HTTP \d{3}: ', '', str(d.get('reply') or ''))
    try:
        r = json.loads(text) if text else {}
    except ValueError:
        return {}
    return r if isinstance(r, dict) else {}


def summarise_queries(qs):
    """Counts and times from the query log."""
    kinds = {}
    for d in qs:
        kinds[d.get('kind')] = kinds.get(d.get('kind'), 0) + 1
    outcomes = {}
    secs = []
    for d in qs:
        if d.get('kind') == 'query':
            outcomes[d.get('outcome')] = outcomes.get(d.get('outcome'), 0) + 1
            if d.get('outcome') == 'ok' and isinstance(d.get('seconds'), (int, float)):
                secs.append(float(d['seconds']))
    return kinds, outcomes, secs


def task_lines(rs):
    """Per task id, its reports in order (records), and the one the server counts (latest accepted)."""
    by = {}
    for d in rs:
        p = d.get('payload') if isinstance(d.get('payload'), dict) else {}
        by.setdefault(str(p.get('task_id', '?')), []).append(d)
    return by


def fmt_report(d):
    p = d.get('payload') or {}
    info = d.get('info') or {}
    what = repr(p.get('message')) if p.get('task_type') == 'qr' else \
        ' '.join(str(x) for x in (p.get('label'), p.get('scene_type')) if x)
    s = f'{_hms(d.get("t"))}  {str(p.get("task_type")):<8} {what:<28} {str(p.get("pos")):<14} {str(d.get("posted")).upper()}'
    if info.get('guess'):
        s += f'  GUESS ({info["guess"]})'
    r = reply_of(d)
    if isinstance(r.get('evaluation'), dict):
        s += '  ' + ' '.join(f'{k}:{"ok" if v else "NO"}' for k, v in r['evaluation'].items())
    if r.get('score') is not None:
        s += f'  {r.get("score")}/{r.get("max_score", "?")}'
    if r.get('reason'):
        s += f'  reason: {r["reason"]}'
    elif d.get('posted') == 'error':
        s += f'  ({str(d.get("reply"))[:80]})'
    return s


def timeline(qs, rs):
    ev = []
    for d in qs:
        k = d.get('kind')
        if k == 'trigger':
            txt = f'trigger   {_where(d)}'
        elif k == 'photo':
            txt = f'photo     {_where(d)}  {d.get("image")} (queue {d.get("queued")})'
        elif k == 'query':
            txt = (f'query     {_where(d)}  try {d.get("attempt")}: {d.get("outcome")}'
                   + (f' {d.get("seconds")} s' if d.get('outcome') == 'ok' else f' ({d.get("error")})'))
        elif k == 'answered':
            bits = [f'{d.get("room_type")} {d.get("confidence")}']
            if d.get('survivors'):
                bits.append(f'{d["survivors"]} survivor(s)')
            if d.get('hazard'):
                bits.append(f'hazard {d["hazard"]}')
            if d.get('objects'):
                bits.append('objects ' + ','.join(d['objects']))
            txt = f'answered  {_where(d)}  ' + ', '.join(bits)
        elif k in ('no_image', 'dropped', 'failed'):
            txt = f'{k:<9} {_where(d)}  {d.get("error") or ""}'
        elif k == 'start':
            txt = f'scene_node started (VLM {d.get("server")}; mission {d.get("mission")!r})'
        else:
            txt = f'{k} {d}'
        ev.append((d.get('t') or 0, txt))
    for d in rs:
        p = d.get('payload') or {}
        ev.append((d.get('t') or 0, f'REPORT    {p.get("task_id")} ' + fmt_report(d).split('  ', 1)[1]))
    return [f'{_hms(t)}  {txt}' for t, txt in sorted(ev, key=lambda e: e[0])]


def render(qs, rs, show_timeline=False, bad=(0, 0), names=('', '')):
    out = []
    kinds, outcomes, secs = summarise_queries(qs)
    out.append(f'VLM QUERIES  ({names[0] or "no query log"}{f", {bad[0]} bad line(s)" if bad[0] else ""})')
    if qs:
        out.append(f'  triggers {kinds.get("trigger", 0)} | photos {kinds.get("photo", 0)} | '
                   f'no_image {kinds.get("no_image", 0)} | answered {kinds.get("answered", 0)} | '
                   f'dropped {kinds.get("dropped", 0)}')
        out.append('  sends to the VLM: ' + (', '.join(f'{k} {v}' for k, v in sorted(outcomes.items(), key=str))
                                            or 'none')
                   + (f'; answer time {min(secs):.1f}-{max(secs):.1f} s, mean {sum(secs) / len(secs):.1f} s'
                      if secs else ''))
        lost = [d for d in qs if d.get('kind') in ('dropped', 'no_image')]
        for d in lost:
            out.append(f'  {d.get("kind").upper():<8} {_hms(d.get("t"))} {_where(d)}: {d.get("error") or ""}')
    out.append('')
    out.append(f'MISSION TASKS  ({names[1] or "no reports file"}{f", {bad[1]} bad line(s)" if bad[1] else ""})')
    by = task_lines(rs)
    if not by:
        out.append('  none sent')
    for tid in sorted(by):
        recs = by[tid]
        counted = [d for d in recs if d.get('posted') in ('accepted', 'dry run')]
        out.append(f'  {tid}: {len(recs)} send(s); counts: '
                   + (fmt_report(counted[-1]).split('  ', 1)[1] if counted else 'NOTHING ACCEPTED'))
        for d in recs:
            out.append('      ' + fmt_report(d))
    if show_timeline:
        out.append('')
        out.append('TIMELINE')
        out.extend('  ' + line for line in timeline(qs, rs))
    return [mask(line) for line in out]


def main(argv=None):
    ap = argparse.ArgumentParser(description='Read a run\'s VLM query log and task reports together.')
    ap.add_argument('run', nargs='?', help='run name (the robot\'s ~ files) or a fetched vision_<RUN> folder')
    ap.add_argument('--queries', help='the query log file (vlm_queries_<RUN>.jsonl)')
    ap.add_argument('--reports', help='the task reports file (task_reports_<RUN>.jsonl)')
    ap.add_argument('--timeline', action='store_true', help='also every event in time order')
    a = ap.parse_args(argv)
    if not (a.run or a.queries or a.reports):
        ap.error('give a run name, a folder, or --queries / --reports')
    q, r = paths_for(a.run) if a.run else (None, None)
    q, r = a.queries or q, a.reports or r
    qs, bq = read_jsonl(q)
    rs, br = read_jsonl(r)
    if not qs and not rs:
        print(f'nothing found: {q} / {r}')
        return 1
    print('\n'.join(render(qs, rs, a.timeline, (bq, br), (q if qs else '', r if rs else ''))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
