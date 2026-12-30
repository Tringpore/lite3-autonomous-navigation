"""Checks for the VLM query queue and circuit breaker (lite3_course.scene_queue; no ROS, no network).

Usage: python3 scene_queue_check.py

A fake clock and a fake server: each case says when the server is up, down, rate-limiting or
refusing, and a worker loop sends jobs like scene_node's (one at a time, each query takes 4 s,
a 'down' answer takes 15 s, the client timeout).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lite3_course.scene_queue import BAD, BUSY, DOWN, OK, Config, Job, SceneQueue, classify  # noqa: E402

failures = []


def expect(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"} {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


def run(server, photos, until=600.0, cfg=None):
    """server(t) -> 'up' | 'down' | 'busy' | 'bad'. photos: [(t, name)]. Returns (queue, answered
    [(t answered, name)], sent [(t, name)])."""
    q = SceneQueue(cfg or Config())
    photos = sorted(photos)
    answered, sent = [], []
    t = 0.0
    while t < until:
        while photos and photos[0][0] <= t:
            pt, name = photos.pop(0)
            q.add(Job(t=pt, reason=name, jpeg=b'', name=name), t)
        job = q.next_job(t)
        if job is None:
            t += 0.1
            continue
        sent.append((t, job.name))
        s = server(t)
        if s == 'up':
            t += 4.0
            r = {'ok': True}
        elif s == 'busy':
            t += 0.1
            r = {'ok': False, 'http': 429, 'retry_after': 5.0, 'error': 'rate'}
        elif s == 'bad':
            t += 0.1
            r = {'ok': False, 'http': 400, 'error': 'image_dimensions_exceeded'}
        else:
            t += 15.0
            r = {'ok': False, 'error': 'timed out'}
        if q.done(job, r, t) == OK:
            answered.append((t, job.name))
    return q, answered, sent


def main():
    expect('classify', [classify(r) for r in (
        {'ok': True}, {'ok': False, 'http': 429}, {'ok': False, 'retry_after': 3.0, 'http': 503},
        {'ok': False, 'http': 400}, {'ok': False, 'http': 500}, {'ok': False, 'error': 'timed out'},
        {'ok': False, 'status': 'busy'})] == [OK, BUSY, BUSY, BAD, DOWN, DOWN, BUSY])

    q, ans, sent = run(lambda t: 'up', [(0, 'a'), (1, 'b'), (2, 'c')], until=30)
    expect('server up: every photo answered once', sorted(n for _, n in ans) == ['a', 'b', 'c'] and len(sent) == 3, ans)
    expect('newest first after the one already running', [n for _, n in ans] == ['a', 'c', 'b'], ans)

    # down from the start for 100 s, then up: photos keep coming every 10 s
    photos = [(10.0 * i, f'p{i}') for i in range(14)]
    q, ans, sent = run(lambda t: 'down' if t < 100 else 'up', photos, until=400)
    opened = [e for _, e in q.events if 'no queries for' in e]
    gaps = [b[0] - a[0] for a, b in zip(sent, sent[1:])]
    expect('breaker opens after 3 failures, cool-downs 30 then 60 s',
           len(opened) >= 2 and 'for 30 s' in opened[0] and 'for 60 s' in opened[1], opened)
    expect('no queries while cooling down', sum(1 for g in gaps if g >= 30) >= 2, gaps[:8])
    expect('only one probe per cool-down while down', len([s for s in sent if s[0] < 100]) <= 6, sent)
    expect('photos taken while down are answered once it is back', len(ans) >= 10
           and all(n in [a for _, a in ans] for _, n in photos[-4:]), f'{len(ans)} answered, dropped {[j.name for j, _ in q.dropped]}')
    expect('back to normal after the first success', q.state == 'closed' and q.trips == 0, q.state)

    q, ans, sent = run(lambda t: 'down', [(0, 'a')], until=1000)
    expect('a job is given up after max_tries sends', [j.name for j, _ in q.dropped] == ['a']
           and len(sent) == q.cfg.max_tries, sent)
    retry = [b[0] - a[0] for a, b in zip(sent, sent[1:])]
    expect('backing off between tries (19 Nov: 3 tries in 0.8 s)', all(g >= 2.0 + 15.0 for g in retry), retry)
    # a model error for 3 s, then fine: the photo is kept and answered, not dropped
    q, ans, sent = run(lambda t: 'down' if t < 3 else 'up', [(0, 'a')], until=60,
                       cfg=Config(breaker_n=3))
    expect('a short server hiccup loses no photo', [n for _, n in ans] == ['a'] and not q.dropped, (sent, ans))
    q, ans, sent = run(lambda t: 'down', [(10.0 * i, f'p{i}') for i in range(60)], until=600)
    opened = [e for _, e in q.events if 'no queries for' in e]
    expect('cool-down stays at 120 s, never gives up for good', opened[-1].split('for ')[1].startswith('120')
           and q.open_until is not None, opened[-3:])
    expect('queue capped at max_queue (oldest dropped)', len(q.jobs) <= 20
           and any(w == 'queue full' for _, w in q.dropped), len(q.jobs))

    q, ans, sent = run(lambda t: 'busy' if t < 12 else 'up', [(0, 'a')], until=60)
    expect('rate-limited: waits Retry-After (5 s) between tries, not counted as down',
           len(sent) == 4 and all(5.0 <= b[0] - a[0] < 5.5 for a, b in zip(sent, sent[1:]))
           and ans and q.trips == 0 and q.dropped == [], sent)

    q, ans, sent = run(lambda t: 'bad', [(0, 'a'), (1, 'b')], until=20)
    expect('bad request: dropped at once, no retry, breaker untouched',
           len(sent) == 2 and len(q.dropped) == 2 and q.state == 'closed', sent)

    print('\nALL PASSED' if not failures else '\nFAILED: ' + ', '.join(failures))
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
