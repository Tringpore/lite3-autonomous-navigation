"""Findings -> task_report JSON for the scoring server (competition booklet v5). No ROS, so it is
testable anywhere; task_reporter_node.py feeds it /findings and does the posting.

POST http://<server>:8001/task_report with JSON
  {"group_id", "task_id", "task_type": object|hazard|survivor|qr, "scene_type", "label", "pos", "message"}
Only the latest valid submission per task counts, and nothing counts after the run ends, so the node
re-sends a task whenever its best finding changes.

The tasks are given as words before the start ("find where medical equipment may be available"). The
operator turns each into a small spec, in a JSON file (see config/tasks.example.json):
  {"M01": {"task_type": "object", "label": "medical_kit", "scene_type": "clinic"},
   "M03": {"task_type": "survivor", "scene_type": "kitchen"},
   "M04": {"task_type": "qr", "near": "M03"},
   "M05": {"task_type": "survivor", "exclude": ["M03"]}}
label / scene_type are optional (left out = any); "near" picks the QR code closest to another task's
finding; "exclude" keeps a task from reusing another task's finding.

18 Nov: a finding from a room photo carries its room's cell (findings.cell_of): its pos is that cell's
centre, and its scene_type the room's (the most confident 'room' finding in that cell), so a survivor
seen in the one photo of a room whose objects were in another is still reported. Tasks are taken in an
order where "near" / "exclude" come after the tasks they name (was: by task id only, so "M01 near M03"
never saw M03's finding).
"""
import json
import math
import os
import re
import urllib.error
import urllib.request

from lite3_course import arena, findings
from lite3_course.prompts import HAZARD_TYPES, OBJECT_LABELS, SCENE_TYPES

TASK_TYPES = ('object', 'hazard', 'survivor', 'qr')
LABELS = {'object': OBJECT_LABELS, 'hazard': HAZARD_TYPES}
GROUP_RE = re.compile(r'^group\d{2}_[A-Za-z0-9]{4}$')          # booklet: group##_XXXX


def validate(p):
    """Problems in a payload, as the scoring server would find them (empty list = fine)."""
    out = []
    t = p.get('task_type')
    if t not in TASK_TYPES:
        return [f'task_type {t!r}']
    if not GROUP_RE.match(str(p.get('group_id', ''))):
        out.append('group_id is not group##_XXXX')
    scene = p.get('scene_type')
    if t == 'qr':
        if scene not in ('', None) and scene not in SCENE_TYPES:
            out.append(f'scene_type {scene!r}')
    elif scene not in SCENE_TYPES:
        out.append(f'scene_type {scene!r}')
    label = p.get('label')
    if t in LABELS:
        if label not in LABELS[t]:
            out.append(f'label {label!r}')
    elif label not in ('', None):
        out.append(f'label {label!r} should be empty')
    pos = p.get('pos')
    if t == 'qr':
        if pos is not None:
            out.append('pos should be null for a qr task')
        if not (isinstance(p.get('message'), str) and p['message'].strip()):
            out.append('message is empty')
    elif not (isinstance(pos, (list, tuple)) and len(pos) == 2 and all(isinstance(v, (int, float)) for v in pos)):
        out.append(f'pos {pos!r}')
    return out


def room_scenes(finds, min_conf=0.6):
    """{cell: scene_type}: per room cell, the scene of its most confident 'room' finding. A name from the
    room's centre photo always beats one from its side views (findings.is_side_named, CentreFallback),
    whatever the confidences (23 Nov): the side-view name only stands in until the centre answers."""
    best = {}
    for f in finds:
        cell = findings.cell_of(f.get('evidence'))
        if f.get('kind') != 'room' or cell is None or f.get('confidence', 0.0) < min_conf:
            continue
        scene = findings.scene_of(f['evidence']) or f.get('label')
        rank = (not findings.is_side_named(f), f['confidence'])
        if scene in SCENE_TYPES and (cell not in best or rank > best[cell][0]):
            best[cell] = (rank, scene)
    return {c: s for c, (_, s) in best.items()}


def scene_for(f, rooms):
    """A finding's scene_type: its room's (rooms: room_scenes()), else its own photo's, else None."""
    cell = findings.cell_of(f.get('evidence'))
    if cell is not None and cell in rooms:
        return rooms[cell]
    return findings.scene_of(f.get('evidence'))


# ---- the tasks file, checked at start (22 Nov, audit 6) ---------------------------------------------
# Booklet v6.2 p. 21: the task type each mission id has. V61 (21 Nov) sent M02 as a survivor with the old
# numbering and every post was rejected (HTTP 422).
BOOKLET_TASKS = {'M01': 'object', 'M02': 'hazard', 'M03': 'survivor', 'M04': 'qr', 'M05': 'survivor'}
SPEC_KEYS = ('task_type', 'label', 'scene_type', 'near', 'exclude')


def _word(v):
    """'Food', ' medical kit', 'Cleaning-Room' -> 'food', 'medical_kit', 'cleaning_room'."""
    return re.sub(r'[\s-]+', '_', str(v).strip().lower())


def _task_id(v):
    """' m01', 'M1', 'm 01' -> 'M01' (23 Nov: the id is the report's task_id, which the server matches
    exactly; anything not shaped M<digits> is returned stripped and upper-cased, and flagged)."""
    s = re.sub(r'\s+', '', str(v)).upper()
    m = re.fullmatch(r'M0*(\d{1,2})', s)
    return f'M{int(m.group(1)):02d}' if m else s


def check_tasks(tasks):
    """The tasks file as the reporter will use it, and what was wrong with it.
    Returns (clean, problems): clean = {task_id: spec} with words lowercased ('Food' -> 'food'), and any
    field that can't match anything left out, so the task still reports (a label 'medical kits' would
    match nothing, ever; without it the task takes any object). problems = [(level, text)], level
    'error' (a task or field dropped, or a task type the booklet gives another id) or 'fixed'."""
    probs, clean = [], {}
    if not isinstance(tasks, dict):
        return {}, [('error', 'the tasks file must be one JSON object {"M01": {...}, ...}, '
                              f'not {type(tasks).__name__}')]
    # an id already written as the booklet writes it first, so it wins over a duplicate like 'm01'
    for raw_id in sorted(tasks, key=lambda k: (_task_id(k) != k, str(k))):
        spec = tasks[raw_id]
        tid = _task_id(raw_id)
        if tid != raw_id:
            if tid in clean or tid in tasks:
                probs.append(('error', f'{raw_id!r}: the same task as {tid!r}, already in the file: left out'))
                continue
            probs.append(('fixed', f'task id {raw_id!r} -> {tid!r}'))
        if not re.fullmatch(r'M\d{2}', tid):
            probs.append(('error', f'{tid!r}: not a mission id like M01 (booklet v6.2: M01-M05): the server '
                                   'will likely reject its reports'))
        if not isinstance(spec, dict):
            probs.append(('error', f'{tid}: not an object {{"task_type": ...}}: left out'))
            continue
        for k in spec:
            if k not in SPEC_KEYS:
                probs.append(('error', f'{tid}: unknown key {k!r} (allowed: {", ".join(SPEC_KEYS)}): ignored'))
        t = _word(spec.get('task_type', ''))
        if t not in TASK_TYPES:
            probs.append(('error', f'{tid}: task_type {spec.get("task_type")!r} is not one of '
                                   f'{", ".join(TASK_TYPES)}: left out'))
            continue
        if t != spec.get('task_type'):
            probs.append(('fixed', f'{tid}: task_type {spec.get("task_type")!r} -> {t!r}'))
        if tid in BOOKLET_TASKS and BOOKLET_TASKS[tid] != t:
            probs.append(('error', f'{tid}: task_type {t!r}, but booklet v6.2 has {tid} as {BOOKLET_TASKS[tid]!r}: '
                                   'the server may reject every report for it'))
        out = {'task_type': t}
        for key, allowed in (('label', LABELS.get(t)), ('scene_type', SCENE_TYPES)):
            if key not in spec or spec[key] in ('', None):
                continue
            w = _word(spec[key])
            if key == 'label' and allowed is None:
                probs.append(('error', f'{tid}: a {t} task has no label ({spec[key]!r}): ignored'))
            elif w not in allowed:
                probs.append(('error', f'{tid}: {key} {spec[key]!r} is not a booklet word '
                                       f'({", ".join(allowed)}): left out, so {tid} takes any'))
            else:
                if w != spec[key]:
                    probs.append(('fixed', f'{tid}: {key} {spec[key]!r} -> {w!r}'))
                out[key] = w
        if spec.get('near') not in (None, ''):
            out['near'] = _task_id(spec['near'])
            if out['near'] == tid:
                probs.append(('error', f'{tid}: near itself: ignored'))
                del out['near']
        ex = spec.get('exclude') or []
        if isinstance(ex, str):
            ex = [ex]
        if ex:
            out['exclude'] = [e for e in dict.fromkeys(_task_id(e) for e in ex) if e != tid]
            if not out['exclude']:
                del out['exclude']
        clean[tid] = out
    for tid, spec in clean.items():
        if 'near' in spec and spec['near'] not in clean:
            probs.append(('error', f'{tid}: near {spec["near"]!r} is not a task in the file: ignored'))
            del spec['near']
        bad = [e for e in spec.get('exclude', []) if e not in clean]
        if bad:
            probs.append(('error', f'{tid}: exclude {bad} not tasks in the file: ignored'))
            spec['exclude'] = [e for e in spec['exclude'] if e in clean]
            if not spec['exclude']:
                del spec['exclude']
    return clean, probs


def task_order(tasks):
    """Task ids, each after the tasks its "near" / "exclude" name (then by id); a cycle is broken by id."""
    left, out = sorted(tasks), []
    while left:
        for tid in left:
            spec = tasks[tid] if isinstance(tasks[tid], dict) else {}
            deps = {spec.get('near')} | set(spec.get('exclude') or [])
            if not (deps & set(left)) or all(d == tid for d in deps & set(left)):
                break
        else:
            tid = left[0]
        out.append(tid)
        left.remove(tid)
    return out


def _candidates(finds, spec, used, min_conf, rooms=None):
    kind = spec['task_type']
    out = []
    for f in finds:
        if f['kind'] != kind or f['id'] in used or f['confidence'] < min_conf:
            continue
        if spec.get('label') and f['label'] != spec['label']:
            continue
        scene = scene_for(f, rooms or {})
        if kind != 'qr' and scene is None:
            continue                                  # no accepted scene type: cannot be reported
        if spec.get('scene_type') and scene != spec['scene_type']:
            continue
        out.append(f)
    return out


def _sentence(text):
    """A QR message that reads like words ("My friend is in the market."), not a lone code ('J')."""
    return len(str(text).split()) >= 2


def build_all(tasks, finds, group_id, origin=(0.0, 0.0, 0.0), min_conf=0.6):
    """tasks: {task_id: spec}; finds: a list of Finding dicts (latest per id). Returns a list of
    (payload, info), one per task that has a usable finding, in task order; info = {'task_id',
    'finding', 'confidence', 'position_known', 'problems'}. Tasks without a finding are left out."""
    chosen, results = {}, []
    rooms = room_scenes(finds, min_conf)
    for tid in task_order(tasks):
        spec = tasks[tid]
        if not isinstance(spec, dict) or spec.get('task_type') not in TASK_TYPES:
            continue
        used = {chosen[e]['id'] for e in spec.get('exclude', []) if e in chosen}
        cands = _candidates(finds, spec, used, min_conf, rooms)
        if not cands:
            continue
        near = chosen.get(spec.get('near'))
        if spec['task_type'] == 'qr':
            # 22 Nov (audit 1): every QR finding has confidence 1.0, so the newest won and V54's 'J' replaced
            # "My friend is in the market.". Now a sentence beats a single code, then the FIRST read wins,
            # so a message once sent is never replaced by a later code (booklet v6.2 FAQ 9: one QR per QR task)
            def qr_key(f):
                d = round(math.hypot(f['x'] - near['x'], f['y'] - near['y']), 1) if near is not None else 0.0
                return d, not _sentence(f['label']), f['stamp']
            best = min(cands, key=qr_key)
        elif near is not None:
            best = min(cands, key=lambda f: math.hypot(f['x'] - near['x'], f['y'] - near['y']))
        else:
            best = max(cands, key=lambda f: (f['confidence'], f['stamp']))
        chosen[tid] = best
        kind = spec['task_type']
        scene = scene_for(best, rooms)
        if kind == 'qr' and scene is None and near is not None:
            scene = scene_for(near, rooms)
        cell = findings.cell_of(best.get('evidence'))
        if kind == 'qr':
            pos = None
        elif cell is not None:
            pos = [round(cell[0] * arena.CELL, 2), round(cell[1] * arena.CELL, 2)]
        else:
            pos = arena.pos_for(best['x'], best['y'], origin)
        p = {'group_id': group_id, 'task_id': tid, 'task_type': kind,
             'scene_type': scene or '',
             'label': best['label'] if kind in LABELS else '',
             'pos': pos,
             'message': best['label'] if kind == 'qr' else ''}
        results.append((p, {'task_id': tid, 'finding': best['id'], 'confidence': best['confidence'],
                            'position_known': best['position_known'], 'problems': validate(p)}))
    return results


# ---- best guesses (20 Nov) ---------------------------------------------------------------------------
# A task with no finding scores 0, a wrong but valid answer also 0 (no penalty in booklet v5), and the
# latest valid submission per task replaces the earlier ones. So for every task that has never had a
# real report, the node sends the best guess it can make, and a real finding later replaces it.
# The scene_type most likely to hold each label (our own guess; the booklet has M01 medical_kit in a
# clinic and M02 high_voltage in a kitchen as examples only).
PRIOR_SCENE = {'medical_kit': 'clinic', 'hand_tools': 'workshop', 'food': 'kitchen', 'water': 'market',
               'utensils': 'kitchen', 'high_voltage': 'workshop', 'radioactive': 'clinic',
               'chemical': 'cleaning_room', 'biological': 'clinic', 'flammable': 'kitchen'}
DEFAULT_LABEL = {'object': 'medical_kit', 'hazard': 'high_voltage'}      # the booklet's examples
DEFAULT_SCENE = 'kitchen'
DEFAULT_POS = (1.02, 0.0)          # the cell ahead of the start room (its only way out)


def _cell_pos(cell):
    return [round(cell[0] * arena.CELL, 2), round(cell[1] * arena.CELL, 2)]


def guess_all(tasks, finds, group_id, skip=(), origin=(0.0, 0.0, 0.0), min_conf=0.6, guess_min_conf=0.2,
              default_pos=DEFAULT_POS):
    """Best-guess payloads for the tasks in `tasks` that are not in `skip` (the tasks with a real report:
    a guess must never replace one) and have no finding at `min_conf`. Returns (payload, info) like
    build_all, info['guess'] saying what the guess rests on, best first:
      'low confidence finding'  a matching finding at guess_min_conf..min_conf (build_all, lower bar)
      'seen in an unnamed room' an item of the right kind (and label) in a room cell whose scene type the
                                VLM was not sure of: its cell, scene from the task or PRIOR_SCENE
      'room of that scene'      no item: a room seen with the task's (or PRIOR_SCENE's) scene type
      'unnamed room'            no such room: a room cell whose scene type is not known
      'no room seen'            nothing: default_pos with the task's / prior scene
    A survivor guess avoids the cells reported for the tasks it excludes. A QR task is guessed only from
    a QR finding (no message, no valid report)."""
    open_ids = {t for t in tasks if t not in set(skip)}
    if not open_ids:
        return []
    # Only valid payloads count: one that fails validate() is never sent, so its task is still open
    # (e.g. an object task with no label whose finding's label is not a booklet word).
    real = {p['task_id']: p for p, i in build_all(tasks, finds, group_id, origin, min_conf) if not i['problems']}
    low = {p['task_id']: (p, i) for p, i in build_all(tasks, finds, group_id, origin, guess_min_conf)
           if not i['problems']}
    rooms = room_scenes(finds, guess_min_conf)                       # {cell: scene}, any confidence above the floor
    cells = {}                                                       # every room cell seen: {cell: best confidence}
    for f in finds:
        c = findings.cell_of(f.get('evidence'))
        if c is not None and f.get('confidence', 0.0) >= guess_min_conf:
            cells[c] = max(cells.get(c, 0.0), f['confidence'])
    unnamed = sorted((c for c in cells if c not in rooms), key=lambda c: -cells[c])
    out, chosen = [], dict(real)
    for tid in task_order(tasks):
        spec = tasks[tid]
        if tid not in open_ids or tid in real or not isinstance(spec, dict):
            continue
        kind = spec.get('task_type')
        if kind not in TASK_TYPES:
            continue
        if tid in low:
            p, info = low[tid]
            info = dict(info, guess='low confidence finding')
            out.append((p, info))
            chosen[tid] = p
            continue
        if kind == 'qr':
            continue
        avoid = {tuple(chosen[e]['pos']) for e in spec.get('exclude', [])
                 if e in chosen and chosen[e].get('pos') is not None}
        label = spec.get('label') or ''
        scene = spec.get('scene_type')
        free = lambda c: tuple(_cell_pos(c)) not in avoid           # noqa: E731
        cell, why, src = None, None, ''
        # an item of the right kind (and label) in a room cell with no known scene type
        items = [f for f in finds if f.get('kind') == kind and f.get('confidence', 0.0) >= guess_min_conf
                 and (not label or f.get('label') == label) and findings.cell_of(f.get('evidence')) is not None
                 and findings.cell_of(f['evidence']) not in rooms and free(findings.cell_of(f['evidence']))]
        if items:
            best = max(items, key=lambda f: f['confidence'])
            cell, why, src = findings.cell_of(best['evidence']), 'seen in an unnamed room', best['id']
            if kind in LABELS and not label and best.get('label') in LABELS[kind]:
                label = best['label']
        if kind in LABELS and not label:
            label = DEFAULT_LABEL[kind]
        want = scene or (PRIOR_SCENE.get(label) if kind in LABELS else None)
        if cell is None:
            same = [c for c, s in rooms.items() if (want is None or s == want) and free(c)]
            if same:
                cell = max(same, key=lambda c: cells.get(c, 0.0))
                why = 'room of that scene'
                want = want or rooms[cell]
        if cell is None:
            left = [c for c in unnamed if free(c)]
            if left:
                cell, why = left[0], 'unnamed room'
        scene = want or (rooms.get(cell) if cell is not None else None) or DEFAULT_SCENE
        pos = _cell_pos(cell) if cell is not None else [round(float(v), 2) for v in default_pos]
        why = why or 'no room seen'
        p = {'group_id': group_id, 'task_id': tid, 'task_type': kind, 'scene_type': scene,
             'label': label if kind in LABELS else '', 'pos': pos, 'message': ''}
        chosen[tid] = p
        out.append((p, {'task_id': tid, 'finding': src, 'confidence': 0.0, 'position_known': cell is not None,
                        'problems': validate(p), 'guess': why}))
    return out


ACCEPTED, REJECTED, ERROR = 'accepted', 'rejected', 'error'


def _reply_status(code, body):
    """The scoring server's verdict from an HTTP status and reply body (booklet v5: JSON
    {"status": "accepted" | "rejected", ..., "reason"}). ACCEPTED only when the body says so: a 2xx
    with any other body is ERROR (tried again), since we cannot tell it was recorded. A "rejected"
    body, or a 4xx other than 408 / 429, is REJECTED: the same payload would be rejected again."""
    try:
        status = json.loads(body).get('status')
    except (ValueError, AttributeError):
        status = None
    if status == ACCEPTED and 200 <= code < 300:
        return ACCEPTED
    if status == REJECTED or (400 <= code < 500 and code not in (408, 429)):
        return REJECTED
    return ERROR


def reply_reason(text):
    """The 'reason' of a rejection reply, else the reply text itself (for the log). post() puts
    'HTTP <code>: ' in front of an HTTP error's body (the real server rejects with HTTP 422)."""
    m = re.match(r'HTTP \d{3}: ', text) if isinstance(text, str) else None
    body = text[m.end():] if m else text
    try:
        return str(json.loads(body).get('reason') or text)
    except (ValueError, AttributeError, TypeError):
        return text


def report_event(p, info, status, text, t):
    """One send, for task_reporter's /task_reports topic (mission_monitor): the payload with the group ID
    cut to 'group##' (never the pin), how it went, and from the reply the reason / the practice
    evaluation and score. Plain JSON types only."""
    pub = dict(p, group_id=str(p.get('group_id', '')).split('_')[0])
    reply = None
    m = re.match(r'HTTP \d{3}: ', text) if isinstance(text, str) else None
    try:
        reply = json.loads(text[m.end():] if m else text) if text else None
    except (ValueError, TypeError):
        reply = None
    reply = reply if isinstance(reply, dict) else {}
    ev = {'t': round(float(t), 3), 'task_id': p.get('task_id'), 'payload': pub, 'status': status,
          'guess': info.get('guess') or '', 'finding': info.get('finding') or '',
          'confidence': round(float(info.get('confidence') or 0.0), 2)}
    if status == REJECTED:
        ev['reason'] = reply_reason(text)
    elif status == ERROR:
        ev['reason'] = (text or '')[:160]
    for k in ('mode', 'evaluation', 'score', 'max_score'):
        if k in reply:
            ev[k] = reply[k]
    return ev


def post(payload, url, timeout=3.0, urlopen=urllib.request.urlopen):
    """POST one payload; returns (status, text): status ACCEPTED, REJECTED (the server refused this
    payload; sending it again will not help) or ERROR (network, timeout, 5xx, or a reply we cannot
    read: try again). Never raises: the run must not stop for a network error."""
    try:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'}, method='POST')
        with urlopen(req, timeout=timeout) as r:
            text = r.read().decode(errors='replace')[:300]
            return _reply_status(r.status, text), text
    except urllib.error.HTTPError as e:               # 4xx / 5xx: the body may still be the verdict
        try:
            text = e.read().decode(errors='replace')[:300]
        except Exception:
            text = ''
        return _reply_status(e.code, text), f'HTTP {e.code}: {text}'
    except Exception as e:                            # URLError, timeout, ...: just a failed try
        return ERROR, f'{type(e).__name__}: {e}'


if __name__ == '__main__':                            # python3 -m lite3_course.report ~/tasks.json
    import sys
    try:
        with open(os.path.expanduser(sys.argv[1])) as f:
            clean, probs = check_tasks(json.load(f))
    except (IndexError, OSError, ValueError) as e:
        sys.exit(f'usage: python3 -m lite3_course.report <tasks.json>  ({e})')
    for level, text in probs:
        print(f'{level.upper():6s} {text}')
    print(json.dumps(clean, indent=1))
    sys.exit(1 if any(level == 'error' for level, _ in probs) else 0)
