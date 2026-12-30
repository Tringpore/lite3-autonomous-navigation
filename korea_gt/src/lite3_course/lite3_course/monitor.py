"""What mission_monitor shows, without ROS (testable anywhere): the scene-understanding queries (each
/scene/trigger -> its photo -> the VLM's answer) and the mission tasks sent to the scoring server
(task_reporter's /task_reports: the latest per task is the one that counts).

Every input is a parsed JSON dict from the topic; anything malformed is counted and ignored, never raised.
Each on_* returns the event to log (a dict with 'kind' and 't'), or None.
"""
import time

OK_MARK = {True: 'ok', False: 'NO'}


def _fmt_t(t):
    return time.strftime('%H:%M:%S', time.localtime(t)) if isinstance(t, (int, float)) and t > 0 else '--:--:--'


def _room(tr):
    """'room (i, j) view' from a trigger dict, '' if none."""
    if not isinstance(tr, dict) or tr.get('room') is None:
        return ''
    room = tr.get('room')
    try:
        r = f'room ({int(room[0])}, {int(room[1])})'
    except (TypeError, ValueError, IndexError):
        r = f'room {room}'
    return r + (f' {tr["view"]}' if tr.get('view') else '')


class Query:
    """One photo for the VLM, keyed by its image name once queued."""
    __slots__ = ('t_trigger', 't_done', 'reason', 'room', 'image', 'state', 'summary')

    def __init__(self, t, reason, room):
        self.t_trigger, self.t_done, self.reason, self.room = t, None, reason, room
        self.image, self.state, self.summary = '', 'sent', ''


class MonitorState:
    def __init__(self, tasks=None, keep=12):
        self.tasks = dict(tasks) if isinstance(tasks, dict) else {}
        self.keep = keep
        self.queries = []                 # Query, oldest first
        self.by_image = {}                # image name -> Query
        self.counts = {'triggers': 0, 'queued': 0, 'answered': 0, 'no_image': 0, 'dropped': 0, 'other': 0}
        self.qr = []                      # (t, text, room)
        self.reports = {}                 # task_id -> the latest /task_reports event (any outcome)
        self.counted = {}                 # task_id -> the latest accepted (or dry-run) one: what the server counts
        self.n_reports = 0
        self.bad = 0                      # malformed inputs ignored

    # ---- inputs
    def on_trigger(self, d, t=None):
        t = time.time() if t is None else t
        if not isinstance(d, dict):
            self.bad += 1
            return None
        self.counts['triggers'] += 1
        extra = {k: v for k, v in d.items() if k not in ('reason', 'pose')}
        q = Query(t, str(d.get('reason') or 'manual'), _room(extra))
        self.queries.append(q)
        return {'kind': 'trigger', 't': t, 'reason': q.reason, 'room': q.room}

    def _match(self, d):
        """The Query a /scene/result belongs to: by image name, else the oldest still waiting for a photo
        with the same room (a no_image has no image name)."""
        img = d.get('image')
        if img and img in self.by_image:
            return self.by_image[img]
        room = _room(d.get('trigger'))
        for q in self.queries:
            if q.state == 'sent' and q.room == room:
                return q
        return None

    def on_result(self, d, t=None):
        t = time.time() if t is None else t
        if not isinstance(d, dict):
            self.bad += 1
            return None
        q = self._match(d)
        if q is None:                     # a result for a trigger sent before the monitor started
            q = Query(t, str(d.get('reason') or '?'), _room(d.get('trigger')))
            self.queries.append(q)
        status = d.get('status')
        ev = {'kind': 'result', 't': t, 'room': q.room, 'reason': q.reason}
        if status == 'queued':
            q.state, q.image = 'waiting', str(d.get('image') or '')
            if q.image:
                self.by_image[q.image] = q
            self.counts['queued'] += 1
            ev.update(status='queued', image=q.image, queue=d.get('queued'), breaker=d.get('breaker'))
        elif d.get('ok') is True:
            sc = d.get('scene') if isinstance(d.get('scene'), dict) else {}
            surv = sc.get('survivors') if isinstance(sc.get('survivors'), list) else []
            objs = [o.get('label') for o in (sc.get('objects') or []) if isinstance(o, dict) and o.get('label')]
            hz = sc.get('hazard') if isinstance(sc.get('hazard'), dict) else None
            try:
                conf = float(sc.get('confidence') or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            parts = [f'{sc.get("room_type") or "?"} {conf:.2f}']
            if surv:
                parts.append(f'{len(surv)} survivor(s)')
            if hz:
                parts.append(f'hazard {hz.get("type")}')
            if objs:
                parts.append('objects ' + ','.join(sorted(set(map(str, objs)))))
            if sc.get('qr_code_visible'):
                parts.append('QR visible')
            if d.get('seconds') is not None:
                parts.append(f'{d.get("seconds")} s')
            q.state, q.t_done, q.summary = 'answered', t, ', '.join(parts)
            self.counts['answered'] += 1
            ev.update(status='answered', summary=q.summary, image=str(d.get('image') or q.image),
                      seconds=d.get('seconds'), late_s=d.get('late_s'))
        elif status in ('no_image', 'dropped'):
            q.state, q.t_done = status, t
            q.summary = str(d.get('error') or ('no camera frame' if status == 'no_image' else ''))
            self.counts[status] += 1
            ev.update(status=status, error=q.summary)
        else:
            q.state, q.t_done, q.summary = str(status or 'failed'), t, str(d.get('error') or '')
            self.counts['other'] += 1
            ev.update(status=q.state, error=q.summary)
        return ev

    def on_qr(self, d, t=None):
        t = time.time() if t is None else t
        if not isinstance(d, dict) or not d.get('text'):
            self.bad += 1
            return None
        room = _room(d.get('trigger'))
        self.qr.append((t, str(d['text']), room))
        return {'kind': 'qr', 't': t, 'text': str(d['text']), 'room': room, 'source': d.get('source')}

    def on_report(self, d, t=None):
        t = time.time() if t is None else t
        if not isinstance(d, dict) or not d.get('task_id'):
            self.bad += 1
            return None
        d = dict(d)
        d.setdefault('t', t)
        p = d.get('payload') if isinstance(d.get('payload'), dict) else {}
        d['payload'] = dict(p, group_id=str(p.get('group_id', '')).split('_')[0])   # never a pin
        self.reports[str(d['task_id'])] = d
        if d.get('status') in ('accepted', 'dry run'):     # a rejected / unrecorded one replaces nothing
            self.counted[str(d['task_id'])] = d
        self.n_reports += 1
        return dict(d, kind='report')

    # ---- output
    def waiting(self):
        return [q for q in self.queries if q.state in ('sent', 'waiting')]

    def render(self, now=None, width=140):
        now = time.time() if now is None else now
        c = self.counts
        out = [f'SCENE QUERIES  triggers {c["triggers"]} | photos {c["queued"]} | answered {c["answered"]} | '
               f'waiting {len(self.waiting())} | no_image {c["no_image"]} | dropped {c["dropped"]}'
               + (f' | other {c["other"]}' if c['other'] else '')]
        for q in self.queries[-self.keep:]:
            what = q.room or q.reason
            if q.state in ('sent', 'waiting'):
                tail = f'{q.state}, {now - q.t_trigger:.0f} s'
            else:
                tail = f'{q.state}: {q.summary}' if q.summary else q.state
            out.append(f'  {_fmt_t(q.t_trigger)}  {what:<22} {tail}'[:width])
        if self.qr:
            out.append('QR CODES  ' + '; '.join(f'{text!r}' + (f' ({room})' if room else '')
                                                 for _, text, room in self.qr[-6:])[:width - 10])
        out.append('')
        out.append(f'MISSION TASKS  {self.n_reports} sends; per task the latest accepted one (what counts)')
        ids = sorted(set(self.tasks) | set(self.reports))
        for tid in ids:
            last = self.reports.get(tid)
            d = self.counted.get(tid) or last
            if d is None:
                spec = self.tasks.get(tid)
                kind = spec.get('task_type', '?') if isinstance(spec, dict) else '?'
                out.append(f'  {tid}  {kind:<8} not sent yet')
                continue
            p = d.get('payload') or {}
            what = ' '.join(str(x) for x in (p.get('label'), p.get('scene_type')) if x)
            if p.get('task_type') == 'qr':
                what = repr(p.get('message', ''))
            pos = p.get('pos')
            status = str(d.get('status', '?')).upper()
            line = f'  {tid}  {str(p.get("task_type", "?")):<8} {what:<26} {str(pos):<14} {status}'
            if d.get('guess'):
                line += f' GUESS({d["guess"]})'
            if d.get('reason'):
                line += f' {d["reason"]}'
            ev = d.get('evaluation')
            if isinstance(ev, dict):
                line += '  ' + ' '.join(f'{k}:{OK_MARK.get(v, v)}' for k, v in ev.items())
            if d.get('score') is not None:
                line += f'  {d.get("score")}/{d.get("max_score", "?")}'
            line += f'  ({_fmt_t(d.get("t"))})'
            if last is not d and last is not None:     # a later try that did not replace it
                line += f'  [last try {str(last.get("status", "?")).upper()}'
                line += f': {last["reason"]}]' if last.get('reason') else ']'
            out.append(line[:width + 40])
        if not ids:
            out.append('  (no tasks file given, nothing sent yet)')
        if self.bad:
            out.append(f'({self.bad} malformed messages ignored)')
        return out
