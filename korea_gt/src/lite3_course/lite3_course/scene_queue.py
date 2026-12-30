"""Which VLM query to send next, and when to stop asking (no ROS, no network: testable with a fake clock).

Every look becomes a job (photo + why + the robot's pose when the photo was taken) in a queue. One
worker sends one job at a time. The answer can arrive long after the photo, so the robot doesn't
wait for it; the pose travels with the job, so a late answer is still placed right.

Failures are told apart (classify):
  busy  the server refused with Retry-After (rate limit / another query of ours): wait that long,
        then try the same job again. Doesn't count as the server being down.
  down  timeout, no connection, 5xx, success: false: counts towards the circuit breaker; the job
        goes back in the queue (up to max_tries sends), not before retry_s, 2 x retry_s, 4 x ...
        after its last failure (19 Nov: a model error was retried 3 times within 0.8 s and the
        photo dropped; a few seconds' hiccup on the server must not lose a room's photo).
  bad   any other 4xx (e.g. image too big): our bug, retrying won't help: the job is dropped.
  retry the server answered, but with nothing we can use (prose such as "Sorry...", no JSON object,
        or no room_type; 22 Nov audit 4): the server is up, so the breaker is not touched, but the
        job goes back in the queue like a 'down' one. Before, this counted as a success and the
        photo was lost.

A room's centre photo (trigger view 'centre') gets centre_extra_tries more sends than the others:
it is the only photo that names the room, so losing it loses every report from that room (22 Nov).

Circuit breaker: after breaker_n 'down' in a row, stop sending for cooldowns[k] s (30, 60, 120, 120...).
Photos keep being queued meanwhile. When the cool-down ends, ONE job is sent as a probe: success
closes the breaker (k back to 0) and the queue drains; another 'down' opens it for the next, longer
cool-down. It never gives up for good: the server may only be down for a minute.

Order: newest job first (the latest view matters most to the mission controller), so a backlog
never delays a fresh look. The queue keeps at most max_queue jobs, dropping the oldest.
"""
from dataclasses import dataclass

OK, BUSY, DOWN, BAD, RETRY = 'ok', 'busy', 'down', 'bad', 'retry'


def classify(r):
    """A VLMClient.ask() result -> OK / BUSY / DOWN / BAD / RETRY."""
    if r.get('ok'):
        return OK
    if r.get('unreadable'):
        return RETRY
    if r.get('status') == 'busy' or r.get('retry_after') is not None or r.get('http') == 429:
        return BUSY
    code = r.get('http')
    if code is not None and 400 <= code < 500:
        return BAD
    return DOWN                                  # timeout, refused, 5xx, garbage


def usable(r):
    """A VLMClient.ask() result for the look-around prompt, or the same dict marked unreadable (-> RETRY)
    when the server answered but not with a scene: no JSON object ("Sorry, I can't..."), or JSON without
    room_type (22 Nov, audit 4: these counted as a success with an empty scene, and the photo was lost)."""
    data = r.get('data')
    if not r.get('ok') or (isinstance(data, dict) and 'room_type' in data):
        return r
    text = str(r.get('result') or '')[:80].replace('\n', ' ')
    return dict(r, ok=False, unreadable=True, error=f'unusable answer: {text!r}')


@dataclass
class Job:
    t: float                     # when the photo was taken
    reason: str
    jpeg: bytes
    pose: tuple = None           # (x, y, yaw) at the photo, as given by the trigger
    tries: int = 0
    name: str = ''
    not_before: float = 0.0      # not sent again before this (backing off after a failure)
    trigger: dict = None         # the trigger's other fields (room, room_xy, tile, view...), echoed


@dataclass
class Config:
    breaker_n: int = 3
    cooldowns: tuple = (30.0, 60.0, 120.0)
    busy_wait: float = 2.0       # s when busy without a Retry-After
    max_tries: int = 5           # sends per job before it is given up (was 3, with no back-off)
    retry_s: float = 2.0         # back-off after a job's first failure, doubled each time
    centre_extra_tries: int = 3  # more sends for a room's centre photo (it alone names the room)
    max_queue: int = 20


class SceneQueue:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()
        self.jobs = []               # oldest first; taken from the end
        self.down_run = 0            # 'down' results in a row
        self.trips = 0               # how many times the breaker has opened since the last success
        self.open_until = None       # breaker open until this time
        self.wait_until = 0.0        # busy: nothing before this time
        self.events = []             # (t, text)
        self.dropped = []            # (job, why)

    @property
    def state(self):
        return 'open' if self.open_until is not None else 'closed'

    def add(self, job, t):
        self.jobs.append(job)
        if len(self.jobs) > self.cfg.max_queue:
            old = self.jobs.pop(0)
            self.dropped.append((old, 'queue full'))
            self.events.append((t, f'queue full: dropped {old.name or old.reason}'))

    def next_job(self, t):
        """The job to send now, or None (nothing queued, waiting after busy, breaker cooling down)."""
        if not self.jobs or t < self.wait_until:
            return None
        if self.open_until is not None and t < self.open_until:
            return None
        for k in range(len(self.jobs) - 1, -1, -1):      # the newest one not backing off
            if self.jobs[k].not_before <= t:
                return self.jobs.pop(k)
        return None

    def done(self, job, r, t):
        """Report how a sent job went. Returns its outcome (OK / BUSY / DOWN / BAD / RETRY); a job
        that failed for good is in self.dropped."""
        c = self.cfg
        out = classify(r)
        job.tries += 1
        if out == OK:
            if self.open_until is not None or self.down_run:
                self.events.append((t, f'server answering again ({len(self.jobs)} queued)'))
            self.down_run, self.trips, self.open_until = 0, 0, None
            return out
        if out == BUSY:
            job.tries -= 1                               # a refusal isn't a failed try
            self.wait_until = t + (r.get('retry_after') or c.busy_wait)
            self.jobs.append(job)
            return out
        if out == BAD:
            self.dropped.append((job, r.get('error', 'bad request')))
            self.events.append((t, f'bad request, dropped (our bug?): {r.get("error")}'))
            return out
        if out == RETRY:                                 # the server is up; the answer was unusable
            if self.open_until is not None or self.down_run:
                self.events.append((t, f'server answering again ({len(self.jobs)} queued)'))
            self.down_run, self.trips, self.open_until = 0, 0, None
            self._again(job, t, r.get('error', 'unusable answer'))
            return out
        # DOWN
        self.down_run += 1
        self._again(job, t, None)
        probe_failed = self.open_until is not None
        if probe_failed or self.down_run >= c.breaker_n:
            cool = c.cooldowns[min(self.trips, len(c.cooldowns) - 1)]
            self.trips += 1
            self.open_until = t + cool
            self.events.append((t, f'server down ({r.get("error")}): no queries for {cool:.0f} s, '
                                   f'{len(self.jobs)} photo(s) kept'))
        return out

    def tries_for(self, job):
        """How many sends this job gets: a room's centre photo gets centre_extra_tries more."""
        extra = self.cfg.centre_extra_tries if (job.trigger or {}).get('view') == 'centre' else 0
        return self.cfg.max_tries + extra

    def _again(self, job, t, why):
        """Back in the queue after a failed send (backing off), or dropped after its last try."""
        if job.tries < self.tries_for(job):
            job.not_before = t + self.cfg.retry_s * 2 ** (job.tries - 1)
            self.jobs.append(job)
        else:
            self.dropped.append((job, f'{job.tries} tries failed' + (f' ({why})' if why else '')))
