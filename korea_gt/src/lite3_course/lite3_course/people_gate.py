"""When should a person detection fire a scene query? No ROS, so it can be tested on bag frames.

YOLO runs a few times a second. One stray detection should not wake the (slow, one-at-a-time) VLM,
and a person standing in view should not wake it every frame. The gate fires when `min_hits`
detections with confidence >= `conf` fall inside `window_s` seconds, then stays quiet for
`cooldown_s`. A different person (x_frac more than `new_x` away from the last fired one) after
`min_gap_s` may fire sooner than the cooldown.
"""
from collections import deque


class PersonGate:
    def __init__(self, conf=0.35, min_hits=2, window_s=2.0, cooldown_s=8.0, new_x=0.3, min_gap_s=3.0):
        self.conf, self.min_hits, self.window_s = conf, min_hits, window_s
        self.cooldown_s, self.new_x, self.min_gap_s = cooldown_s, new_x, min_gap_s
        self.hits = deque()          # (t, x_frac)
        self.last_t = None
        self.last_x = None

    def update(self, t, people):
        """people: list of (confidence, x_frac). Returns True when a scene query should be fired."""
        good = [(c, x) for c, x in people if c >= self.conf]
        if not good:
            self._trim(t)
            return False
        best = max(good)
        self.hits.append((t, best[1]))
        self._trim(t)
        if len(self.hits) < self.min_hits:
            return False
        since = None if self.last_t is None else t - self.last_t
        if since is not None and since < self.min_gap_s:
            return False
        if since is not None and since < self.cooldown_s and abs(best[1] - self.last_x) <= self.new_x:
            return False
        self.last_t, self.last_x = t, best[1]
        self.hits.clear()
        return True

    def _trim(self, t):
        while self.hits and t - self.hits[0][0] > self.window_s:
            self.hits.popleft()
