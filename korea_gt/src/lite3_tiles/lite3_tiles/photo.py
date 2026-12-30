"""
PhotoStop: hold the robot still for a photo, on a flat tile, between two steps (14 Nov).

The scene teammate's node takes a photo on /scene/trigger and wants the robot still for about
1 s (TEAM_INTERFACES.md 3.2). The behaviour tree (lite3_bt PhotosOnNewTiles) decides when it
wants one and sends "photo ID S" on /tile_executor/command; the executor decides where:

  - only between two steps (no routine running): never in the middle of a WALK / TURN, a
    module crossing or the stairs;
  - only on a flat tile, with the terrain node out of its rugged states: never a stop on a
    module (14 Nov, the user: looks only from flat tiles);
  - the hold is zero speed for S seconds (at most max_s), then the mission goes on as before.

A request that meets a module or stairs tile at the next step boundary is 'skipped'; one that
finds no step boundary within wait_s (a long crossing) is 'expired'. Either way the tree asks
again on a later tile. ~/status carries photo_id, photo_state (waiting / holding / done /
skipped / expired / cancelled) and photo_tile, so the tree triggers the camera while
'holding' and remembers the tile.
"""

from typing import Optional, Tuple

RUGGED = ('SWITCH_TO_RUGGED', 'CROSSING', 'EXIT_CONFIRM', 'RUGGED_HOLD')


def photo_kind(tm, tile) -> str:
    """
    Return the tile's kind for a photo: 'flat' if the map or module_kind says flat.

    16 Nov B1: course 2's low tile before the stairs reads 'uneven' on the map but module_kind
    identifies it flat (the executor goes to the flat gait there); the start tile is flat
    (TileMap.stood_flat).
    """
    kind = tm.tile(tile).kind
    m = tm.module(tile) if hasattr(tm, 'module') else None
    if kind == 'uneven' and m is not None and m[0] == 'flat':
        return 'flat'
    return kind


class PhotoStop:
    """One photo request at a time: waiting -> holding -> done (or skipped / expired)."""

    def __init__(self, max_s: float = 3.0, wait_s: float = 20.0):
        self.max_s, self.wait_s = max_s, wait_s
        self.id = 0
        self.state = ''
        self.s = 0.0
        self.asked = 0.0
        self.since = 0.0
        self.tile: Optional[Tuple[int, int]] = None
        self.why = ''

    def request(self, pid: int, s: float, t: float):
        """Take "photo ID S": a new request replaces one not yet holding."""
        if self.state == 'holding':
            return False
        self.id, self.s, self.asked = pid, max(0.2, min(self.max_s, s)), t
        self.state, self.tile, self.why = 'waiting', None, ''
        return True

    def cancel(self):
        if self.state in ('waiting', 'holding'):
            self.state = 'cancelled'

    def gate(self, t: float, between_steps: bool, kind: str, node_state: Optional[str],
             climbing: bool, tile: Tuple[int, int]) -> bool:
        """Return True while the robot must stand still for the photo (zero speed)."""
        if self.state == 'holding':
            if t - self.since < self.s:
                return True
            self.state = 'done'
            return False
        if self.state != 'waiting':
            return False
        if t - self.asked > self.wait_s:
            self.state, self.why = 'expired', f'no step boundary within {self.wait_s:.0f} s'
            return False
        if not between_steps or climbing:
            return False
        if kind != 'flat':
            self.state, self.tile = 'skipped', tuple(tile)
            self.why = f'{kind} tile'
            return False
        if node_state in RUGGED:
            # 16 Nov B1: a flat tile the terrain node is still crossing (course 2's low tile,
            # on its way to FLAT): wait for the next step boundary instead of skipping.
            return False
        self.state, self.since, self.tile = 'holding', t, tuple(tile)
        return True

    def fields(self) -> dict:
        """Return the photo part of ~/status, flat values only for the tree's JSON reader."""
        return {'photo_id': self.id, 'photo_state': self.state,
                'photo_tile': list(self.tile) if self.tile is not None else None}
