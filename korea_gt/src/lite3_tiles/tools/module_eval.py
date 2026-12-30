#!/usr/bin/env python3
"""
Score module_replay.py's verdicts against module_labels.json.

  python3 module_eval.py REPLAY.jsonl [--lock 5] [--cover 0.5] [--dist 2.2] [--quiet]

Per verdict (cover >= --cover, distance <= --dist): kind accuracy on labelled tiles, and every
'ladder' verdict on a tile that is not the labelled ladder (all bags: the safety number).
Per bag, as the robot would: verdicts in time order through KindVotes; for each labelled tile the
kind it had when the robot first stood on it (or at the end of the bag), and whether a ladder had
its kind before that.
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from lite3_tiles.module_kind import KindResult, KindVotes, VoteParams  # noqa: E402


def labels():
    g = json.load(open(os.path.join(HERE, 'module_labels.json')))['groups']
    out = {}
    for grp in g.values():
        for b in grp['bags']:
            out[b] = {tuple(int(x) for x in k.split(',')): tuple(v)
                      for k, v in grp['tiles'].items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('replay')
    ap.add_argument('--need', type=int, default=5)
    ap.add_argument('--window', type=int, default=10)
    ap.add_argument('--cover', type=float, default=0.5)
    ap.add_argument('--dist', type=float, default=2.2)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    lab = labels()
    by_bag = collections.defaultdict(list)
    for line in open(a.replay):
        r = json.loads(line)
        by_bag[r['bag']].append(r)
    conf = collections.Counter()          # (true kind, verdict) over labelled tiles
    false_ladder = []                      # (bag, tile, t, dist, why)
    wrong_slots = collections.Counter()
    locks = collections.Counter()          # (true, locked) per labelled tile per bag
    late, early, bad_locks = [], [], []
    flips = collections.defaultdict(set)   # (bag, tile) -> every kind it was given
    for bag, rs in sorted(by_bag.items()):
        rs.sort(key=lambda r: r['t'])
        L = lab.get(bag, {})
        ladders = {t for t, v in L.items() if v[0] == 'ladder'}
        votes = KindVotes(VoteParams(window=a.window, need=a.need, min_cover=a.cover,
                                     max_dist=a.dist))
        lock_t, first_on, last_k = {}, {}, {}
        for r in rs:
            tile, robot = tuple(r['tile']), tuple(r['robot'])
            first_on.setdefault(robot, r['t'])
            ok = r['cover'] >= a.cover and r['dist'] <= a.dist
            if ok and r['kind'] == 'ladder' and tile not in ladders and (L or True):
                if not (L == {} and False):
                    false_ladder.append((bag, tile, r['t'], r['dist'], r['why'], bag in lab))
            if ok and tile in L:
                tk, ts = L[tile]
                conf[(tk, r['kind'])] += 1
                if tk == 'ladder' and r['kind'] == 'ladder' and r['slots'] != ts:
                    wrong_slots[bag] += 1
            if robot not in votes.frozen and robot in votes.kinds:
                lock_t.setdefault(robot, (r['t'], votes.kinds[robot], 0.0))
                votes.freeze(robot)
            if tile != robot and tile not in votes.frozen:
                res = KindResult(r['kind'], r['slots'], r['cover'])
                k = votes.add(tile, res, r['dist'])
                if k is not None:
                    flips[(bag, tile)].add(k)
                    last_k[tile] = (r['t'], k, r['dist'])
        for tile, v in last_k.items():
            lock_t.setdefault(tile, v)
        for tile, (t, k, d) in lock_t.items():
            truth = L.get(tile)
            if truth is not None:
                locks[(truth[0], k[0])] += 1
                if k != truth and not (truth[0] != 'ladder' and k[0] == truth[0]):
                    bad_locks.append((bag, tile, truth, k, t))
                if truth[0] == 'ladder':
                    (early if k == truth else late).append((bag, tile, t, first_on.get(tile), k))
            elif k[0] == 'ladder':
                bad_locks.append((bag, tile, None, k, t))
        for tile, truth in L.items():
            if truth[0] == 'ladder' and tile not in lock_t:
                locks[('ladder', 'none')] += 1
                late.append((bag, tile, None, first_on.get(tile), None))
    print('== verdicts on labelled tiles (true kind: verdict counts)')
    for tk in ('ladder', 'blocks', 'ramps', 'stairs', 'flat'):
        row = {vk: conf[(tk, vk)]
               for vk in ('ladder', 'blocks', 'ramps', 'stairs', 'flat', 'unsure')}
        tot = sum(row.values())
        if tot:
            print(f'  {tk:7s} n={tot:6d} '
                  + ' '.join(f'{k} {v / tot:5.1%}' for k, v in row.items()))
    print(f'== ladder verdicts with the wrong slot direction: {sum(wrong_slots.values())} '
          f'{dict(wrong_slots)}')
    lab_fl = [f for f in false_ladder if f[5]]
    print(f'== ladder verdicts on non-ladder tiles: {len(false_ladder)} '
          f'({len(lab_fl)} in labelled bags, {len({(f[0], f[1]) for f in false_ladder})} tiles)')
    seen = collections.Counter((f[0], f[1]) for f in false_ladder)
    for (b, t), n in seen.most_common(30 if not a.quiet else 10):
        ex = next(f for f in false_ladder if (f[0], f[1]) == (b, t))
        print(f'    {b} {t}: {n}x, first t={ex[2]} d={ex[3]} {ex[4]}')
    many = {k: v for k, v in flips.items() if len(v) > 1}
    print(f'== tiles whose kind changed while looking: {len(many)}')
    for k, v in sorted(many.items())[:15]:
        print('   ', k, sorted(v, key=str))
    print('== kind per labelled tile when the robot stepped on it (or at the end)')
    for k, v in sorted(locks.items()):
        print(f'  {k[0]:7s} -> {k[1]:7s} {v}')
    print(f'== wrong locks: {len(bad_locks)}')
    for x in bad_locks:
        print('   ', x)
    print('== ladders with the right kind and slots when stepped on (or at the end): '
          f'{len(early)}; '
          f'not: {len(late)}')
    for x in late:
        print('    not', x)


if __name__ == '__main__':
    main()
