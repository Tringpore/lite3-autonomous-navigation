#!/usr/bin/env python3
"""
Score module_kind on module_cache.py's patches, before / after: kinds per view and per tile.

  python3 stairs_eval.py CACHE_DIR [--ref OLD_module_kind.py] [--dist 2.2] [--cover 0.5]
                         [--bags tiles_V] [--examples N] [--jobs 6]

Labels: module_labels.json (lab bags) and module_labels_v.json (the V runs: also 'lowflat' and
'room', a room's floor with its props). Each patch is classified as the robot does
(ModuleMap.update: mask_patch for the modules, stairs_mask for the stairs' shape, the robot's
side for the stairs' direction); --ref classifies them with another module_kind.py as well
(e.g. `git show ladder_arc:korea_gt/src/lite3_tiles/lite3_tiles/module_kind.py > old.py`).

Per view (distance <= --dist; every cached view, >= 20 % seen unmasked): the verdicts per true
kind ('low cover' = cover < --cover, a verdict the votes skip), 'stairs' precision (stairs
verdicts the votes count on the stairs tile / on any labelled tile) and recall (/ views of the
stairs tile >= --cover seen unmasked), stairs verdicts on unlabelled tiles; per bag through
KindVotes (as module_eval.py): each labelled tile's kind when the robot first stood on it, or
at the end of the bag. CACHE_DIR: module_cache.py's (~3 min for the 157 bags in ~/bags).
"""
import argparse
import collections
import glob
import importlib.util
import json
import multiprocessing
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from lite3_tiles import module_kind as NEW  # noqa: E402, I100

KINDS = ('ladder', 'blocks', 'ramps', 'stairs', 'flat', 'unsure', 'low cover')
TRUTHS = ('ladder', 'blocks', 'ramps', 'stairs', 'flat', 'lowflat', 'room')


def labels():
    out = {}
    for fn in ('module_labels.json', 'module_labels_v.json'):
        for grp in json.load(open(os.path.join(HERE, fn)))['groups'].values():
            for b in grp['bags']:
                out[b] = {tuple(int(x) for x in k.split(',')): v[0]
                          for k, v in grp['tiles'].items()}
    return out


def load_module(path):
    spec = importlib.util.spec_from_file_location('ref_module_kind', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def verdict(mk, raw, feet, toward):
    p = mk.KindParams()
    patch = mk.mask_patch(raw, feet, p)
    if hasattr(mk, 'stairs_mask'):
        return mk.classify(patch, p, stairs=mk.stairs_mask(raw, feet, p), toward=toward)
    return mk.classify(patch, p)


MODS = []


def classify_bag(fn):
    """Classify one bag's cached patches: {module name: [(rec, KindResult)]}, in time order."""
    z = np.load(fn)
    out = {name: [] for name, _ in MODS}
    if not len(z['feet']):
        return out
    recs = [json.loads(s) for s in str(z['meta']).split('\n')]
    for i in sorted(range(len(recs)), key=lambda i: recs[i]['t']):
        rec, raw, feet = recs[i], z['patch'][i].astype(np.float64), float(z['feet'][i])
        rec['seen'] = float(np.isfinite(raw).mean())
        for name, mk in MODS:
            r = verdict(mk, raw, feet, rec.get('toward'))      # (the same views for both)
            out[name].append((rec, NEW.KindResult(r.kind, r.slots, r.cover, r.why)))
    return out


def score(views, lab, a, name):
    """Print the tables for one module's views ([(rec, KindResult)], in time order per bag)."""
    conf = collections.Counter()
    st_lab, st_true, st_unlab, st_unlab_bags = 0, 0, collections.Counter(), collections.Counter()
    stairs_views = 0
    locks = collections.Counter()
    lockex = collections.defaultdict(list)
    by_bag = collections.defaultdict(list)
    for rec, r in views:
        by_bag[rec['bag']].append((rec, r))
    for bag, rs in sorted(by_bag.items()):
        L = lab.get(bag, {})
        votes = NEW.KindVotes(NEW.VoteParams(min_cover=a.cover, max_dist=a.dist))
        lockd = {}
        for rec, r in rs:
            tile, robot = tuple(rec['tile']), tuple(rec['robot'])
            if robot not in votes.frozen:
                lockd.setdefault(robot, votes.kinds[robot][0] if robot in votes.kinds
                                 else 'none')
                votes.freeze(robot)
            if rec['dist'] > a.dist:
                continue
            counted = r.kind != 'unsure' and r.cover >= a.cover
            v = r.kind if r.cover >= a.cover else 'low cover'
            if tile in L:
                conf[(L[tile], v)] += 1
                if L[tile] == 'stairs' and rec['seen'] >= a.cover:
                    stairs_views += 1
                if counted and r.kind == 'stairs':
                    st_lab += 1
                    st_true += L[tile] == 'stairs'
            elif counted and r.kind == 'stairs':
                (st_unlab if L else st_unlab_bags)[bag] += 1
            if tile != robot and tile not in votes.frozen:
                votes.add(tile, r, rec['dist'])
        end = dict(votes.kinds)
        for t, truth in L.items():
            k = lockd[t] if t in lockd else 'end:' + (end[t][0] if t in end else 'none')
            locks[(truth, k)] += 1
            lockex[(truth, k)].append(bag.replace('tiles_', ''))
    print(f'==== {name}')
    print(f'verdicts per view (distance <= {a.dist}; low cover < {a.cover})')
    print('  ' + ' ' * 17 + ' '.join(f'{k:>9s}' for k in KINDS))
    for tk in TRUTHS:
        row = [conf[(tk, k)] for k in KINDS]
        n = sum(row)
        if n:
            print(f'  {tk:8s} n={n:6d} ' + ' '.join(f'{x / n:9.1%}' for x in row))
    prec = st_true / st_lab if st_lab else float('nan')
    rec_ = st_true / stairs_views if stairs_views else float('nan')
    print(f"'stairs' verdicts counted on labelled tiles: {st_lab}, on the stairs {st_true}: "
          f'precision {prec:.1%}; recall {st_true}/{stairs_views} views of the stairs '
          f'(>= {a.cover:.0%} seen) = {rec_:.1%}')
    print(f"'stairs' on unlabelled tiles of labelled bags: {sum(st_unlab.values())} "
          f'{dict(st_unlab.most_common(8))}')
    print(f"'stairs' in unlabelled bags: {sum(st_unlab_bags.values())} "
          f'{dict(st_unlab_bags.most_common(8))}')
    print('kind per labelled tile when first stood on (or end:<kind>)')
    for k in sorted(locks):
        print(f'  {k[0]:8s} -> {k[1]:12s} {locks[k]:3d}  {" ".join(lockex[k][:10])}')
    return conf, locks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache')
    ap.add_argument('--ref')
    ap.add_argument('--dist', type=float, default=2.2)
    ap.add_argument('--cover', type=float, default=0.5)
    ap.add_argument('--bags', default='', help='only bags whose name starts with this')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--examples', type=int, default=0,
                    help='print this many views that changed kind, per (before, after)')
    a = ap.parse_args()
    lab = labels()
    mods = [('after (this module_kind)', NEW)]
    if a.ref:
        mods.insert(0, ('before (' + os.path.basename(a.ref) + ')', load_module(a.ref)))
    global MODS
    MODS = mods
    fns = [fn for fn in sorted(glob.glob(os.path.join(a.cache, '*.npz')))
           if os.path.basename(fn).startswith(a.bags)]
    res = {name: [] for name, _ in mods}
    with multiprocessing.Pool(a.jobs) as pool:
        for out in pool.imap(classify_bag, fns):
            for name, _ in mods:
                res[name] += out[name]
    for name, _ in mods:
        score(res[name], lab, a, name)
    if a.ref and a.examples:
        before = {(rec['bag'], rec['t'], tuple(rec['tile'])): r for rec, r in res[mods[0][0]]}
        ch = collections.defaultdict(list)
        for rec, r in res[mods[1][0]]:
            b = before.get((rec['bag'], rec['t'], tuple(rec['tile'])))
            if b is not None and b.kind != r.kind and rec['dist'] <= a.dist:
                truth = lab.get(rec['bag'], {}).get(tuple(rec['tile']), '?')
                ch[(truth, b.kind, r.kind)].append((rec, b, r))
        print('==== views that changed kind (truth, before -> after): count')
        for k, v in sorted(ch.items(), key=lambda x: -len(x[1])):
            print(f'  {k}: {len(v)}')
            for rec, b, r in v[:a.examples]:
                print(f"      {rec['bag']} t={rec['t']} {rec['tile']} d={rec['dist']} "
                      f'{b.why[:40]} -> {r.why[:60]}')


if __name__ == '__main__':
    main()
