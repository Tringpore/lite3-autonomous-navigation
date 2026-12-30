#!/usr/bin/env python3
"""
Save the unmasked tile patches module_replay.py would classify, one npz per bag.

  python3 module_cache.py OUT_DIR BAG [BAG ...] [--every 2]

OUT_DIR/<bag>.npz: patch (N, 18, 18) float32, the tile's heights unmasked; feet (N,) the feet
height (odom z - stand height); meta, one JSON line per patch (module_replay.views' record).
stairs_eval.py classifies them again with any KindParams / module_kind.py in seconds.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from module_replay import views  # noqa: E402, I100


def cache(bag, out_dir, every=2):
    name = bag.rstrip('/').split('/')[-1]
    recs, pts, feet = [], [], []
    for rec, pt, f in views(bag, every):
        recs.append(json.dumps(rec))
        pts.append(pt.astype(np.float32))
        feet.append(f)
    np.savez_compressed(os.path.join(out_dir, name + '.npz'),
                        patch=np.array(pts, np.float32).reshape(-1, 18, 18),
                        feet=np.array(feet, np.float64), meta='\n'.join(recs))
    return len(recs)


if __name__ == '__main__':
    args = sys.argv[1:]
    every = 2
    if '--every' in args:
        i = args.index('--every')
        every = int(args[i + 1])
        del args[i:i + 2]
    out_dir, bags = args[0], args[1:]
    os.makedirs(out_dir, exist_ok=True)
    for b in bags:
        try:
            print(f'{b}: {cache(b, out_dir, every)} patches', file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'{b}: ERROR {type(e).__name__}: {e}', file=sys.stderr, flush=True)
