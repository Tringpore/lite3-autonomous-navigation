#!/usr/bin/env python3
"""Remove small obstacle specks (people walking by, lidar noise) from a saved map_saver map.

  python3 clean_map.py ~/course_map_1.yaml [--max-px 3] [--out ~/course_map_1_clean]

Occupied blobs of at most --max-px pixels (8-connected; 3 px at 0.05 m = a 15 cm speck) become
free. Walls and real obstacles are bigger and stay. Writes <out>.pgm / <out>.yaml (default:
<name>_clean next to the input) and prints how many blobs it removed. Look at the result before
using it: a thin pole or table leg can be a small blob too.
"""
import argparse
import os

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('map_yaml')
    ap.add_argument('--max-px', type=int, default=3)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    meta = yaml.safe_load(open(a.map_yaml))
    img_path = os.path.join(os.path.dirname(os.path.abspath(a.map_yaml)), meta['image'])
    img = np.array(Image.open(img_path))
    occ = img < 50                                  # map_saver trinary: 0 occupied, 205 unknown, 254 free
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, lab, range(1, n + 1))
    small = np.isin(lab, np.nonzero(sizes <= a.max_px)[0] + 1)
    img[small] = 254
    out = a.out or os.path.splitext(os.path.abspath(a.map_yaml))[0] + '_clean'
    Image.fromarray(img).save(out + '.pgm')
    meta['image'] = os.path.basename(out) + '.pgm'
    with open(out + '.yaml', 'w') as f:
        yaml.safe_dump(meta, f, default_flow_style=None, sort_keys=False)
    print(f'removed {int((sizes <= a.max_px).sum())} of {n} blobs ({int(small.sum())} px): {out}.pgm / .yaml')


if __name__ == '__main__':
    main()
