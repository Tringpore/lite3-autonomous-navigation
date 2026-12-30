"""
Figure for README_tiles.md: tiles_test vs the trial merge with terrain_tuning (14 Nov campaign).

python3 tools/plot_overnight.py <results dir> <out.png>

<results dir> holds sim_<variant>/results.jsonl from tools/sim_random.py. Seeds 0-99, stairs on
every course, explore and goal. A run is OK when it finishes (EXPLORED / ARRIVED) with no wall
contact and no terrain node abort. The merge counts wall contact with a 0.610 m body, tiles_test
with 0.548 m; scoring tiles_test at 0.610 m (LITE3_CONTACT_LENGTH=0.61) gave the same numbers.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = [   # (results folder, label, colour: default palette slots 1-4, fixed order)
    ('sim_base_stairs', 'tiles_test (ours)', '#2a78d6'),
    ('sim_merge_off_nododge', 'merge, sideways off, step-round off', '#eb6834'),
    ('sim_merge_off', 'merge, sideways off', '#1baf7a'),
    ('sim_merge_auto', 'merge, sideways auto', '#eda100'),
]
MODES = ['explore', 'goal']
SEEDS = range(100)


def load(path):
    rs = [json.loads(ln) for ln in open(os.path.join(path, 'results.jsonl'))]
    return [r for r in rs if r['seed'] in SEEDS]


def main(res, out):
    data = {name: load(os.path.join(res, name)) for name, _, _ in VARIANTS}
    panels = [('Runs OK (of 100)', lambda r: r['ok']),
              ('Runs with wall contact (of 100)', lambda r: r['contact'] > 0),
              ('Terrain node aborts (of 100)', lambda r: r['aborted'])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    w = 0.2
    for ax, (title, f) in zip(axes, panels):
        for i, (name, label, col) in enumerate(VARIANTS):
            vals = [sum(1 for r in data[name] if r['mode'] == m and f(r)) for m in MODES]
            xs = [k + (i - 1.5) * (w + 0.02) for k in range(len(MODES))]
            bars = ax.bar(xs, vals, w, color=col, label=label, zorder=2)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v), ha='center',
                        fontsize=8, color='#333333')
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_xticks(range(len(MODES)))
        ax.set_xticklabels(MODES)
        ax.set_ylim(0, 105)
        ax.set_xlim(-0.6, len(MODES) - 0.4)
        ax.grid(axis='y', color='#e5e5e5', zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.spines['left'].set_color('#999999')
        ax.spines['bottom'].set_color('#999999')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=9, frameon=False, loc='lower center', ncol=4)
    fig.suptitle('Random courses with stairs (simulator, seeds 0-99): tiles_test vs the trial '
                 'merge with terrain_tuning', fontsize=10, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=130)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
