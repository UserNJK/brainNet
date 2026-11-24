"""make_fig.py - fig_readout.png from stats.json (accuracy per condition, per task)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
COND = ['A', 'B', 'C', 'D', 'E']
LABEL = {'A': 'A\npixels', 'B': 'B\ntrained\nreadout', 'C': 'C\nuntrained\nreadout',
         'D': 'D\nrule\n(native)', 'E': 'E\nshuffled\nlabels'}
TITLE = {'T0': 'T0  sanity (1 pixel)', 'T1': 'T1  XOR (2 pixels)', 'T2': 'T2  row-count (3x3)'}
INK, MUTED, POINT = '#1f1f1f', '#8a8a8a', '#2a6fdb'


def main():
    S = json.load(open(os.path.join(HERE, 'stats.json')))
    tasks = [t for t in ('T0', 'T1', 'T2') if t in S]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tasks):
        tab, ch = S[t]['table'], S[t]['chance']
        x = np.arange(len(COND))
        rng = np.random.default_rng(0)
        pts = {c: np.array(tab[c]['per_seed']) for c in COND}
        jit = {c: rng.uniform(-0.12, 0.12, len(pts[c])) for c in COND}
        # pairing lines for the key contrast B -> D (same seed)
        for s in range(len(pts['B'])):
            ax.plot([1 + jit['B'][s], 3 + jit['D'][s]], [pts['B'][s], pts['D'][s]],
                    color=MUTED, lw=0.6, alpha=0.35, zorder=1)
        for i, c in enumerate(COND):
            ax.scatter(i + jit[c], pts[c], s=22, color=POINT, alpha=0.75,
                       edgecolor='white', linewidth=0.6, zorder=3)
            m, sd = tab[c]['mean'], tab[c]['sd']
            ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=2, zorder=4)
            ax.plot([i, i], [m - sd, m + sd], color=INK, lw=1, zorder=4)
            ax.text(i, 1.065, f'{m:.2f}', ha='center', va='bottom', fontsize=8.5, color=INK)
        ax.axhline(ch, color=MUTED, ls='--', lw=1, zorder=0)
        ax.text(-0.55, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top',
                fontsize=8, color=MUTED)
        ax.set_xticks(x); ax.set_xticklabels([LABEL[c] for c in COND], fontsize=8.5)
        ax.set_title(TITLE[t], fontsize=10.5, color=INK, pad=18, loc='left')
        ax.set_ylim(0, 1.06); ax.set_xlim(-0.6, len(COND) - 0.4)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.spines['left'].set_color(MUTED); ax.spines['bottom'].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=8.5)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6, zorder=0)
    axes[0].set_ylabel('held-out accuracy', fontsize=9.5, color=INK)
    fig.text(0.01, 0.005, 'Dots: 8 seeds. Bar: mean, whisker: ±1 SD (ddof=1). Grey lines pair B and D '
             'by seed.\nB, C, E: logistic regression on stimulus-window spike counts of all '
             'non-input neurons. E: mean over 100 label shuffles.',
             fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_readout.png'), dpi=160)


if __name__ == '__main__':
    main()
