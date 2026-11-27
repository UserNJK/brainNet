"""make_figs.py - fig_endpoint.png and fig_curves.png from stats.json / curves.csv."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = '#1f1f1f', '#8a8a8a', '#e6e6e6'
# Entities keep the colours of the earlier figures (O1r blue, G1 orange, O3r aqua, G3 magenta,
# E0 green). New: G5 violet (slot 7), E1 yellow (slot 4); the control G6 is neutral grey.
# validate_palette.js (light, order G5 E1 O1r G1 O3r G3 E0): all checks pass; CVD and contrast
# WARN -> every series is direct-labelled (x tick labels / line-end labels).
COL = {'G5': '#6250d6', 'E1': '#eda100', 'G6': '#8a8a8a', 'O1r': '#2a78d6', 'G1': '#eb6834',
       'O3r': '#1baf7a', 'G3': '#e87ba4', 'E0': '#008300'}
ORDER = ['G5', 'E1', 'G6', 'O1r', 'G1', 'O3r', 'G3', 'E0']
NAME = {'G5': 'G5\ngated +\nε-greedy', 'E1': 'E1\nungated +\nε-greedy',
        'G6': 'G6\nG5 with\nshuffled labels', 'O1r': 'O1r\npaper rule',
        'G1': 'G1\ngated,\nno exploration', 'O3r': 'O3r\nlocal\nperceptron',
        'G3': 'G3\ngated +\nsoftmax τ=2', 'E0': 'E0\nungated +\nsoftmax τ=2'}
SHORT = {'G5': 'G5 gated + ε-greedy', 'E1': 'E1 ungated + ε-greedy',
         'G6': 'G6 shuffled labels (control)', 'O1r': 'O1r paper rule (ref.)',
         'G1': 'G1 gated, deterministic (ref.)', 'O3r': 'O3r local perceptron (ref.)',
         'G3': 'G3 gated + softmax τ=2 (ref.)'}


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis='y', color=GRID, lw=0.6, zorder=0)


def endpoint(S):
    T, ch = S['table'], S['chance']
    os_ = np.array(T['O_start']['per_seed'])
    off = np.linspace(-0.27, 0.27, len(os_))
    order = [c for c in ORDER if c in T]
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    for i, c in enumerate(order):
        v = np.array(T[c]['per_seed'])
        for s in range(len(v)):
            x = i + off[s]
            ax.plot([x, x], [os_[s], v[s]], color=MUTED, lw=0.7, alpha=0.6, zorder=2)
            ax.scatter(x, os_[s], s=16, facecolor='white', edgecolor=MUTED, lw=0.9, zorder=3)
            ax.scatter(x, v[s], s=28, color=COL[c], edgecolor='white', lw=0.6, zorder=4)
        m, sdv = T[c]['mean'], T[c]['sd']
        ax.plot([i - 0.33, i + 0.33], [m, m], color=INK, lw=2, zorder=5)
        ax.plot([i + 0.36, i + 0.36], [m - sdv, m + sdv], color=INK, lw=1, zorder=5)
        ax.text(i, 1.035, f'{m:.2f}', ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.axvline(2.5, color=GRID, lw=1, zorder=0)
    ax.axhline(ch, color=MUTED, ls='--', lw=1, zorder=0)
    ax.text(-0.55, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top', fontsize=8, color=MUTED,
            bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.85), zorder=6)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([NAME[c] for c in order], fontsize=7.8)
    ax.set_xlim(-0.6, len(order) - 0.4); ax.set_ylim(0, 1.03)
    ax.set_ylabel('held-out accuracy (deterministic WTA decision)', fontsize=9.5, color=INK)
    ax.set_title(f'T2 row-count, only R→M learns (ε = {S["epsilon"][0]:g})', fontsize=10.5,
                 color=INK, loc='left', pad=16)
    style(ax)
    fig.text(0.01, 0.005,
             'Filled dot: a seed\'s endpoint; hollow dot joined to it: the same seed\'s O_start '
             '(starting network). Bar: mean, whisker: ±1 SD (ddof=1).\n'
             '180 held-out test trials, fixed noise seed; testing is the deterministic WTA in every '
             'condition. Right of the divider: reused from the credit-gating and gating-exploration '
             'tests.', fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_endpoint.png'), dpi=160)


def curves(S):
    rows = list(csv.DictReader(open(os.path.join(HERE, 'curves.csv'))))
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    ends = []
    for c in ['O3r', 'G1', 'G3', 'O1r', 'G5', 'E1', 'G6']:
        R = [r for r in rows if r['condition'] == c]
        if not R:
            continue
        seeds = sorted({int(r['seed']) for r in R})
        trials = sorted({int(r['trial']) for r in R})
        look = {(int(r['seed']), int(r['trial'])): float(r['heldout_acc']) for r in R}
        M = np.array([[look[(s, t)] for t in trials] for s in seeds])
        ref = c in ('O1r', 'G1', 'O3r', 'G3')
        m, sdv = M.mean(0), M.std(0, ddof=1)
        if not ref:
            for row in M:
                ax.plot(trials, row, color=COL[c], lw=0.5, alpha=0.15, zorder=1)
            ax.fill_between(trials, m - sdv, m + sdv, color=COL[c], alpha=0.10, lw=0, zorder=2)
        ax.plot(trials, m, color=COL[c], lw=1.4 if ref else 2.2, ls='--' if ref else '-',
                zorder=3, label=SHORT[c])
        ends.append((m[-1], c, trials[-1]))
    ends.sort()
    ys = []
    for y, c, x in ends:
        y2 = max(y, ys[-1] + 0.035) if ys else y
        ys.append(y2)
        ax.text(x + 80, y2, c, color=INK, fontsize=8.5, va='center')
    ch = S['chance']
    ax.axhline(ch, color=MUTED, ls=':', lw=1, zorder=0)
    ax.text(60, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top', fontsize=8, color=MUTED,
            bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.85), zorder=5)
    ax.set_xlim(0, 6600); ax.set_ylim(0, 1.0)
    ax.set_xlabel('training trial', fontsize=9.5, color=INK)
    ax.set_ylabel('balanced-block held-out accuracy (WTA)', fontsize=9.5, color=INK)
    ax.set_title('T2 learning curves', fontsize=10.5, color=INK, loc='left')
    ax.legend(loc='upper left', fontsize=8, frameon=False, ncol=2)
    style(ax)
    fig.text(0.01, 0.005, 'Blocks every 200 trials. Solid: this test (mean of 8 seeds, band ±1 SD, '
             'thin lines: seeds). Dashed: references from the earlier tests (means).',
             fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_curves.png'), dpi=160)


if __name__ == '__main__':
    S = json.load(open(os.path.join(HERE, 'stats.json')))
    endpoint(S)
    curves(S)
