"""make_figs.py - fig_endpoint.png and fig_curves.png from stats.json / curves.csv."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = '#1f1f1f', '#8a8a8a', '#e6e6e6'
# categorical slots 1-3 (validated: dataviz validate_palette.js, light); control in neutral grey
COL = {'O1': '#2a78d6', 'O2': '#eb6834', 'O3': '#1baf7a', 'O5': '#8a8a8a', 'O4': '#1f1f1f'}
NAME = {'O1': 'O1\npaper\nrule', 'O2': 'O2\nper-stimulus\nbaseline', 'O3': 'O3\nlocal\nperceptron',
        'O4': 'O4\nlinear\nreadout', 'O5': 'O5\nshuffled\nreward'}
SHORT = {'O1': 'O1 paper rule', 'O2': 'O2 per-stimulus baseline', 'O3': 'O3 local perceptron',
         'O5': 'O5 shuffled reward'}


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis='y', color=GRID, lw=0.6, zorder=0)


def endpoint(S):
    panels = [(t, sub) for t in ('T2', 'T1') if t in S for sub in ('all', 'driven') if sub in S[t]]
    title = {('T2', 'all'): 'T2 row-count (primary)', ('T1', 'all'): 'T1 XOR, all 4 patterns',
             ('T1', 'driven'): 'T1 XOR, driven patterns (01, 10, 11)'}
    conds = ['O1', 'O2', 'O3', 'O4', 'O5']
    fig, axes = plt.subplots(1, len(panels), figsize=(max(6.0, 4.6 * len(panels)), 4.9), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, (t, sub) in zip(axes, panels):
        tab, ch = S[t][sub]['table'], S[t]['chance']
        for i, c in enumerate(conds):
            if c not in tab:
                continue
            v = np.array(tab[c]['per_seed'])
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=COL[c], alpha=0.8,
                       edgecolor='white', linewidth=0.6, zorder=3)
            m, s = tab[c]['mean'], tab[c]['sd']
            ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=2, zorder=4)
            ax.plot([i, i], [m - s, m + s], color=INK, lw=1, zorder=4)
            ax.text(i, 1.065, f'{m:.2f}', ha='center', va='bottom', fontsize=8.5, color=INK)
        ax.axhline(ch, color=MUTED, ls='--', lw=1, zorder=0)
        ax.text(-0.55, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top', fontsize=8, color=MUTED, zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.85))
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([NAME[c] for c in conds], fontsize=7.8)
        ax.set_ylim(0, 1.06); ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.set_title(title[(t, sub)], fontsize=10.5, color=INK, loc='left', pad=18)
        style(ax)
    axes[0].set_ylabel('held-out accuracy (motor WTA decision)', fontsize=9.5, color=INK)
    fig.text(0.01, 0.005, 'Dots: seeds 0-7. Bar: mean, whisker: ±1 SD (ddof=1).\nO1-O3, O5: only '
             'reservoir->motor weights learn, from trial-0 values; scored on the readout test\'s D trials.\n'
             'O4 = readout test B, a logistic readout (not the WTA decision): the linear ceiling.',
             fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_endpoint.png'), dpi=160)


def curves(S):
    rows = list(csv.DictReader(open(os.path.join(HERE, 'curves.csv'))))
    tasks = [t for t in ('T2', 'T1') if t in S]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tasks):
        ends = []
        for c in ('O1', 'O2', 'O3', 'O5'):
            R = [r for r in rows if r['task'] == t and r['condition'] == c]
            if not R:
                continue
            seeds = sorted({int(r['seed']) for r in R})
            trials = sorted({int(r['trial']) for r in R})
            M = np.array([[float(next(r['heldout_acc'] for r in R if int(r['seed']) == s
                                      and int(r['trial']) == tr)) for tr in trials] for s in seeds])
            for row in M:
                ax.plot(trials, row, color=COL[c], lw=0.5, alpha=0.18, zorder=1)
            m, s = M.mean(0), M.std(0, ddof=1)
            ax.fill_between(trials, m - s, m + s, color=COL[c], alpha=0.12, lw=0, zorder=2)
            ax.plot(trials, m, color=COL[c], lw=2, zorder=3, label=SHORT[c])
            ends.append((m[-1], c, trials[-1]))
        # direct labels at line ends, nudged apart
        ends.sort()
        ys = []
        for y, c, x in ends:
            y2 = max(y, ys[-1] + 0.045) if ys else y
            ys.append(y2)
            ax.text(x + 80, y2, SHORT[c].split(' ', 1)[0], color=INK, fontsize=8.5, va='center')
        ch = S[t]['chance']
        ax.axhline(ch, color=MUTED, ls='--', lw=1, zorder=0)
        ax.text(60, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top', fontsize=8, color=MUTED, zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.85))
        ax.set_xlim(0, 6450); ax.set_ylim(0, 1.0)
        ax.set_xlabel('training trial', fontsize=9.5, color=INK)
        ax.set_title({'T2': 'T2 row-count: held-out exemplars',
                      'T1': 'T1 XOR: the 4 clean patterns'}[t], fontsize=10.5, color=INK, loc='left')
        style(ax)
    axes[0].set_ylabel('balanced-block accuracy (WTA decision)', fontsize=9.5, color=INK)
    axes[0].legend(loc='upper left', fontsize=8, frameon=False)
    fig.text(0.01, 0.005, 'Blocks every 200 trials (paper\'s balanced block: T2 held-out x 4, T1 clean '
             'patterns x 4).\nLine: mean of 8 seeds, band: ±1 SD, thin lines: seeds. '
             'Only reservoir->motor weights learn.',
             fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_curves.png'), dpi=160)


if __name__ == '__main__':
    S = json.load(open(os.path.join(HERE, 'stats.json')))
    endpoint(S)
    curves(S)
