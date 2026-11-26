"""make_figs.py - fig_endpoint.png and fig_curves.png from stats.json / curves.csv."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = '#1f1f1f', '#8a8a8a', '#e6e6e6'
# categorical slots 1-4 in fixed order (dataviz validate_palette.js, light: all checks pass;
# contrast WARN on slots 3-4 -> every series is direct-labelled); control in neutral grey
COL = {'O1r': '#2a78d6', 'G1': '#eb6834', 'O3r': '#1baf7a', 'P1': '#eda100', 'G2': '#8a8a8a'}
CONDS = ['P1', 'O1r', 'G1', 'O3r', 'G2']
NAME = {'P1': 'P1\npaper rule\nP→M only', 'O1r': 'O1r\npaper rule\nR→M only',
        'G1': 'G1\nwinner-gated\nR→M only', 'O3r': 'O3r\nlocal perceptron\nR→M only',
        'G2': 'G2\nG1, shuffled\nreward'}
SHORT = {'P1': 'P1 paper rule, P→M', 'O1r': 'O1r paper rule, R→M', 'G1': 'G1 winner-gated, R→M',
         'O3r': 'O3r local perceptron, R→M', 'G2': 'G2 shuffled reward (control)'}
REF = {'Dprime': ('D′ (all pathways)', 'D'), 'O_start': ('O_start (trial-0 motor)', 's')}


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis='y', color=GRID, lw=0.6, zorder=0)


def endpoint(S):
    panels = [(t, sub) for t in ('T2', 'T1') if t in S for sub in ('all', 'driven')
              if sub in S[t] and not (t == 'T1' and sub == 'all')]
    panels += [('T1', 'all')] if 'T1' in S else []
    title = {('T2', 'all'): 'T2 row-count (primary)', ('T1', 'all'): 'T1 XOR, all 4 patterns',
             ('T1', 'driven'): 'T1 XOR, driven patterns (01, 10, 11)'}
    cols = CONDS + ['Dprime', 'O_start']
    fig, axes = plt.subplots(1, len(panels), figsize=(max(6.8, 5.6 * len(panels)), 5.0),
                             sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, (t, sub) in zip(axes, panels):
        tab, ch = S[t][sub]['table'], S[t]['chance']
        for i, c in enumerate(cols):
            if c not in tab:
                continue
            v = np.array(tab[c]['per_seed'])
            x = i + rng.uniform(-0.12, 0.12, len(v))
            if c in REF:
                ax.scatter(x, v, s=20, facecolor='white', edgecolor=MUTED, linewidth=1,
                           marker=REF[c][1], zorder=3)
            else:
                ax.scatter(x, v, s=24, color=COL[c], alpha=0.85, edgecolor='white',
                           linewidth=0.6, zorder=3)
            m, s = tab[c]['mean'], tab[c]['sd']
            ax.plot([i - 0.28, i + 0.28], [m, m], color=INK if c not in REF else MUTED, lw=2,
                    zorder=4)
            ax.plot([i, i], [m - s, m + s], color=INK if c not in REF else MUTED, lw=1, zorder=4)
            ax.text(i, 1.065, f'{m:.2f}', ha='center', va='bottom', fontsize=8.5, color=INK)
        ax.axvline(len(CONDS) - 0.5, color=GRID, lw=1, zorder=0)
        ax.axhline(ch, color=MUTED, ls='--', lw=1, zorder=0)
        ax.text(-0.55, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top', fontsize=8,
                color=MUTED, zorder=5,
                bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.85))
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([NAME.get(c, REF.get(c, (c,))[0].replace(' (', '\n(')) for c in cols],
                           fontsize=7.4)
        ax.set_ylim(0, 1.06); ax.set_xlim(-0.6, len(cols) - 0.4)
        ax.set_title(title[(t, sub)], fontsize=10.5, color=INK, loc='left', pad=18)
        style(ax)
    axes[0].set_ylabel('held-out accuracy (motor WTA decision)', fontsize=9.5, color=INK)
    fig.text(0.01, 0.005,
             'Dots: seeds 0-7. Bar: mean, whisker: ±1 SD (ddof=1). Scored on the readout test\'s '
             'D trials, fixed noise seed.\nThe learning pathway starts from trial-0 values; the '
             'other motor pathway is frozen at trial-0; the rest of the network at trained values.\n'
             'Hollow, right of the divider: references reused from the output-stage test '
             '(D′ = the paper\'s rule on all pathways; O_start = the shared starting network).',
             fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_endpoint.png'), dpi=160)


def curves(S):
    rows = list(csv.DictReader(open(os.path.join(HERE, 'curves.csv'))))
    tasks = [t for t in ('T2', 'T1') if t in S]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.8 * len(tasks), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, tasks):
        ends = []
        for c in CONDS:
            R = [r for r in rows if r['task'] == t and r['condition'] == c]
            if not R:
                continue
            seeds = sorted({int(r['seed']) for r in R})
            trials = sorted({int(r['trial']) for r in R})
            look = {(int(r['seed']), int(r['trial'])): float(r['heldout_acc']) for r in R}
            M = np.array([[look[(s, tr)] for tr in trials] for s in seeds])
            for row in M:
                ax.plot(trials, row, color=COL[c], lw=0.5, alpha=0.16, zorder=1)
            m, s = M.mean(0), M.std(0, ddof=1)
            ax.fill_between(trials, m - s, m + s, color=COL[c], alpha=0.10, lw=0, zorder=2)
            ax.plot(trials, m, color=COL[c], lw=2, zorder=3, label=SHORT[c])
            ends.append((m[-1], c, trials[-1]))
        ends.sort()
        ys = []
        for y, c, x in ends:                                  # direct labels, nudged apart
            y2 = max(y, ys[-1] + 0.045) if ys else y
            ys.append(y2)
            ax.text(x + 80, y2, c, color=INK, fontsize=8.5, va='center')
        ch = S[t]['chance']
        ax.axhline(ch, color=MUTED, ls='--', lw=1, zorder=0)
        ax.text(60, ch - 0.012, f'chance {ch:.2f}', ha='left', va='top', fontsize=8, color=MUTED,
                zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=1, alpha=0.85))
        ax.set_xlim(0, 6550); ax.set_ylim(0, 1.0)
        ax.set_xlabel('training trial', fontsize=9.5, color=INK)
        ax.set_title({'T2': 'T2 row-count: held-out exemplars',
                      'T1': 'T1 XOR: the 4 clean patterns'}[t], fontsize=10.5, color=INK,
                     loc='left')
        style(ax)
    axes[0].set_ylabel('balanced-block accuracy (WTA decision)', fontsize=9.5, color=INK)
    axes[0].legend(loc='upper left', fontsize=8, frameon=False)
    fig.text(0.01, 0.005, 'Blocks every 200 trials (the paper\'s balanced block: T2 held-out × 4, '
             'T1 clean patterns × 4).\nLine: mean of 8 seeds, band: ±1 SD, thin lines: seeds.',
             fontsize=7.5, color=MUTED, ha='left', va='bottom')
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_curves.png'), dpi=160)


if __name__ == '__main__':
    S = json.load(open(os.path.join(HERE, 'stats.json')))
    endpoint(S)
    curves(S)
