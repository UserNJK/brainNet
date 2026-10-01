"""
make_lr_figs.py — figures for the consolidation-rate sweep.

Reads docs/lr_sweep.json (written by src/run_lr_sweep.py) and writes
docs/pattern_figs/pfig5_lr_sweep.png.

The figure answers one question: as the consolidation rate falls, does the
weight structure stop oscillating? Convergence (churn, weight range) is the
primary panel set; accuracy is secondary and plotted against the linear ceiling
so it is read relative to what the task affords.

    python make_lr_figs.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, 'pattern_figs')
JSON_PATH = os.path.join(HERE, 'lr_sweep.json')
os.makedirs(FIGS, exist_ok=True)

BLUE, AMBER, GREEN = '#0072B2', '#E69F00', '#009E73'
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'

plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans',
                     'axes.titlecolor': INK, 'axes.labelcolor': INK,
                     'text.color': INK, 'figure.dpi': 300})


def _style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(MUTED); ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def main():
    with open(JSON_PATH) as f:
        D = json.load(f)
    meta, agg = D['meta'], D['agg']
    lrs = meta['lrs']
    keys = [f"{lr:g}" for lr in lrs]
    x = np.arange(len(lrs))
    batch = meta['batch']

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) convergence: churn over the run's second half
    ax = axes[0, 0]
    m = np.array([agg[k]['sel_churn_tail'][0] for k in keys])
    sd = np.array([agg[k]['sel_churn_tail'][1] for k in keys])
    ax.errorbar(x, m, yerr=sd, fmt='-o', color=BLUE, lw=2.0, ms=6,
                capsize=3, ecolor=MUTED, elinewidth=0.9)
    ax.set_xticks(x); ax.set_xticklabels(keys)
    ax.set_xlabel('consolidation rate $\\eta$')
    ax.set_ylabel('selectivity churn (tail)')
    ax.set_title('(a) Does the structure settle?', fontweight='bold',
                 loc='left', fontsize=10)
    ax.text(0.98, 0.90, 'lower = converging', transform=ax.transAxes,
            fontsize=7.5, color=MUTED, ha='right')
    ax.set_ylim(bottom=-0.02)
    _style(ax)

    # (b) readout weight excursion range
    ax = axes[0, 1]
    lo = np.array([agg[k]['ro_min'][0] for k in keys])
    hi = np.array([agg[k]['ro_max'][0] for k in keys])
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.20, lw=0)
    ax.plot(x, lo, '-o', color=BLUE, lw=1.6, ms=5)
    ax.plot(x, hi, '-o', color=BLUE, lw=1.6, ms=5)
    ax.axhline(0.22, color=MUTED, lw=0.9, ls='--')
    ax.text(x[-1], 0.235, 'initial 0.22', color=MUTED, fontsize=7.5, ha='right')
    ax.set_xticks(x); ax.set_xticklabels(keys)
    ax.set_xlabel('consolidation rate $\\eta$')
    ax.set_ylabel('readout weight range')
    ax.set_title('(b) Weight excursions', fontweight='bold', loc='left',
                 fontsize=10)
    _style(ax)

    # (c) selectivity trajectories
    ax = axes[1, 0]
    cmap = plt.get_cmap('viridis')
    for i, k in enumerate(keys):
        y = np.array(agg[k]['sel_mean_curve'])
        t = (np.arange(len(y)) + 1) * batch
        ax.plot(t, y, lw=1.8, color=cmap(i / max(1, len(keys) - 1)),
                label=f'$\\eta$={k}')
    ax.axhline(0, color=MUTED, lw=0.9, ls='--')
    ax.set_xlabel('training trial'); ax.set_ylabel('selectivity index')
    ax.set_title('(c) Selectivity over training', fontweight='bold',
                 loc='left', fontsize=10)
    ax.set_ylim(-0.05, 0.95)
    leg = ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=3,
                    handlelength=1.2, labelspacing=0.2, columnspacing=1.0,
                    borderpad=0.1)
    for t_ in leg.get_texts():
        t_.set_color(MUTED)
    _style(ax)

    # (d) accuracy against the linear ceiling
    ax = axes[1, 1]
    m = np.array([agg[k]['acc_25'][0] for k in keys])
    sd = np.array([agg[k]['acc_25'][1] for k in keys])
    ax.errorbar(x, m, yerr=sd, fmt='-o', color=AMBER, lw=2.0, ms=6,
                capsize=3, ecolor=MUTED, elinewidth=0.9)
    ax.axhline(meta['chance'], color=MUTED, lw=0.9, ls='--')
    ax.text(x[0], meta['chance'] + 0.03, 'chance', color=MUTED, fontsize=8)
    ceil = meta['logreg_ceiling']['0.25']
    ax.axhline(ceil, color=GREEN, lw=1.2, ls=':')
    ax.text(x[0], ceil - 0.09, 'linear ceiling', color=GREEN, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(keys)
    ax.set_xlabel('consolidation rate $\\eta$')
    ax.set_ylabel('held-out accuracy at $\\nu$=0.25')
    ax.set_ylim(0, 1.08)
    ax.set_title('(d) Accuracy (secondary)', fontweight='bold', loc='left',
                 fontsize=10)
    _style(ax)

    fig.suptitle(f"Consolidation-rate sweep "
                 f"({len(meta['seeds'])} seeds, {meta['n_trials']} trials, N={meta['N']})",
                 fontweight='bold', x=0.02, ha='left', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(FIGS, 'pfig5_lr_sweep.png')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == '__main__':
    main()
