"""
make_figs.py -- docs/recog/fig_recog.png from docs/recog/results.json (written by analyze.py).

Three panels, hv4 (4x4 horizontal vs vertical lines), 8 paired seeds, 600 trials:
  (a) test-block clean accuracy against trial, per condition (mean +- SEM, thin per-seed lines),
      with chance (0.5) and the linear bound (7/8 = 0.875) marked;
  (b) endpoint (trial-600 block) per seed, lines joining the same seed across conditions;
  (c) exemplars solved of 8 per seed, with the bound (7) marked; 8 is the only value that
      counts as "more than the bound".

Colours: Okabe-Ito blue / vermillion / bluish green (validated: no adjacent pair below
CVD dE 11); marker shape and line style repeat the identity, so colour is never the only cue.

    python docs/recog/make_figs.py [--results docs/recog/results.json] [--out docs/recog/fig_recog.png]
"""
from __future__ import annotations
import os, json, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = ('LEARN', 'SHUFFLED', 'FROZEN')
COL = {'LEARN': '#0072B2', 'SHUFFLED': '#D55E00', 'FROZEN': '#009E73'}
MRK = {'LEARN': 'o', 'SHUFFLED': 's', 'FROZEN': '^'}
LST = {'LEARN': '-', 'SHUFFLED': '--', 'FROZEN': '-.'}
INK, MUTED, GRID = '#222222', '#666666', '#dddddd'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=os.path.join(HERE, 'results.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'fig_recog.png'))
    a = ap.parse_args()
    R = json.load(open(a.results))
    seeds = [str(s) for s in R['design']['seeds']]
    bound = R['design']['linear_bound']['acc']
    bound_n = R['design']['linear_bound']['best']
    chance = R['design']['chance']
    ps = R['per_seed']
    summ = R['summary']
    trials = R['posthoc']['block_mean_diff']['trials']
    tests = {t['contrast']: t for t in R['registered']['endpoint_tests']}

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={'width_ratios': [1.35, 1, 1]})

    # (a) learning curves ----------------------------------------------------
    A = ax[0]
    for c in CONDS:
        arr = np.array([ps[c][s]['block_acc'] for s in seeds])
        for row in arr:
            A.plot(trials, row, color=COL[c], lw=0.7, alpha=0.20, ls=LST[c])
        m = arr.mean(0)
        sem = arr.std(0, ddof=1) / np.sqrt(len(arr))
        A.fill_between(trials, m - sem, m + sem, color=COL[c], alpha=0.18, lw=0)
        A.plot(trials, m, color=COL[c], lw=2.0, ls=LST[c], marker=MRK[c], ms=6,
               mfc=COL[c], mec='white', mew=0.8, label=f'{c} (n={len(arr)})')
    A.axhline(chance, color=MUTED, lw=1, ls=':')
    A.axhline(bound, color=INK, lw=1.2, ls=(0, (6, 3)))
    A.annotate('chance', xy=(1.0, chance), xycoords=('axes fraction', 'data'), xytext=(4, 0),
               textcoords='offset points', color=MUTED, fontsize=9, va='center', annotation_clip=False)
    A.text(trials[0] + 4, bound + 0.008, f'linear bound {bound_n}/8 = {bound:.3f} (best linear pixel readout)',
           color=INK, fontsize=9, va='bottom')
    A.set_ylim(0.1, 1.0)
    A.set_xlim(trials[0] - 15, trials[-1] + 15)
    A.set_xticks(trials)
    A.set_xlabel('training trial')
    A.set_ylabel('clean accuracy, balanced test block (80 presentations)')
    A.set_title('(a) Learning curves: mean +- SEM, thin lines = seeds', loc='left', fontsize=11)
    A.legend(frameon=False, loc='lower left', fontsize=9, ncol=1)
    A.grid(axis='y', color=GRID, lw=0.6)

    # (b) endpoint per seed ---------------------------------------------------
    B = ax[1]
    xs = {c: i for i, c in enumerate(CONDS)}
    for s in seeds:
        B.plot([xs[c] for c in CONDS], [ps[c][s]['endpoint'] for c in CONDS], color='#999999', lw=0.7, alpha=0.5, zorder=1)
    for c in CONDS:
        y = np.array([ps[c][s]['endpoint'] for s in seeds])
        B.scatter(np.full(len(y), xs[c]), y, s=46, color=COL[c], marker=MRK[c], edgecolor='white',
                  linewidth=0.8, zorder=3)
        m, sd = y.mean(), y.std(ddof=1)
        B.hlines(m, xs[c] - 0.28, xs[c] + 0.28, color=INK, lw=2.2, zorder=4)
        B.vlines(xs[c], m - sd, m + sd, color=INK, lw=1.0, zorder=2)
        B.text(xs[c] + 0.32, m, f'{m:.3f}', color=INK, fontsize=9, va='center')
    B.axhline(chance, color=MUTED, lw=1, ls=':')
    B.axhline(bound, color=INK, lw=1.2, ls=(0, (6, 3)))
    B.text(-0.45, bound + 0.008, f'linear bound {bound:.3f}', color=INK, fontsize=9, va='bottom')
    B.text(-0.45, chance + 0.008, 'chance', color=MUTED, fontsize=9, va='bottom')
    B.set_xticks(range(len(CONDS)))
    B.set_xticklabels(CONDS)
    B.set_xlim(-0.55, len(CONDS) - 0.4)
    B.set_ylim(0.1, 1.0)
    B.set_ylabel('endpoint: clean accuracy at trial 600')
    tl = tests['LEARN - SHUFFLED']
    tf = tests['LEARN - FROZEN']
    B.set_title('(b) Endpoint per seed (bar = mean, line = +-1 SD)', loc='left', fontsize=11)
    B.text(0.98, 0.83,
           f"LEARN - SHUFFLED {tl['mean_diff']:+.3f}, p_Holm = {tl['p_holm']:.3f}\n"
           f"LEARN - FROZEN   {tf['mean_diff']:+.3f}, p_Holm = {tf['p_holm']:.3f}\n"
           f"(exact sign-flip, 8 seeds; grey lines join a seed)",
           transform=B.transAxes, fontsize=8.5, color=INK, va='top', ha='right',
           bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=GRID, alpha=0.95))
    B.grid(axis='y', color=GRID, lw=0.6)

    # (c) exemplars solved ----------------------------------------------------
    C = ax[2]
    rng = np.random.default_rng(0)
    for s in seeds:
        C.plot([xs[c] for c in CONDS], [ps[c][s]['solved'] for c in CONDS], color='#999999', lw=0.7, alpha=0.5, zorder=1)
    for c in CONDS:
        y = np.array([ps[c][s]['solved'] for s in seeds], float)
        jit = rng.uniform(-0.12, 0.12, len(y))
        C.scatter(xs[c] + jit, y, s=46, color=COL[c], marker=MRK[c], edgecolor='white', linewidth=0.8, zorder=3)
        m = y.mean()
        C.hlines(m, xs[c] - 0.28, xs[c] + 0.28, color=INK, lw=2.2, zorder=4)
        C.text(xs[c] + 0.32, m, f'{m:.2f}', color=INK, fontsize=9, va='center')
    C.axhline(bound_n, color=INK, lw=1.2, ls=(0, (6, 3)))
    C.text(-0.45, bound_n - 0.12, f'linear bound = {bound_n} of 8 (must exceed it)', color=INK,
           fontsize=9, va='top')
    C.axhline(4, color=MUTED, lw=1, ls=':')
    C.text(-0.45, 4.1, '4 = one class answered for everything', color=MUTED, fontsize=9, va='bottom')
    C.set_xticks(range(len(CONDS)))
    C.set_xticklabels(CONDS)
    C.set_xlim(-0.55, len(CONDS) - 0.4)
    C.set_ylim(-0.3, 8.5)
    C.set_yticks(range(0, 9))
    C.set_ylabel('exemplars solved (of 8; end-of-session sweep > 0.5)')
    nm = R['registered']['linear_bound']['n_seeds_solving_more_than_bound']
    C.set_title('(c) Exemplars solved per seed', loc='left', fontsize=11)
    C.text(0.98, 0.02, f"LEARN solves all 8 in {nm} of {len(seeds)} seeds (7 needed)",
           transform=C.transAxes, fontsize=8.5, color=INK, va='bottom', ha='right',
           bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=GRID, alpha=0.95))
    C.grid(axis='y', color=GRID, lw=0.6)

    bars = R['registered']['bars']
    fig.suptitle('hv4: 4x4 horizontal vs vertical lines, 8 paired seeds, 600 trials, eta 0.005.  '
                 f"Learned bar: {'met' if bars['learned'] else 'NOT met'};  beyond-linear bar: "
                 f"{'met' if bars['beyond_linear'] else 'NOT met'}",
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(a.out, dpi=170)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
