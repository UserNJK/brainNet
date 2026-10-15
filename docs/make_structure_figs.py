"""
make_structure_figs.py — figures for the structural-plasticity experiment.

figS1_synapses.png  (paper, full width) synapse count over training for every
    seed of the two structural-plasticity arms, side by side: (a) homeostatic
    scaling on, (b) off. Panel (a) shows the plateau near 7700 synapses (which is
    the out-degree capacity of the initial wiring, 7645-7680 by seed: both the
    grown and the plateau-matched random arm are bounded by it) and the
    one seed (seed 1) that loses a third of its synapses in the last 50 trials
    (labelled; it ends at 64% of its peak, so it is NOT counted as a collapse);
    panel (b) shows that without homeostasis the counts churn throughout.
    Trial 0 is the initial wiring, which a seed fixes identically in every arm
    (read from the frozen arm, where it never changes); later points are sampled
    every 50 trials. "Collapse" = final count below 60% of the seed's own peak.

    Reads the CORRECTED reruns (rowcount_grown_v2.json,
    rowcount_grown_nohomeo_v2.json). The first runs left the growth cone and
    pruning running during tests; see docs/growth_v2_correction.md.

figS2_arms.png  (documentation) held-out accuracy by arm: every seed as a dot,
    mean +- sd, against chance and the routing baseline. The post hoc mechanism
    probe is set apart from the four arms of the design note (written after the
    first runs and before the reruns; see docs/growth_v2_correction.md). RANDOM-MEAN (6531
    synapses) is the lower-density random arm; it is no longer "mean-matched",
    because GROWN's corrected mean end-of-training count is 7370, not 6547.

300 dpi, Okabe-Ito palette (the repo standard), direct labels, no legend.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, 'pattern_figs')

ARM_FILE = {'FROZEN-STRUCTURE': 'rowcount_study.json',
            'GROWN': 'rowcount_grown_v2.json',
            'RANDOM-PLATEAU': 'rowcount_random.json',
            'RANDOM-MEAN': 'rowcount_random_mean.json',
            'GROWN-NO-HOMEO': 'rowcount_grown_nohomeo_v2.json'}
PLANNED = ['FROZEN-STRUCTURE', 'RANDOM-MEAN', 'RANDOM-PLATEAU', 'GROWN']
PROBE = ['GROWN-NO-HOMEO']
TICK = {'FROZEN-STRUCTURE': 'frozen\nstructure', 'RANDOM-MEAN': 'random,\nlower density',
        'RANDOM-PLATEAU': 'random,\nplateau-matched', 'GROWN': 'grown',
        'GROWN-NO-HOMEO': 'grown,\nno homeostasis'}
COLOR = {'FROZEN-STRUCTURE': '#009E73', 'RANDOM-MEAN': '#8a8a8a',
         'RANDOM-PLATEAU': '#E69F00', 'GROWN': '#0072B2',
         'GROWN-NO-HOMEO': '#CC79A7'}
COLLAPSE = '#D55E00'
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'
CHANCE, ROUTING = 1 / 3, 0.32
BATCH = 50


def _style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(MUTED); ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def load():
    out = {}
    for arm, fn in ARM_FILE.items():
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            D = json.load(open(p))
            out[arm] = {s['seed']: s for s in D['sessions']
                        if s['condition'] == 'LEARN'}
    return out


def collapsed(t):
    return t[-1] < 0.6 * max(t)


def _lab_color(is_collapsed, arm):
    return COLLAPSE if is_collapsed else COLOR[arm]


def fig_synapses(A):
    frozen = A['FROZEN-STRUCTURE']
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), sharey=True)
    panels = [('GROWN', '(a) growth cone, homeostasis on'),
              ('GROWN-NO-HOMEO', '(b) growth cone, homeostasis off')]
    for ax, (arm, title) in zip(axes, panels):
        if arm not in A:
            ax.set_visible(False); continue
        n_coll, n_drops = 0, 0
        per_seed_drops = {s: int((np.diff(np.array(A[arm][s]['syn_trace'], float))
                                  < -1000).sum()) for s in A[arm]}
        # when drops are rare (panel a) label the seeds that have one, even if
        # they stay above the 60%-of-peak collapse line
        label_drops = sum(per_seed_drops.values()) <= 2
        for seed in sorted(A[arm]):
            t = list(A[arm][seed]['syn_trace'])
            full = np.array([frozen[seed]['n_synapses']] + t, float)
            x = np.arange(len(full)) * BATCH
            c = collapsed(t)
            n_coll += c
            n_drops += per_seed_drops[seed]
            hi = c or (label_drops and per_seed_drops[seed] > 0)
            ax.plot(x, full, lw=1.4 if hi else 0.9,
                    color=COLLAPSE if c else COLOR[arm],
                    alpha=0.95 if hi else 0.6, zorder=3 if hi else 2)
            if label_drops and per_seed_drops[seed] > 0:
                ax.text(x[-1] - 10, full[-1] - 230,
                        f'seed {seed}: {int(t[-2])}→{int(t[-1])}',
                        color=_lab_color(c, arm), fontsize=6.8, ha='right', va='top')
        # fixed-density references, labelled at the left where no trace sits
        for ref, lab in (('RANDOM-PLATEAU', 'random, plateau-matched'),
                         ('FROZEN-STRUCTURE', 'frozen structure')):
            y = float(np.mean([s['n_synapses'] for s in A[ref].values()]))
            ax.axhline(y, color=COLOR[ref], lw=0.9, ls='--', zorder=1)
            # the frozen-structure label goes BELOW its line (traces leave that
            # line steeply and would run through a label placed above it)
            below = ref == 'FROZEN-STRUCTURE'
            ax.text(8, y - 170 if below else y + 170, lab, color=COLOR[ref],
                    fontsize=6.8, ha='left', va='top' if below else 'bottom')
        ax.set_title(title, fontsize=8.5, loc='left', color=INK)
        ax.set_xlabel('training trial', fontsize=8)
        ax.set_xlim(0, 600); ax.set_ylim(0, 9000)
        ax.set_xticks([0, 200, 400, 600])
        ax.text(592, 480, f'{n_coll}/8 seeds collapse\n'
                          f'{n_drops} drop{"" if n_drops == 1 else "s"} '
                          f'of >1000 synapses',
                color=COLLAPSE, fontsize=7, ha='right', va='bottom')
        _style(ax)
    axes[0].set_ylabel('synapses', fontsize=8)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIGS, 'figS1_synapses.png'), dpi=300,
                bbox_inches='tight')
    plt.close(fig)
    print('wrote figS1_synapses.png')


def fig_arms(A):
    arms = [a for a in PLANNED if a in A] + [a for a in PROBE if a in A]
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    rng = np.random.default_rng(0)
    for i, arm in enumerate(arms):
        seeds = sorted(A[arm])
        acc = np.array([A[arm][s]['final_test']['0.00'] for s in seeds], float)
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(acc)), acc, s=22,
                   color=COLOR[arm], alpha=0.55, edgecolors='none', zorder=3)
        ax.errorbar(i, acc.mean(), yerr=acc.std(ddof=1), fmt='_', ms=22,
                    color=COLOR[arm], lw=1.8, capsize=4, zorder=4)
        ax.text(i + 0.17, acc.mean(), f'{acc.mean():.2f}', color=COLOR[arm],
                fontsize=8.5, fontweight='bold', va='center', ha='left')
    ticks = []
    for arm in arms:
        syn = np.mean([s['n_synapses'] for s in A[arm].values()])
        ticks.append(f'{TICK[arm]}\n{syn:.0f} syn')
    ax.set_xticks(range(len(arms))); ax.set_xticklabels(ticks, fontsize=7.5)
    if any(a in A for a in PROBE):
        sep = len([a for a in PLANNED if a in A]) - 0.5
        ax.axvline(sep, color=GRID, lw=1.0)
        ax.text(sep + 0.06, 0.965, 'post hoc probe', color=MUTED, fontsize=7.5,
                va='top')
    ax.axhline(CHANCE, color=MUTED, lw=0.9, ls='--', zorder=1)
    ax.axhline(ROUTING, color=MUTED, lw=0.7, ls=':', zorder=1)
    ax.text(-0.45, CHANCE + 0.012, 'chance 0.33', color=MUTED, fontsize=7,
            va='bottom')
    ax.text(-0.45, ROUTING - 0.012, 'routing baseline 0.32', color=MUTED,
            fontsize=7, va='top')
    ax.set_xlim(-0.55, len(arms) - 0.35); ax.set_ylim(0, 1.0)
    ax.set_ylabel('held-out accuracy (clean, frozen)', fontsize=8.5)
    ax.set_title('Structure condition vs generalisation, row-count, 8 paired seeds',
                 fontweight='bold', loc='left', fontsize=10, pad=8)
    _style(ax); fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'figS2_arms.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('wrote figS2_arms.png')


def main():
    os.makedirs(FIGS, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.titlecolor': INK,
                         'axes.labelcolor': INK, 'text.color': INK})
    A = load()
    print('arms found:', list(A))
    fig_synapses(A)
    fig_arms(A)


if __name__ == '__main__':
    main()
