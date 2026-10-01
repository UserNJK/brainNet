"""
make_posinv_figs.py — the recognition-vs-routing comparison and the
position-invariant result.

Writes docs/pattern_figs/pfig6_tasks.png and pfig7_posinv.png, plus
docs/task_comparison.json, which the paper quotes.

    python make_posinv_figs.py
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', 'src'))
FIGS = os.path.join(HERE, 'pattern_figs')
sys.path.insert(0, SRC)
os.makedirs(FIGS, exist_ok=True)
import pattern_battery as pb          # noqa: E402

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


def load(name):
    with open(os.path.join(HERE, name)) as f:
        return json.load(f)


def main():
    # ── gather ─────────────────────────────────────────────────────
    sweep = load('lr_sweep.json')                 # 36-pixel, LEARN only
    shapes = load('pattern_study.json')           # orient4, 3 conditions
    full = load('posinv_full.json')
    reso = load('posinv_resonly.json')

    tasks = []
    # overlap-36: best eta from the sweep. Pooled accuracy is recomputed from the
    # raw sessions rather than read from 'agg', because that file predates the
    # per-level pooling and stores only the single trained-level cell.
    per_seed = [np.mean(list(s['final_test'].values()))
                for s in sweep['sessions'] if s['neuromod_lr'] == 0.005]
    tasks.append(dict(
        name='overlap-36\n(4 classes)', chance=0.25,
        routing=np.mean(list(pb.routing_baseline(
            pb.task_def('random').exemplars, pb.TEST_NOISE).values())),
        ceiling=np.mean(list(sweep['meta']['logreg_ceiling'].values())),
        learner=float(np.mean(per_seed)),
        err=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
        kind='routing'))
    # orient4: LEARN from the controlled study
    L = shapes['agg']['LEARN']
    acc = [L['final_by_noise'][k][0] for k in sorted(L['final_by_noise'], key=float)]
    sd = [L['final_by_noise'][k][1] for k in sorted(L['final_by_noise'], key=float)]
    tasks.append(dict(
        name='orientation-4\n(4 classes)', chance=0.25,
        routing=np.mean(list(pb.routing_baseline(
            pb.task_def('shapes').exemplars, pb.SHAPE_NOISE).values())),
        ceiling=np.mean(list(shapes['meta']['logreg_ceiling'].values())),
        learner=float(np.mean(acc)), err=float(np.mean(sd)), kind='routing'))
    # row-count: no private pixels, but linearly separable — the middle rung.
    # Accuracy here is on HELD-OUT exemplars the network never trained on.
    rc = load('rowcount_study.json')
    Lr = rc['agg']['LEARN']
    tasks.append(dict(
        name='row-count\n(3 classes)', chance=1 / 3,
        routing=np.mean(list(pb.routing_baseline(
            pb.task_def('rowcount').exemplars, [0.0]).values())),
        ceiling=np.mean(list(rc['meta']['logreg_ceiling'].values())),
        learner=Lr['final_by_noise']['0.00'][0],
        err=float(np.std([s['final_test']['0.00'] for s in rc['sessions']
                          if s['condition'] == 'LEARN'], ddof=1)),
        kind='linear'))
    # posinv: both arms
    for tag, d in (('full', full), ('reservoir‑only', reso)):
        Lp = d['agg']['LEARN']
        a = [Lp['final_by_noise'][k][0] for k in sorted(Lp['final_by_noise'], key=float)]
        s = [Lp['final_by_noise'][k][1] for k in sorted(Lp['final_by_noise'], key=float)]
        tasks.append(dict(
            name=f'position-invariant\n({tag})', chance=0.50,
            routing=np.mean(list(pb.routing_baseline(
                pb.task_def('posinv').exemplars, pb.POSINV_NOISE).values())),
            ceiling=np.mean(list(d['meta']['nonlinear_ceiling'].values())),
            learner=float(np.mean(a)), err=float(np.mean(s)), kind='nonlinear'))

    # ── Fig 6: what each task affords, and what the network reached ──
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(tasks)); w = 0.26
    ax.bar(x - w, [t['routing'] for t in tasks], w, color=AMBER, edgecolor=INK,
           lw=0.5, label='routing baseline (no learning)')
    ax.bar(x, [t['ceiling'] for t in tasks], w, color=GRID, edgecolor=INK,
           lw=0.5, label='best readout (linear / quadratic)')
    ax.bar(x + w, [t['learner'] for t in tasks], w,
           yerr=[t['err'] for t in tasks], capsize=3,
           error_kw=dict(lw=0.9, ecolor=MUTED), color=BLUE, edgecolor=INK,
           lw=0.5, label='BrainNet (LEARN)')
    for i, t in enumerate(tasks):
        ax.plot([i - 1.5 * w, i + 1.5 * w], [t['chance']] * 2, ls='--',
                color=MUTED, lw=1.0)
    ax.text(-0.42, tasks[0]['chance'] + 0.025, 'chance', color=MUTED, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([t['name'] for t in tasks], fontsize=8.5)
    ax.set_ylabel('pooled accuracy'); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=1)
    ax.set_title('The network beats the routing baseline only on the task built so routing\n'
                 'cannot win; where the task needs a nonlinearity it stays at chance',
                 fontweight='bold', loc='left', fontsize=10)
    _style(ax); fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'pfig6_tasks.png'), bbox_inches='tight')
    plt.close(fig)

    # ── Fig 7: per-exemplar clean accuracy on the position-invariant task ──
    labels = ['H row0', 'H row1', 'H row2', 'V col0', 'V col1', 'V col2']
    keys = ['0:0', '0:1', '0:2', '1:0', '1:1', '1:2']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (tag, d) in zip(axes, (('full network', full),
                                   ('reservoir-only readout', reso))):
        xx = np.arange(6); wid = 0.26
        for j, (cond, col) in enumerate((('LEARN', BLUE), ('SHUFFLED', AMBER),
                                         ('FROZEN', GREEN))):
            if cond not in d['agg']:
                continue
            v = [d['agg'][cond]['exemplar_acc'][k][0] for k in keys]
            ax.bar(xx + (j - 1) * wid, v, wid, color=col, edgecolor=INK, lw=0.4,
                   label=cond if ax is axes[0] else None)
        ax.axhline(0.5, color=MUTED, lw=1.0, ls='--')
        ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7.5, rotation=30)
        ax.set_title(tag, fontsize=9.5, loc='left', fontweight='bold')
        _style(ax)
    axes[0].set_ylabel('clean accuracy (20 looks)')
    axes[0].set_ylim(0, 1.05)
    axes[0].text(0.03, 0.04, 'dashed line = chance', transform=axes[0].transAxes,
                 fontsize=7.5, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=3, loc='upper right',
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle('Per-exemplar clean accuracy', fontweight='bold', x=0.02,
                 ha='left', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(FIGS, 'pfig7_posinv.png'), bbox_inches='tight')
    plt.close(fig)

    with open(os.path.join(HERE, 'task_comparison.json'), 'w') as f:
        json.dump(tasks, f, indent=1, default=float)
    print('wrote pfig6_tasks.png, pfig7_posinv.png, task_comparison.json')
    for t in tasks:
        print(f"  {t['name'][:24]:26s} chance {t['chance']:.2f} | router "
              f"{t['routing']:.3f} | ceiling {t['ceiling']:.3f} | "
              f"network {t['learner']:.3f}+-{t['err']:.3f}")


if __name__ == '__main__':
    main()
