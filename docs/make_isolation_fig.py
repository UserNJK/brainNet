"""
make_isolation_fig.py — does isolating credit rescue the default rate?

Compares the orientation-4 consolidation-rate sweep with and without credit
isolation, plus the magnitude-matched control (isolated eta=0.13, whose
own-trial consolidation matches unisolated eta=0.08). Writes
docs/pattern_figs/pfig8_isolation.png.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, 'pattern_figs')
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


def pooled(sessions):
    v = [np.mean(list(s['final_test'].values())) for s in sessions]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def main():
    norm = json.load(open(os.path.join(HERE, 'lr_sweep_shapes.json')))
    iso = json.load(open(os.path.join(HERE, 'lr_sweep_shapes_isolated.json')))
    m13 = json.load(open(os.path.join(HERE, 'lr_sweep_shapes_iso013.json')))
    etas = [0.08, 0.02, 0.005]

    def grab(d, lr):
        return pooled([s for s in d['sessions'] if s['neuromod_lr'] == lr])

    def sel(d, lr):
        v = [s['sel_tail'] for s in d['sessions'] if s['neuromod_lr'] == lr]
        return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    x = np.arange(len(etas)); w = 0.34
    for ax, fn, ylab, ttl in (
            (axes[0], grab, 'pooled held-out accuracy', '(a) Accuracy'),
            (axes[1], sel, 'retained selectivity', '(b) Class-specific structure')):
        nm = [fn(norm, e) for e in etas]
        im = [fn(iso, e) for e in etas]
        ax.bar(x - w / 2, [a for a, _ in nm], w, yerr=[b for _, b in nm], capsize=3,
               error_kw=dict(lw=0.9, ecolor=MUTED), color=GRID, edgecolor=INK,
               lw=0.5, label='credit as implemented')
        ax.bar(x + w / 2, [a for a, _ in im], w, yerr=[b for _, b in im], capsize=3,
               error_kw=dict(lw=0.9, ecolor=MUTED), color=BLUE, edgecolor=INK,
               lw=0.5, label='credit isolated')
        # magnitude-matched control sits above the eta=0.08 pair
        a13, e13 = fn(m13, 0.13)
        ax.plot([x[0] + w / 2], [a13], marker='D', ms=7, color=AMBER,
                markeredgecolor=INK, zorder=5, lw=0)
        ax.errorbar([x[0] + w / 2], [a13], yerr=[e13], color=AMBER, lw=0.9, capsize=3)
        ax.set_xticks(x); ax.set_xticklabels([f'$\\eta$={e:g}' for e in etas])
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontweight='bold', loc='left', fontsize=10)
        _style(ax)
    axes[0].axhline(0.25, color=MUTED, lw=0.9, ls='--')
    axes[0].text(-0.45, 0.27, 'chance', color=MUTED, fontsize=8)
    axes[0].annotate('isolated, magnitude-matched ($\\eta$=0.13)',
                     xy=(x[0] + w / 2, 0.50), xytext=(x[0] + 0.28, 0.70),
                     fontsize=7.5, color=AMBER,
                     arrowprops=dict(arrowstyle='-', color=AMBER, lw=0.9))
    axes[0].set_ylim(0, 0.75)
    axes[1].legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle('At the published rate the damage is mis-assigned credit, not step size:\n'
                 'isolating credit at matched consolidation magnitude recovers most of the gap',
                 fontweight='bold', x=0.02, ha='left', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = os.path.join(FIGS, 'pfig8_isolation.png')
    fig.savefig(out, bbox_inches='tight'); plt.close(fig)
    print('wrote', out)
    for e in etas:
        print(f"  eta={e:<6g} normal {grab(norm, e)[0]:.3f} | isolated {grab(iso, e)[0]:.3f} "
              f"| sel {sel(norm, e)[0]:+.3f} -> {sel(iso, e)[0]:+.3f}")
    print(f"  eta=0.13 isolated (magnitude-matched to normal 0.08): "
          f"{grab(m13, 0.13)[0]:.3f} | sel {sel(m13, 0.13)[0]:+.3f}")


if __name__ == '__main__':
    main()
