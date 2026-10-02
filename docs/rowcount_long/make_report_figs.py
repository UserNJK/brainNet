"""
make_report_figs.py - figures for docs/rowcount_long/REPORT.md

Reads the raw session JSONs of the long rowcount run (nothing is typed in):
  docs/rowcount_long/sessions/{LEARN,SHUFFLED,HOMEO}_s{0..7}.json   (6000 trials)
  docs/rowcount_long_frozen/sessions/FROZEN_s{0..7}.json            (600 trials)
  docs/rowcount_study.json                                          (published 600-trial run)

Writes docs/rowcount_long/figs/report_trajectory.png and report_mechanism.png.

    python make_report_figs.py

Conventions: Okabe-Ito colours as elsewhere in this repo (LEARN blue, SHUFFLED
amber, FROZEN green, HOMEO pink). The amber and pink slots are below 3:1 contrast
and the pink/green pair is in the CVD 6-8 delta-E band, so series are also
separated by line style / marker and are direct-labelled and legended.
Bands are mean +- SD (sample SD, ddof=1) over the 8 seeds.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
SESS = os.path.join(HERE, 'sessions')
FRZ = os.path.join(HERE, '..', 'rowcount_long_frozen', 'sessions')
PUB = os.path.join(HERE, '..', 'rowcount_study.json')
FIGS = os.path.join(HERE, 'figs')
os.makedirs(FIGS, exist_ok=True)
NS = 8

C = {'LEARN': '#0072B2', 'SHUFFLED': '#E69F00', 'FROZEN': '#009E73', 'HOMEO': '#CC79A7'}
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'
LS = {'LEARN': '-', 'SHUFFLED': (0, (5, 2)), 'HOMEO': (0, (1, 1.5)), 'FROZEN': '-'}
MK = {'LEARN': 'o', 'SHUFFLED': 's', 'HOMEO': '^', 'FROZEN': 'D'}

plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans',
                     'axes.titlecolor': INK, 'axes.labelcolor': INK,
                     'text.color': INK, 'figure.dpi': 150, 'savefig.dpi': 200})


def style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(MUTED); ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def load(cond, s):
    d = FRZ if cond == 'FROZEN' else SESS
    with open(os.path.join(d, f'{cond}_s{s}.json')) as f:
        return json.load(f)


SES = {c: [load(c, s) for s in range(NS)] for c in C}


def blocks(cond, key='heldout_acc'):
    t = np.array([b['trial'] for b in SES[cond][0]['test_blocks']])
    A = np.array([[b[key] for b in SES[cond][s]['test_blocks']] for s in range(NS)])
    return t, A


def band(ax, t, A, cond, label=None, marker=True, lw=1.8, ms=3.2, alpha=0.16):
    m, sd = A.mean(0), A.std(0, ddof=1)
    ax.fill_between(t, m - sd, m + sd, color=C[cond], alpha=alpha, lw=0)
    ax.plot(t, m, color=C[cond], lw=lw, ls=LS[cond], label=label,
            marker=MK[cond] if marker else None, ms=ms, mec='white', mew=0.4)
    return m, sd


# ---- published 600-trial run (legacy 18-random-probe blocks) -----------------
with open(PUB) as f:
    pub = json.load(f)
pl = [x for x in pub['sessions'] if x['condition'] == 'LEARN']
pub_t = np.array([b['trial'] for b in pl[0]['test_blocks']])
pub_A = np.array([[b['acc_by_noise']['0.00'] for b in x['test_blocks']] for x in pl])
pub_m = pub_A.mean(0)


# ============================================================================
# Figure 1: held-out trajectory
# ============================================================================
def fig_trajectory():
    t, L = blocks('LEARN')
    _, SH = blocks('SHUFFLED')
    _, HO = blocks('HOMEO')
    tf, FR = blocks('FROZEN')

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={'width_ratios': [1.55, 1]})
    for ax, xmax in [(a, 6000), (b, 1200)]:
        style(ax)
        sel = t <= xmax
        # per-seed LEARN (thin)
        for s in range(NS):
            ax.plot(t[sel], L[s, sel], color=C['LEARN'], lw=0.6, alpha=0.38, zorder=1)
        band(ax, t[sel], SH[:, sel], 'SHUFFLED', ms=2.6 if xmax == 6000 else 3.6, lw=1.4)
        band(ax, t[sel], HO[:, sel], 'HOMEO', ms=2.6 if xmax == 6000 else 3.6, lw=1.4)
        band(ax, t[sel], L[:, sel], 'LEARN', ms=3 if xmax == 6000 else 4.2, lw=2.0, alpha=0.20)
        band(ax, tf, FR, 'FROZEN', ms=4.5, lw=1.6, alpha=0.18)
        # published run (legacy probes), pooled mean
        ax.plot(pub_t, pub_m, ls='none', marker='D', ms=6, mfc='white', mec=INK, mew=1.2, zorder=6)
        # references
        ax.axhline(1 / 3, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=0)
        ax.axhline(1.0, color=MUTED, lw=1.1, ls=(0, (6, 3)), zorder=0)
        ax.set_xlim(-0.015 * xmax, xmax * (1.0 if xmax == 1200 else 1.0))
        ax.set_ylim(0.0, 1.06)
        ax.set_xlabel('training trials')
    a.set_ylabel('held-out accuracy (18 unseen exemplars x 4 reps)')

    # annotations, panel a
    pk = int(L.mean(0).argmax())
    a.annotate(f'pooled peak {L.mean(0)[pk]:.3f}\n(trial {t[pk]})', xy=(t[pk], L.mean(0)[pk]),
               xytext=(1300, 0.485), fontsize=8.5, color=INK, ha='left',
               arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    a.annotate(f'trial 6000: {L[:, -1].mean():.3f}', xy=(6000, L[:, -1].mean()),
               xytext=(4300, 0.485), fontsize=8.5, color=INK, ha='left',
               arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    a.text(6000, 1.015, 'association vote / naive Bayes: 1.000 held-out', fontsize=8.2, color=MUTED, ha='right', va='bottom')
    a.axvspan(0, 1200, color='#f0f0f0', lw=0, zorder=0)
    a.text(600, 0.045, 'zoom\n(right)', fontsize=7.8, color=MUTED, ha='center', va='bottom')
    # direct labels (right margin of panel a)
    a.text(6060, L.mean(0)[-1], 'LEARN', color=INK, fontsize=8.8, va='center', ha='left', fontweight='bold')
    a.text(6060, SH.mean(0)[-1] + 0.012, 'SHUFFLED', color=INK, fontsize=8.3, va='center', ha='left')
    a.text(6060, HO.mean(0)[-1] - 0.030, 'HOMEO', color=INK, fontsize=8.3, va='center', ha='left')
    a.set_xlim(-90, 6900)
    a.set_title('(a) Full run: 6000 trials, 8 seeds', loc='left', fontsize=10.5, fontweight='bold')

    # annotations, panel b
    b.text(1180, 0.755, 'LEARN', color=INK, fontsize=8.8, ha='right', va='bottom', fontweight='bold')
    b.text(1180, 0.185, 'SHUFFLED / HOMEO', color=INK, fontsize=8.3, ha='right', va='top')
    b.text(640, 0.455, 'FROZEN\n(0-600)', color=INK, fontsize=8.3, ha='left', va='center')
    b.text(1180, 1.015, 'association vote / naive Bayes: 1.000', fontsize=8.2, color=MUTED, ha='right', va='bottom')
    b.set_title('(b) First 1200 trials', loc='left', fontsize=10.5, fontweight='bold')
    b.set_xticks([0, 200, 400, 600, 800, 1000, 1200])

    handles = [
        Line2D([0], [0], color=C['LEARN'], lw=2, marker='o', ms=4, mec='white', label='LEARN, mean +- SD (8 seeds)'),
        Line2D([0], [0], color=C['LEARN'], lw=0.7, alpha=0.5, label='LEARN, single seeds'),
        Line2D([0], [0], color=C['SHUFFLED'], lw=1.6, ls=LS['SHUFFLED'], marker='s', ms=3.5, mec='white', label='SHUFFLED (reward uninformative)'),
        Line2D([0], [0], color=C['HOMEO'], lw=1.6, ls=LS['HOMEO'], marker='^', ms=4, mec='white', label='HOMEO (homeostasis + iSTDP only)'),
        Line2D([0], [0], color=C['FROZEN'], lw=1.6, marker='D', ms=4, mec='white', label='FROZEN (no plasticity, 600 trials)'),
        Line2D([0], [0], ls='none', marker='D', ms=6, mfc='white', mec=INK, mew=1.2, label='published 600-trial LEARN (legacy probes)'),
        Line2D([0], [0], color=MUTED, lw=0.9, ls=(0, (1, 2)), label='chance (1/3)'),
        Line2D([0], [0], color=MUTED, lw=1.1, ls=(0, (6, 3)), label='association vote / naive Bayes (1.000)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8.4,
               bbox_to_anchor=(0.5, -0.005), handlelength=2.6, columnspacing=1.5)
    fig.suptitle('Rowcount, 6000 training trials: held-out accuracy rises to ~0.72-0.75 by trial 600-1200, then plateaus near 0.68',
                 x=0.012, ha='left', fontsize=11, fontweight='bold', color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0.13, 1, 0.965))
    out = os.path.join(FIGS, 'report_trajectory.png')
    fig.savefig(out)
    plt.close(fig)
    return out


# ============================================================================
# Figure 2: mechanism (observational)
# ============================================================================
def diag(cond, getter):
    X = np.array([[getter(r) for r in SES[cond][s]['diag_trace']] for s in range(NS)], float)
    tr = np.array([r['trial'] for r in SES[cond][0]['diag_trace']])
    return tr, X


def mc_cv(r):
    m = np.array(r['motor_counts'], float)
    return m.std() / m.mean()


def fig_mechanism():
    G = [
        ('a', 'reservoir-E rate in the stimulus window (Hz)', lambda r: r['rate_stim_hz']['res_exc']),
        ('b', 'mean I -> reservoir weight', lambda r: r['proj']['resI->res']['w_mean']),
        ('c', 'CV of the 3 motor-group decode counts', mc_cv),
    ]
    titles = {
        'a': '(a) Reservoir rate: rises in all plastic\n      arms, ~%.2fx more in LEARN',
        'b': '(b) I -> reservoir weight: transient in\n      all arms, then only LEARN collapses',
        'c': '(c) Motor-group imbalance:\n      grows only in LEARN',
    }
    refs = {}
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5))
    fig.subplots_adjust(left=0.06, right=0.925, wspace=0.52, top=0.80, bottom=0.25)
    for ax, (tag, ylab, g) in zip(axes, G):
        style(ax)
        _, FRX = diag('FROZEN', g)
        ref = FRX.mean()
        refs[tag] = ref
        late_mean = {}
        for cond in ['SHUFFLED', 'HOMEO', 'LEARN']:
            tr, X = diag(cond, g)
            m, sd = X.mean(0), X.std(0, ddof=1)
            ax.fill_between(tr, m - sd, m + sd, color=C[cond], alpha=0.14, lw=0)
            ax.plot(tr, m, color=C[cond], lw=2.0 if cond == 'LEARN' else 1.4, ls=LS[cond])
            late_mean[cond] = X[:, tr > 3000].mean()
        ax.axhline(ref, color=C['FROZEN'], lw=1.3, ls='-', zorder=0)
        ax.set_xscale('log')
        ax.set_xlim(48, 6000)
        ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel('training trials (log scale)')
        ax.set_ylabel(ylab)
        ax.axvline(600, color=MUTED, lw=0.7, ls=(0, (2, 3)))
        # direct labels at the right edge, placed at each arm's late-window mean
        order = sorted(late_mean, key=late_mean.get)           # low -> high
        offs = {}
        for i, cond in enumerate(order):
            offs[cond] = 0
        # separate the two close arms vertically (HOMEO / SHUFFLED are near-identical in a, b)
        close = [c for c in ('HOMEO', 'SHUFFLED')]
        lo, hi = sorted(close, key=late_mean.get)
        offs[lo], offs[hi] = -6, 6
        for cond in ['LEARN', 'HOMEO', 'SHUFFLED']:
            ax.annotate(cond, xy=(6000, late_mean[cond]), xytext=(5, offs[cond]), textcoords='offset points',
                        fontsize=8.4, color=INK, ha='left', va='center', annotation_clip=False,
                        fontweight='bold' if cond == 'LEARN' else 'normal')
        if tag == 'a':
            XL = diag('LEARN', g)[1]; XH = diag('HOMEO', g)[1]; XS = diag('SHUFFLED', g)[1]
            trd = diag('LEARN', g)[0]
            late = trd > 3000
            ratio = XL[:, late].mean() / np.mean([XH[:, late].mean(), XS[:, late].mean()])
            ax.set_title(titles['a'] % ratio, loc='left', fontsize=9.6, fontweight='bold')
        else:
            ax.set_title(titles[tag], loc='left', fontsize=9.6, fontweight='bold')
    a, b, c = axes
    # (b) transient pile-up at w_max
    pk = {}
    for cond in ['LEARN', 'HOMEO', 'SHUFFLED']:
        _, F = diag(cond, lambda r: r['proj']['resI->res']['frac_wmax'])
        pk[cond] = F.max(1).mean()
    b.set_ylim(0, 2.75)
    b.text(55, 2.70, 'share of I->res synapses at w_max, peak batch:\nLEARN %.2f, HOMEO %.2f, SHUFFLED %.2f;\nlate (trials >3000): ~0 in all' % (pk['LEARN'], pk['HOMEO'], pk['SHUFFLED']),
           fontsize=7.6, color=MUTED, ha='left', va='top')
    c.set_ylim(0, 0.30)
    handles = [
        Line2D([0], [0], color=C['LEARN'], lw=2.2, label='LEARN (mean +- SD, 8 seeds)'),
        Line2D([0], [0], color=C['SHUFFLED'], lw=1.6, ls=LS['SHUFFLED'], label='SHUFFLED'),
        Line2D([0], [0], color=C['HOMEO'], lw=1.6, ls=LS['HOMEO'], label='HOMEO'),
        Line2D([0], [0], color=C['FROZEN'], lw=1.6,
               label='FROZEN = initial network (a: %.2f Hz, b: %.2f, c: %.3f)' % (refs['a'], refs['b'], refs['c'])),
        Line2D([0], [0], color=MUTED, lw=0.8, ls=(0, (2, 3)), label='trial 600 (end of published run)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=1.6)
    fig.suptitle('Inside the network (observational, 50-trial batch diagnostics): most change is shared with the chance-level controls',
                 x=0.012, ha='left', fontsize=11, fontweight='bold', color=INK, y=0.985)
    out = os.path.join(FIGS, 'report_mechanism.png')
    fig.savefig(out)
    plt.close(fig)
    return out


if __name__ == '__main__':
    for f in (fig_trajectory, fig_mechanism):
        p = f()
        print('wrote', p, os.path.getsize(p), 'bytes')
