"""
make_pattern_figs.py — figures for the pattern-recognition extension paper.

Reads docs/pattern_pilot.json (the recorded 700-trial LEARN session) and the
deterministic task definition from pattern_battery, and writes docs/pattern_figs/*.png.
Calibration tables measured during design are stored as literals below, each
annotated with the run that produced it.

    python make_pattern_figs.py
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

import pattern_battery as pb          # noqa: E402  (needs SRC on the path)

# Okabe-Ito, as used across this repo; validated for categorical use
# (lightness band, chroma floor, CVD separation, normal-vision floor all pass;
# the amber slot is below 3:1 on the surface, so series are direct-labelled).
BLUE, AMBER, GREEN = '#0072B2', '#E69F00', '#009E73'
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'

plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans',
                     'axes.titlecolor': INK, 'axes.labelcolor': INK,
                     'text.color': INK, 'figure.dpi': 300})

# ── measured calibration tables (see paper Sec. IV) ──────────────
# Readout gain: accuracy of the frozen decode with an artificial multiplicative
# bias installed on class-exclusive pixels -> matching group.
GAIN_BIAS = [1.00, 1.15, 1.35, 1.80]
GAIN_ACC = {                      # (wta_strength, wta_delay) -> accuracy
    (1.0, 25): [0.25, 0.62, 0.79, 0.92],
    (3.0, 25): [0.38, 0.62, 0.92, 0.96],
    (3.0, 40): [0.33, 0.42, 0.75, 0.92],
    (8.0, 40): [0.21, 0.33, 0.54, 0.88],
}
# Winner-take-all sweep, plasticity frozen, 8 repeats of each clean template.
WTA_SWEEP = {  # wta: (out_total, winner_share, choice_consistency, n_distinct)
    0.00: (138.2, 0.26, 0.56, 2), 0.35: (104.2, 0.27, 0.59, 3),
    1.00: (71.5, 0.33, 0.59, 2), 3.00: (39.2, 0.41, 0.62, 2),
    8.00: (37.0, 0.99, 1.00, 1),
}
# Per-trial diagnostic (300-trial instrumented run; every 25th trial logged).
DIAG_TRIAL = [25, 50, 75, 100]
DIAG_RO_MEAN = [0.4644, 0.0630, 0.1903, 0.5941]
DIAG_RES_MEAN = [0.2159, 0.2381, 0.2577, 0.2866]

with open(os.path.join(HERE, 'pattern_pilot.json')) as f:
    P = json.load(f)


def _style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(MUTED); ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


# ── Fig 1: the task ───────────────────────────────────────────────
def fig_task():
    T = pb.make_templates()
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.0, 3.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.45, wspace=0.35)

    for c in range(4):                       # the four class templates
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(T[c].reshape(6, 6), cmap='Blues', vmin=0, vmax=1.4)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'class {c}', fontsize=8.5, color=INK, pad=3)
        for s in ax.spines.values():
            s.set_color(GRID)

    for j, nu in enumerate([0.25, 0.55]):    # corruption ladder on class 0
        ax = fig.add_subplot(gs[0, 4 + j])
        ax.imshow(pb.corrupt(T[0], nu, rng).reshape(6, 6), cmap='Blues',
                  vmin=0, vmax=1.4)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'class 0, $\\nu$={nu:g}', fontsize=8.5, color=INK, pad=3)
        for s in ax.spines.values():
            s.set_color(AMBER); s.set_linewidth(1.4)

    ax = fig.add_subplot(gs[1, :3])          # pairwise overlap
    ov = (T.astype(int) @ T.astype(int).T)
    im = ax.imshow(ov, cmap='Blues', vmin=0, vmax=12)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, ov[i, j], ha='center', va='center', fontsize=8,
                    color='white' if ov[i, j] > 7 else INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_title('pairwise pixel overlap', fontsize=9, loc='left')
    for s in ax.spines.values():
        s.set_visible(False)

    ax = fig.add_subplot(gs[1, 3:])          # the reference ceiling
    ceil = pb.logreg_ceiling(T, pb.TEST_NOISE)
    x = [float(k) for k in ceil]; y = list(ceil.values())
    ax.plot(x, y, '-o', color=MUTED, lw=1.8, ms=5)
    ax.axhline(0.25, color=MUTED, lw=0.9, ls='--')
    ax.text(0.0, 0.28, 'chance', color=MUTED, fontsize=8)
    ax.set_xlabel('corruption $\\nu$'); ax.set_ylabel('accuracy')
    ax.set_ylim(0, 1.05)
    ax.set_title('logistic-regression ceiling', fontsize=9, loc='left')
    _style(ax)
    fig.savefig(os.path.join(FIGS, 'pfig1_task.png'), bbox_inches='tight')
    plt.close(fig)


# ── Fig 2: readout gain calibration ───────────────────────────────
def fig_gain():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    for (wta, d), acc in GAIN_ACC.items():
        chosen = (wta, d) == (1.0, 25)
        ax.plot(GAIN_BIAS, acc, '-o', lw=2.0 if chosen else 1.2,
                ms=5.5 if chosen else 4, color=BLUE if chosen else GRID,
                zorder=3 if chosen else 2,
                label=(f'wta {wta:g}, delay {d}' + (' (used)' if chosen else '')))
    ax.axhline(0.25, color=MUTED, lw=0.9, ls='--')
    ax.text(1.55, 0.28, 'chance', color=MUTED, fontsize=8)
    ax.set_xlabel('installed weight bias ($\\times$)')
    ax.set_ylabel('frozen-decode accuracy')
    ax.set_xlim(0.97, 1.86); ax.set_ylim(0, 1.16)
    leg = ax.legend(frameon=False, fontsize=7, loc='upper left',
                    handlelength=1.4, labelspacing=0.25, borderpad=0.1)
    for t in leg.get_texts():
        t.set_color(MUTED)
    leg.get_texts()[0].set_color(BLUE)
    ax.set_title('Readout gain', fontweight='bold', loc='left', fontsize=10)
    _style(ax)

    ax = axes[1]                              # WTA sweep
    w = sorted(WTA_SWEEP)
    share = [WTA_SWEEP[k][1] for k in w]
    cons = [WTA_SWEEP[k][2] for k in w]
    nd = [WTA_SWEEP[k][3] for k in w]
    xs = np.arange(len(w))
    ax.plot(xs, share, '-o', color=BLUE, lw=1.9, ms=5)
    ax.plot(xs, cons, '-s', color=AMBER, lw=1.9, ms=5)
    ax.text(xs[-1] - 0.15, share[-1] + 0.09, 'winner share', color=BLUE,
            fontsize=8, ha='right')
    ax.text(xs[0] - 0.1, cons[0] + 0.06, 'choice consistency', color=AMBER,
            fontsize=8, ha='left')
    for i, n in enumerate(nd):                 # green row: distinct winners
        ax.text(xs[i], 0.045, f'{n}', ha='center', fontsize=8.5, color=GREEN)
    ax.axhline(0.25, color=MUTED, lw=0.9, ls='--')
    ax.text(xs[0] - 0.1, 0.28, 'chance', color=MUTED, fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([f'{k:g}' for k in w])
    ax.set_xlabel('lateral inhibition strength\n'
                  '(green: distinct winners across the 4 classes)')
    ax.set_ylabel('fraction')
    ax.set_xlim(-0.5, len(w) - 0.5); ax.set_ylim(0, 1.16)
    ax.set_title('Competition regimes', fontweight='bold', loc='left', fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'pfig2_gain.png'), bbox_inches='tight')
    plt.close(fig)


# ── Fig 3: the 700-trial session ──────────────────────────────────
def fig_session():
    batch = 50
    tc = np.array(P['train_curve']); st = np.array(P['sel_trace'])
    rt = np.array(P['rate_trace'])
    x = (np.arange(len(tc)) + 1) * batch
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 5.4), sharex=True)

    ax = axes[0]
    ax.plot(x, tc, '-o', color=BLUE, lw=1.9, ms=4)
    ax.axhline(P['chance'], color=MUTED, lw=0.9, ls='--')
    ax.text(x[-1], 0.055, 'chance', color=MUTED, fontsize=8, ha='right')
    ax.set_ylabel('accuracy'); ax.set_ylim(0, 0.62)
    ax.set_title('Training accuracy never departs from chance',
                 fontweight='bold', loc='left', fontsize=10)
    _style(ax)

    ax = axes[1]
    ax.plot(x, st, '-o', color=AMBER, lw=1.9, ms=4)
    ax.axhline(0, color=MUTED, lw=0.9, ls='--')
    ax.set_ylabel('selectivity index')
    ax.set_title('Class-specific structure appears, then is destroyed',
                 fontweight='bold', loc='left', fontsize=10)
    _style(ax)

    ax = axes[2]
    ax.plot(x, rt, '-o', color=GREEN, lw=1.9, ms=4)
    ax.axhline(5.0, color=MUTED, lw=0.9, ls='--')
    ax.text(x[-1], 1.15, 'homeostatic set-point', color=MUTED, fontsize=8,
            ha='right')
    ax.set_yscale('log')
    ax.set_ylabel('population rate (Hz)'); ax.set_xlabel('training trial')
    ax.set_title('Rate excursions of two orders of magnitude',
                 fontweight='bold', loc='left', fontsize=10)
    _style(ax)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'pfig3_session.png'), bbox_inches='tight')
    plt.close(fig)


# ── Fig 4: the mechanism ──────────────────────────────────────────
def fig_mechanism():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9),
                             gridspec_kw={'width_ratios': [1.15, 1, 1]})
    ax = axes[0]
    ax.plot(DIAG_TRIAL, DIAG_RO_MEAN, '-o', color=BLUE, lw=2.0, ms=6)
    ax.plot(DIAG_TRIAL, DIAG_RES_MEAN, '-s', color=GREEN, lw=1.6, ms=5)
    ax.axhline(0.22, color=MUTED, lw=0.9, ls='--')
    ax.text(88, 0.155, 'initial value', color=MUTED, fontsize=7.5, ha='right')
    ax.text(97, DIAG_RO_MEAN[-1] + 0.045, 'readout', color=BLUE, fontsize=8,
            ha='right')
    ax.text(106, DIAG_RES_MEAN[-1] + 0.045, 'recurrent', color=GREEN, fontsize=8,
            ha='right')
    ax.set_xlabel('trial'); ax.set_ylabel('mean weight')
    ax.set_xlim(18, 108); ax.set_ylim(0, 0.70)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_title('Readout weights oscillate', fontweight='bold', loc='left',
                 fontsize=9.5)
    _style(ax)

    S = np.array(P['S_final'])                 # selectivity matrix
    ax = axes[1]
    im = ax.imshow(S, cmap='Blues')
    for i in range(len(S)):
        for j in range(len(S)):
            ax.text(j, i, f'{S[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if S[i, j] > S.max() * 0.6 else INK)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xlabel('motor group'); ax.set_ylabel('class (exclusive pixels)')
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Structure by row, not column', fontweight='bold', loc='left',
                 fontsize=9.5)

    C = np.array(P['confusion_tail'], float)   # confusion, final fifth
    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    ax = axes[2]
    im = ax.imshow(Cn, cmap='Blues', vmin=0, vmax=1)
    for i in range(Cn.shape[0]):
        for j in range(Cn.shape[1]):
            ax.text(j, i, f'{Cn[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                    color='white' if Cn[i, j] > 0.5 else INK)
    ax.set_xticks(range(5)); ax.set_xticklabels(['0', '1', '2', '3', 'none'])
    ax.set_yticks(range(4))
    ax.set_xlabel('chosen group'); ax.set_ylabel('true class')
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Collapse onto group 0', fontweight='bold', loc='left',
                 fontsize=9.5)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'pfig4_mechanism.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig_task(); fig_gain(); fig_session(); fig_mechanism()
    print(f"wrote 4 figures to {FIGS}")
