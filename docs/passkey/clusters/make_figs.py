"""fig_clusters.png: (a) Phase A cluster-memory probe, (b) Phase B passkey bars, (c) cluster code.

Reads phase_a.json, phase_b.json and posthoc_cluster_code.json (run phase_a.py, phase_b.py and
posthoc_cluster_code.py first).

    python docs/passkey/clusters/make_figs.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = '#222222', '#666666', '#e5e5e5'
# colour-blind-safe (Okabe-Ito)
COL = {8: '#0072B2', 16: '#D55E00', 0: '#555555'}
JSTYLE = {2: ':', 4: '-', 8: '--', 1: '-'}


def main():
    A = json.load(open(os.path.join(HERE, 'phase_a.json'), encoding='utf-8'))
    B = json.load(open(os.path.join(HERE, 'phase_b.json'), encoding='utf-8'))
    Q = json.load(open(os.path.join(HERE, 'posthoc_cluster_code.json'), encoding='utf-8'))
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(16, 5.6), gridspec_kw={'width_ratios': [1.2, 1.1, 0.8]})

    # (a) Phase A: ping decoding above chance against the silence, STP_RES (solid markers) and FROZEN
    for r in A['configs']:
        C, J = r['C'], r['J']
        ds = sorted(float(d) for d in r['by_delay'])
        for lobe, mk, alpha in (('STP_RES', 'o', 1.0), ('FROZEN', 'x', 0.45)):
            v = [r['by_delay'][str(d)][lobe]['ping'] - r['by_delay'][str(d)][lobe]['chance'] if str(d) in r['by_delay']
                 else r['by_delay'][d][lobe]['ping'] - r['by_delay'][d][lobe]['chance'] for d in ds]
            ax.plot(ds, v, color=COL[C], ls=JSTYLE.get(J, '-'), marker=mk, alpha=alpha, lw=1.6 if lobe == 'STP_RES' else 1.0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axhline(0.30, color=INK, ls='--', lw=1.0)
    ax.text(2.02, 0.31, 'bar +0.30', fontsize=8.5, color=INK, va='bottom', ha='right')
    ax.set_xticks([0.5, 1, 2]); ax.set_xlabel('silence before the ping (s)')
    ax.set_ylabel('ping decoding of the stimulated group, minus chance')
    ax.set_title('(a) Phase A: one cluster stimulated, then silence, then a ping', loc='left', fontsize=10.5)
    h = [Line2D([0], [0], color=COL[8], lw=1.6, label='C = 8'), Line2D([0], [0], color=COL[16], lw=1.6, label='C = 16'),
         Line2D([0], [0], color=COL[0], lw=1.6, label='no clusters (control)'),
         Line2D([0], [0], color=INK, ls=':', label='J = 2'), Line2D([0], [0], color=INK, ls='-', label='J = 4'),
         Line2D([0], [0], color=INK, ls='--', label='J = 8'),
         Line2D([0], [0], color=INK, marker='o', ls='none', label='STP_RES'),
         Line2D([0], [0], color=INK, marker='x', ls='none', alpha=0.5, label='FROZEN')]
    ax.legend(handles=h, fontsize=8, ncol=2, frameon=False, loc='upper right')
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_ylim(-0.1, 0.85)

    # (b) Phase B: the registered measures, clustered (C8 J4) vs random wiring (sparse k = 8)
    runs = B['runs']
    def get(run, lobe, key):
        s = runs[run][lobe]
        return s['ping_primary'][1] if key == 'ping' else s[key]
    cats = [('ping read\nSILENCE (H3)', 'silence', 'ping'), ('ping read\nFILLER (H4)', 'filler', 'ping'),
            ('u at chunk end\nSILENCE (H1)', 'silence', 'u_end'), ('question read\nSILENCE', 'silence', 'question')]
    clus = {'silence': next(k for k in runs if k.startswith('silence_C')), 'filler': next(k for k in runs if k.startswith('filler_C'))}
    rand = {'silence': 'sparse_random_silence_k8', 'filler': 'sparse_random_filler_k8'}
    x = np.arange(len(cats)); w = 0.2
    for i, (lab, cond, key) in enumerate(cats):
        vals = [get(clus[cond], 'STP_RES', key), get(rand[cond], 'STP_RES', key), get(clus[cond], 'FROZEN', key)]
        for j, (v, c, hatch) in enumerate(zip(vals, [COL[8], COL[0], '#bbbbbb'], ['', '', '//'])):
            bx.bar(i + (j - 1) * w, v, w, color=c, hatch=hatch, edgecolor='white')
            bx.text(i + (j - 1) * w, v + 0.01, f'{v:.2f}', ha='center', fontsize=7.5, rotation=90)
    bx.axhline(0.10, color=MUTED, ls=':', lw=1.0); bx.axhline(0.30, color=INK, ls='--', lw=1.0)
    bx.set_xticks(x); bx.set_xticklabels([c[0] for c in cats], fontsize=8.5)
    bx.set_ylim(0, 0.75); bx.set_ylabel('key accuracy (test, 200 episodes; chance 0.10)')
    bx.set_title('(b) Phase B: the passkey (C = 8, J = 4)', loc='left', fontsize=10.5)
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL[8], label='STP_RES, clustered'),
                       plt.Rectangle((0, 0), 1, 1, color=COL[0], label='STP_RES, random wiring (sparse k = 8)'),
                       plt.Rectangle((0, 0), 1, 1, color='#bbbbbb', hatch='//', label='FROZEN, clustered'),
                       Line2D([0], [0], color=INK, ls='--', label='registered bar 0.30'),
                       Line2D([0], [0], color=MUTED, ls=':', label='chance 0.10')], fontsize=8, frameon=False, loc='upper right')
    bx.grid(axis='y', color=GRID, lw=0.6)

    # (c) post hoc: how many clusters a token drives, and the key from group-level input
    labels = ['C = 8', 'C = 16']
    drv = [Q['C8']['groups_driven_all_tokens_mean'], Q['C16']['groups_driven_all_tokens_mean']]
    dig = [Q['C8']['groups_driven_digit_mean'], Q['C16']['groups_driven_digit_mean']]
    xs = np.arange(2)
    cx.bar(xs - 0.18, dig, 0.36, color=COL[8], label='digit tokens')
    cx.bar(xs + 0.18, drv, 0.36, color='#56B4E9', label='all tokens')
    for i in range(2):
        cx.text(xs[i] - 0.18, dig[i] + 0.1, f'{dig[i]:.1f}', ha='center', fontsize=8)
        cx.text(xs[i] + 0.18, drv[i] + 0.1, f'{drv[i]:.1f}', ha='center', fontsize=8)
        cx.plot([xs[i] - 0.4, xs[i] + 0.4], [8 if i == 0 else 16] * 2, color=INK, lw=0.8)
        cx.text(xs[i], (8 if i == 0 else 16) + 0.2, f'all {8 if i == 0 else 16} clusters', ha='center',
                fontsize=8, color=INK)
    cx.set_xticks(xs); cx.set_xticklabels(labels)
    cx.set_ylabel('clusters driven by one token (k = 8 code)')
    cx.set_ylim(0, 17.5)
    cx.set_title('(c) Post hoc: one token drives many clusters', loc='left', fontsize=10.5)
    cx.legend(fontsize=8, frameon=False, loc='upper left')
    cx.text(0.5, 0.62, f"mean Jaccard overlap of digits' cluster sets:\nC = 8: {Q['C8']['mean_jaccard_between_digits']:.2f}, "
            f"C = 16: {Q['C16']['mean_jaccard_between_digits']:.2f}", transform=cx.transAxes, ha='center', fontsize=8, color=MUTED)
    cx.grid(axis='y', color=GRID, lw=0.6)

    fig.text(0.01, 0.005, 'Clustered lobe: 240 excitatory neurons in C clusters (within-cluster p 0.4, weight J x w_res_e), '
             'each fed by its own sensory group (in_sel 0.9); k-winners code k = 8, 3 Hz, 100 ms per token, 1,000 episodes.',
             fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(HERE, 'fig_clusters.png'), dpi=160, facecolor='white')
    print('wrote', os.path.join(HERE, 'fig_clusters.png'))


if __name__ == '__main__':
    main()
