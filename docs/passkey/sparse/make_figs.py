"""fig_sparse.png from the Phase B gate.json files (docs/passkey/sparse/silence_k*/ and filler_k*/).

    python docs/passkey/sparse/make_figs.py [root]

(a) STP_RES u-probe(k): accuracy of the key from the reservoir axons' facilitation u at the end of
    token kpos + k, SILENCE vs FILLER, one line per kept k; the end-of-chunk point is marked
    separately at the right. Grey band: chance 0.10 +- 1.96 SE at n_test = 200; dashed line: the
    0.30 bar of H1/H2.
(b) take-up, ping read (validation-selected primary amplitude) and question read for FROZEN and
    STP_RES in SILENCE and FILLER, one group per (k, condition). Error bars: +-1 binomial SE.
Colours are the Okabe-Ito blue / bluish green / vermillion (checked with the dataviz palette
validator: colour-blind separation passes); lobes and k are also told apart by hatch, line style
and marker, so no meaning rests on colour alone.
"""
import glob
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else HERE
CHANCE = 0.10
BLUE, GREEN, VERM, GREY, INK = '#0072B2', '#009E73', '#D55E00', '#9a9a9a', '#222222'
COND_COL = {'SILENCE': BLUE, 'FILLER': VERM}
K_STYLE = [('-', 'o'), ('--', 's'), (':', '^'), ('-.', 'D')]
OFFSETS = [0, 1, 2, 3, 4, 6, 8, 12, 16]


def load(root):
    runs = {}
    for p in sorted(glob.glob(os.path.join(root, '*', 'gate.json'))):
        name = os.path.basename(os.path.dirname(p))
        m = re.fullmatch(r'(silence|filler)_k(\d+)', name)
        if m:
            runs[(m.group(1).upper(), int(m.group(2)))] = json.load(open(p, encoding='utf-8'))
    return runs


def se(p, n):
    return math.sqrt(max(p * (1 - p), 0.0) / n) if n else 0.0


def main():
    runs = load(ROOT)
    if not runs:
        print('no silence_k*/filler_k* gate.json found under', ROOT)
        return
    ks = sorted({k for _, k in runs})
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#555555', 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(14.5, 6.6), gridspec_kw={'width_ratios': [1, 1.25]})

    # ---- (a) u-probe(k), STP_RES
    xpos = {o: i for i, o in enumerate(OFFSETS)}
    x_end = len(OFFSETS) + 0.6
    n_ref = 200
    band = 1.96 * se(CHANCE, n_ref)
    axa.axhspan(CHANCE - band, CHANCE + band, color=GREY, alpha=0.30, lw=0, zorder=0)
    axa.axhline(0.30, color=INK, ls=(0, (5, 3)), lw=1.1, zorder=1)
    ymax = 0.0
    for cond in ('SILENCE', 'FILLER'):
        for ik, k in enumerate(ks):
            g = runs.get((cond, k))
            if not g:
                continue
            ls, mk = K_STYLE[ik % len(K_STYLE)]
            up = g['lobes']['STP_RES'].get('u_probe') or {}
            xs, ys, es = [], [], []
            for o in OFFSETS:
                e = up.get(str(o))
                if e:
                    xs.append(xpos[o]); ys.append(e['acc']); es.append(se(e['acc'], e['n_test']))
            if xs:
                axa.errorbar(xs, ys, yerr=es, color=COND_COL[cond], ls=ls, marker=mk, ms=6, lw=1.6, capsize=2,
                             mfc=COND_COL[cond], mec='white', mew=0.8, zorder=3)
                ymax = max(ymax, max(ys) + max(es))
            ue = g['lobes']['STP_RES'].get('u_end_of_chunk')
            if ue:
                axa.errorbar([x_end + 0.18 * (ik - (len(ks) - 1) / 2) + (0.0 if cond == 'SILENCE' else 0.06)], [ue['acc']],
                             yerr=[se(ue['acc'], ue['n_test'])], color=COND_COL[cond], marker='*', ms=13, ls='none',
                             mec='white', mew=0.8, capsize=2, zorder=4)
                ymax = max(ymax, ue['acc'] + se(ue['acc'], ue['n_test']))
    axa.axvline(len(OFFSETS) - 0.2, color='#bbbbbb', lw=0.8)
    axa.set_xticks(list(range(len(OFFSETS))) + [x_end])
    axa.set_xticklabels([str(o) for o in OFFSETS] + ['end of\nchunk'])
    axa.set_xlim(-0.5, x_end + 0.7)
    axa.set_ylim(0, max(0.45, ymax * 1.15))
    axa.set_xlabel('tokens after the digit (100 ms each); star = end of the 64-token chunk')
    axa.set_ylabel('key accuracy from facilitation u (test)')
    axa.set_title('(a) STP_RES facilitation-u probe', loc='left', fontsize=11, color=INK)
    handles = [Line2D([0], [0], color=BLUE, lw=1.8, label="SILENCE (input off after the digit's last appearance)"),
               Line2D([0], [0], color=VERM, lw=1.8, label='FILLER (full drive)')]
    for ik, k in enumerate(ks):
        ls, mk = K_STYLE[ik % len(K_STYLE)]
        handles.append(Line2D([0], [0], color='#444444', ls=ls, marker=mk, ms=6, lw=1.4, label=f'k = {k}'))
    handles.append(Line2D([0], [0], color='#444444', marker='*', ms=11, ls='none', label='end of chunk'))
    handles.append(Line2D([0], [0], color=INK, ls=(0, (5, 3)), lw=1.1, label='bar 0.30 (H1, H2)'))
    handles.append(Patch(facecolor=GREY, alpha=0.30, label='chance 0.10 ± 1.96 SE (n_test 200)'))
    axa.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5, frameon=False)
    axa.grid(axis='y', color='#e5e5e5', lw=0.6, zorder=0)

    # ---- (b) take-up, ping reads, question read
    groups = [(cond, k) for k in ks for cond in ('SILENCE', 'FILLER') if (cond, k) in runs]
    measures = [('take-up (digit + 3 tokens)', BLUE, lambda r: (r['encode_at_key'], None)),
                ('ping read, best amplitude on validation', GREEN,
                 lambda r: (((r.get('ping') or {}).get('primary') or {}).get('acc'), None)),
                ('question read', VERM, lambda r: (r['read_d0'], None))]
    lobes = [('FROZEN', None), ('STP_RES', '////')]
    bw = 0.12
    n_bars = len(measures) * len(lobes)
    for gi, (cond, k) in enumerate(groups):
        g = runs[(cond, k)]
        n = g['n_test']
        for mi, (mname, col, fn) in enumerate(measures):
            for li, (lobe, hatch) in enumerate(lobes):
                val, _ = fn(g['lobes'][lobe])
                if val is None:
                    continue
                x = gi + (mi * len(lobes) + li - (n_bars - 1) / 2) * bw
                axb.bar(x, val, width=bw * 0.92, color=col, hatch=hatch, edgecolor='white' if hatch is None else 'white',
                        lw=0.0, zorder=3)
                axb.errorbar([x], [val], yerr=[se(val, n)], color=INK, lw=0.9, capsize=1.5, ls='none', zorder=4)
                axb.text(x, val + se(val, n) + 0.012, f'{val:.2f}', ha='center', va='bottom', fontsize=6.8, color=INK, rotation=90)
    axb.axhline(CHANCE, color='#555555', ls=(0, (2, 2)), lw=1.0, zorder=2)
    axb.axhline(0.70, color=INK, ls=(0, (5, 3)), lw=1.1, zorder=2)
    axb.set_xticks(range(len(groups)))
    axb.set_xticklabels([f'k = {k}\n{cond}' for cond, k in groups])
    axb.set_xlim(-0.6, len(groups) - 0.4)
    axb.set_ylim(0, 1.12)
    axb.set_ylabel('key accuracy (test, 200 episodes)')
    axb.set_xlabel('kept k, condition (bars ± 1 binomial SE)')
    axb.set_title('(b) take-up, ping read and question read', loc='left', fontsize=11, color=INK)
    hb = [Patch(facecolor=c, label=m) for m, c, _ in measures]
    hb += [Patch(facecolor='#dddddd', edgecolor='#666666', label='FROZEN (left bar of each pair)'),
           Patch(facecolor='#dddddd', edgecolor='#666666', hatch='////', label='STP_RES (hatched, right bar)')]
    hb += [Line2D([0], [0], color='#555555', ls=(0, (2, 2)), lw=1.0, label='chance 0.10'),
           Line2D([0], [0], color=INK, ls=(0, (5, 3)), lw=1.1, label='gate 0.70')]
    axb.legend(handles=hb, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.2, frameon=False)
    axb.grid(axis='y', color='#e5e5e5', lw=0.6, zorder=0)
    c0 = next(iter(runs.values()))['config']
    n_ep = next(iter(runs.values()))['episodes']
    sub = (f"Sparse k-winners input code, passkey lobe, {c0['token_ms']:g} ms per token, GPT-2 layer {c0['layer']}, "
           f"{n_ep:,} episodes; bias {c0['bias']:g}, sel-bias {c0['sel_bias']:g}, gain {c0['gain']:g}.\n"
           f"FROZEN write rate calibrated to {c0['target_hz']:g} Hz; STP_RES shares FROZEN's weight scale, its rec_scale "
           f"rate-matched at k = 8 (8.47) but not at k = 4 (no crossing; 0.25, 3.32 Hz vs 2.98 Hz).")
    fig.text(0.01, 0.005, sub, fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = os.path.join(ROOT, 'fig_sparse.png')
    fig.savefig(out, dpi=170, facecolor='white')
    print('wrote', out)


if __name__ == '__main__':
    main()
