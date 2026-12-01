"""
analyze.py — the analysis PLAN.md specifies, on runs/<arm>/sessions/*.json.

    python experiments/degree_floor/analyze.py

Writes stats.json, fig_endpoint.png and fig_curves.png next to this file and
prints the tables summary.md quotes.
"""
from __future__ import annotations
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('DF_RUNS', os.path.join(HERE, 'runs'))
ARMS = [('FIXED', 'fixed'), ('GROWN-LEGACY', 'grown-legacy'), ('GROWN-FLOOR', 'grown-floor'),
        ('GROWN-FLOOR-CAP', 'grown-floor-cap'),
        ('FLOOR-CAP-NOTOPUP', 'floor-cap-notopup'),
        ('FLOOR-CAP-NOPROTECT', 'floor-cap-noprotect'),
        ('FLOOR-CAP-NEITHER', 'floor-cap-neither'),
        ('FLOOR-NOPROTECT', 'floor-noprotect')]
DEFAULT = ['GROWN-LEGACY', 'GROWN-FLOOR', 'FLOOR-NOPROTECT']
MAIN = ['FIXED', 'GROWN-LEGACY', 'GROWN-FLOOR', 'GROWN-FLOOR-CAP']
ABLATION = ['GROWN-LEGACY', 'GROWN-FLOOR-CAP', 'FLOOR-CAP-NOTOPUP',
            'FLOOR-CAP-NOPROTECT', 'FLOOR-CAP-NEITHER']
FAMILY = [('GROWN-FLOOR', 'GROWN-LEGACY'), ('GROWN-LEGACY', 'FIXED'), ('GROWN-FLOOR', 'FIXED')]
# PLAN.md addendum: the capped-floor arm, added after the first family's result
FAMILY2 = [('GROWN-FLOOR-CAP', 'GROWN-LEGACY'), ('GROWN-FLOOR-CAP', 'GROWN-FLOOR')]
# PLAN.md addendum 2: which part of the floor rule hurts
FAMILY3 = [('FLOOR-CAP-NOTOPUP', 'GROWN-FLOOR-CAP'), ('FLOOR-CAP-NOPROTECT', 'GROWN-FLOOR-CAP'),
           ('FLOOR-CAP-NEITHER', 'GROWN-LEGACY')]
# PLAN.md addendum 3: the new default (uncapped floor, unprotected pruning)
FAMILY4 = [('FLOOR-NOPROTECT', 'GROWN-LEGACY'), ('FLOOR-NOPROTECT', 'GROWN-FLOOR')]
NU = '0.00'
N_NEURONS, FLOOR = 150, 50
# Okabe-Ito, the palette this repo already validated for 3 categorical slots
# (run_pattern_study.py); every series is also direct-labelled.
COLOR = {'FIXED': '#009E73', 'GROWN-LEGACY': '#0072B2', 'GROWN-FLOOR': '#E69F00',
         'GROWN-FLOOR-CAP': '#CC79A7',     # 4th slot: the repo's HOMEO purple
         # Okabe-Ito sky blue, vermillion, black for the ablation arms
         'FLOOR-CAP-NOTOPUP': '#56B4E9', 'FLOOR-CAP-NOPROTECT': '#D55E00',
         'FLOOR-CAP-NEITHER': '#000000',
         'FLOOR-NOPROTECT': '#7f7f7f'}     # the new default; tick-labelled
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'


def load(d):
    return {r['seed']: r for r in (json.load(open(f)) for f in
                                   glob.glob(os.path.join(RUNS, d, 'sessions', '*.json')))}


def signflip(d, reps=200_000, seed=0):
    d = np.asarray(d, float)
    s = np.random.default_rng(seed).choice([-1.0, 1.0], size=(reps, len(d)))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def boot_ci(d, reps=20_000, seed=0):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
    return adj


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def _end_labels(ax, ends, x, gap):
    """Direct labels at the line ends, pushed apart to at least `gap`."""
    ends = sorted(ends)
    ys = [y for y, _ in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for y, (_, n) in zip(ys, ends):
        ax.text(x + 8, y, n, color=INK, fontsize=8, va='center')


def main():
    arms = {n: load(d) for n, d in ARMS}
    names = [n for n, _ in ARMS if arms[n]]
    seeds = sorted(set.intersection(*[set(arms[n]) for n in names]))
    print(f"arms {names}\npaired seeds n={len(seeds)}\n")
    out = dict(seeds=seeds, arms={}, validity={}, family=[])

    st = {}
    for n in names:
        rs = [arms[n][s] for s in seeds]
        tr = [r['syn_trace'] for r in rs]
        st[n] = dict(
            acc=np.array([r['final_test'][NU] for r in rs]),
            early=np.array([r['early_test'][NU] for r in rs]),
            ex=np.array([r['exemplars_solved'] for r in rs], float),
            syn=np.array([r['n_synapses'] for r in rs], float),
            syn0=np.array([r['n_synapses_initial'] for r in rs], float),
            peak=np.array([max(t) for t in tr], float),
            grown=np.array([r['end_struct'].get('n_grown', 0) for r in rs], float),
            rate=np.array([r['rate_max'] for r in rs]),
            w=np.array([r['weight_mean'] for r in rs]),
            coll=np.array([t[-1] < 0.6 * max(t) for t in tr]),
            traces=tr,
            blocks=[[(b['trial'], b['acc_by_noise'][NU]) for b in r['test_blocks']] for r in rs],
            wall=np.array([r['wall_s'] for r in rs]))
        a = st[n]
        out['arms'][n] = {k: (v.tolist() if isinstance(v, np.ndarray) else None)
                          for k, v in a.items() if k not in ('traces', 'blocks')}
        out['arms'][n] = {k: v for k, v in out['arms'][n].items() if v is not None}
        print(f"{n:13s} acc {a['acc'].mean():.3f}+-{a['acc'].std(ddof=1):.3f} "
              f"(early {a['early'].mean():.3f})  ex/18 {a['ex'].mean():.1f}  "
              f"syn init {a['syn0'].mean():.0f} peak {a['peak'].mean():.0f} "
              f"end {a['syn'].mean():.0f} [{a['syn'].min():.0f}-{a['syn'].max():.0f}]  "
              f"grown {a['grown'].mean():.0f}  rate {a['rate'].mean():.1f} Hz  "
              f"w {a['w'].mean():.3f}  collapse {int(a['coll'].sum())}/{len(seeds)}")

    # validity checks
    v = out['validity']
    if 'GROWN-LEGACY' in st:
        e = st['GROWN-LEGACY']['syn']
        v['V1_legacy_plateau'] = dict(mean_end=float(e.mean()), min=float(e.min()),
                                      max=float(e.max()), cpu_v2_mean=7370,
                                      passed=bool(6500 <= e.mean() <= 8500))
    if 'GROWN-FLOOR' in st:
        mins = [min(t) for t in st['GROWN-FLOOR']['traces']]
        mins_end = st['GROWN-FLOOR']['syn']
        lo = float(min(min(mins), mins_end.min()))
        v['V2_floor_holds'] = dict(min_recorded=lo, floor_total=FLOOR * N_NEURONS,
                                   passed=bool(lo >= FLOOR * N_NEURONS))
    if 'FIXED' in st:
        moved = [len(set(t)) > 1 or t[0] != r for t, r in
                 zip(st['FIXED']['traces'], st['FIXED']['syn'])]
        v['V3_fixed_static'] = dict(n_moved=int(sum(moved)), passed=not any(moved))
    if 'GROWN-FLOOR-CAP' in st:
        a = st['GROWN-FLOOR-CAP']
        vals = [x for t in a['traces'] for x in t] + a['syn'].tolist()
        v['V4_cap_and_floor_hold'] = dict(min=float(min(vals)), max=float(max(vals)),
                                          passed=bool(7450 <= min(vals) and max(vals) <= 7500))
    if 'FLOOR-CAP-NOTOPUP' in st and 'GROWN-FLOOR-CAP' in st:
        f = lambda n: float(np.mean([t[0] for t in st[n]['traces']]))
        gap = f('GROWN-FLOOR-CAP') - f('FLOOR-CAP-NOTOPUP')
        v['V5_topups_off'] = dict(first_sample_cap=f('GROWN-FLOOR-CAP'),
                                  first_sample_notopup=f('FLOOR-CAP-NOTOPUP'),
                                  gap=gap, passed=bool(gap >= 500))
    if 'FLOOR-CAP-NOPROTECT' in st:
        lows = [min(t) for t in st['FLOOR-CAP-NOPROTECT']['traces']]
        v['V6_protection_off'] = dict(min_recorded=float(min(lows)),
                                      n_below_7450=int(sum(x < 7450 for x in lows)),
                                      passed=bool(min(lows) < 7450))
    if 'FLOOR-NOPROTECT' in st:
        vals = [x for t in st['FLOOR-NOPROTECT']['traces'] for x in t]
        v['V7_default_floor_holds'] = dict(min_recorded=float(min(vals)),
                                           passed=bool(min(vals) >= 7400))
    print('\nvalidity', json.dumps(v, indent=1))

    def family(pairs, title):
        res = []
        for a, b in [(a, b) for a, b in pairs if a in st and b in st]:
            d = st[a]['acc'] - st[b]['acc']
            lo, hi = boot_ci(d)
            res.append(dict(contrast=f'{a} - {b}', diff_mean=float(d.mean()), ci=[lo, hi],
                            p=signflip(d),
                            dz=float(d.mean() / d.std(ddof=1)) if d.std() else 0.0,
                            wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                            losses=int((d < 0).sum()), per_seed=d.tolist()))
        if res:
            adj = holm(np.array([r['p'] for r in res]))
            print(f'\n{title} (held-out accuracy, paired sign-flip, Holm):')
            for r, pa in zip(res, adj):
                r['p_holm'] = float(pa)
                print(f"  {r['contrast']:32s} {r['diff_mean']:+.3f} [{r['ci'][0]:+.3f},"
                      f"{r['ci'][1]:+.3f}] p={r['p']:.4f} p_holm={pa:.4f} "
                      f"dz={r['dz']:+.2f} (+{r['wins']} ={r['ties']} -{r['losses']})")
        return res

    out['family'] = family(FAMILY, 'PRE-SPECIFIED FAMILY')
    out['family2'] = family(FAMILY2, 'ADDENDUM FAMILY (capped floor)')
    out['family3'] = family(FAMILY3, 'ADDENDUM 2 FAMILY (floor-rule ablations)')
    out['family4'] = family(FAMILY4, 'ADDENDUM 3 FAMILY (new default)')
    out['endpoint'] = 'final_test[0.00]: held-out exemplars, clean, plasticity and structure frozen'
    json.dump(out, open(os.path.join(HERE, 'stats.json'), 'w'), indent=1)

    # figures: endpoint per seed, and trajectories (accuracy, synapses)
    fig, ax = plt.subplots(figsize=(1.45 * len(names) + 1.0, 3.8))
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        y = st[n]['acc']
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=14, color=COLOR[n],
                   alpha=0.6, lw=0)
        m = y.mean(); se = y.std(ddof=1) / np.sqrt(len(y))
        ax.errorbar(i + 0.28, m, yerr=1.96 * se, fmt='o', color=INK, ms=5, capsize=3, lw=1.2)
        ax.text(i + 0.36, m, f'{m:.3f}', va='center', fontsize=8.5, color=INK)
    ax.axhline(1 / 3, color=MUTED, lw=0.9, ls='--')
    ax.text(len(names) - 0.5, 1 / 3 + 0.01, 'chance', fontsize=8, color=MUTED, ha='right')
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace('-', '-' + chr(10), 1) for n in names], fontsize=8, color=INK)
    ax.set_xlim(-0.5, len(names) - 0.2)
    ax.set_ylabel('held-out accuracy', color=INK)
    ax.set_title(f'Final held-out accuracy, {len(seeds)} paired seeds (mean, 95% CI)',
                 fontsize=10, color=INK, loc='left')
    _style(ax); fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'fig_endpoint.png'), dpi=160); plt.close(fig)

    def curves(arms_, fname):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
        ends1, ends2 = [], []
        for n in [n for n in arms_ if n in st]:
            b = np.array(st[n]['blocks'], float)          # [seeds, blocks, 2]
            x, y = b[0, :, 0], b[:, :, 1].mean(0)
            a1.plot(x, y, color=COLOR[n], lw=2, label=n)
            ends1.append((y[-1], n))
            L = min(len(t) for t in st[n]['traces'])
            t = np.array([tt[:L] for tt in st[n]['traces']], float).mean(0)
            xs = 50 * np.arange(1, L + 1)          # sampled after each 50-trial batch
            a2.plot(xs, t, color=COLOR[n], lw=2, label=n)
            ends2.append((t[-1], n))
        if len(ends1) <= 4:                  # more lines: the legend alone
            _end_labels(a1, ends1, 600, 0.018)
        if len(ends2) <= 4:
            _end_labels(a2, ends2, 600, 480)
        a1.axhline(1 / 3, color=MUTED, lw=0.9, ls='--')
        a1.set_title('Held-out accuracy per test block (mean over seeds)', fontsize=10,
                     color=INK, loc='left')
        a1.set_xlabel('trial', color=INK); a1.set_xlim(0, 800)
        a2.axhline(FLOOR * N_NEURONS, color=MUTED, lw=0.9, ls=':')
        a2.text(5, FLOOR * N_NEURONS + 150, 'floor total, 50 x 150', fontsize=8, color=MUTED)
        a2.set_title('Synapse count (mean over seeds)', fontsize=10, color=INK, loc='left')
        a2.set_xlabel('trial', color=INK); a2.set_xlim(0, 800)
        for a in (a1, a2):
            _style(a); a.legend(frameon=False, fontsize=8, loc='best')
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, fname), dpi=160); plt.close(fig)

    curves(MAIN, 'fig_curves.png')
    curves(ABLATION, 'fig_ablation.png')
    curves(DEFAULT, 'fig_default.png')
    print('\nwrote stats.json, fig_endpoint.png, fig_curves.png, fig_ablation.png, fig_default.png')


if __name__ == '__main__':
    main()
