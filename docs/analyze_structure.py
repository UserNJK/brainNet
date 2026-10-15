"""
analyze_structure.py — does activity-grown connectivity beat matched random wiring?

Four arms, all LEARN (reward-modulated weight learning identical), all on the
row-count task, paired by seed:

    FROZEN-STRUCTURE  structure fixed at the initial microcircuit (mean 2663 syn)
    GROWN             growth cone + pruning on        (plateaus ~7700 syn; mean 7370)
    RANDOM-PLATEAU    +5023 random synapses pre-placed (mean 7660 syn)  <- density match
    RANDOM-MEAN       +3868 random synapses pre-placed (mean 6531 syn)  <- dose-response

GROWN and GROWN-NO-HOMEO are read from the CORRECTED reruns (*_v2.json). The first
runs (rowcount_grown.json, rowcount_grown_nohomeo.json) used a probe harness that
left the growth cone and pruning running during tests and are superseded; see
docs/growth_v2_correction.md for the v1 -> v2 mapping.

The decisive contrast is GROWN vs RANDOM-PLATEAU: it holds synapse count fixed,
so a difference there is about WHERE the synapses went, not how many there are.

Pre-specified Holm family (three comparisons on the primary endpoint):
    GROWN          - FROZEN-STRUCTURE   does growing help at all?
    GROWN          - RANDOM-PLATEAU     does activity-dependent placement matter?
    RANDOM-PLATEAU - FROZEN-STRUCTURE   does added density alone change anything?
RANDOM-MEAN is reported as a density dose-response check, outside the family.

Tests are paired across seeds (same seed = same initial network, same probe
stream), two-sided exact sign-flip permutation on the mean paired difference.
"""
from __future__ import annotations
import os, json, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [('FROZEN-STRUCTURE', 'rowcount_study.json'),
        ('GROWN',            'rowcount_grown_v2.json'),
        ('RANDOM-PLATEAU',   'rowcount_random.json'),
        ('RANDOM-MEAN',      'rowcount_random_mean.json'),
        ('GROWN-NO-HOMEO',   'rowcount_grown_nohomeo_v2.json')]
FAMILY = [('GROWN', 'FROZEN-STRUCTURE'),
          ('GROWN', 'RANDOM-PLATEAU'),
          ('RANDOM-PLATEAU', 'FROZEN-STRUCTURE')]
EXTRA = [('RANDOM-MEAN', 'FROZEN-STRUCTURE'), ('GROWN', 'RANDOM-MEAN'),
         ('GROWN-NO-HOMEO', 'GROWN'), ('GROWN-NO-HOMEO', 'FROZEN-STRUCTURE')]
NU = '0.00'
CHANCE = 1 / 3


def exact_signflip(d, n_max_exact=20):
    """Two-sided exact paired permutation test on the mean of d."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= n_max_exact:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())
    rng = np.random.default_rng(0)
    s = rng.choice([-1.0, 1.0], size=(200000, n))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


def holm(pvals, labels):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return {labels[i]: float(adj[i]) for i in range(m)}


def boot_ci(d, reps=20000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    m = rng.choice(d, size=(reps, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load(fn):
    p = os.path.join(HERE, fn)
    if not os.path.exists(p):
        return None
    D = json.load(open(p))
    return {s['seed']: s for s in D['sessions'] if s['condition'] == 'LEARN'}


def main():
    arms, missing = {}, []
    for name, fn in ARMS:
        a = load(fn)
        if a:
            arms[name] = a
        else:
            missing.append(f'{name} ({fn})')
    if missing:
        print('missing arms:', ', '.join(missing))
    names = [n for n, _ in ARMS if n in arms]
    seeds = sorted(set.intersection(*[set(arms[n]) for n in names]))
    print(f"arms {names}\npaired seeds {seeds}\n")

    # ── descriptives, incl. the confound the control exists to remove ──
    hdr = (f"{'arm':18s} {'held-out acc':>16s} {'exemplars/18':>13s} "
           f"{'synapses':>10s} {'peak Hz':>8s} {'mean w':>8s} {'collapse':>9s}")
    print(hdr); print('-' * len(hdr))
    stat = {}
    for n in names:
        g = lambda k: np.array([arms[n][s][k] for s in seeds], float)
        acc = np.array([arms[n][s]['final_test'][NU] for s in seeds])
        # a collapse = final synapse count far below this seed's own peak, which
        # only structural plasticity can produce (the fixed arms cannot move).
        coll = []
        for s in seeds:
            t = arms[n][s].get('syn_trace') or []
            coll.append(bool(t) and t[-1] < 0.6 * max(t))
        # drops = losses of >1000 synapses between consecutive 50-trial samples
        drp = [int((np.diff(np.array(arms[n][s].get('syn_trace') or [0, 0], float))
                    < -1000).sum()) for s in seeds]
        stat[n] = dict(acc=acc, ex=g('exemplars_solved'), syn=g('n_synapses'),
                       rate=g('rate_max'), w=g('weight_mean'),
                       collapse=np.array(coll, float),
                       drops=np.array(drp, float))
        print(f"{n:18s} {acc.mean():7.3f}+-{acc.std(ddof=1):.3f} "
              f"{stat[n]['ex'].mean():8.1f}+-{stat[n]['ex'].std(ddof=1):.1f} "
              f"{stat[n]['syn'].mean():10.0f} {stat[n]['rate'].mean():8.1f} "
              f"{stat[n]['w'].mean():8.3f} {int(sum(coll)):6d}/{len(seeds)}")
        print(f"{'':18s} per-seed acc {np.round(acc, 3).tolist()}")
        print(f"{'':18s} per-seed syn {stat[n]['syn'].astype(int).tolist()}")
        if any(coll):
            print(f"{'':18s} collapsed seeds {[s for s, c in zip(seeds, coll) if c]}")
        if sum(drp):
            print(f"{'':18s} drops of >1000 synapses {int(sum(drp))} "
                  f"(per seed {drp})")
    print(f"\nchance {CHANCE:.3f} | routing baseline 0.32 | logistic ceiling 1.00")

    def compare(a, b):
        d = stat[a]['acc'] - stat[b]['acc']
        lo, hi = boot_ci(d)
        return dict(contrast=f'{a} - {b}', d=d, p=exact_signflip(d),
                    dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0
                    else float('inf'), lo=lo, hi=hi,
                    wins=int((d > 0).sum()), n=len(d))

    def show(r, extra=''):
        print(f"  {r['contrast']:38s} {r['d'].mean():+.3f} "
              f"[{r['lo']:+.3f},{r['hi']:+.3f}] p={r['p']:.4f}{extra} "
              f"dz={r['dz']:+.2f} ({r['wins']}/{r['n']} favour first)")
        print(f"     per-seed {np.round(r['d'], 3).tolist()}")

    print("\nPRE-SPECIFIED FAMILY — held-out accuracy, exact sign-flip, Holm:")
    fam = [compare(a, b) for a, b in FAMILY if a in arms and b in arms]
    adj = holm([r['p'] for r in fam], [r['contrast'] for r in fam]) if fam else {}
    for r in fam:
        show(r, f" p_holm={adj[r['contrast']]:.4f}")

    print("\nDENSITY DOSE-RESPONSE (descriptive, outside the family):")
    ext = [compare(a, b) for a, b in EXTRA if a in arms and b in arms]
    for r in ext:
        show(r)

    out = {'seeds': seeds, 'chance': CHANCE,
           'provenance': {n: fn for n, fn in ARMS},
           'note': 'GROWN / GROWN-NO-HOMEO are the corrected reruns (v2); the first '
                   'runs left growth and pruning running during tests (superseded)',
           'endpoint': 'accuracy on held-out exemplars, clean, plasticity frozen',
           'arms': {n: {k: v.tolist() for k, v in stat[n].items()} for n in names},
           'family': [{**{k: r[k] for k in ('contrast', 'p', 'dz', 'lo', 'hi')},
                       'diff_mean': float(r['d'].mean()),
                       'p_holm': adj[r['contrast']], 'per_seed': r['d'].tolist()}
                      for r in fam],
           'dose_response': [{**{k: r[k] for k in ('contrast', 'p', 'dz')},
                              'diff_mean': float(r['d'].mean()),
                              'per_seed': r['d'].tolist()} for r in ext]}
    with open(os.path.join(HERE, 'structure_stats.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('\nwrote structure_stats.json')


if __name__ == '__main__':
    main()
