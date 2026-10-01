"""
analyze_controls.py — paired significance tests for the orientation-4 control study.

The three conditions are a PAIRED design: for a given seed they share initial
weights, the torch noise stream and the held-out probe sets, differing only in
what the reward signal carries. The unit of analysis is therefore the seed, not
the probe, and the correct test is paired.

Pre-specified before the 8-seed data existed:

  PRIMARY    LEARN vs SHUFFLED on clean (m=0) accuracy. m=0 is the unseen
             prototype; m=1 is the training distribution (only 72 class/mask
             pairs exist at m=1 and 500 trials visit essentially all of them),
             so m=1 is reported but is not the primary endpoint.
  SECONDARY  LEARN vs FROZEN on clean accuracy; LEARN vs SHUFFLED on the
             selectivity index.
  Family of 3, Holm-corrected. Two-sided exact sign-flip permutation test
  (2^n sign assignments enumerated), with Wilcoxon signed-rank as a check.

    python analyze_controls.py [--json pattern_study8.json]
"""
from __future__ import annotations
import os, json, argparse, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def exact_signflip(d, n_max_exact=20):
    """Two-sided exact paired permutation test on the mean of d."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= n_max_exact:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        means = np.abs((signs * d).mean(axis=1))
        return float((means >= obs - 1e-12).mean())
    rng = np.random.default_rng(0)
    s = rng.choice([-1.0, 1.0], size=(200000, n))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


def holm(pvals, labels):
    order = np.argsort(pvals)
    m = len(pvals); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        run = max(run, val)
        adj[i] = min(1.0, run)
    return {labels[i]: float(adj[i]) for i in range(m)}


def boot_ci(d, reps=20000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    m = rng.choice(d, size=(reps, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='pattern_study8.json')
    a = ap.parse_args()
    D = json.load(open(os.path.join(HERE, a.json)))
    S = D['sessions']
    seeds = sorted({s['seed'] for s in S})
    by = {(s['condition'], s['seed']): s for s in S}
    conds = [c for c in ('LEARN', 'SHUFFLED', 'FROZEN') if any(c == s['condition'] for s in S)]
    print(f"{a.json}: {len(S)} sessions | conditions {conds} | seeds {seeds}")

    # sanity: the pairing claim. Untrained block-0 accuracy should match across
    # conditions within a seed if they really share initial weights and probes.
    same = all(by[(conds[0], sd)]['test_blocks'][0]['acc_by_noise'] ==
               by[(c, sd)]['test_blocks'][0]['acc_by_noise']
               for sd in seeds for c in conds if (c, sd) in by)
    print(f"pairing check (identical block-0 accuracy within seed): {same}")

    def get(cond, key):
        if key == 'sel':
            return np.array([by[(cond, sd)]['sel_final'] for sd in seeds])
        return np.array([by[(cond, sd)]['final_test'][key] for sd in seeds])

    tests = [('LEARN vs SHUFFLED, clean (m=0)', 'LEARN', 'SHUFFLED', '0.00'),
             ('LEARN vs FROZEN, clean (m=0)', 'LEARN', 'FROZEN', '0.00'),
             ('LEARN vs SHUFFLED, selectivity', 'LEARN', 'SHUFFLED', 'sel')]
    rows, praw, skipped = [], [], []
    for name, a_, b_, key in tests:
        x, y = get(a_, key), get(b_, key)
        d = x - y
        if not np.all(np.isfinite(d)):
            # e.g. the selectivity index is undefined on tasks where no class
            # owns exclusive pixels. Drop the comparison entirely rather than
            # let NaN propagate into the test and the multiplicity correction.
            skipped.append(name)
            continue
        p = exact_signflip(d)
        dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.inf
        lo, hi = boot_ci(d)
        rows.append(dict(test=name, mean_a=float(x.mean()), sd_a=float(x.std(ddof=1)),
                         mean_b=float(y.mean()), sd_b=float(y.std(ddof=1)),
                         diff=float(d.mean()), ci=[lo, hi], dz=float(dz),
                         p_raw=p, per_seed=[round(v, 3) for v in d]))
        praw.append(p)
    adj = holm(praw, [r['test'] for r in rows])

    live = [t for t in tests if t[0] not in skipped]
    try:
        from scipy.stats import wilcoxon
        for r, (name, a_, b_, key) in zip(rows, live):
            d = get(a_, key) - get(b_, key)
            r['p_wilcoxon'] = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception as e:                                  # optional dependency
        print('(wilcoxon unavailable:', e, ')')
    if skipped:
        print('skipped (metric undefined for this task): ' + '; '.join(skipped))

    n = len(seeds)
    print(f"\nn = {n} paired seeds; two-sided exact sign-flip test "
          f"(min attainable p = {2/2**n:.4f}); Holm over {len(rows)} live "
          f"comparison{'s' if len(rows) != 1 else ''}\n")
    for r in rows:
        r['p_holm'] = adj[r['test']]
        print(f"{r['test']}")
        print(f"   {r['mean_a']:.3f} +- {r['sd_a']:.3f}  vs  {r['mean_b']:.3f} +- {r['sd_b']:.3f}"
              f"   diff {r['diff']:+.3f}  95% CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")
        w = f" | wilcoxon p={r['p_wilcoxon']:.4f}" if 'p_wilcoxon' in r else ''
        print(f"   dz {r['dz']:+.2f} | p_exact {r['p_raw']:.4f} | p_holm {r['p_holm']:.4f}{w}")
        print(f"   per-seed differences: {r['per_seed']}\n")

    # context the tests do not provide, computed for whichever task this is
    meta = D['meta']
    import sys as _sys
    _sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'src')))
    import pattern_battery as pb
    td = pb.task_def(meta['task'].split('/')[0])
    router = pb.routing_baseline(td.exemplars, td.noise_levels, n=4000)
    r_clean = router.get('0.00', float('nan'))
    learn_clean = float(get('LEARN', '0.00').mean())
    print(f"\ncontext: task {meta['task']} | chance {meta['chance']:.3f} | "
          f"routing baseline (no learning) clean {r_clean:.3f}")
    print(f"         best readout {meta.get('logreg_ceiling') or meta.get('nonlinear_ceiling')}")
    if r_clean >= learn_clean:
        print(f"         LEARN clean {learn_clean:.3f} does NOT beat the router "
              f"({r_clean:.3f}): reward-dependence, not recognition")
    else:
        print(f"         LEARN clean {learn_clean:.3f} EXCEEDS the router "
              f"({r_clean:.3f}) --- accuracy here cannot come from 'which wire fired'")

    out = dict(json=a.json, n_seeds=n, paired_check=bool(same), tests=rows,
               routing_baseline=router, chance=meta['chance'])
    with open(os.path.join(HERE, 'control_stats.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote control_stats.json')


if __name__ == '__main__':
    main()
