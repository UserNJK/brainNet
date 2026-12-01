"""
confirm_new_seeds.py — PLAN.md addendum 4: the capped floor default on seeds
that played no part in choosing the cap (32-39), paired with legacy_cap.

    python experiments/degree_floor/confirm_new_seeds.py   # ~1 min on the GPU

NEW-DEFAULT passes degree_mode='floor' and no other floor settings, so it runs
the floor's own defaults (max_out_degree=50, unprotected pruning, top-ups on);
the script asserts that these are still the configuration being checked. (When
this ran, the floor was the library default; it is opt-in since.) Same study
settings as run_all.sh. Writes confirm_new_seeds.json next to this file.
"""
from __future__ import annotations
import os, io, json, itertools, contextlib
import numpy as np
from bioneuron import pattern_battery as pb, pattern_gpu as pg
from bioneuron.core import NeuronParams

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = list(range(32, 40))
KW = dict(N=150, n_trials=600, taskdef=pb.task_def('rowcount'), neuromod_lr=0.005,
          n_test_blocks=10, probes_per_noise=20, group_size=20, exemplar_reps=10,
          grow=True)
ARMS = {'LEGACY': dict(degree_mode='legacy_cap'), 'NEW-DEFAULT': dict(degree_mode='floor')}


def exact_signflip(d):
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def boot_ci(d, reps=20_000, seed=0):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    p = NeuronParams(degree_mode='floor')
    assert (p.max_out_degree, p.floor_protects_pruning, p.floor_topups) \
        == (50, False, True), "the floor defaults are not the ones PLAN.md checks"
    out = {'seeds': SEEDS, 'arms': {}}
    for arm, extra in ARMS.items():
        with contextlib.redirect_stdout(io.StringIO()):
            recs = pg.run_sessions_batched([('LEARN', s) for s in SEEDS], device='cuda',
                                           **KW, **extra)
        tr = [r['syn_trace'] for r in recs]
        out['arms'][arm] = dict(
            acc=[r['final_test']['0.00'] for r in recs],
            peak=[max(t) for t in tr], end=[r['n_synapses'] for r in recs],
            collapse=[bool(t[-1] < 0.6 * max(t)) for t in tr],
            rate_max=[r['rate_max'] for r in recs])
        a = out['arms'][arm]
        print(f"{arm:12s} acc {np.mean(a['acc']):.3f}  per seed {a['acc']}  "
              f"syn peak {np.mean(a['peak']):.0f} end {np.mean(a['end']):.0f}  "
              f"collapses {sum(a['collapse'])}/{len(SEEDS)}")
    d = np.array(out['arms']['NEW-DEFAULT']['acc']) - np.array(out['arms']['LEGACY']['acc'])
    lo, hi = boot_ci(d)
    c1 = sum(out['arms']['NEW-DEFAULT']['collapse']) == 0
    c2 = bool(d.mean() >= -0.05)
    out['contrast'] = dict(diff_mean=float(d.mean()), ci=[lo, hi], p=exact_signflip(d),
                           per_seed=d.tolist(), wins=int((d > 0).sum()),
                           ties=int((d == 0).sum()), losses=int((d < 0).sum()))
    out['criteria'] = dict(C1_no_collapses=c1, C2_mean_diff_ge_minus_0_05=c2,
                           justified=bool(c1 and c2))
    print(f"NEW-DEFAULT - LEGACY {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}] "
          f"p={out['contrast']['p']:.3f}  (+{out['contrast']['wins']} "
          f"={out['contrast']['ties']} -{out['contrast']['losses']})")
    print('criteria', out['criteria'])
    json.dump(out, open(os.path.join(HERE, 'confirm_new_seeds.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
