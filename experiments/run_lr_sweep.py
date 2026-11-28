"""
run_lr_sweep.py — does reducing the consolidation rate fix the instability?

The 700-trial session in the extension paper oscillated instead of converging.
The diagnosis was that the three-factor consolidation step is 1-2 orders of
magnitude too large: with neuromod_lr=0.08 over a 120-step settle window at
dt_ms=0.5, |dw| per trial is approximately 6.5*e0, i.e. >=7% of a readout weight
per trial. This sweeps neuromod_lr and asks whether the weight structure settles.

PRIMARY endpoint is convergence, not accuracy: `sel_churn_tail`, the mean
absolute change in the selectivity index between consecutive batches over the
second half of the run. A step that is too large keeps this high no matter how
long the run. Accuracy is secondary, because a rule can converge to a wrong
solution and that is still informative.

    python run_lr_sweep.py                         # full sweep
    python run_lr_sweep.py --trials 300 --seeds 1  # quick look
"""
from __future__ import annotations
import os, sys, json, time, argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.abspath(os.path.join(HERE, '..', 'docs'))
OUT = os.path.join(DOCS, 'lr_sweep.json')

# 0.08 is the published default and acts as the control arm.
LRS = [0.08, 0.02, 0.005, 0.001, 0.0002]


def _job(spec):
    lr, seed, kw = spec
    import torch
    torch.set_num_threads(1)
    from bioneuron import pattern_battery as pb
    t0 = time.time()
    r = pb.run_session('LEARN', seed=seed, device=torch.device('cpu'),
                       verbose=False, neuromod_lr=lr, **kw)
    r['wall_s'] = time.time() - t0
    print(f"  lr={lr:<7g} seed {seed} | {r['wall_s']/60:5.1f} min "
          f"| sel_churn_tail {r['sel_churn_tail']:.3f} "
          f"| sel_tail {r['sel_tail']:+.3f} "
          f"| readout w {r['ro_min']:.3f}-{r['ro_max']:.3f} "
          f"| acc {list(r['final_test'].values())} "
          f"| rate_max {r['rate_max']:.0f} Hz", flush=True)
    return r


def main():
    from bioneuron import pattern_battery as pb
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=700)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--blocks', type=int, default=6)
    ap.add_argument('--probes', type=int, default=12)
    ap.add_argument('--N', type=int, default=200)
    ap.add_argument('--task', default='random',
                    choices=['random', 'shapes', 'posinv'])
    ap.add_argument('--posinv-net', default='',
                    help='JSON dict of build_pattern_net overrides (posinv arms)')
    ap.add_argument('--exemplar-reps', type=int, default=10)
    ap.add_argument('--group-size', type=int, default=20)
    ap.add_argument('--isolate', action='store_true',
                    help='credit isolation: clear eligibility and dopamine each trial')
    ap.add_argument('--lrs', default='', help='comma list overriding the default rates')
    ap.add_argument('--out', default='', help='JSON path (default docs/lr_sweep.json)')
    a = ap.parse_args()
    lrs = [float(x) for x in a.lrs.split(',')] if a.lrs else LRS
    out_path = a.out or OUT

    kw = dict(n_trials=a.trials, N=a.N, n_test_blocks=a.blocks,
              probes_per_noise=a.probes, task=a.task, group_size=a.group_size,
              isolate_credit=a.isolate, exemplar_reps=a.exemplar_reps,
              posinv_net=json.loads(a.posinv_net) if a.posinv_net else None)
    specs = [(lr, s, kw) for lr in lrs for s in range(a.seeds)]
    print(f"{len(specs)} sessions ({len(lrs)} rates x {a.seeds} seeds), "
          f"{a.trials} trials, {a.workers} workers")
    print("PRIMARY endpoint: sel_churn_tail (lower = converging)\n")

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(_job, specs):
            rows.append(r)
    print(f"\nTOTAL {(time.time()-t0)/60:.1f} min")

    # ── aggregate per learning rate ──
    def ms(x):
        x = np.asarray(x, float)
        return [float(np.nanmean(x)), float(np.nanstd(x))]

    agg = {}
    for lr in lrs:
        g = [r for r in rows if r['neuromod_lr'] == lr]
        agg[f"{lr:g}"] = {
            'n_seeds': len(g),
            'sel_churn_tail': ms([r['sel_churn_tail'] for r in g]),
            'sel_churn': ms([r['sel_churn'] for r in g]),
            'sel_tail': ms([r['sel_tail'] for r in g]),
            'sel_final': ms([r['sel_final'] for r in g]),
            'ro_churn_frac': ms([r['ro_churn_frac'] for r in g]),
            'ro_min': ms([r['ro_min'] for r in g]),
            'ro_max': ms([r['ro_max'] for r in g]),
            'rate_max': ms([r['rate_max'] for r in g]),
            'train_end': ms([np.mean(r['train_curve'][-3:]) for r in g]),
            'acc_pooled': ms([np.mean(list(r['final_test'].values())) for r in g]),
            'acc_00': ms([r['final_test']['0.00'] for r in g]),
            'sel_mean_curve': np.mean([r['sel_trace'] for r in g], axis=0).tolist(),
            'ro_mean_curve': np.mean([r['ro_trace'] for r in g], axis=0).tolist(),
            'train_mean_curve': np.mean([r['train_curve'] for r in g], axis=0).tolist(),
            'exemplars_solved_each': [r['exemplars_solved'] for r in g],
            'n_exemplars': g[0]['n_exemplars'],
            'exemplar_acc': {k: ms([r['exemplar_acc'][k] for r in g])
                             for k in g[0]['exemplar_acc']},
        }

    meta = {'lrs': lrs, 'isolate_credit': a.isolate, 'seeds': list(range(a.seeds)), 'n_trials': a.trials,
            'N': a.N, 'batch': 50, 'chance': rows[0]['chance'],
            'tau_elig': rows[0]['tau_elig'],
            'task': a.task,
            'logreg_ceiling': {}}
    _td = pb.task_def(a.task,
                      posinv_net=json.loads(a.posinv_net) if a.posinv_net else None)
    meta['net_kw'] = _td.net_kw
    if a.task == 'posinv':
        # the logistic fit is degenerate by symmetry here; report the exact
        # linear bound and a quadratic ceiling instead
        best, total = pb.linear_bound(_td.exemplars)
        meta['linear_bound'] = {'best': best, 'total': total,
                                'clean_accuracy': best / total}
        meta['nonlinear_ceiling'] = pb.nonlinear_ceiling(
            _td.exemplars, _td.noise_levels, train_noise=_td.train_noise)
    else:
        meta['logreg_ceiling'] = pb.logreg_ceiling(_td.exemplars, _td.noise_levels)
    os.makedirs(DOCS, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'meta': meta, 'agg': agg, 'sessions': rows}, f, indent=1)
    print(f"wrote {out_path}")

    # ── console table ──
    print(f"\n{'lr':>8} {'sel_churn_tail':>15} {'sel_tail':>10} "
          f"{'readout w range':>18} {'rate_max':>9} {'acc_pool':>9} {'train':>7}")
    for lr in lrs:
        g = agg[f"{lr:g}"]
        solved = f"{g['exemplars_solved_each']} of {g['n_exemplars']}"
        print(f"{lr:>8g} {g['sel_churn_tail'][0]:>10.3f}+-{g['sel_churn_tail'][1]:.3f} "
              f"{g['sel_tail'][0]:>+10.3f} "
              f"{g['ro_min'][0]:>8.3f}-{g['ro_max'][0]:<8.3f} "
              f"{g['rate_max'][0]:>9.0f} "
              f"{g['acc_pooled'][0]:>9.2f} {g['train_end'][0]:>7.2f}"
              f"  solved {solved}")
    print(f"\nchance {meta['chance']:.2f} ")
    if meta.get('linear_bound'):
        print(f"linear bound {meta['linear_bound']['best']}/"
              f"{meta['linear_bound']['total']} exemplars | nonlinear ceiling "
              f"{meta['nonlinear_ceiling']}")
    if meta.get('logreg_ceiling'):
        print(f"linear ceiling {meta['logreg_ceiling']}")
    print("Converging = sel_churn_tail falls AND readout w range narrows.")


if __name__ == '__main__':
    main()
