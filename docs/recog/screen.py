"""
screen.py -- the registered screen of docs/recog/PLAN.md
=========================================================
C0 posinv, C1 hv4, C2 adjpair3, C3 adjpair4  x  {full, resonly}  x  3 input
points  =  24 configurations, one network seed (0) each, nothing trained.

    python screen.py criteria              task-level criteria 1-4 + preflight verdict
    python screen.py run --workers 4       the 24 frozen-reservoir probes (resumable)
    python screen.py assemble              screen.json, selection, SCREEN table

The input points (p_pix_res, w_ff) are fixed here, before any screen run:

  A  (0.5, 0.4)  POSINV_NET, the same for every task
  W  (0.5, 0.6)  the weight step of the stored C0 sweep (docs/posinv_feasibility.json)
  P  the pixel->reservoir probability that keeps the fraction of reservoir
     neurons receiving >= 2 ACTIVE pixels equal to C0's (P[Bin(k, p) >= 2] = 0.5
     for k = 3, p = 0.5; "near threshold for two-pixel conjunctions" is the
     reason POSINV_NET works): k = 4 -> p = 0.4 (fraction 0.52), k = 2 -> p = 0.7
     (0.49), weight 0.4 (the matched point also keeps the mean input current
     k*p*w = 0.6 to within 7%). For C0 the matched point IS point A, so C0 gets
     the stored neighbour (0.3, 0.4) instead.

Criteria 1-4 depend on the task alone (not on the architecture or the input),
so they are computed once per task with the battery's own functions:
  1 routing_baseline            <= chance + 0.05  (every noise level)
  2 association_baseline and naive_bayes_baseline <= chance + 0.05
  3 linear bound < all exemplars (linear_bound_exact; pb.linear_bound needs scipy
    and returns -1 here, recorded alongside)
  4 nonlinear_ceiling (pairwise products) >= 0.99 clean
plus agents.preflight's verdict ('requires-nonlinear' is the expected one).

Selection (PLAN): among configurations meeting 1-4, the highest frozen-reservoir
nearest-class-mean accuracy; tie-break on exemplar SNR. Feasibility bar: NCM >=
0.75 and exemplar SNR >= 1. The primary feature window is PRIMARY below.
"""
from __future__ import annotations
import os, sys, json, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, '..', '..', 'experiments'))   # agents.py
for p_ in (EXP, HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import numpy as np

TASKS = [('C0', 'posinv'), ('C1', 'hv4'), ('C2', 'adjpair3'), ('C3', 'adjpair4')]
K_ON = {'posinv': 3, 'hv4': 4, 'adjpair3': 2, 'adjpair4': 2}
GRID = {'posinv': [(0.5, 0.4), (0.5, 0.6), (0.3, 0.4)],
        'hv4': [(0.5, 0.4), (0.5, 0.6), (0.4, 0.4)],
        'adjpair3': [(0.5, 0.4), (0.5, 0.6), (0.7, 0.4)],
        'adjpair4': [(0.5, 0.4), (0.5, 0.6), (0.7, 0.4)]}
ARCHS = ['full', 'resonly']
PRIMARY = 'all'                   # feature window: stimulus + response (120 steps)
NCM_BAR, SNR_BAR = 0.75, 1.0
RUNS = os.path.join(HERE, 'screen_runs')
RAW = os.path.join(HERE, 'raw')
CRIT = os.path.join(HERE, 'screen_criteria.json')


def configs():
    out = []
    for label, task in TASKS:
        for arch in ARCHS:
            for p, w in GRID[task]:
                out.append(dict(id=f"{label}_{task}_{arch}_p{p}_w{w}", label=label,
                                task=task, arch=arch, p_pix_res=p, w_ff=w))
    return out


# ── task-level criteria ──────────────────────────────────────────
def spec_from_taskdef(task):
    """An AgentSpec equivalent of task_def(task), for agents.preflight/calibrate."""
    from bioneuron import pattern_battery as pb
    from agents import AgentSpec
    td = pb.task_def(task)
    side = int(round(np.sqrt(td.n_pixels)))
    k = td.k_on
    return AgentSpec(
        name=f'recog-{task}', purpose=f'screen candidate {task}', grid=(side, side),
        classes=tuple((lab, tuple(tuple(int(i) for i in np.flatnonzero(r)) for r in E))
                      for lab, E in zip(('horizontal', 'vertical'), td.exemplars)),
        train_swaps=0, test_swaps=tuple(int(round(nu * k)) for nu in td.noise_levels),
        novel=tuple(tuple(int(i) for i in np.flatnonzero(r)) for r in td.novel),
        neuromod_lr=0.005, N=200, group_size=20, net=dict(td.net_kw), stim_amp=td.stim_amp)


def task_criteria(task):
    from bioneuron import pattern_battery as pb
    from agents import preflight, calibrate
    td = pb.task_def(task)
    ex = td.exemplars
    chance = 1.0 / td.n_classes
    r = pb.routing_baseline(ex, td.noise_levels)
    a = pb.association_baseline(td)
    nb = pb.naive_bayes_baseline(td)
    q = pb.nonlinear_ceiling(ex, td.noise_levels, train_noise=td.train_noise)
    lb_exact = pb.linear_bound_exact(ex)
    lb_scipy = pb.linear_bound(ex)
    info = pb.pixel_class_information(td)
    spec = spec_from_taskdef(task)
    pf = preflight(spec)
    cal = calibrate(spec, verdict=pf['verdict'])
    clean = f"{0.0:.2f}"
    c = dict(
        task=task, n_exemplars=int(sum(len(E) for E in ex)), k_on=td.k_on,
        n_pixels=td.n_pixels, noise_levels=td.noise_levels, chance=chance,
        routing=r, association=a['by_noise'], naive_bayes=nb['by_noise'],
        nonlinear_ceiling=q, linear_bound_exact=list(lb_exact),
        linear_bound_scipy=list(lb_scipy), max_pixel_mi_bits=info['max_mi_bits'],
        preflight_verdict=pf['verdict'], preflight_calibrate=cal,
        pass1=bool(max(r.values()) <= chance + 0.05),
        pass2=bool(max(max(a['by_noise'].values()), max(nb['by_noise'].values()))
                   <= chance + 0.05),
        pass3=bool(lb_exact[0] < lb_exact[1]),
        pass4=bool(q[clean] >= 0.99))
    c['meets_1_4'] = all(c[k] for k in ('pass1', 'pass2', 'pass3', 'pass4'))
    return c


def cmd_criteria(_a):
    out = {}
    for label, task in TASKS:
        t0 = time.time()
        out[task] = task_criteria(task)
        out[task]['label'] = label
        print(f"{label} {task}: 1-4 {[out[task][k] for k in ('pass1','pass2','pass3','pass4')]}"
              f" lb {out[task]['linear_bound_exact']} verdict {out[task]['preflight_verdict']}"
              f" ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(CRIT, 'w'), indent=1)


# ── the 24 probes ────────────────────────────────────────────────
def _job(c):
    import feasibility as F
    path = os.path.join(RUNS, c['id'] + '.json')
    if os.path.exists(path):
        return c['id'], 'cached'
    r = F.probe(c['task'], c['arch'], c['p_pix_res'], c['w_ff'], seed=0, order_seed=0,
                save_raw=os.path.join(RAW, c['id'] + '.npz'))
    r.update(id=c['id'], label=c['label'])
    tmp = path + '.tmp'
    json.dump(r, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
    a = r[PRIMARY]
    print(f"  done {c['id']} in {r['wall_s']:.0f}s | ncm {a['ncm_reservoir']:.3f} "
          f"snr {a['exemplar_snr']:.2f} lin {a['lin_reservoir']:.3f} "
          f"solved {a['exemplars_solved']}/{a['n_exemplars']}", flush=True)
    return c['id'], 'ran'


def cmd_run(a):
    import multiprocessing as mp
    os.makedirs(RUNS, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    cs = configs()
    cost = {'adjpair4': 0, 'adjpair3': 1, 'hv4': 2, 'posinv': 3}       # longest first
    cs.sort(key=lambda c: cost[c['task']])
    print(f"{len(cs)} configurations, {a.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for _ in pool.imap_unordered(_job, cs, chunksize=1):
            pass
    print(f"TOTAL {(time.time()-t0)/60:.1f} min", flush=True)


# ── assemble ─────────────────────────────────────────────────────
def _row(c, crit, r):
    w = r[PRIMARY]
    s = r['stim' if PRIMARY == 'all' else 'all']
    return dict(
        id=c['id'], label=c['label'], task=c['task'], arch=c['arch'],
        p_pix_res=c['p_pix_res'], w_ff=c['w_ff'], n_res=r['n_res'],
        criteria=dict(c1=crit['pass1'], c2=crit['pass2'], c3=crit['pass3'], c4=crit['pass4']),
        meets_1_4=crit['meets_1_4'],
        ncm=w['ncm_reservoir'], ncm_pixels=w['ncm_pixels'],
        snr=w['exemplar_snr'], eta2=w['eta2'], snr_neuron=w['exemplar_snr_neuron'],
        lin=w['lin_reservoir'], lin_pixels=w['lin_pixels'],
        solved=w['exemplars_solved'], n_exemplars=w['n_exemplars'],
        ncm_solved=w['ncm_exemplars_solved'], mean_spikes=w['mean_spikes'],
        frac_neurons_active=w['frac_neurons_active'],
        motor_silent_frac=w['motor_silent_frac'], choice_share=w['choice_share'],
        decode_acc_frozen=w['decode_acc_frozen'],
        other_window=PRIMARY == 'all' and 'stim' or 'all',
        ncm_other_window=s['ncm_reservoir'], snr_other_window=s['exemplar_snr'],
        meets_bar=bool(w['ncm_reservoir'] >= NCM_BAR and w['exemplar_snr'] >= SNR_BAR),
        wall_s=r['wall_s'])


def cmd_assemble(_a):
    crit = json.load(open(CRIT))
    rows = []
    for c in configs():
        path = os.path.join(RUNS, c['id'] + '.json')
        if not os.path.exists(path):
            print('MISSING', c['id']); continue
        rows.append(_row(c, crit[c['task']], json.load(open(path))))
    elig = [r for r in rows if r['meets_1_4']]
    key = lambda r: (round(r['ncm'], 9), r['snr'])
    ranked = sorted(elig, key=key, reverse=True)
    chosen = ranked[0] if ranked else None
    new_only = [r for r in ranked if r['task'] != 'posinv']
    sel = dict(rule='highest frozen-reservoir NCM among configurations meeting criteria 1-4; '
                    'tie-break on exemplar SNR (PLAN.md)',
               window=PRIMARY, n_configs=len(rows), n_eligible=len(elig),
               chosen=chosen['id'] if chosen else None,
               best_new_task=new_only[0]['id'] if new_only else None,
               top5=[dict(id=r['id'], ncm=r['ncm'], snr=r['snr']) for r in ranked[:5]],
               bar=dict(ncm=NCM_BAR, snr=SNR_BAR),
               chosen_meets_bar=chosen['meets_bar'] if chosen else None,
               any_config_meets_bar=any(r['meets_bar'] for r in rows))
    out = dict(plan='docs/recog/PLAN.md (registered 2026-10-14)', protocol=dict(
        n_per=50, N=200, seed=0, K=5, window=PRIMARY, grid=GRID, archs=ARCHS,
        arch_overrides=__import__('feasibility').ARCH),
        criteria=crit, configs=rows, selection=sel)
    json.dump(out, open(os.path.join(HERE, 'screen.json'), 'w'), indent=1)
    print(json.dumps(sel, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('criteria')
    r = sub.add_parser('run'); r.add_argument('--workers', type=int, default=4)
    sub.add_parser('assemble')
    a = ap.parse_args()
    {'criteria': cmd_criteria, 'run': cmd_run, 'assemble': cmd_assemble}[a.cmd](a)


if __name__ == '__main__':
    main()
