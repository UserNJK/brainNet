"""
run.py - driver for the gating + exploration test. Jobs are resumable (skipped if the
output file exists) and single-threaded; they run in a process pool.

    python run.py pilot [--taus 0.5,2,8,32] [--workers 4]          # seed 100, G3, 1500 trials
    python run.py main --tau T [--conds G3,E0,G4] [--seeds 0-7] [--workers 8]
"""
from __future__ import annotations
import argparse, csv, importlib.util, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gating_exploration as ge  # noqa: E402
cg, os_, ro, pb = ge.cg, ge.os_, ge.ro, ge.pb

_spec = importlib.util.spec_from_file_location('os_run', os.path.join(cg.OUTPUT_STAGE, 'run.py'))
os_run = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(os_run)

TASK = 'T2'
RES = os.path.join(HERE, 'runs')
RUNTIME = os.path.join(HERE, 'runtime.csv')
PILOT_SEED, PILOT_TRIALS = 100, 1500


def out_path(cond, seed, tag=''):
    return os.path.join(RES, f'{TASK}_{cond}{tag}_s{seed}.json')


def job(seed, cond, tau, n_trials, block_every, tag):
    torch.set_num_threads(1)
    times = {}
    t = time.time()
    saved = torch.load(os_run.net_path(TASK, seed), weights_only=False)
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed); random.seed(2000 + seed)
    loop = ge.setup(saved['loop'], saved['W0'], cond, tau, seed)
    start = pb.probe_copy(loop)
    rec0 = os_.record_endpoint(loop, TASK, seed)
    rts = ge.permuted_targets(TASK, seed, n_trials) if cond == 'G4' else None
    times['setup'] = time.time() - t
    t = time.time()
    loop.log = dict(det=[], act=[], target=[], tie=[])
    tr = ge.train_explore(loop, TASK, seed, n_trials, block_every, reward_targets=rts)
    times['train'] = time.time() - t
    t = time.time()
    rec = os_.record_endpoint(loop, TASK, seed)
    times['endpoint'] = time.time() - t
    outside, on = cg.changed(loop, start)
    L, n = loop.log, loop.layout.n_classes
    det, act = np.asarray(L['det']), np.asarray(L['act'])
    last = slice(max(0, n_trials - 1000), n_trials)
    gate = dict(n=int(len(det)), silent=int((det < 0).sum()), ties=int(np.sum(L['tie'])),
                explore_rate=float(np.mean(act != det)),
                det_counts=ge.group_counts(det, n), act_counts=ge.group_counts(act, n),
                det_counts_last1000=ge.group_counts(det[last], n),
                act_counts_last1000=ge.group_counts(act[last], n),
                det_counts_last500=ge.group_counts(det[-500:], n))
    meta = dict(kind='cond', task=TASK, seed=seed, condition=cond, tau=tau, tag=tag,
                n_trials=n_trials, endpoint_score=os_.score(rec), start_score=os_.score(rec0),
                max_dW_outside_learn=outside, max_dW_on_learn=on, gate=gate,
                curve=tr['curve'], train_acc_by_500=tr['train_acc_by_500'], times_s=times,
                train_log=dict(det=det.tolist(), act=act.tolist(), target=L['target']),
                reward_targets=None if rts is None else rts.tolist(),
                endpoint=dict(decision=rec['decision'], y=rec['y'], exemplar=rec['exemplar']))
    os.makedirs(RES, exist_ok=True)
    os_run._dump(out_path(cond, seed, tag), meta)
    return meta


def append_runtime(m):
    new = not os.path.exists(RUNTIME)
    with open(RUNTIME, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['condition', 'tag', 'seed', 'stage', 'seconds'])
        for k, v in m['times_s'].items():
            w.writerow([m['condition'], m['tag'], m['seed'], k, f'{v:.1f}'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['pilot', 'main'])
    ap.add_argument('--taus', default=','.join(str(t) for t in ge.TAU_GRID))
    ap.add_argument('--tau', type=float)
    ap.add_argument('--conds', default=','.join(ge.CONDITIONS))
    ap.add_argument('--seeds', default='0-7')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.kind == 'pilot':
        jobs = [(PILOT_SEED, 'G3', float(t), PILOT_TRIALS, None, f'_pilot_tau{float(t):g}')
                for t in a.taus.split(',')]
    else:
        if a.tau is None:
            ap.error('main needs --tau')
        jobs = [(s, c, a.tau, ge.N_TRIALS, ge.BLOCK_EVERY, '') for c in a.conds.split(',')
                for s in os_run.parse_seeds(a.seeds)]
    jobs = [j for j in jobs if not os.path.exists(out_path(j[1], j[0], j[5]))]
    print(f'{a.kind}: {len(jobs)} jobs, {a.workers} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for f in as_completed(futs):
            try:
                m = f.result()
            except Exception as e:                       # report, keep the others going
                print(f'  FAILED {futs[f]}: {e!r}', flush=True)
                continue
            append_runtime(m)
            g = m['gate']
            print(f'  {m["condition"]}{m["tag"]} s{m["seed"]} tau {m["tau"]:g}: '
                  f'end {m["endpoint_score"]["all"]:.3f} start {m["start_score"]["all"]:.3f}  '
                  f'dW outside {m["max_dW_outside_learn"]:.3g} on {m["max_dW_on_learn"]:.3g}  '
                  f'explore {g["explore_rate"]:.3f} silent {g["silent"]} ties {g["ties"]} '
                  f'det last1000 {g["det_counts_last1000"]}  '
                  f'train {m["times_s"]["train"]:.0f} s  [{time.time() - t0:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
