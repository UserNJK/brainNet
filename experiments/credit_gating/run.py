"""
run.py - driver for the credit-gating test. Every job is resumable (skipped if
its output file exists) and single-threaded; jobs run in a process pool.

    python run.py --task T2 [--conds G1,P1,O1r,G2,O3r] [--seeds 0-7] [--workers 8]
"""
from __future__ import annotations
import argparse, csv, importlib.util, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import credit_gating as cg  # noqa: E402
os_, ro, pb = cg.os_, cg.ro, cg.pb

# the output-stage driver's helpers (net paths, JSON dump, seed parsing), read-only
_spec = importlib.util.spec_from_file_location('os_run', os.path.join(cg.OUTPUT_STAGE, 'run.py'))
os_run = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(os_run)

RES = os.path.join(HERE, 'runs')
RUNTIME = os.path.join(HERE, 'runtime.csv')


def out_path(task, cond, seed):
    return os.path.join(RES, f'{task}_{cond}_s{seed}.json')


def job(task, seed, cond):
    torch.set_num_threads(1)
    times = {}
    t = time.time()
    saved = torch.load(os_run.net_path(task, seed), weights_only=False)
    # the output-stage noise-RNG fix (job_cond since 2f36e05), same seed and place
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed); random.seed(2000 + seed)
    loop = cg.setup(saved['loop'], saved['W0'], cond)
    start = pb.probe_copy(loop)
    rec0 = os_.record_endpoint(loop, task, seed)
    times['setup'] = time.time() - t
    t = time.time()
    if isinstance(loop, cg.GatedLoop):
        loop.gate_log = []
    tr = os_.train_condition(loop, task, seed, cg.STREAM[cond], cg.N_TRIALS, cg.BLOCK_EVERY)
    times['train'] = time.time() - t
    t = time.time()
    rec = os_.record_endpoint(loop, task, seed)
    times['endpoint'] = time.time() - t
    outside, on = cg.changed(loop, start)
    gate = None
    if isinstance(loop, cg.GatedLoop):
        g = np.asarray(loop.gate_log, int)
        gate = dict(n=int(len(g)), silent=int((g < 0).sum()),
                    winner_counts=[int((g == k).sum()) for k in range(loop.layout.n_classes)])
    meta = dict(kind='cond', task=task, seed=seed, condition=cond,
                eta=cg.ETA_O3 if cond == 'O3r' else None, n_trials=cg.N_TRIALS,
                endpoint_score=os_.score(rec), start_score=os_.score(rec0),
                max_dW_outside_learn=outside, max_dW_on_learn=on, gate=gate,
                curve=tr['curve'], train_acc_by_500=tr['train_acc_by_500'], times_s=times,
                endpoint=dict(decision=rec['decision'], y=rec['y'], exemplar=rec['exemplar']))
    os.makedirs(RES, exist_ok=True)
    os_run._dump(out_path(task, cond, seed), meta)
    return meta


def append_runtime(m):
    new = not os.path.exists(RUNTIME)
    with open(RUNTIME, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['task', 'condition', 'seed', 'stage', 'seconds'])
        for k, v in m['times_s'].items():
            w.writerow([m['task'], m['condition'], m['seed'], k, f'{v:.1f}'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='T2')
    ap.add_argument('--conds', default=','.join(cg.CONDITIONS))
    ap.add_argument('--seeds', default='0-7')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    jobs = [(a.task, s, c) for c in a.conds.split(',') for s in os_run.parse_seeds(a.seeds)
            if not os.path.exists(out_path(a.task, c, s))]
    print(f'{a.task}: {len(jobs)} jobs, {a.workers} workers', flush=True)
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
            print(f'  {m["task"]} {m["condition"]} s{m["seed"]}: end {m["endpoint_score"]}  '
                  f'start {m["start_score"]["all"]:.3f}  dW outside {m["max_dW_outside_learn"]:.3g} '
                  f'on {m["max_dW_on_learn"]:.3g}  gate {m["gate"]}  '
                  f'last block {m["curve"][-1]["heldout_acc"]:.3f}  '
                  f'train {m["times_s"]["train"]:.0f} s  [{time.time() - t0:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
