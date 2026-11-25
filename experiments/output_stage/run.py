"""
run.py - driver for the output-stage test. Every job is resumable (skipped if
its output file exists) and single-threaded; jobs run in a process pool.

    python run.py timing
    python run.py regen --task T2 --seeds 0-7,100
    python run.py pilot                       # O3 eta grid, T2 seed 100, 1500 trials
    python run.py cond --task T2 --conds O1,O2,O5 --seeds 0-7
    python run.py cond --task T2 --conds O3 --seeds 0-7 --eta <from pilot>
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import output_stage as os_  # noqa: E402
ro, pb = os_.ro, os_.pb

NETS = os.path.join(HERE, 'nets')
RES = os.path.join(HERE, 'runs')
RUNTIME = os.path.join(HERE, 'runtime.csv')
READOUT_FEAT = os.path.join(os_.READOUT, 'features')


def _dump(path, obj):
    def default(o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, default=default)
    os.replace(tmp, path)


def net_path(task, seed):
    return os.path.join(NETS, f'{task}_s{seed}.pt')


# ─────────────────────────── jobs ───────────────────────────

def job_regen(task, seed, device='cpu'):
    """Regenerate the readout test's trained network exactly as run.py made it."""
    torch.set_num_threads(1)
    dev = torch.device(device)
    times = {}
    t = time.time()
    ro.run_net(task, seed, 0, dev)                      # same order as the readout job
    times['untrained_session'] = time.time() - t
    t = time.time()
    out, model, W0, M0 = ro.run_net(task, seed, ro.TRIALS[task], dev)
    times['train'] = time.time() - t
    t = time.time()
    verify = {}
    fpath = os.path.join(READOUT_FEAT, f'{task}_s{seed}.npz')
    if os.path.exists(fpath):
        z = np.load(fpath)
        R = ro.record_net(task, model)
        for k in ('train_X', 'test_X', 'test_decision', 'train_decision'):
            verify[k] = bool(np.array_equal(R[k], z['T_' + k]))
    verify['D_paper'] = float(out['test_blocks'][-1]['heldout_acc'])
    times['verify'] = time.time() - t
    loop = model['loop']
    rec = os_.record_endpoint(loop, task, seed)
    os.makedirs(NETS, exist_ok=True)
    torch.save(dict(loop=pb.probe_copy(loop), W0=W0, M0=M0), net_path(task, seed))
    meta = dict(kind='regen', task=task, seed=seed, device=device, verify=verify,
                bit_exact=all(v for k, v in verify.items() if k != 'D_paper'),
                Dprime=os_.score(rec), times_s=times,
                endpoint=dict(decision=rec['decision'], y=rec['y'], exemplar=rec['exemplar']))
    os.makedirs(RES, exist_ok=True)
    _dump(os.path.join(RES, f'{task}_regen_s{seed}.json'), meta)
    return meta


def job_cond(task, seed, cond, eta=None, n_trials=os_.N_TRIALS, block_every=os_.BLOCK_EVERY,
             tag=''):
    torch.set_num_threads(1)
    times = {}
    t = time.time()
    saved = torch.load(net_path(task, seed), weights_only=False)
    # Fix the global noise streams per seed (added after the T2 runs, before T1's):
    # without this, a worker's torch RNG state carries over from its previous job,
    # so membrane noise depended on scheduling and runs were not reproducible.
    import random
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed); random.seed(2000 + seed)
    loop = os_.setup_condition(saved['loop'], saved['W0'], cond, eta)
    start = pb.probe_copy(loop)
    rec0 = os_.record_endpoint(loop, task, seed)
    times['setup'] = time.time() - t
    t = time.time()
    tr = os_.train_condition(loop, task, seed, cond, n_trials, block_every)
    times['train'] = time.time() - t
    t = time.time()
    rec = os_.record_endpoint(loop, task, seed)
    times['endpoint'] = time.time() - t
    outside, on_rm = os_.changed_outside(loop, start)
    meta = dict(kind='cond', task=task, seed=seed, condition=cond, eta=eta,
                n_trials=n_trials, endpoint_score=os_.score(rec),
                start_score=os_.score(rec0), max_dW_outside_RM=outside, max_dW_on_RM=on_rm,
                curve=tr['curve'], train_acc_by_500=tr['train_acc_by_500'], times_s=times,
                endpoint=dict(decision=rec['decision'], y=rec['y'], exemplar=rec['exemplar']))
    os.makedirs(RES, exist_ok=True)
    _dump(os.path.join(RES, f'{task}_{cond}{tag}_s{seed}.json'), meta)
    return meta


def append_runtime(m):
    new = not os.path.exists(RUNTIME)
    with open(RUNTIME, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['task', 'kind', 'condition', 'seed', 'stage', 'seconds'])
        for k, v in m['times_s'].items():
            w.writerow([m['task'], m['kind'], m.get('condition', ''), m['seed'], k, f'{v:.1f}'])


def run_pool(jobs, workers):
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, *a, **k): (fn.__name__, a, k) for fn, a, k in jobs}
        for f in as_completed(futs):
            name, a, k = futs[f]
            try:
                m = f.result()
            except Exception as e:                       # report, keep the others going
                print(f'  FAILED {name} {a} {k}: {e!r}', flush=True)
                continue
            append_runtime(m)
            if m['kind'] == 'regen':
                print(f'  regen {m["task"]} s{m["seed"]}: bit_exact {m["bit_exact"]} '
                      f'{m["verify"]}  D\' {m["Dprime"]}  [{time.time() - t0:.0f} s]', flush=True)
            else:
                print(f'  {m["task"]} {m["condition"]} s{m["seed"]} eta={m["eta"]}: '
                      f'end {m["endpoint_score"]}  start {m["start_score"]["all"]:.3f}  '
                      f'dW outside {m["max_dW_outside_RM"]:.3g} on R->M {m["max_dW_on_RM"]:.3g}  '
                      f'last block {m["curve"][-1]}  [{time.time() - t0:.0f} s]', flush=True)


def parse_seeds(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def timing(n=100):
    torch.set_num_threads(1)
    devs = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for d in devs:
        _, model, W0, _ = ro.run_net('T2', 0, 0, torch.device(d))
        loop = os_.setup_condition(model['loop'], W0, 'O1')
        t = time.time()
        os_.train_condition(loop, 'T2', 0, 'O1', n, None)
        dt = time.time() - t
        print(f'T2 O1 masked, N=150, {d}: {n} trials in {dt:.1f} s '
              f'({dt / n * 1000:.0f} ms/trial, final block included)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['timing', 'regen', 'pilot', 'cond'])
    ap.add_argument('--task', default='T2')
    ap.add_argument('--seeds', default='0-7')
    ap.add_argument('--conds', default='O1,O2,O5')
    ap.add_argument('--eta', type=float, default=None)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.kind == 'timing':
        timing(); return
    jobs = []
    if a.kind == 'regen':
        for s in parse_seeds(a.seeds):
            if not os.path.exists(net_path(a.task, s)):
                jobs.append((job_regen, (a.task, s), {}))
    elif a.kind == 'pilot':
        for eta in os_.ETA_GRID:
            tag = f'_pilot_eta{eta:g}'
            if not os.path.exists(os.path.join(RES, f'T2_O3{tag}_s100.json')):
                jobs.append((job_cond, ('T2', 100, 'O3'),
                             dict(eta=eta, n_trials=1500, block_every=None, tag=tag)))
    else:
        for c in a.conds.split(','):
            for s in parse_seeds(a.seeds):
                if not os.path.exists(os.path.join(RES, f'{a.task}_{c}_s{s}.json')):
                    jobs.append((job_cond, (a.task, s, c),
                                 dict(eta=a.eta if c == 'O3' else None)))
        if any(c == 'O3' for c in a.conds.split(',')) and a.eta is None:
            sys.exit('O3 needs --eta (from the pilot)')
    print(f'{a.kind} {a.task}: {len(jobs)} jobs, {a.workers} workers', flush=True)
    run_pool(jobs, a.workers)


if __name__ == '__main__':
    main()
