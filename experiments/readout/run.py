"""
run.py - train / record driver for the readout test. One job = (task, seed):

  1. untrained network: LEARN session with n_trials=0 (build + warm-up), recorded frozen
  2. trained network:   LEARN session with the paper protocol, recorded frozen
  3. integrity: untrained W/mask == trained session's trial-0 W/mask

Writes features/<task>_s<seed>.npz, sessions/<task>_LEARN_s<seed>.json and appends
to runtime.csv. Resumable: a job whose npz exists is skipped.

    python run.py --task T0 --seeds 0-7 --workers 4 --device cpu
    python run.py --timing                      # T0 per-trial cost, N x device
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as ro  # noqa: E402

FEAT = os.path.join(HERE, 'features')
SESS = os.path.join(HERE, 'sessions')
RUNTIME = os.path.join(HERE, 'runtime.csv')


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def job(task: str, seed: int, device: str, n_trials: int, N: int) -> dict:
    torch.set_num_threads(1)
    dev = torch.device(device)
    times = {}

    t = time.time()
    u_out, u_model, uW0, uM0 = ro.run_net(task, seed, 0, dev, N)
    times['build_untrained'] = time.time() - t
    # nothing may have changed the untrained network after its trial-0 capture
    s = u_model['brain'].synapses
    u_static = (np.array_equal(s.W.detach().cpu().numpy(), uW0)
                and np.array_equal(s.mask.detach().cpu().numpy().astype(bool), uM0))
    t = time.time()
    U = ro.record_net(task, u_model)
    times['record_untrained'] = time.time() - t

    t = time.time()
    tr_out, tr_model, tW0, tM0 = ro.run_net(task, seed, n_trials, dev, N)
    times['train'] = time.time() - t
    t = time.time()
    T = ro.record_net(task, tr_model)
    times['record_trained'] = time.time() - t

    same_w0 = bool(np.array_equal(uW0, tW0) and np.array_equal(uM0, tM0))
    w_changed = float(np.abs(tr_model['brain'].synapses.W.detach().cpu().numpy() - tW0).max())

    os.makedirs(FEAT, exist_ok=True); os.makedirs(SESS, exist_ok=True)
    np.savez_compressed(os.path.join(FEAT, f'{task}_s{seed}.npz'),
                        **{f'T_{k}': v for k, v in T.items()},
                        **{f'U_{k}': v for k, v in U.items()})
    meta = dict(task=task, seed=seed, device=device, N=N, n_trials=n_trials,
                untrained_equals_trial0=same_w0, untrained_static=bool(u_static),
                max_abs_dW_training=w_changed, times_s=times,
                D_paper=float(tr_out['test_blocks'][-1]['heldout_acc']),
                D_paper_untrained=float(u_out['test_blocks'][-1]['heldout_acc']),
                session_kw=ro.SESSION_KW)
    with open(os.path.join(SESS, f'{task}_LEARN_s{seed}.json'), 'w') as f:
        json.dump(dict(meta=meta, session=tr_out), f, default=_json_default)
    return meta


def parse_seeds(s: str):
    if '-' in s:
        a, b = s.split('-')
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(',')]


def append_runtime(meta: dict):
    new = not os.path.exists(RUNTIME)
    with open(RUNTIME, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['task', 'seed', 'device', 'N', 'n_trials', 'stage', 'seconds'])
        for k, v in meta['times_s'].items():
            w.writerow([meta['task'], meta['seed'], meta['device'], meta['N'],
                        meta['n_trials'], k, f'{v:.2f}'])


def timing(n_trials: int = 100):
    """Per-trial training cost of T0, seed 0, for N in (100, 150) x (cpu, cuda)."""
    torch.set_num_threads(1)
    devs = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for N in (100, 150):
        for d in devs:
            t = time.time()
            ro.run_net('T0', 0, n_trials, torch.device(d), N)
            dt = time.time() - t
            print(f'T0 N={N} {d}: {n_trials} trials in {dt:.1f} s '
                  f'({dt / n_trials * 1000:.0f} ms/trial incl. build+warmup+blocks)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=ro.TASKS)
    ap.add_argument('--seeds', default='0-7')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--N', type=int, default=ro.SESSION_KW['N'])
    ap.add_argument('--trials', type=int, default=None)
    ap.add_argument('--timing', action='store_true')
    a = ap.parse_args()
    if a.timing:
        timing(); return
    n_trials = a.trials if a.trials is not None else ro.TRIALS[a.task]
    todo = [s for s in parse_seeds(a.seeds)
            if not os.path.exists(os.path.join(FEAT, f'{a.task}_s{s}.npz'))]
    print(f'{a.task}: {len(todo)} jobs, {n_trials} trials, N={a.N}, {a.device}, '
          f'{a.workers} workers', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, a.task, s, a.device, n_trials, a.N): s for s in todo}
        for f in as_completed(futs):
            m = f.result()
            append_runtime(m)
            print(f'  {a.task} s{m["seed"]} done  times={ {k: round(v) for k, v in m["times_s"].items()} } '
                  f'untrained==trial0 {m["untrained_equals_trial0"]}  '
                  f'D_paper {m["D_paper"]:.3f}  max|dW| {m["max_abs_dW_training"]:.3g}  '
                  f'[{time.time() - t0:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
