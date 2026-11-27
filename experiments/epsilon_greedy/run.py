"""
run.py - driver for the epsilon-greedy test. Jobs are resumable (skipped if the output
file exists) and single-threaded; they run in a process pool, interleaved by seed.

    python run.py [--conds G5,E1,G6] [--seeds 0-7] [--workers 8] [--trials 6000]
"""
from __future__ import annotations
import argparse, csv, importlib.util, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import epsilon_greedy as eg  # noqa: E402
ge, cg, os_, ro, pb = eg.ge, eg.cg, eg.os_, eg.ro, eg.pb

_spec = importlib.util.spec_from_file_location('os_run', os.path.join(cg.OUTPUT_STAGE, 'run.py'))
os_run = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(os_run)

TASK = 'T2'
RES = os.path.join(HERE, 'runs')
RUNTIME = os.path.join(HERE, 'runtime.csv')


def out_path(cond, seed, tag=''):
    return os.path.join(RES, f'{TASK}_{cond}{tag}_s{seed}.json')


def job(seed, cond, n_trials, block_every, tag):
    torch.set_num_threads(1)
    times = {'wall_start': time.time()}
    t = time.time()
    saved = torch.load(os_run.net_path(TASK, seed), weights_only=False)
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed); random.seed(2000 + seed)
    loop = eg.setup(saved['loop'], saved['W0'], cond, seed)
    start = pb.probe_copy(loop)
    rec0 = os_.record_endpoint(loop, TASK, seed)
    rts = ge.permuted_targets(TASK, seed, n_trials) if cond == 'G6' else None
    times['setup'] = time.time() - t
    t = time.time()
    loop.log = eg.new_log()
    D = eg.install_diag(loop)
    tr = ge.train_explore(loop, TASK, seed, n_trials, block_every, reward_targets=rts)
    eg.remove_diag()
    times['train'] = time.time() - t
    t = time.time()
    rec = os_.record_endpoint(loop, TASK, seed)
    times['endpoint'] = time.time() - t
    times['wall_end'] = time.time()
    outside, on = cg.changed(loop, start)
    L, n = loop.log, loop.layout.n_classes
    det, act, xp = np.asarray(L['det']), np.asarray(L['act']), np.asarray(L['explore'])
    last = slice(max(0, n_trials - 1000), n_trials)
    gate = dict(n=int(len(det)), silent=int((det < 0).sum()), ties=int(np.sum(L['tie'])),
                explore_n=int(xp.sum()), explore_n_last1000=int(xp[last].sum()),
                off_winner_rate=float(np.mean(act != det)),
                det_counts=ge.group_counts(det, n), act_counts=ge.group_counts(act, n),
                det_counts_last1000=ge.group_counts(det[last], n),
                act_counts_last1000=ge.group_counts(act[last], n),
                explore_act_counts=ge.group_counts(act[xp], n))
    diag = dict(trial_s=[round(x, 5) for x in D.trial_s], trial_spikes=D.trial_spikes,
                method_s_train={k: round(v, 3) for k, v in D.t.items()},
                method_calls_train=D.n,
                method_s_other={k: round(v, 3) for k, v in D.t_other.items()},
                subnormal=D.subnormal)
    meta = dict(kind='cond', task=TASK, seed=seed, condition=cond, epsilon=loop.epsilon, tag=tag,
                n_trials=n_trials, endpoint_score=os_.score(rec), start_score=os_.score(rec0),
                max_dW_outside_learn=outside, max_dW_on_learn=on, gate=gate,
                curve=tr['curve'], train_acc_by_500=tr['train_acc_by_500'], times_s=times,
                diag=diag, pid=os.getpid(),
                train_log=dict(det=det.tolist(), act=act.tolist(), target=L['target'],
                               explore=xp.astype(int).tolist()),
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
        for k in ('setup', 'train', 'endpoint'):
            w.writerow([m['condition'], m['tag'], m['seed'], k, f'{m["times_s"][k]:.1f}'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conds', default=','.join(eg.CONDITIONS))
    ap.add_argument('--seeds', default='0-7')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--trials', type=int, default=eg.N_TRIALS)
    ap.add_argument('--block-every', type=int, default=eg.BLOCK_EVERY)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    jobs = [(s, c, a.trials, a.block_every, a.tag) for s in os_run.parse_seeds(a.seeds)
            for c in a.conds.split(',')]                    # interleaved by seed (PLAN 4.4)
    jobs = [j for j in jobs if not os.path.exists(out_path(j[1], j[0], j[4]))]
    print(f'{len(jobs)} jobs, {a.workers} workers, order {[(j[0], j[1]) for j in jobs]}',
          flush=True)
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
            g, d = m['gate'], m['diag']
            print(f'  {m["condition"]}{m["tag"]} s{m["seed"]}: '
                  f'end {m["endpoint_score"]["all"]:.3f} start {m["start_score"]["all"]:.3f}  '
                  f'dW outside {m["max_dW_outside_learn"]:.3g} on {m["max_dW_on_learn"]:.3g}  '
                  f'explore {g["explore_n"]} offwin {g["off_winner_rate"]:.3f} '
                  f'silent {g["silent"]} ties {g["ties"]} det last1000 {g["det_counts_last1000"]}  '
                  f'train {m["times_s"]["train"]:.0f} s (trials {sum(d["trial_s"]):.0f} s, '
                  f'spikes/trial {np.mean(d["trial_spikes"]):.0f})  [{time.time() - t0:.0f} s]',
                  flush=True)


if __name__ == '__main__':
    main()
