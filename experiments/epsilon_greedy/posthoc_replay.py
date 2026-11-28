"""
posthoc_replay.py - POST HOC diagnostic, not registered. Replays a G5 run (same nets, seeds,
stream and exploration draws; no blocks, which draw nothing and leave the network untouched)
and records, per training trial:

  counts[g]   decode-window spike counts per motor group (what the WTA reads)
  elig_E/I[g] summed eligibility on R->M synapses onto group g from excitatory / inhibitory
              reservoir neurons (W stores magnitudes, so I potentiation adds inhibition), at the moment the action
              is chosen (before that trial's dopamine)
  dW_E/I[g]   summed change of those R->M weights onto group g (E / I presynaptic) over the window in which that
              trial's gate holds (from its decision to the next decision)

The replay is checked against the saved main-run train_log (deterministic winners and
actions must match on every trial).

    python posthoc_replay.py --cond G5 --seeds 0,1,2 [--trials 6000] [--workers 3]
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import epsilon_greedy as eg  # noqa: E402
import run as egrun  # noqa: E402
ge, os_, pb = eg.ge, eg.os_, eg.pb
OUT = os.path.join(HERE, 'posthoc')


class ReplayLoop(eg.EpsLoop):
    rec = None
    _Wprev = None

    def present(self, mask):                                   # type: ignore[override]
        choice, counts = super().present(mask)
        R = self.rec
        if R is not None:
            S = self.brain.synapses
            W = S.W
            if self._Wprev is not None:
                d = W - self._Wprev
                for key, rows in (('dW_E', self._rowsE), ('dW_I', self._rowsI)):
                    dr = d[rows]
                    R[key].append([float(dr[:, g].sum()) for g in self._gcols])
            self._Wprev = W.clone()
            for key, rows, m in (('elig_E', self._rowsE, self._rmE), ('elig_I', self._rowsI, self._rmI)):
                Er = S.elig[rows]
                R[key].append([float((Er[:, g] * m[:, g]).sum()) for g in self._gcols])
            R['counts'].append([float(x) for x in counts])
        return choice, counts


def job(seed, cond, n_trials):
    torch.set_num_threads(1)
    t = time.time()
    saved = torch.load(egrun.os_run.net_path('T2', seed), weights_only=False)
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed); random.seed(2000 + seed)
    loop = eg.setup(saved['loop'], saved['W0'], cond, seed)
    _ = os_.record_endpoint(loop, 'T2', seed)                  # as the main job, before training
    rts = ge.permuted_targets('T2', seed, n_trials) if cond == 'G6' else None
    loop.__class__ = ReplayLoop
    L = loop.layout
    rows = torch.zeros(loop.brain.N, dtype=torch.bool); rows[L.reservoir] = True
    inh = loop.brain.population.is_inhibitory.to('cpu').bool()
    loop._rowsE, loop._rowsI = rows & ~inh, rows & inh
    loop._rmE = loop._rm[loop._rowsE].float()
    loop._rmI = loop._rm[loop._rowsI].float()
    loop._gcols = [torch.tensor(g) for g in L.groups]
    loop._Wprev = None
    loop.rec = dict(counts=[], elig_E=[], elig_I=[], dW_E=[], dW_I=[])
    loop.log = eg.new_log()
    ge.train_explore(loop, 'T2', seed, n_trials, None, reward_targets=rts)
    rec = loop.rec
    for k in ('dW_E', 'dW_I'):
        rec[k].append([0.0] * len(L.groups))                     # last window not closed
    sign = dict(n_res_exc=int(loop._rowsE.sum()), n_res_inh=int(loop._rowsI.sum()),
                n_RM_exc=int(loop._rmE.sum()), n_RM_inh=int(loop._rmI.sum()))
    main = json.load(open(egrun.out_path(cond, seed)))
    tl = main['train_log']
    same = (loop.log['det'] == tl['det'][:n_trials] and loop.log['act'] == tl['act'][:n_trials])
    out = dict(cond=cond, seed=seed, n_trials=n_trials, replay_matches_main=bool(same),
               det=loop.log['det'], act=loop.log['act'], target=loop.log['target'],
               explore=[int(x) for x in loop.log['explore']],
               reward_target=None if rts is None else rts.tolist(),
               sign=sign, counts=rec['counts'], elig_E=rec['elig_E'], elig_I=rec['elig_I'],
               dW_E=rec['dW_E'], dW_I=rec['dW_I'], seconds=time.time() - t)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f'replay_{cond}_s{seed}.json'), 'w') as f:
        json.dump(out, f)
    return cond, seed, same, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', default='G5')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--trials', type=int, default=eg.N_TRIALS)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(',')]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job, s, a.cond, a.trials) for s in seeds]
        for f in as_completed(futs):
            try:
                print('done', f.result(), flush=True)
            except Exception as e:
                print('FAILED', repr(e), flush=True)


if __name__ == '__main__':
    main()
