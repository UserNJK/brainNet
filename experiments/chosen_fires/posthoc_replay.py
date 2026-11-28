"""
posthoc_replay.py - POST HOC diagnostic, not registered. Replays G7 / G8 runs (same nets,
seeds, stimulus stream and exploration draws; no test blocks, which draw nothing and leave
the network untouched) and records what each trial does to the R->M weights.

Every training trial is exactly 240 steps: present 120 (decision at step 120), then the
window or G5's plain steps (120-179), then the plain settle (180-239). A wrapper on
brain.step uses the step index inside the trial to take snapshots at the decision (120),
the window end (180) and the settle end (240). The gate set at trial t's decision holds
through t's settle AND t+1's presentation, so trial t's weight change has three phases:

  A  window       W(t, 180) - W(t, 120)
  B  settle       W(t, 240) - W(t, 180)
  C  next present W(t+1, 120) - W(t, 240)     (the last trial has no C)

Per trial it records:
  dWE / dWI [phase, group]   summed change of R->M weights onto each group from excitatory /
                             inhibitory reservoir neurons (W stores magnitudes: drive = E - I)
  eligE / eligI at the decision and at the window end, per group (masked R->M synapses)
  dopamine set at the decision
  per-neuron spike counts (all 150 neurons) in steps 0-24 (before the WTA), 25-119 (the
  decode window) and 120-179 (the window, or G5's plain steps)
  linear drive proxy per group at the decision: sum_i sign_i * count_i * sum_{j in g} W_ij
  over every presynaptic neuron (reservoir and pixels), with the decode-window counts and
  with the pre-WTA counts
and, for trials >= DW_FROM, the full gate-period change of every masked R->M entry, plus
snapshots of those entries at the decisions of trials 0, 1000, ..., 5000 and after the end.

The replay is checked against the main run's train_log: det, act, target, window, wspk,
rspk, elig_dec and elig_w must all be equal on every trial.

    python posthoc_replay.py --conds G7,G8 --seeds 0-7 [--trials 6000] [--workers 8]
"""
from __future__ import annotations
import argparse, importlib.util, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chosen_fires as cf  # noqa: E402
eg, ge, cg, os_, ro, pb = cf.eg, cf.ge, cf.cg, cf.os_, cf.ro, cf.pb
_s = importlib.util.spec_from_file_location('cf_run', os.path.join(HERE, 'run.py'))
cf_run = importlib.util.module_from_spec(_s); _s.loader.exec_module(cf_run)

OUT = os.path.join(HERE, 'posthoc')
STEPS, DEC, WEND = 240, 120, 180
SNAP_EVERY = 1000
DW_FROM = 5000


class Recorder:
    """Instance-level wrapper on brain.step (installed after the endpoint probe)."""

    def __init__(self, loop, n_trials: int, dw_from: int):
        b, L = loop.brain, loop.layout
        self.loop, self.f, self.n, self.T = loop, b.step, 0, n_trials
        self.dw_from = dw_from
        self.ng, self.gs, self.o0, self.o1 = L.n_classes, loop._gs, loop._o0, loop._o1
        self.decode_from = loop.decode_from
        inh = b.population.is_inhibitory.to('cpu').bool()
        self.sign = (1.0 - 2.0 * inh.float())                         # +1 E, -1 I (all N)
        res = torch.zeros(b.N, dtype=torch.bool); res[L.reservoir] = True
        self.rowsE, self.rowsI = res & ~inh, res & inh
        rm = loop._rm.to('cpu')[:, self.o0:self.o1]                   # [N, 3gs] learnable
        assert not rm[~res].any()
        self.rm = rm
        self.idx = torch.nonzero(rm, as_tuple=False)                  # [nnz, 2] (row, col)
        self.nnz = int(self.idx.shape[0])
        N, T, g = b.N, n_trials, self.ng
        self.c_early = np.zeros((T, N), np.uint8)
        self.c_dec = np.zeros((T, N), np.uint8)
        self.c_win = np.zeros((T, N), np.uint8)
        self.dWE = np.zeros((T, 3, g), np.float64)
        self.dWI = np.zeros((T, 3, g), np.float64)
        self.eligE_dec = np.zeros((T, g)); self.eligI_dec = np.zeros((T, g))
        self.eligE_w = np.zeros((T, g)); self.eligI_w = np.zeros((T, g))
        self.dopamine = np.zeros(T)
        self.proxy_dec = np.zeros((T, g)); self.proxy_early = np.zeros((T, g))
        self.dW_gate = np.zeros((max(0, T - dw_from), self.nnz), np.float32)
        self.snaps, self.snap_trials = [], []
        self.W_full0 = self.Wsub().numpy().copy()                     # [N, 3gs] all presyn
        self._cnt = torch.zeros(N)
        self._Wdec = self._Wwin = self._Wset = None
        self.gate_other_max = 0.0                                     # dW onto ungated groups

    def Wsub(self):
        return self.loop.brain.synapses.W.detach().to('cpu')[:, self.o0:self.o1].clone()

    def group_sum(self, D, rows):
        """Sum of D[rows, :] within each motor group's columns."""
        return D[rows].sum(0).reshape(self.ng, self.gs).sum(1).double().numpy()

    def elig(self):
        E = self.loop.brain.synapses.elig
        if E is None:
            return np.zeros(self.ng), np.zeros(self.ng)
        E = E.detach().to('cpu')[:, self.o0:self.o1] * self.rm
        return self.group_sum(E, self.rowsE), self.group_sum(E, self.rowsI)

    def proxy(self, counts, W):
        v = (self.sign * counts).unsqueeze(1) * W                     # [N, 3gs]
        return v.sum(0).reshape(self.ng, self.gs).sum(1).double().numpy()

    def close_gate_period(self, t, W_next_dec):
        """Phase C of trial t, and the gate-period vector, once W at t+1's decision is known."""
        D = (W_next_dec - self._Wset) * self.rm
        self.dWE[t, 2] = self.group_sum(D, self.rowsE)
        self.dWI[t, 2] = self.group_sum(D, self.rowsI)
        Dg = (W_next_dec - self._Wdec) * self.rm
        a = self.loop.log['act'][t]
        other = Dg.clone(); other[:, a * self.gs:(a + 1) * self.gs] = 0
        self.gate_other_max = max(self.gate_other_max, float(other.abs().max()))
        if t >= self.dw_from:
            self.dW_gate[t - self.dw_from] = Dg[self.idx[:, 0], self.idx[:, 1]].numpy()

    def __call__(self, I=None, *a, **k):
        out = self.f(I, *a, **k)
        t, s = divmod(self.n, STEPS)
        self.n += 1
        if t >= self.T:
            return out
        sp = out[0].detach().to('cpu').float()
        self._cnt += sp
        s += 1                                                        # steps done in trial t
        if s == self.decode_from:
            self.c_early[t] = self._cnt.numpy(); self._cnt.zero_()
        elif s == DEC:
            self.c_dec[t] = self._cnt.numpy(); self._cnt.zero_()
            W = self.Wsub()
            if t > 0:
                self.close_gate_period(t - 1, W)
            if t % SNAP_EVERY == 0:
                self.snaps.append(W[self.idx[:, 0], self.idx[:, 1]].numpy().copy())
                self.snap_trials.append(t)
            self.eligE_dec[t], self.eligI_dec[t] = self.elig()
            self.proxy_dec[t] = self.proxy(torch.from_numpy(self.c_dec[t].astype(np.float32)), W)
            self.proxy_early[t] = self.proxy(torch.from_numpy(self.c_early[t].astype(np.float32)), W)
            self._Wdec = W
        elif s == WEND:
            self.c_win[t] = self._cnt.numpy(); self._cnt.zero_()
            W = self.Wsub()
            D = (W - self._Wdec) * self.rm
            self.dWE[t, 0], self.dWI[t, 0] = self.group_sum(D, self.rowsE), self.group_sum(D, self.rowsI)
            self.eligE_w[t], self.eligI_w[t] = self.elig()
            self._Wwin = W
        elif s == STEPS:
            self._cnt.zero_()
            W = self.Wsub()
            D = (W - self._Wwin) * self.rm
            self.dWE[t, 1], self.dWI[t, 1] = self.group_sum(D, self.rowsE), self.group_sum(D, self.rowsI)
            self._Wset = W
        return out

    def finish(self):
        """The last trial has no phase C: its gate period ends with its settle."""
        t = self.T - 1
        W = self._Wset
        Dg = (W - self._Wdec) * self.rm
        if t >= self.dw_from:
            self.dW_gate[t - self.dw_from] = Dg[self.idx[:, 0], self.idx[:, 1]].numpy()
        self.snaps.append(W[self.idx[:, 0], self.idx[:, 1]].numpy().copy())
        self.snap_trials.append(self.T)


def train(loop, task, seed, n_trials):
    """ge.train_explore's stimulus stream and trial calls, without any test block."""
    td = ro.taskdef(task)
    EXS = td.exemplars
    rng = np.random.default_rng(seed)
    for i in range(n_trials):
        c = int(rng.integers(0, len(EXS)))
        x, e = pb.draw_exemplar(EXS[c], rng)
        m = pb.corrupt(x, td.train_noise, rng)
        loop.trial(m, c, reward_target=c)
        loop.recorder.dopamine[i] = loop.last_feedback[1]


def job(seed, cond, n_trials, dw_from):
    torch.set_num_threads(1)
    t0 = time.time()
    saved = torch.load(cf_run.os_run.net_path('T2', seed), weights_only=False)
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed); random.seed(2000 + seed)
    loop = cf.setup(saved['loop'], saved['W0'], cond, seed)
    _ = pb.probe_copy(loop)                                       # as the main job
    _ = os_.record_endpoint(loop, 'T2', seed)
    assert cf_run.reward_targets(cond, seed, n_trials) is None    # G7 / G8 only
    loop.log = cf.new_log()
    R = Recorder(loop, n_trials, dw_from)
    loop.recorder = R
    loop.brain.step = R
    train(loop, 'T2', seed, n_trials)
    R.finish()
    del loop.brain.step
    assert R.n == STEPS * n_trials, (R.n, STEPS * n_trials)

    main = json.load(open(cf_run.out_path(cond, seed)))
    tl, L = main['train_log'], loop.log
    win = [int(x) for x in L['window']]
    checks = dict(det=L['det'] == tl['det'][:n_trials], act=L['act'] == tl['act'][:n_trials],
                  target=L['target'] == tl['target'][:n_trials],
                  window=win == tl['window'][:n_trials],
                  wspk=L['wspk'] == tl['wspk'][:n_trials], rspk=L['rspk'] == tl['rspk'][:n_trials],
                  elig_dec=L['elig_dec'] == tl['elig_dec'][:n_trials],
                  elig_w=L['elig_w'] == tl['elig_w'][:n_trials])
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, f'replay_{cond}_s{seed}')
    np.savez_compressed(base + '.npz', c_early=R.c_early, c_dec=R.c_dec, c_win=R.c_win,
                        dWE=R.dWE, dWI=R.dWI, eligE_dec=R.eligE_dec, eligI_dec=R.eligI_dec,
                        eligE_w=R.eligE_w, eligI_w=R.eligI_w, dopamine=R.dopamine,
                        proxy_dec=R.proxy_dec, proxy_early=R.proxy_early, dW_gate=R.dW_gate,
                        snaps=np.array(R.snaps), snap_trials=np.array(R.snap_trials),
                        idx=R.idx.numpy(), W_full0=R.W_full0, sign=R.sign.numpy(),
                        rowsE=R.rowsE.numpy(), rowsI=R.rowsI.numpy())
    meta = dict(cond=cond, seed=seed, n_trials=n_trials, dw_from=dw_from, checks=checks,
                replay_matches_main=all(checks.values()),
                gate_other_max=R.gate_other_max, nnz=R.nnz,
                n_res_exc=int(R.rowsE.sum()), n_res_inh=int(R.rowsI.sum()),
                det=L['det'], act=L['act'], target=L['target'], window=win,
                explore=[int(x) for x in L['explore']], wspk=L['wspk'],
                seconds=time.time() - t0)
    with open(base + '.json', 'w') as f:
        json.dump(meta, f)
    return cond, seed, meta['replay_matches_main'], checks, R.gate_other_max, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conds', default='G7,G8')
    ap.add_argument('--seeds', default='0-7')
    ap.add_argument('--trials', type=int, default=cf.N_TRIALS)
    ap.add_argument('--dw-from', type=int, default=DW_FROM)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    seeds = cf_run.os_run.parse_seeds(a.seeds)
    jobs = [(s, c) for s in seeds for c in a.conds.split(',')]
    print(f'{len(jobs)} jobs, {a.workers} workers, {a.trials} trials, order {jobs}', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, s, c, a.trials, a.dw_from): (s, c) for s, c in jobs}
        for f in as_completed(futs):
            try:
                cond, seed, ok, checks, other, sec = f.result()
                print(f'  {cond} s{seed}: matches main {ok} {"" if ok else checks}  '
                      f'max |dW| onto ungated groups {other:.3g}  {sec:.0f} s '
                      f'[{time.time() - t0:.0f} s]', flush=True)
            except Exception as e:
                print(f'  FAILED {futs[f]}: {e!r}', flush=True)


if __name__ == '__main__':
    main()
