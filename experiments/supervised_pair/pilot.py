"""
pilot.py - learning-dynamics pilot on the held-out pilot seed 100 (not one of the main seeds
0-7), run while drafting PLAN.md. The corrective-credit run saturated every R->M weight
within ~500-2000 trials; this checks the new design for that before any main run.

Jobs (T2, seed 100, 1500 training trials, blocks every 250):
  S1 m=1.0, S1 m=0.5, S2 m=1.0 (sham), and G1 (credit_gating's gated rule) as the reference.
Recorded: held-out curve, endpoint, error rate per 250 trials, the fraction of R->M entries at
w_max / w_min at the end (excitatory and inhibitory presynaptic separately), the mean R->M
weight, and the cumulative logged drive per group (S runs).
    python pilot.py [--workers 4]  -> pilot/*.json
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supervised_pair as sp  # noqa: E402
cc, ge, cg, os_, pb = sp.cc, sp.ge, sp.cg, sp.os_, sp.pb
_s = importlib.util.spec_from_file_location('os_run', os.path.join(cg.OUTPUT_STAGE, 'run.py'))
os_run = importlib.util.module_from_spec(_s); _s.loader.exec_module(os_run)

SEED, N, BLOCK = 100, 1500, 250
OUT = os.path.join(HERE, 'pilot')
JOBS = [('S1', 1.0), ('S1', 0.5), ('S2', 1.0), ('G1', None)]
# second pilot: the long-phase variant (each phase gated for 240 steps, as G1's gate is held
# from one decision to the next): W 240; window 60 + 180 held; then 90 rest steps, gate closed
LONG = dict(w_steps=240, t_hold_steps=180, tail_steps=0, rest_steps=90)
# the first pilot's short variant (the module defaults when it ran; now set explicitly)
SHORT = dict(w_steps=60, t_hold_steps=0, tail_steps=30, rest_steps=240)
JOBS2 = [('S1', 1.0, 'long'), ('S2', 1.0, 'long')]


def rm_stats(loop):
    p = loop.brain.params
    o0, o1 = loop._o0, loop._o1
    W = loop.brain.synapses.W.detach().cpu()[:, o0:o1]
    rm = loop._rm.cpu()[:, o0:o1]
    res = torch.zeros(loop.brain.N, dtype=torch.bool); res[loop.layout.reservoir] = True
    inh = loop.brain.population.is_inhibitory.cpu().bool()
    out = {}
    for name, rows in (('E', res & ~inh), ('I', res & inh)):
        w = W[rows][rm[rows]]
        out[name] = dict(n=int(w.numel()), at_wmax=float((w >= p.w_max - 1e-6).float().mean()),
                         at_wmin=float((w <= p.w_min + 1e-6).float().mean()),
                         mean=float(w.mean()))
    return out


def job(cond, m, variant=None):
    torch.set_num_threads(1)
    t0 = time.time()
    saved = torch.load(os_run.net_path('T2', SEED), weights_only=False)
    torch.manual_seed(2000 + SEED); np.random.seed(2000 + SEED); random.seed(2000 + SEED)
    if cond == 'G1':
        loop = cg.setup(saved['loop'], saved['W0'], 'G1')
        ref = cc.setup(saved['loop'], saved['W0'], 'C1', SEED)     # for rm_stats' helpers
        loop._o0, loop._o1 = ref._o0, ref._o1
    else:
        loop = sp.setup(saved['loop'], saved['W0'], cond, SEED, m=m)
        for k, v in (LONG if variant == 'long' else SHORT).items():
            setattr(loop, k, v)
        loop.log = sp.new_log()
    rec0 = os_.record_endpoint(loop, 'T2', SEED)
    s0 = rm_stats(loop)
    tr = ge.train_explore(loop, 'T2', SEED, N, BLOCK)
    rec = os_.record_endpoint(loop, 'T2', SEED)
    out = dict(cond=cond, m=m, seed=SEED, n_trials=N, start_score=os_.score(rec0),
               endpoint_score=os_.score(rec), curve=tr['curve'],
               train_acc_by_500=tr['train_acc_by_500'], rm_start=s0, rm_end=rm_stats(loop),
               seconds=time.time() - t0)
    if cond != 'G1':
        loop.finish_log()
        L = loop.log
        err = np.array(L['error'], bool)
        D = np.array([[sum(r[q][g] for q in sp.PHASES if r[q] is not None) for g in range(3)]
                      for r in L['drive']])
        cum = D.cumsum(0)
        W = np.array(L['wspk'], float); rt = np.array(L['rtarget'])
        out.update(error_by_250=[float(err[k:k + BLOCK].mean()) for k in range(0, N, BLOCK)],
                   cum_drive_by_250={k: cum[k - 1].tolist() for k in range(BLOCK, N + 1, BLOCK)},
                   target_spikes=float(W[err, :][np.arange(err.sum()), rt[err]].mean()),
                   rival_spikes=float((W[err].sum(1) - W[err, :][np.arange(err.sum()), rt[err]]).mean()),
                   elig_w=float(np.mean([v for v in L['elig_w'] if v is not None])),
                   elig_t0=float(np.mean([v for v in L['elig_t0'] if v is not None])),
                   elig_t1=float(np.mean([v for v in L['elig_t1'] if v is not None])),
                   drive_by_phase={q: float(np.mean([r[q][g] for r, g, e in zip(
                       L['drive'], L['rtarget'], L['error']) if e and r[q] is not None]))
                       for q in sp.PHASES},
                   drive_w_onto_action=float(np.mean([r['w'][a] for r, a, e in zip(
                       L['drive'], L['act'], L['error']) if e])),
                   drive_t_onto_target=float(np.mean([r['t'][g] for r, g, e in zip(
                       L['drive'], L['rtarget'], L['error']) if e])))
    os.makedirs(OUT, exist_ok=True)
    tag = cond if m is None else f'{cond}_m{m:g}' + ('' if variant is None else f'_{variant}')
    out['variant'] = variant
    with open(os.path.join(OUT, f'T2_{tag}_s{SEED}.json'), 'w') as f:
        json.dump(out, f)
    return tag, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--long', action='store_true', help='run the long-phase pilot (JOBS2)')
    a = ap.parse_args()
    jobs = JOBS2 if a.long else [(c, m, None) for c, m in JOBS]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for f in as_completed(futs):
            try:
                tag, o = f.result()
            except Exception as e:
                print('FAILED', futs[f], repr(e), flush=True); continue
            print(f'{tag}: start {o["start_score"]["all"]:.3f} end {o["endpoint_score"]["all"]:.3f} '
                  f'curve {[round(b["heldout_acc"], 3) for b in o["curve"]]} '
                  f'R->M at w_max E {o["rm_end"]["E"]["at_wmax"]:.3f} I {o["rm_end"]["I"]["at_wmax"]:.3f} '
                  f'at w_min E {o["rm_end"]["E"]["at_wmin"]:.3f} I {o["rm_end"]["I"]["at_wmin"]:.3f} '
                  f'mean E {o["rm_start"]["E"]["mean"]:.3f}->{o["rm_end"]["E"]["mean"]:.3f} '
                  f'I {o["rm_start"]["I"]["mean"]:.3f}->{o["rm_end"]["I"]["mean"]:.3f} '
                  + (f'err {[round(x, 2) for x in o["error_by_250"]]} tgt spk {o["target_spikes"]:.1f} '
                     f'rival {o["rival_spikes"]:.1f} elig W {o["elig_w"]:.2f} T {o["elig_t0"]:.2f}->{o["elig_t1"]:.2f} '
                     f'drive W {o["drive_w_onto_action"]:+.3f} T {o["drive_t_onto_target"]:+.3f}'
                     if 'error_by_250' in o else '')
                  + f' [{o["seconds"]:.0f} s]', flush=True)


if __name__ == '__main__':
    main()
