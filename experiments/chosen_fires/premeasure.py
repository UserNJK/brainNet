"""
premeasure.py - read-only measurement for drafting PLAN.md. Not a pilot: no learning happens
(neuromod_lr = 0 on a copy) and no accuracy is looked at.

On each seed's TRIAL-0 network (the G5 setup: R->M at its trial-0 values, everything else
trained and frozen), 25 trials of the training stimulus stream. Each trial runs the unchanged
PatternLoop.present(); at the decision the brain is copied, and the 120-step settle window is
run once per variant below. In every variant the first W = 60 steps are the candidate
"execution window" and the last 60 are the plain settle.

  plain            as G5: no stimulus, no drive
  sham{S}          stimulus on; every motor group gets -S
  drive{A}         stimulus on; the probed group gets +A, the other two -24
  off{A}           stimulus OFF; the probed group gets +A, the other two -24

The probed group is the trial's lowest-count group (a stand-in for an explored, losing group)
and, separately, the WTA winner. Per variant: probed-group, rival and reservoir spikes in the
window; the eligibility the probed group's columns gain over the window (excitatory reservoir
presynaptic neurons, R->M synapses only; W stores magnitudes); and the cosine between that
gain and the reservoir's stimulus-window spike pattern.

    python premeasure.py            (8 workers; writes premeasure.json, prints a table)
"""
import copy, importlib.util, json, os, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EG = os.path.normpath(os.path.join(HERE, '..', 'epsilon_greedy'))
sys.path.insert(0, EG)
import epsilon_greedy as eg  # noqa: E402
_s = importlib.util.spec_from_file_location('eg_run', os.path.join(EG, 'run.py'))
eg_run = importlib.util.module_from_spec(_s); _s.loader.exec_module(eg_run)
pb, ro = eg.pb, eg.ro

N_TRIALS = 25
WINDOW = 60
SILENCE = 24.0
VARIANTS = ([('plain', None, 0.0, False, 0.0)]
            + [(f'sham{S:g}', 'none', 0.0, True, S) for S in (8.0, 24.0)]
            + [(f'drive{A:g}', 'probe', A, True, SILENCE) for A in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)]
            + [(f'off{A:g}', 'probe', A, False, SILENCE) for A in (2.0, 4.0)])


def job(seed):
    torch.set_num_threads(1)
    torch.manual_seed(2000 + seed); np.random.seed(2000 + seed)
    saved = torch.load(eg_run.os_run.net_path('T2', seed), weights_only=False)
    loop = eg.setup(saved['loop'], saved['W0'], 'G5', seed)
    b, L = loop.brain, loop.layout
    b.params.neuromod_lr = 0.0                                   # measurement only
    N = b.N
    res = torch.zeros(N, dtype=torch.bool); res[L.reservoir] = True
    rowsE = res & ~b.population.is_inhibitory.cpu().bool()
    rmE = loop._rm[rowsE].float()
    pix = np.asarray(L.pixels)
    groups = [list(g) for g in L.groups]
    m = b.synapses.mask.cpu().bool()
    outs = torch.zeros(N, dtype=torch.bool); outs[L.outputs] = True
    conn = dict(M_to_R=int(m[outs][:, res].sum()), R_to_M=int(loop._rm.sum()),
                M_to_M=int(m[outs][:, outs].sum()))

    def elig_vec(S, g):                       # per excitatory reservoir neuron, onto group g
        if S.elig is None:
            return torch.zeros(int(rowsE.sum()))
        return (S.elig[rowsE][:, groups[g]] * rmE[:, groups[g]]).sum(1)

    td = ro.taskdef('T2'); EXS = td.exemplars; rng = np.random.default_rng(seed)
    decay = float(np.exp(-WINDOW * loop.dt * 1000 / b.params.tau_elig))
    rows = []
    for t in range(N_TRIALS):
        c = int(rng.integers(0, len(EXS))); x, _ = pb.draw_exemplar(EXS[c], rng)
        mask = pb.corrupt(x, td.train_noise, rng)
        tap = torch.zeros(N); loop.stim_spike_tap = tap
        _, counts = loop.present(mask)                           # unchanged decision
        loop.stim_spike_tap = None
        xres = tap[rowsE]
        stim = torch.zeros(N)
        stim[torch.tensor(pix[np.flatnonzero(mask)], dtype=torch.long)] = loop.stim_amp
        win, low = int(np.argmax(counts)), int(np.argmin(counts))
        snap = copy.deepcopy(b)
        rec = dict(counts=[float(v) for v in counts], win=win, low=low, v={})
        for probe_name, g in (('low', low), ('win', win)):
            for name, who, A, with_stim, S_amp in VARIANTS:
                if probe_name == 'win' and who != 'probe':
                    continue                                     # probe-independent variants once
                bb = copy.deepcopy(snap)
                e0 = elig_vec(bb.synapses, g) * decay
                gs = rs = riv = 0.0
                for k in range(loop.settle_steps):
                    I = torch.zeros(N)
                    if k < WINDOW:
                        if with_stim:
                            I += stim
                        for j in range(len(groups)):
                            if who == 'none' or (who == 'probe' and j != g):
                                I[groups[j]] -= S_amp
                            elif who == 'probe' and j == g:
                                I[groups[j]] += A
                    sp = bb.step(I, dt=loop.dt)[0]
                    if k < WINDOW:
                        gs += float(sp[groups[g]].sum())
                        riv += float(sum(sp[groups[j]].sum() for j in range(len(groups)) if j != g))
                        rs += float(sp[res].sum())
                    if k == WINDOW - 1:
                        gain = elig_vec(bb.synapses, g) - e0
                cos = float(torch.dot(gain, xres) / (gain.norm() * xres.norm() + 1e-12))
                rec['v'][f'{probe_name}:{name}'] = dict(probe_spikes=gs, rival_spikes=riv,
                                                       res_spikes=rs, elig_gain=float(gain.sum()),
                                                       cos_stim=cos)
        for _ in range(loop.settle_steps):                       # the real network: plain settle
            b.step(dt=loop.dt)
        rows.append(rec)
    return seed, dict(conn=conn, trials=rows)


def target_rate():
    """The firing a natural winner has after G5's training: the deterministic winner's
    decode-window count (95 steps) on greedy trials 5000-5999 of the G5 replay, pooled over
    seeds; median, rescaled to the WINDOW-step window."""
    w = []
    for s in range(8):
        R = json.load(open(os.path.join(EG, 'posthoc', f'replay_G5_s{s}.json')))
        C = np.array(R['counts'])[5000:6000]
        xp = np.array(R['explore'][5000:6000]).astype(bool)
        w.append(C.max(1)[~xp])
    w = np.concatenate(w)
    decode_steps = 120 - 25                                      # stim + response - decode_from
    med = float(np.median(w))
    return dict(winner_median_decode=med, decode_steps=decode_steps,
                per_window=med * WINDOW / decode_steps)


def main():
    with ProcessPoolExecutor(8) as ex:
        R = dict(ex.map(job, range(8)))
    tgt = target_rate()
    json.dump(dict(n_trials=N_TRIALS, window=WINDOW, silence=SILENCE, target=tgt, seeds=R),
              open(os.path.join(HERE, 'premeasure.json'), 'w'))
    for s in R:
        print('seed', s, R[s]['conn'])
    print('target:', tgt)
    allt = [t for s in R for t in R[s]['trials']]
    w = np.array([max(t['counts']) for t in allt]); l = np.array([min(t['counts']) for t in allt])
    print(f'{len(allt)} trials. decode-window counts: winner {w.mean():.1f}, lowest {l.mean():.1f}')
    print('| probed | variant | probed spikes (window) | rival spikes | reservoir spikes | '
          'elig gain | cos(gain, stimulus pattern) |\n|---|---|---|---|---|---|---|')
    for key in allt[0]['v']:
        V = [t['v'][key] for t in allt]
        m = lambda f: float(np.mean([v[f] for v in V]))
        p10 = float(np.percentile([v['probe_spikes'] for v in V], 10))
        pr, name = key.split(':')
        print(f'| {pr} | {name} | {m("probe_spikes"):.1f} (p10 {p10:.1f}) | {m("rival_spikes"):.1f} | '
              f'{m("res_spikes"):.1f} | {m("elig_gain"):.2f} | {m("cos_stim"):.2f} |')


if __name__ == '__main__':
    main()
