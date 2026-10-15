"""
calibrate_gain.py -- readout-gain calibration for a configuration with no linear solution
==========================================================================================
agents.calibrate installs a multiplicative bias on the pathway from each class's
PIXELS to its motor group and checks the frozen decode reports it. For a task no
linear map of the pixels solves, preflight's verdict is 'requires-nonlinear' and
calibrate() skips (a pixel bias cannot express the mapping). The question it
answers still has to be answered: IF the synapses held a solution, would the
winner-take-all spike-count decode show it?

The equivalent used here moves the bias to where a solution on these tasks must
live, the reservoir -> motor projection:

  1. From the screen's frozen presentations of the configuration (raw/<id>.npz)
     take, for every reservoir neuron j, the difference of its mean spike count
     between class 0 and class 1 (primary feature window) and the t statistic of
     that difference. A neuron "prefers" class 0 if the difference is positive.
  2. Multiply every EXISTING reservoir -> motor synapse from an excitatory neuron
     preferring class c onto motor group c by a gain b (from an inhibitory neuron
     preferring c, onto the rival group, so that its firing suppresses the other
     class); 'sign' set: every neuron, 'top' set: the TOP neurons by |t|.
     b = 1 installs nothing.
  3. On a FRESH noise stream (the preferences were estimated on other
     presentations) present every exemplar `reps` times with plasticity frozen
     and read the network's own decode (argmax of motor-group spike counts, a
     silent network is wrong), exactly as the test blocks do.

The gain ladder 1.00/1.15/1.35/1.80 is the one agents.calibrate uses; 2.5 to 16
extend it because the pathway being biased is a sparse sample of a thin
representation. The reference line is the offline ceiling of the same
information: nearest class mean on the fresh presentations' reservoir counts
with the means from the screen presentations.

Reading it: a solution is visible if accuracy rises with b above the b = 1 level
(chance, if the decode itself is unbiased), uses both motor groups, and
approaches the offline ceiling. Not in PLAN.md: a diagnostic, reported as such.
"""
from __future__ import annotations
import os, sys, json, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'src'))
for p_ in (SRC, HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import numpy as np

GAINS = (1.0, 1.15, 1.35, 1.8, 2.5, 4.0, 8.0, 16.0)


def preferences(raw_path, window='all'):
    """(d, t, n_per): per reservoir neuron, class-0 minus class-1 mean count and its t."""
    d = np.load(raw_path)
    X = {'stim': d['stim'].astype(float), 'resp': d['resp'].astype(float),
         'all': d['stim'].astype(float) + d['resp'].astype(float)}[window]
    y = d['ex_cls'][d['order']]
    a, b = X[y == 0], X[y == 1]
    diff = a.mean(0) - b.mean(0)
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)) + 1e-12
    return diff, diff / se, X, y


def _job(spec):
    import torch
    torch.set_num_threads(1)
    import pattern_battery as pb
    import feasibility as F
    (cid, task, arch, p, w, gain, subset, top, reps, raw_path, window, null_seed) = spec
    diff, t, Xs, ys = preferences(raw_path, window)
    net = dict(F.ARCH[arch]); net.update(p_pix_res=p, w_ff=w)
    td = pb.task_def(task, posinv_net=net)
    brain, L = pb.build_pattern_net(N=200, n_pixels=td.n_pixels, n_classes=td.n_classes,
                                    group_size=20, seed=0, device=torch.device('cpu'),
                                    plastic=False, **td.net_kw)
    res = np.asarray(L.reservoir)
    if subset == 'sign':
        chosen = np.arange(len(res))
    else:
        chosen = np.argsort(-np.abs(t))[:top]
    pref = np.where(diff > 0, 0, 1)
    if null_seed is not None:
        # NULL CONTROL: the same gains on the same neurons, but each neuron's
        # preferred class is a random permutation of the measured one, so the
        # installed bias carries no information about the stimulus. Any accuracy
        # rise with b that survives here is an artefact of the gain, not a solution.
        pref = np.random.default_rng(null_seed).permutation(pref)
    inh = brain.population.is_inhibitory.detach().to('cpu').numpy().astype(bool)[res]
    if gain != 1.0:
        W = brain.synapses.W
        # an excitatory neuron preferring class c is wired harder onto group c; an
        # inhibitory one onto the RIVAL group, so that its firing (class c evidence)
        # suppresses the other class's group
        for c in range(td.n_classes):
            for target, kind in ((c, ~inh), (1 - c, inh)):
                sel = [j for j in chosen if pref[j] == c and kind[j]]
                if not sel:
                    continue
                pre = torch.tensor(res[sel], dtype=torch.long)
                grp = torch.tensor(L.groups[target], dtype=torch.long)
                W[pre.unsqueeze(1), grp.unsqueeze(0)] *= gain
    loop = pb.PatternLoop(brain, L, stim_amp=td.stim_amp, **pb.SESSION_LOOP_KW)
    torch.manual_seed(777)                                  # a fresh noise stream
    loop.warmup()
    rows, cls = [], []
    for c, E in enumerate(td.exemplars):
        for r in E:
            rows.append(r); cls.append(c)
    order = np.tile(np.arange(len(rows)), reps)
    np.random.default_rng(5).shuffle(order)
    res_t = torch.as_tensor(res, dtype=torch.long)
    buf = []
    step0 = brain.step

    def step(*a, **k):
        out = step0(*a, **k)
        buf.append(out[0][res_t].to(torch.int16))
        return out
    brain.step = step
    choice, feats = [], []
    for e in order:
        buf.clear()
        ch, cn = loop.probe_detail([rows[e]])[0]
        choice.append(ch); feats.append(torch.stack(buf).sum(0).numpy().astype(float))
    y = np.asarray(cls)[order]
    choice = np.asarray(choice)
    # class-balanced accuracy of the network's own decode
    acc = float(np.mean([np.mean(choice[y == c] == c) for c in range(td.n_classes)]))
    # offline ceiling: NCM on these fresh counts, means from the screen presentations
    mu = np.stack([Xs[ys == c].mean(0) for c in range(td.n_classes)])
    Xf = np.stack(feats)
    pred = (((Xf[:, None, :] - mu[None]) ** 2).sum(-1)).argmin(1)
    ncm = float(np.mean([np.mean(pred[y == c] == c) for c in range(td.n_classes)]))
    return dict(id=cid, gain=gain, subset=subset if subset == 'sign' else f'top{top}',
                null_seed=null_seed, acc=acc, n=int(len(y)), groups_used=int(len({c for c in choice if c >= 0})),
                silent=float(np.mean(choice < 0)),
                choice_share=[float(np.mean(choice == c)) for c in range(td.n_classes)],
                ncm_fresh=ncm,
                n_pref=[int(np.sum(pref[chosen] == c)) for c in range(td.n_classes)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reps', type=int, default=6)
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--subsets', default='sign,top')
    ap.add_argument('--window', default='all')
    ap.add_argument('--gains', default='', help='comma list; default the whole ladder')
    ap.add_argument('--null-seed', type=int, default=None,
                    help="null control: permute the neurons' preferred classes with this seed")
    ap.add_argument('--out', default=os.path.join(HERE, 'calibration.json'))
    a = ap.parse_args()
    scr = json.load(open(os.path.join(HERE, 'screen.json')))
    cid = a.id or scr['selection']['chosen']
    cfg = next(c for c in scr['configs'] if c['id'] == cid)
    raw_path = os.path.join(HERE, 'raw', cid + '.npz')
    gains = [float(x) for x in a.gains.split(',')] if a.gains else list(GAINS)
    specs = [(cid, cfg['task'], cfg['arch'], cfg['p_pix_res'], cfg['w_ff'], g, sub, a.top,
              a.reps, raw_path, a.window, a.null_seed)
             for sub in a.subsets.split(',') for g in gains if not (g == 1.0 and sub != 'sign')]
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = pool.map(_job, specs, chunksize=1)
    # the b = 1 control is shared by both subsets
    out = dict(id=cid, task=cfg['task'], arch=cfg['arch'], p_pix_res=cfg['p_pix_res'],
               w_ff=cfg['w_ff'], reps=a.reps, window=a.window, gains=gains,
               null_seed=a.null_seed,
               results=res, wall_s=time.time() - t0)
    json.dump(out, open(a.out, 'w'), indent=1)
    for r in res:
        print(f"{r['subset']:>6s} b={r['gain']:<5} acc {r['acc']:.3f} groups {r['groups_used']} "
              f"silent {r['silent']:.2f} share {r['choice_share']} ncm_fresh {r['ncm_fresh']:.3f}")


if __name__ == '__main__':
    main()
