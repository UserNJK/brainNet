"""
feasibility.py -- the frozen-reservoir feasibility probe (docs/recog/PLAN.md)
==============================================================================
The original probe's script (behind docs/posinv_feasibility.json) is not in the
repository. This is a re-implementation from its published description ("six
sensory->reservoir configurations, 50 presentations per exemplar, plasticity
frozen; nearest-class-mean on reservoir activity against raw pixels, plus a
cross-validated linear readout"), VALIDATED against that file in
docs/recog/validation.json before it is used on anything else.

What it does, for one (task, architecture, input) configuration:

  1. builds the network exactly as run_session builds a FROZEN session for that
     task (pb.task_def -> pb.build_pattern_net(plastic=False) -> PatternLoop with
     SESSION_LOOP_KW -> warmup), so the wiring, drive and decode are the study's;
  2. presents every clean exemplar `n_per` (50) times, in one random order,
     back to back as the battery's own test blocks do (loop.probe_detail, no
     settle), recording the spike counts of every RESERVOIR neuron per
     presentation (a thin wrapper on brain.step; read-only) in the stimulus
     window (steps 0-59) and the response window (60-119);
  3. scores, with presentations the means were NOT computed from:
       ncm_reservoir  nearest-class-mean accuracy on reservoir counts
       ncm_pixels     the same on the raw pixel vectors
       lin_reservoir  offline logistic readout of reservoir counts
       lin_pixels     the same on pixels
       per_exemplar   the linear readout's accuracy on each exemplar
       exemplars_solved  exemplars with per-exemplar accuracy > 0.5
       exemplar_snr   see below
     all by K-fold (default 5) cross-validation that is STRATIFIED BY EXEMPLAR:
     every fold holds n_per/K presentations of every exemplar; class means (and
     the readout) are computed from the other K-1 folds only.

Accuracy is the plain mean over presentations; with equal exemplars per class
that is class balanced. Ties in the nearest-mean rule are credited 1/k (expected
accuracy under a uniform tie-break), so an exact tie scores exactly chance.
`ncm_*_argmin` is the same with a first-index tie-break, which is what a naive
`argmin` returns: on the position-invariant task the class pixel means are
exactly equal, so that variant measures floating-point round-off, not signal.

EXEMPLAR SNR (defined here; no definition survives in the repository). The paper
describes it only as "between-exemplar variance below within-exemplar variance".
For reservoir counts x[i, j] (presentation i, neuron j) of exemplar g(i):

    B_j = variance across exemplars of the exemplar means  mean_g[x_j]   (ddof 0)
    W_j = mean over exemplars of the within-exemplar variance of x_j      (ddof 1)
    exemplar_snr = sum_j B_j / sum_j W_j          (ratio of totals; primary)
    exemplar_snr_neuron = mean_j B_j / W_j        (mean of per-neuron ratios)

The noise floor of a signal-free reservoir is about (1 - 1/G)/n_per (0.017 at
G = 6, n_per = 50), not 0 and not 1; "SNR >= 1" means the exemplar means differ
by more than the presentation-to-presentation spread. `class_snr` is the same
with classes in place of exemplars (the part of the signal a class readout
could use). Which variant is the registered "exemplar SNR" is fixed against the
stored values in validation.json, see SCREEN.md.

Command line:
    python feasibility.py one --task posinv --arch full --p 0.5 --w 0.4 --out x.json
    python feasibility.py validate --out-dir <dir> [--reps 3] [--workers 3]
"""
from __future__ import annotations
import os, sys, json, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'src'))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np

# The two input architectures already used for the position-invariant task
# (net_kw of docs/posinv_full.json and docs/posinv_resonly.json). 'full' is the
# task default (direct pixel->motor plus reservoir); 'resonly' removes the direct
# pathway so the motor readout is driven through the reservoir.
ARCH = {'full': {},
        'resonly': dict(p_pix_out=0.0, w_res_out=1.0, k_res_out=30)}


# ═════════════════════════════════════════════════════════════════
#  1. collect: frozen network, presentations, reservoir counts
# ═════════════════════════════════════════════════════════════════

def collect(task: str, arch: str, inp: dict, n_per: int = 50, N: int = 200,
            group_size: int = 20, seed: int = 0, noise_seed=None,
            order_seed: int = 0, extra_net: dict | None = None,
            settle: int = 0, order_mode: str = 'shuffled') -> dict:
    """Run the frozen network; return raw per-presentation arrays and the task.

    settle      idle (zero-input) steps run after every presentation; 0 = the
                battery's own back-to-back test blocks
    order_mode  'shuffled' (one random order of all presentations), 'cyclic'
                (exemplar 0,1,2,... repeated) or 'blocked' (all presentations of
                one exemplar in a row)
    """
    import torch
    torch.set_num_threads(1)
    import pattern_battery as pb
    net = dict(ARCH[arch]); net.update(inp); net.update(extra_net or {})
    td = pb.task_def(task, posinv_net=net)
    brain, L = pb.build_pattern_net(
        N=N, n_pixels=td.n_pixels, n_classes=td.n_classes, group_size=group_size,
        seed=seed, device=torch.device('cpu'), plastic=False, **td.net_kw)
    loop = pb.PatternLoop(brain, L, stim_amp=td.stim_amp, **pb.SESSION_LOOP_KW)
    if noise_seed is not None:                  # BrainNet(seed) seeded torch; re-seed
        torch.manual_seed(noise_seed)           # the noise stream for replicates
    loop.warmup()
    res = torch.as_tensor(L.reservoir, dtype=torch.long)
    n_stim = loop.stim_steps
    buf = []
    step0 = brain.step

    def step(*a, **k):                          # read-only tap on the spike vector
        out = step0(*a, **k)
        buf.append(out[0][res].to(torch.int16))
        return out
    brain.step = step

    rows, ex_cls = [], []
    for c, E in enumerate(td.exemplars):
        for r in E:
            rows.append(r); ex_cls.append(c)
    n_ex = len(rows)
    if order_mode == 'cyclic':
        order = np.tile(np.arange(n_ex), n_per)
    else:
        order = np.repeat(np.arange(n_ex), n_per)
        if order_mode == 'shuffled':
            np.random.default_rng(order_seed).shuffle(order)
        elif order_mode != 'blocked':
            raise ValueError(f"unknown order_mode {order_mode!r}")

    n_res = len(L.reservoir)
    stim = np.zeros((len(order), n_res), np.int16)
    resp = np.zeros((len(order), n_res), np.int16)
    motor = np.zeros((len(order), td.n_classes), np.int32)
    choice = np.zeros(len(order), np.int32)
    for i, e in enumerate(order):
        buf.clear()
        ch, cn = loop.probe_detail([rows[e]])[0]
        S = torch.stack(buf).numpy()
        stim[i] = S[:n_stim].sum(0); resp[i] = S[n_stim:].sum(0)
        motor[i] = np.asarray(cn, int); choice[i] = ch
        for _ in range(settle):
            brain.step(dt=loop.dt)
    return dict(task=task, arch=arch, inp=dict(inp), seed=seed, noise_seed=noise_seed,
                n_per=n_per, N=N, n_exemplars=n_ex, order=order,
                ex_cls=np.asarray(ex_cls), pixels=np.stack(rows).astype(float),
                stim=stim, resp=resp, motor=motor, choice=choice,
                n_res=n_res, net_kw=dict(td.net_kw), n_classes=td.n_classes)


# ═════════════════════════════════════════════════════════════════
#  2. score: leave-presentations-out evaluation
# ═════════════════════════════════════════════════════════════════

def stratified_folds(g: np.ndarray, K: int, seed: int = 0) -> np.ndarray:
    """Fold id per presentation; every fold holds ~n/K presentations of EVERY
    exemplar g (so every class is balanced in every fold)."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(g), int)
    for e in np.unique(g):
        idx = np.flatnonzero(g == e)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % K
    return fold


def ncm_predict(Xtr, ytr, Xte, n_cls, tol=1e-9):
    """Nearest class mean. Returns (credit [n_te], argmin_pred [n_te], d2)."""
    mu = np.stack([Xtr[ytr == c].mean(0) for c in range(n_cls)])
    d2 = ((Xte[:, None, :] - mu[None]) ** 2).sum(-1)
    return d2, mu


def ncm_cv(X, y_cls, g, folds, n_cls, tol=1e-9):
    """CV nearest-class-mean. Per-presentation credit (ties 1/k) and the plain
    first-index-argmin correctness, both against the class label."""
    n = len(y_cls)
    credit = np.zeros(n); argmin_ok = np.zeros(n)
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        d2, _ = ncm_predict(X[tr], y_cls[tr], X[te], n_cls)
        top = d2 <= d2.min(1, keepdims=True) + tol * (1.0 + d2.min(1, keepdims=True))
        k = top.sum(1)
        yt = y_cls[te]
        credit[te] = top[np.arange(len(yt)), yt] / k
        argmin_ok[te] = (d2.argmin(1) == yt)
    return credit, argmin_ok


def logreg_fit(X, y, lam=1.0, iters=25):
    """L2-penalised binary logistic regression (Newton / IRLS) on standardised
    features; minimises sum log-loss + (lam/2)|w|^2 (the intercept is free).
    Returns a predictor returning P(class 1)."""
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 1e-9
    Z = (X[:, keep] - mu[keep]) / sd[keep]
    n, d = Z.shape
    A = np.c_[Z, np.ones(n)]
    w = np.zeros(d + 1)
    R = lam * np.eye(d + 1); R[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - y) + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A + R + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break

    def predict(Xn):
        An = np.c_[(Xn[:, keep] - mu[keep]) / sd[keep], np.ones(len(Xn))]
        return 1.0 / (1.0 + np.exp(-np.clip(An @ w, -30, 30)))
    return predict


def logreg_cv(X, y_cls, folds, lam=1.0):
    """CV logistic readout (two classes). Per-presentation correctness."""
    ok = np.zeros(len(y_cls))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        p = logreg_fit(X[tr], (y_cls[tr] == 1).astype(float), lam)(X[te])
        ok[te] = ((p > 0.5).astype(int) == y_cls[te])
    return ok


def exemplar_snr(X, g):
    """Between/within variance of the exemplar means. Returns a dict:
    snr (ratio of totals, primary), snr_neuron (mean of per-neuron ratios),
    eta2 = B/(B+W) and eta2_neuron (the share of variance that is between
    exemplars; snr = eta2/(1-eta2), so snr >= 1 <=> eta2 >= 0.5), B and W."""
    ids = np.unique(g)
    M = np.stack([X[g == e].mean(0) for e in ids])             # [G, J]
    B = M.var(0)                                               # ddof 0
    W = np.mean([X[g == e].var(0, ddof=1) for e in ids], axis=0)
    live = W > 1e-12
    return dict(snr=float(B.sum() / W.sum()),
                snr_neuron=float(np.mean(B[live] / W[live])) if live.any() else float('nan'),
                eta2=float(B.sum() / (B.sum() + W.sum())),
                eta2_neuron=(float(np.mean(B[live] / (B[live] + W[live])))
                             if live.any() else float('nan')),
                B=float(B.sum()), W=float(W.sum()))


def class_snr(X, y_cls):
    ids = np.unique(y_cls)
    M = np.stack([X[y_cls == c].mean(0) for c in ids])
    B = M.var(0)
    W = np.mean([X[y_cls == c].var(0, ddof=1) for c in ids], axis=0)
    return float(B.sum() / W.sum())


def ncm_variants(X, y, g, folds, n_cls, K, fold_seed):
    """NCM under other protocols, reported so the stored file's protocol can be
    compared with ours (the screen uses none of them):
      ncm_insample  means and test on the SAME presentations (what the task forbids)
      ncm_randomcv  random (unstratified) K-fold: exemplar counts differ per fold
      ncm_zscore    the primary protocol on features z-scored with training-fold
                    statistics"""
    mu = np.stack([X[y == c].mean(0) for c in range(n_cls)])
    d2 = ((X[:, None, :] - mu[None]) ** 2).sum(-1)
    top = d2 <= d2.min(1, keepdims=True) * (1 + 1e-9) + 1e-9
    ins = float((top[np.arange(len(y)), y] / top.sum(1)).mean())
    rf = np.random.default_rng(fold_seed + 7).permutation(len(g)) % K
    rcr, _ = ncm_cv(X, y, g, rf, n_cls)
    zcr = np.zeros(len(y))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        m_, s_ = X[tr].mean(0), X[tr].std(0) + 1e-9
        d2z, _ = ncm_predict((X[tr] - m_) / s_, y[tr], (X[te] - m_) / s_, n_cls)
        tp = d2z <= d2z.min(1, keepdims=True) * (1 + 1e-9) + 1e-9
        zcr[te] = tp[np.arange(te.sum()), y[te]] / tp.sum(1)
    return dict(ncm_insample=ins, ncm_randomcv=float(rcr.mean()), ncm_zscore=float(zcr.mean()))


def score(raw: dict, window: str = 'stim', K: int = 5, fold_seed: int = 0,
          lam: float = 1.0) -> dict:
    """All feasibility statistics for one collected configuration."""
    stim, resp = raw['stim'].astype(float), raw['resp'].astype(float)
    X = {'stim': stim, 'resp': resp, 'all': stim + resp}[window]
    order, ex_cls = raw['order'], raw['ex_cls']
    g, y = order, ex_cls[order]
    n_cls, G = raw['n_classes'], raw['n_exemplars']
    P = raw['pixels'][order]
    folds = stratified_folds(g, K, fold_seed)

    def per_exemplar(ok):
        return [float(ok[g == e].mean()) for e in range(G)]

    cr, am = ncm_cv(X, y, g, folds, n_cls)
    cp, amp_ = ncm_cv(P, y, g, folds, n_cls)
    lr_ok = logreg_cv(X, y, folds, lam)
    lp_ok = logreg_cv(P, y, folds, lam)
    pe = per_exemplar(lr_ok)
    sn = exemplar_snr(X, g)
    active = X.sum(0) > 0
    variants = ncm_variants(X, y, g, folds, n_cls, K, fold_seed)
    return dict(
        window=window, K=K, n_per=raw['n_per'], n_presentations=int(len(g)),
        n_exemplars=G, mean_spikes=float(X.mean()),
        mean_spikes_stim=float(stim.mean()), mean_spikes_all=float((stim + resp).mean()),
        frac_active=float(np.mean(X.sum(1) > 0)), frac_neurons_active=float(active.mean()),
        ncm_reservoir=float(cr.mean()), ncm_reservoir_argmin=float(am.mean()),
        ncm_pixels=float(cp.mean()), ncm_pixels_argmin=float(amp_.mean()),
        ncm_exemplar=per_exemplar(cr), ncm_exemplars_solved=int(sum(a > 0.5 for a in per_exemplar(cr))),
        lin_reservoir=float(lr_ok.mean()), lin_pixels=float(lp_ok.mean()),
        per_exemplar=pe, exemplars_solved=int(sum(a > 0.5 for a in pe)),
        pix_per_exemplar=per_exemplar(lp_ok),
        exemplar_snr=sn['snr'], exemplar_snr_neuron=sn['snr_neuron'],
        eta2=sn['eta2'], eta2_neuron=sn['eta2_neuron'],
        snr_between=sn['B'], snr_within=sn['W'],
        class_snr=class_snr(X, y),
        variants=variants,
        motor_mean=raw['motor'].mean(0).tolist(),
        motor_silent_frac=float(np.mean(raw['motor'].sum(1) == 0)),
        choice_share=[float(np.mean(raw['choice'] == c)) for c in range(n_cls)],
        decode_acc_frozen=float(np.mean(raw['choice'] == y)),
    )


def probe(task, arch, p_pix_res, w_ff, n_per=50, N=200, seed=0, noise_seed=None,
          order_seed=0, windows=('stim', 'all'), K=5, save_raw=None, extra_net=None,
          settle=0, order_mode='shuffled'):
    """collect + score; returns the record (and writes raw arrays to .npz)."""
    t0 = time.time()
    inp = dict(p_pix_res=p_pix_res, w_ff=w_ff)
    raw = collect(task, arch, inp, n_per=n_per, N=N, seed=seed, noise_seed=noise_seed,
                  order_seed=order_seed, extra_net=extra_net, settle=settle,
                  order_mode=order_mode)
    if save_raw:
        os.makedirs(os.path.dirname(os.path.abspath(save_raw)), exist_ok=True)
        np.savez_compressed(save_raw, **{k: v for k, v in raw.items()
                                          if isinstance(v, np.ndarray)})
    rec = dict(task=task, arch=arch, p_pix_res=p_pix_res, w_ff=w_ff, seed=seed,
               noise_seed=noise_seed, order_seed=order_seed, settle=settle,
               order_mode=order_mode, N=N, net_kw=raw['net_kw'],
               n_res=raw['n_res'], collect_wall_s=time.time() - t0)
    for w in windows:
        rec[w] = score(raw, w, K)
    rec['wall_s'] = time.time() - t0
    return rec


# ═════════════════════════════════════════════════════════════════
#  3. validation against docs/posinv_feasibility.json
# ═════════════════════════════════════════════════════════════════
# The stored file holds ONE run per configuration, with the network built from
# seed 0 and an unknown presentation protocol, so "reproduce within sampling
# noise" is tested against the spread of OUR OWN replicates: the same network
# with other noise streams and other network instances. A stored value that
# lies inside that spread is reproduced; one outside it is not, and the
# validation says so.

_OUT_DIR = HERE


def _validate_job(spec):
    task, arch, p, w, net_seed, noise_seed = spec
    tag = f"{task}_{arch}_p{p}_w{w}_s{net_seed}_n{noise_seed}"
    r = probe(task, arch, p, w, seed=net_seed, noise_seed=noise_seed, order_seed=net_seed + 11,
              save_raw=os.path.join(_OUT_DIR, 'raw', f"validate_{tag}.npz"))
    r['tag'] = tag
    print(f"  done {tag} in {r['wall_s']:.0f}s | ncm {r['stim']['ncm_reservoir']:.3f}"
          f"/{r['all']['ncm_reservoir']:.3f} spikes {r['stim']['mean_spikes']:.3f}"
          f"/{r['all']['mean_spikes']:.3f}", flush=True)
    return r


def _init_worker(out_dir):
    global _OUT_DIR
    _OUT_DIR = out_dir


def main():
    global _OUT_DIR
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('one')
    o.add_argument('--task', default='posinv'); o.add_argument('--arch', default='full')
    o.add_argument('--p', type=float, default=0.5); o.add_argument('--w', type=float, default=0.4)
    o.add_argument('--n-per', type=int, default=50); o.add_argument('--seed', type=int, default=0)
    o.add_argument('--noise-seed', type=int, default=None); o.add_argument('--out', default='')
    v = sub.add_parser('validate', help='replicate stored posinv configs; writes validation_raw_runs.json')
    v.add_argument('--out-dir', default=HERE)
    v.add_argument('--workers', type=int, default=4)
    v.add_argument('--configs', default='0.5:0.4,1.0:0.25',
                   help='stored posinv_feasibility.json configs as p:w pairs')
    v.add_argument('--net-seeds', default='0,1,2,3',
                   help='network instances (default noise stream)')
    v.add_argument('--noise-seeds', default='1001,1002',
                   help='extra noise streams on network seed 0')
    a = ap.parse_args()
    if a.cmd == 'one':
        r = probe(a.task, a.arch, a.p, a.w, n_per=a.n_per, seed=a.seed, noise_seed=a.noise_seed)
        txt = json.dumps(r, indent=1)
        if a.out:
            open(a.out, 'w').write(txt)
        print(txt)
    elif a.cmd == 'validate':
        _OUT_DIR = os.path.abspath(a.out_dir)
        os.makedirs(os.path.join(_OUT_DIR, 'raw'), exist_ok=True)
        import multiprocessing as mp
        cfgs = [(float(c.split(':')[0]), float(c.split(':')[1])) for c in a.configs.split(',')]
        specs = []
        for p, w in cfgs:
            for ns in [int(x) for x in a.net_seeds.split(',')]:
                specs.append(('posinv', 'full', p, w, ns, None))
            for nz in [int(x) for x in a.noise_seeds.split(',') if x]:
                specs.append(('posinv', 'full', p, w, 0, nz))
        ctx = mp.get_context('spawn')
        with ctx.Pool(a.workers, initializer=_init_worker, initargs=(_OUT_DIR,)) as pool:
            res = pool.map(_validate_job, specs, chunksize=1)
        json.dump(res, open(os.path.join(_OUT_DIR, 'validation_raw_runs.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
