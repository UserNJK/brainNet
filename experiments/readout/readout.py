"""
readout.py - the frozen-network readout test (see PLAN.md, CRITERIA.md).

Everything the network does comes from src/pattern_battery.py unchanged:
build_pattern_net / PatternLoop / run_session for building and training,
probe_detail + isolated() for frozen, non-interfering presentation, and the
read-only stim_spike_tap for per-neuron stimulus-window spike counts. This file
only defines the two new tasks (as TaskDefs), records features from a frozen
copy, and fits the readouts.
"""
from __future__ import annotations
import os, sys, time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from bioneuron import pattern_battery as pb  # noqa: E402

# Networks saved with torch.save before the library moved to src/bioneuron/
# (output_stage/nets/*.pt, loaded by every later study in this chain) record
# their classes under the old flat module names `core` and `pattern_battery`.
# Point those names at the package modules so the stored files still unpickle.
# Name resolution only: the classes are the same objects either way.
import importlib  # noqa: E402
for _flat in ('core', 'closed_loop', 'sparse_synapses', 'neurochemistry', 'cortex',
              'pattern_battery'):
    sys.modules.setdefault(_flat, importlib.import_module(f'bioneuron.{_flat}'))

# ─────────────────────────── tasks ───────────────────────────

TASKS = ('T0', 'T1', 'T2')
CHANCE = {'T0': 0.5, 'T1': 0.5, 'T2': 1 / 3}

# PLAN decision 2: T0/T1 run at the repo's operating point for nonlinear
# tasks (SMALL_SHEET_NET + POSINV_NET), T2 at the paper's (SMALL_SHEET_NET).
NONLIN_NET = dict(pb.SMALL_SHEET_NET, **pb.POSINV_NET)


def _bool(rows: Sequence[Sequence[int]]) -> np.ndarray:
    return np.array(rows, dtype=bool)


def taskdef(task: str) -> pb.TaskDef:
    """T0, T1 as TaskDefs; T2 is the repo's row-count task unchanged."""
    if task == 'T0':
        ex = [_bool([[0]]), _bool([[1]])]                       # black, white
        return pb.TaskDef(ex, [0.0], 0.0, _bool([[0], [1]]), dict(NONLIN_NET),
                          pb.SMALL_SHEET_AMP, ['0:black', '1:white'], 'readout/T0')
    if task == 'T1':
        ex = [_bool([[0, 0], [1, 1]]), _bool([[0, 1], [1, 0]])]  # XOR
        return pb.TaskDef(ex, [0.0], 0.0, _bool([[0, 0], [0, 1]]), dict(NONLIN_NET),
                          pb.SMALL_SHEET_AMP, ['0:same', '1:differ'], 'readout/T1')
    if task == 'T2':
        return pb.task_def('rowcount')
    raise ValueError(task)


# Training protocol: the paper's row-count run_config (docs/rowcount_long),
# with the PLAN decision-3 trial budgets.
TRIALS = {'T0': 600, 'T1': 6000, 'T2': 6000}
SESSION_KW = dict(N=150, neuromod_lr=0.005, tau_elig=300.0, group_size=20,
                  exemplar_reps=10, grow=False, extra_random=0, homeostasis=True,
                  block_mode='balanced', block_reps=4, block_every=200,
                  diagnostics=False, verbose=False)

# Recording design (PLAN 3.3)
REPS_SMALL = 60          # T0/T1: each pattern x 60, split 50/50 by pattern
REPS_T2 = 10             # T2: each exemplar x 10 (train and held-out sets)
ORDER_SEED = 12345       # presentation order; same for every seed/condition
SPLIT_SEED = 23456       # T0/T1 trial split; same for every seed/condition


# ─────────────────────────── sessions ───────────────────────────

class capture_trial0:
    """
    Capture W and mask at the first balanced test block (trial 0, i.e. after
    warm-up and before the first training trial) by wrapping the module-level
    pb.balanced_block that run_session calls. Read-only: it copies tensors and
    then calls the original.
    """
    def __enter__(self):
        self.W0 = self.M0 = None
        self._orig = pb.balanced_block

        def wrapped(loop, *a, **k):
            if self.W0 is None:
                s = loop.brain.synapses
                self.W0 = s.W.detach().to('cpu').numpy().copy()
                self.M0 = s.mask.detach().to('cpu').numpy().astype(bool).copy()
            return self._orig(loop, *a, **k)
        pb.balanced_block = wrapped
        return self

    def __exit__(self, *exc):
        pb.balanced_block = self._orig
        return False


def run_net(task: str, seed: int, n_trials: int, device, N: Optional[int] = None):
    """LEARN session (n_trials=0 gives the untrained, warmed-up network)."""
    kw = dict(SESSION_KW)
    if N is not None:
        kw['N'] = N
    with capture_trial0() as cap:
        out = pb.run_session('LEARN', n_trials=n_trials, seed=seed, device=device,
                             taskdef=taskdef(task), keep_model=True, **kw)
    model = out.pop('_model')
    return out, model, cap.W0, cap.M0


# ─────────────────────────── recording ───────────────────────────

def presentation_plan(task: str) -> Dict[str, List[Tuple[int, int]]]:
    """
    Which (class, exemplar) pairs are presented, in what order.

    Order is a fixed random permutation (ORDER_SEED), not the class-interleaved
    order of balanced_block: probes run back to back, so with a fixed cyclic
    order the previous pattern (whose residual activity carries over) would be
    a deterministic function of the current class - on XOR the cycle
    00,01,11,10 makes the current class exactly 1 - previous class. A random
    order makes carry-over uninformative about the label.
    """
    td = taskdef(task)
    rng = np.random.default_rng(ORDER_SEED)
    if task == 'T2':
        sets = {'train': td.exemplars, 'test': td.holdout}
        plan = {}
        for k, S in sets.items():
            pairs = [(c, e) for c, E in enumerate(S) for e in range(len(E))] * REPS_T2
            plan[k] = [pairs[i] for i in rng.permutation(len(pairs))]
        return plan
    pairs = [(c, e) for c, E in enumerate(td.exemplars) for e in range(len(E))] * REPS_SMALL
    return {'all': [pairs[i] for i in rng.permutation(len(pairs))]}


def record(loop, sets: Sequence[np.ndarray], order: Sequence[Tuple[int, int]]) -> dict:
    """
    Present `order` to a frozen, isolated deep copy of `loop` and return, per
    presentation: per-neuron stimulus-window spike counts [n, N], the
    network's own decision, and its motor-group counts. The original network
    and the global RNG are untouched (pb.isolated).
    """
    def fn(lc):
        tap = torch.zeros(lc.brain.N, device=lc._dev)
        lc.stim_spike_tap = tap
        X, dec, mc = [], [], []
        try:
            for c, e in order:
                tap.zero_()
                (ch, cn), = lc.probe_detail([sets[c][e]])
                X.append(tap.detach().to('cpu').numpy().copy())
                dec.append(ch); mc.append(np.asarray(cn, float))
        finally:
            lc.stim_spike_tap = None
        return np.array(X, np.float32), np.array(dec, int), np.array(mc)
    X, dec, mc = pb.isolated(loop, fn)
    return dict(X=X, decision=dec, motor_counts=mc,
                y=np.array([c for c, _ in order], int),
                exemplar=np.array([c * 1000 + e for c, e in order], int),
                pixels=np.array([sets[c][e] for c, e in order], np.float32))


def record_net(task: str, model: dict) -> dict:
    """All recordings of one network for one task -> flat dict of arrays."""
    td, loop, L = model['taskdef'], model['loop'], model['layout']
    plan = presentation_plan(task)
    out = {}
    if task == 'T2':
        for k, S in (('train', td.exemplars), ('test', td.holdout)):
            r = record(loop, S, plan[k])
            out.update({f'{k}_{n}': v for n, v in r.items()})
    else:
        r = record(loop, td.exemplars, plan['all'])
        split = small_split(r['exemplar'])
        for k, m in (('train', ~split), ('test', split)):
            out.update({f'{k}_{n}': v[m] for n, v in r.items()})
    out['idx_pixels'] = np.asarray(L.pixels)
    out['idx_reservoir'] = np.asarray(L.reservoir)
    out['idx_motor'] = np.asarray(L.outputs)
    return out


def small_split(exemplar: np.ndarray) -> np.ndarray:
    """T0/T1: boolean 'is test' mask, half of each pattern's trials (fixed RNG)."""
    rng = np.random.default_rng(SPLIT_SEED)
    test = np.zeros(len(exemplar), bool)
    for p in np.unique(exemplar):
        idx = np.flatnonzero(exemplar == p)
        test[rng.choice(idx, size=len(idx) // 2, replace=False)] = True
    return test


# ─────────────────────────── readouts ───────────────────────────

C_GRID = np.logspace(-3, 3, 13)
N_SHUFFLES = 100         # condition E, CRITERIA_AMENDMENT.md
N_JOBS = int(os.environ.get('READOUT_N_JOBS', '1'))   # GridSearchCV parallelism


def fit_logreg(Xtr, ytr, Xte, yte, groups=None, seed: int = 0) -> Tuple[float, float]:
    """
    Standardise + L2 logistic regression, C by 5-fold inner CV on the training
    split only (stratified; stratified-grouped by exemplar when `groups`).
    Returns (test accuracy, chosen C).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(penalty='l2', solver='lbfgs', max_iter=10000))
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    else:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, {'logisticregression__C': C_GRID}, cv=cv,
                      scoring='accuracy', refit=True, n_jobs=N_JOBS)
    gs.fit(Xtr, ytr, groups=groups)
    return float((gs.predict(Xte) == yte).mean()), float(gs.best_params_['logisticregression__C'])


def readouts(task: str, seed: int, trained: dict, untrained: dict) -> List[dict]:
    """Conditions A, A_spk, B, C, D, E and the secondary readouts for one seed."""
    rows = []
    grp = (lambda R: R['train_exemplar']) if task == 'T2' else (lambda R: None)
    nonin = np.r_[trained['idx_reservoir'], trained['idx_motor']]
    res = trained['idx_reservoir']
    pix = trained['idx_pixels']

    def add(cond, R, Xtr, Xte, ytr=None, extra=None):
        t0 = time.time()
        ytr = R['train_y'] if ytr is None else ytr
        acc, C = fit_logreg(Xtr, ytr, Xte, R['test_y'], grp(R), seed=0)
        rows.append(dict(task=task, condition=cond, seed=seed, accuracy=acc,
                         chance=CHANCE[task], n_train=len(ytr), n_test=len(R['test_y']),
                         C_chosen=C, fit_s=time.time() - t0, **(extra or {})))

    T, U = trained, untrained
    add('A', T, T['train_pixels'], T['test_pixels'])
    add('A_spk', T, T['train_X'][:, pix], T['test_X'][:, pix])
    add('B', T, T['train_X'][:, nonin], T['test_X'][:, nonin])
    add('C', U, U['train_X'][:, nonin], U['test_X'][:, nonin])
    # E_single: the originally registered single shuffle (reported, outside criteria)
    yshuf = np.random.default_rng(1000 + seed).permutation(T['train_y'])
    add('E_single', T, T['train_X'][:, nonin], T['test_X'][:, nonin], ytr=yshuf)
    # E (CRITERIA_AMENDMENT.md): mean over N_SHUFFLES permutations, same pipeline as B
    t0 = time.time()
    accs = [fit_logreg(T['train_X'][:, nonin],
                       np.random.default_rng([1000, seed, k]).permutation(T['train_y']),
                       T['test_X'][:, nonin], T['test_y'], grp(T), seed=0)[0]
            for k in range(N_SHUFFLES)]
    rows.append(dict(task=task, condition='E', seed=seed, accuracy=float(np.mean(accs)),
                     chance=CHANCE[task], n_train=len(T['train_y']), n_test=len(T['test_y']),
                     C_chosen=float('nan'), fit_s=time.time() - t0,
                     E_shuffle_sd=float(np.std(accs, ddof=1)), n_shuffles=N_SHUFFLES))
    add('B_res', T, T['train_X'][:, res], T['test_X'][:, res])
    add('C_res', U, U['train_X'][:, res], U['test_X'][:, res])
    for cond, R in (('D', T), ('D_untrained', U)):
        rows.append(dict(task=task, condition=cond, seed=seed,
                         accuracy=float((R['test_decision'] == R['test_y']).mean()),
                         chance=CHANCE[task], n_train=0, n_test=len(R['test_y']),
                         C_chosen=float('nan'), fit_s=0.0,
                         silent=int((R['test_decision'] < 0).sum())))
    return rows
