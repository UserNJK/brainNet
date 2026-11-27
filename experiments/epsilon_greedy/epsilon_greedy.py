"""
epsilon_greedy.py - the epsilon-greedy test (PLAN.md, CRITERIA.md).

Reuses the gating-exploration test unchanged (setup, ExploreLoop.trial, train_explore,
the permuted label sequence) and replaces only the training-action sampler:

  G5  winner-gated consolidation on R->M, the gate follows the epsilon-greedy action
  E1  ungated (all of R->M), same epsilon-greedy action
  G6  G5 with the reward scored against G4's fixed permutation of the label sequence

Each training trial makes exactly two draws (u, r) from default_rng([seed, 4242]):
u < epsilon -> group floor(3 r) (uniform over all groups); otherwise the WTA argmax,
ties (and all-silent trials) broken uniformly among the tied top groups with r.
present() is NOT overridden, so probes / blocks / endpoint stay the deterministic WTA.

Also holds the read-only runtime diagnostics (PLAN.md 4.4): class-level timers on core
methods, per-trial wall time and spike counts, subnormal counts. Nothing in src/,
output_stage/, credit_gating/ or gating_exploration/ is modified.
"""
from __future__ import annotations
import functools, os, sys, time
from typing import Dict, Optional, Sequence

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GATING_EXPLORATION = os.path.normpath(os.path.join(HERE, '..', 'gating_exploration'))
if GATING_EXPLORATION not in sys.path:
    sys.path.insert(0, GATING_EXPLORATION)
import gating_exploration as ge  # noqa: E402
cg, os_, ro, pb = ge.cg, ge.os_, ge.ro, ge.pb

CONDITIONS = ('G5', 'E1', 'G6')
BASE = {'G5': 'G3', 'E1': 'E0', 'G6': 'G4'}          # same gate as the gating-exploration condition
EPSILON = 0.1                                          # fixed in advance (CRITERIA.md)
N_TRIALS = ge.N_TRIALS                                 # 6000
BLOCK_EVERY = ge.BLOCK_EVERY                           # 200
SUBNORMAL_EVERY = 500


def eps_probs(counts: Sequence[float], eps: float) -> np.ndarray:
    """Analytic action probabilities of the sampler (for tests)."""
    c = np.asarray(counts, float)
    top = (c == c.max()).astype(float)
    return eps / len(c) + (1 - eps) * top / top.sum()


# ─────────────────────── runtime diagnostics (read-only) ───────────────────────

class Diag:
    """Accumulators. `in_train` is True only inside a training trial()."""

    def __init__(self):
        self.in_train = False
        self.t = {}          # method -> seconds inside training trials
        self.n = {}          # method -> calls inside training trials
        self.t_other = {}    # method -> seconds outside (blocks, endpoint)
        self.spikes = 0      # network spikes in the current training trial
        self.trial_s, self.trial_spikes, self.subnormal = [], [], []


DIAG: Optional[Diag] = None
_PATCHED = set()


def _timed(name, f):
    @functools.wraps(f)
    def w(self, *a, **k):
        D = DIAG
        if D is None:
            return f(self, *a, **k)
        t0 = time.perf_counter()
        out = f(self, *a, **k)
        dt = time.perf_counter() - t0
        if D.in_train:
            D.t[name] = D.t.get(name, 0.0) + dt
            D.n[name] = D.n.get(name, 0) + 1
            if name == 'BrainNet.step':
                D.spikes += int(out[0].sum())
        else:
            D.t_other[name] = D.t_other.get(name, 0.0) + dt
        return out
    return w


def install_diag(loop) -> Diag:
    """Wrap core methods at CLASS level (deep copies keep working), once per process."""
    global DIAG
    b = loop.brain
    targets = [(type(b), 'step', 'BrainNet.step'),
               (type(b.population), 'step', 'NeuronPopulation.step'),
               (type(b.synapses), 'apply_stdp', 'Synapses.apply_stdp'),
               (type(b.synapses), 'apply_neuromodulation', 'Synapses.apply_neuromodulation'),
               (type(b.thoughts), 'detect', 'ThoughtDetector.detect'),
               (type(b.oscillation), 'analyze', 'OscillationAnalyzer.analyze'),
               (type(b.criticality), 'analyze', 'CriticalityAnalyzer.analyze')]
    for cls, meth, name in targets:
        if (cls, meth) not in _PATCHED:
            setattr(cls, meth, _timed(name, getattr(cls, meth)))
            _PATCHED.add((cls, meth))
    DIAG = Diag()
    return DIAG


def remove_diag():
    global DIAG
    DIAG = None          # wrappers stay installed but pass straight through


def subnormal_counts(brain) -> Dict[str, int]:
    out = {}
    for owner, obj in (('syn', brain.synapses), ('pop', brain.population)):
        for k, v in vars(obj).items():
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0:
                tiny = torch.finfo(v.dtype).tiny
                out[f'{owner}.{k}'] = int(((v != 0) & (v.abs() < tiny)).sum())
    return out


# ─────────────────────── the sampler ───────────────────────

class EpsLoop(ge.ExploreLoop):
    """ExploreLoop with the epsilon-greedy sampler; trial() body is ExploreLoop's."""
    epsilon = EPSILON

    def sample(self, counts) -> int:                       # type: ignore[override]
        n = self.layout.n_classes
        c = np.asarray(counts, float)
        u = float(self.xrng.random())
        r = float(self.xrng.random())
        explore = u < self.epsilon
        if explore:
            a = min(int(r * n), n - 1)
        else:
            top = np.flatnonzero(c == c.max())             # all-silent: all three tie
            a = int(top[min(int(r * len(top)), len(top) - 1)])
        if self.log is not None and 'explore' in self.log:
            self.log['explore'].append(bool(explore))
        return a

    def trial(self, mask, target_class, reward_target=None, key=None):  # type: ignore[override]
        D = DIAG
        if D is None:
            return super().trial(mask, target_class, reward_target, key)
        D.spikes = 0
        D.in_train = True
        t0 = time.perf_counter()
        try:
            r = super().trial(mask, target_class, reward_target, key)
        finally:
            D.in_train = False
        D.trial_s.append(time.perf_counter() - t0)
        D.trial_spikes.append(D.spikes)
        if len(D.trial_s) % SUBNORMAL_EVERY == 0:
            D.subnormal.append(dict(trial=len(D.trial_s), **subnormal_counts(self.brain)))
        return r


def setup(trained_loop, W0: np.ndarray, cond: str, seed: int, epsilon: float = EPSILON):
    """gating_exploration.setup for the matching gate (G3 / E0 / G4), then EpsLoop."""
    if cond not in CONDITIONS:
        raise ValueError(cond)
    loop = ge.setup(trained_loop, W0, BASE[cond], 0.0, seed)   # xrng = default_rng([seed, 4242])
    if type(loop) is not ge.ExploreLoop:
        raise TypeError(type(loop))
    loop.__class__ = EpsLoop
    loop.epsilon = float(epsilon)
    return loop


def new_log():
    return dict(det=[], act=[], target=[], tie=[], explore=[])
