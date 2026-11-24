"""
output_stage.py - the output-stage credit test (PLAN.md, CRITERIA.md).

Starts from the readout test's trained networks (regenerated bit-for-bit),
resets the reservoir->motor (R->M) and pixel->motor (P->M) weights to their
trial-0 values, freezes every other synapse, and retrains R->M only under:

  O1  the paper's three-factor rule (PatternLoop.trial, global EMA baseline)
  O2  the same rule with a per-training-exemplar EMA baseline
  O3  a local perceptron on R->M (teacher signal, no reward)
  O5  O2 with reward scored against a random class

Nothing in src/ is modified. Masking and the trial variants are subclasses
installed by swapping __class__ on the (copied) network objects, so they
survive the deep copies pb.isolated() makes.
"""
from __future__ import annotations
import copy, os, sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
READOUT = os.path.normpath(os.path.join(HERE, '..', 'readout'))
if READOUT not in sys.path:
    sys.path.insert(0, READOUT)
import readout as ro  # noqa: E402  (also puts src/ on sys.path)
import pattern_battery as pb  # noqa: E402

CONDITIONS = ('O1', 'O2', 'O3', 'O5')
N_TRIALS = 6000
BLOCK_EVERY = 200
BLOCK_REPS = 4
EMA_RATE = 0.05            # the paper's baseline rate (PatternLoop.trial)
ETA_GRID = (1e-4, 3e-4, 1e-3, 3e-3)
NOISE_SEED = 777           # endpoint recording: torch/numpy seeded to NOISE_SEED + seed


# ─────────────────────── masked consolidation ───────────────────────

class MaskedConsolidation:
    """Mixin: three-factor consolidation applied only where self._plastic_mask."""

    def apply_neuromodulation(self, modulator, dt):
        W_before = self.W
        super().apply_neuromodulation(modulator, dt)
        self.W = torch.where(self._plastic_mask, self.W, W_before)


_masked_classes: Dict[type, type] = {}


def masked_class(base: type) -> type:
    if base not in _masked_classes:
        _masked_classes[base] = type('Masked' + base.__name__, (MaskedConsolidation, base), {})
    return _masked_classes[base]


# ─────────────────────── trial variants ───────────────────────

class StimBaselineLoop(pb.PatternLoop):
    """
    O2 / O5: PatternLoop.trial with the global expectation replaced by one EMA
    per stimulus key (training exemplar). Everything else - presentation, WTA,
    dopamine = max(0, 1 + 2*reward_mag*rpe), settle window - is unchanged.
    """
    def trial(self, mask, target_class, reward_target=None, key=None):
        if self.isolate_credit:
            if getattr(self.brain.synapses, 'elig', None) is not None:
                self.brain.synapses.elig.zero_()
            self.brain.modulator.dopamine, self.brain.modulator.cortisol = 1.0, 0.0
        choice, counts = self.present(mask)
        correct = (choice == target_class)
        rewarded = (choice == (target_class if reward_target is None else reward_target))
        outcome = 1.0 if rewarded else 0.0
        e = self.exp_by_key.get(key, 0.5)
        rpe = outcome - e
        self.exp_by_key[key] = e + EMA_RATE * rpe
        self.brain.modulator.dopamine = max(0.0, 1.0 + 2.0 * self.reward_mag * rpe)
        self.last_feedback = (float(rpe), float(self.brain.modulator.dopamine))
        for _ in range(self.settle_steps):
            self.brain.step(dt=self.dt)
        return dict(target=int(target_class), choice=choice, correct=bool(correct),
                    rewarded=bool(rewarded), counts=counts.tolist())


class PerceptronLoop(pb.PatternLoop):
    """
    O3: local supervised perceptron on R->M. After the presentation, if the WTA
    choice is wrong (or silent), every R->M synapse i->j moves by
        +eta * s_i * x_i   for j in the target group,
        -eta * s_i * x_i   for j in the chosen group (if not silent),
    with x_i the presynaptic reservoir neuron's stimulus-window spike count and
    s_i = +1 (excitatory) / -1 (inhibitory; W stores magnitudes). Clamped to
    [w_min, w_max]. No reward is delivered (dopamine stays at baseline); the
    settle window runs as in the paper so trial timing is identical.
    """
    def trial(self, mask, target_class, reward_target=None, key=None):
        b = self.brain
        tap = torch.zeros(b.N, device=self._dev)
        self.stim_spike_tap = tap
        try:
            choice, counts = self.present(mask)
        finally:
            self.stim_spike_tap = None
        correct = (choice == target_class)
        if not correct:
            S, p = b.synapses, b.params
            x = tap * self._sign                     # s_i * x_i, [N]
            col = torch.zeros(b.N, device=self._dev)
            col[self.layout.groups[target_class]] = 1.0
            if choice >= 0:
                col[self.layout.groups[choice]] = -1.0
            dW = self.eta * x.unsqueeze(1) * col.unsqueeze(0)
            S.W = torch.where(S._plastic_mask, (S.W + dW).clamp(p.w_min, p.w_max), S.W)
        b.modulator.dopamine = 1.0
        self.last_feedback = (float('nan'), 1.0)
        for _ in range(self.settle_steps):
            b.step(dt=self.dt)
        return dict(target=int(target_class), choice=choice, correct=bool(correct),
                    rewarded=False, counts=counts.tolist())


# ─────────────────────── condition setup ───────────────────────

def pathway_masks(loop) -> Tuple[torch.Tensor, torch.Tensor]:
    """(R->M, P->M) boolean [N, N] masks over EXISTING synapses."""
    L, S = loop.layout, loop.brain.synapses
    N = loop.brain.N
    rm = np.zeros((N, N), bool); rm[np.ix_(L.reservoir, L.outputs)] = True
    pm = np.zeros((N, N), bool); pm[np.ix_(L.pixels, L.outputs)] = True
    m = S.mask.detach().to('cpu').numpy().astype(bool)
    dev = S.W.device
    return (torch.tensor(rm & m, device=dev), torch.tensor(pm & m, device=dev))


def setup_condition(trained_loop, W0: np.ndarray, cond: str, eta: float = None):
    """
    A deep copy of the trained loop, prepared for `cond`:
      R->M and P->M reset to trial-0 values; only R->M plastic; iSTDP,
      homeostasis and the growth cone off; eligibility cleared, dopamine 1,
      cortisol 0, expectation(s) 0.5.
    """
    if cond not in CONDITIONS:
        raise ValueError(cond)
    loop = pb.probe_copy(trained_loop)
    b, S, p = loop.brain, loop.brain.synapses, loop.brain.params
    rm, pm = pathway_masks(loop)
    W0t = torch.tensor(W0, device=S.W.device, dtype=S.W.dtype)
    S.W = torch.where(rm | pm, W0t, S.W)
    S.__class__ = masked_class(type(S))
    S._plastic_mask = rm
    p.enable_istdp = False; p.eta_istdp = 0.0
    p.enable_homeostasis = False
    p.seek_interval = 10 ** 9; p.prune_interval = 10 ** 9
    p.neuromod_lr = 0.0 if cond == 'O3' else ro.SESSION_KW['neuromod_lr']
    if getattr(S, 'elig', None) is not None:
        S.elig.zero_()
    b.modulator.dopamine, b.modulator.cortisol = 1.0, 0.0
    loop._expected = 0.5
    if cond in ('O2', 'O5'):
        loop.__class__ = StimBaselineLoop
        loop.exp_by_key = {}
    elif cond == 'O3':
        loop.__class__ = PerceptronLoop
        if eta is None:
            raise ValueError('O3 needs eta')
        loop.eta = float(eta)
        inh = b.population.is_inhibitory.to(S.W.device)
        loop._sign = torch.where(inh, -1.0, 1.0).to(S.W.dtype)
    return loop


def train_condition(loop, task: str, seed: int, cond: str, n_trials: int = N_TRIALS,
                    block_every: Optional[int] = BLOCK_EVERY, progress=None) -> dict:
    """
    n_trials training trials with the paper's stimulus stream (default_rng(seed)),
    balanced blocks every `block_every` trials and after training.
    """
    td = ro.taskdef(task)
    EXS = td.exemplars
    TEST = td.holdout if td.holdout is not None else EXS
    rng = np.random.default_rng(seed)                    # stimulus stream, as run_session
    srng = np.random.default_rng([seed, 999])            # O5's shuffled reward target
    curve, train_correct = [], []

    def block(i):
        r = pb.balanced_block(loop, TEST, EXS, BLOCK_REPS)
        curve.append(dict(trial=i, heldout_acc=r['heldout_acc'],
                          train_sweep_acc=r['train_sweep_acc'],
                          heldout_silent=r['heldout_silent']))
        if progress:
            progress(i, curve[-1])

    for i in range(n_trials):
        if block_every and i % block_every == 0:
            block(i)
        c = int(rng.integers(0, len(EXS)))
        x, e = pb.draw_exemplar(EXS[c], rng)
        m = pb.corrupt(x, td.train_noise, rng)
        rt = int(srng.integers(0, len(EXS))) if cond == 'O5' else c
        if cond == 'O1':
            r = loop.trial(m, c, reward_target=rt)
        else:
            r = loop.trial(m, c, reward_target=rt, key=(c, e))
        train_correct.append(r['correct'])
    block(n_trials)
    return dict(curve=curve,
                train_acc_by_500=[float(np.mean(train_correct[k:k + 500]))
                                  for k in range(0, n_trials, 500)])


# ─────────────────────── endpoint recording ───────────────────────

def record_endpoint(loop, task: str, seed: int) -> dict:
    """
    D's held-out test trials (readout.presentation_plan / small_split), on a
    frozen isolated copy, with torch and numpy seeded to NOISE_SEED + seed so
    every condition sees the same noise draws.
    """
    td = ro.taskdef(task)
    plan = ro.presentation_plan(task)
    if task == 'T2':
        sets, order = td.holdout, plan['test']
    else:
        sets, order = td.exemplars, plan['all']

    def fn(lc):
        torch.manual_seed(NOISE_SEED + seed); np.random.seed(NOISE_SEED + seed)
        dec, mc = [], []
        for c, e in order:
            (ch, cn), = lc.probe_detail([sets[c][e]])
            dec.append(ch); mc.append(np.asarray(cn, float))
        return np.array(dec, int), np.array(mc)

    dec, mc = pb.isolated(loop, fn)
    y = np.array([c for c, _ in order], int)
    ex = np.array([c * 1000 + e for c, e in order], int)
    pix = np.array([sets[c][e] for c, e in order], bool)
    if task != 'T2':
        keep = ro.small_split(ex)
        dec, mc, y, ex, pix = dec[keep], mc[keep], y[keep], ex[keep], pix[keep]
    return dict(decision=dec, motor_counts=mc, y=y, exemplar=ex, pixels=pix)


def score(rec: dict) -> Dict[str, float]:
    ok = rec['decision'] == rec['y']
    out = dict(all=float(ok.mean()), silent=int((rec['decision'] < 0).sum()),
               n=int(len(ok)))
    driven = rec['pixels'].sum(1) > 0
    if not driven.all():
        out['driven'] = float(ok[driven].mean())
        out['n_driven'] = int(driven.sum())
    return out


def changed_outside(loop_a, loop_b) -> Tuple[float, float]:
    """(max |dW| outside R->M, max |dW| on R->M) between two loops' weights."""
    rm, _ = pathway_masks(loop_a)
    Wa, Wb = loop_a.brain.synapses.W, loop_b.brain.synapses.W
    d = (Wa - Wb).abs()
    return float(d[~rm].max()), float(d[rm].max()) if rm.any() else 0.0
