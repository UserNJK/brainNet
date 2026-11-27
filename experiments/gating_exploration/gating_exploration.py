"""
gating_exploration.py - the gating + exploration test (PLAN.md, CRITERIA.md).

Reuses the output-stage / credit-gating setup, masking, stimulus stream, blocks and
endpoint, and adds a training action SAMPLED from a softmax over the motor groups'
spike counts:

  G3  winner-gated consolidation on R->M, the gate follows the sampled action
  E0  ungated (all of R->M), same sampled action
  G4  G3 with the reward scored against a fixed permutation of the label sequence

Nothing in src/, output_stage/ or credit_gating/ is modified. Test decisions (probes,
blocks, endpoint) go through the unchanged PatternLoop.present(): deterministic WTA.
"""
from __future__ import annotations
import os, sys
from typing import Optional, Sequence

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CREDIT_GATING = os.path.normpath(os.path.join(HERE, '..', 'credit_gating'))
if CREDIT_GATING not in sys.path:
    sys.path.insert(0, CREDIT_GATING)
import credit_gating as cg  # noqa: E402
os_, ro, pb = cg.os_, cg.ro, cg.pb

CONDITIONS = ('G3', 'E0', 'G4')                      # also the job order
GATED = {'G3': True, 'E0': False, 'G4': True}
N_TRIALS = os_.N_TRIALS                               # 6000
BLOCK_EVERY = os_.BLOCK_EVERY                         # 200
EXPLORE_SEED = 4242                                   # default_rng([seed, 4242])
PERM_SEED = 999                                       # G4: default_rng([seed, 999]).permutation
TAU_GRID = (0.5, 2.0, 8.0, 32.0)


def softmax_probs(counts: Sequence[float], tau: float) -> np.ndarray:
    c = np.asarray(counts, float)
    z = (c - c.max()) / tau
    p = np.exp(z)
    return p / p.sum()


class ExploreLoop(pb.PatternLoop):
    """
    PatternLoop whose TRAINING action is sampled: p_k ~ exp(counts_k / tau).
    All-silent trials sample uniformly. tau == 0 means the deterministic argmax
    (np.argmax ties, exactly present()'s decode). Reward, the EMA baseline and
    dopamine are PatternLoop.trial's, scored on the sampled action. If `gated`,
    the consolidation mask becomes R->M restricted to the action group's columns
    right after the action is chosen, and holds until the next decision (G1's
    timing). present() is NOT overridden, so probes/blocks/endpoint are unchanged.
    """
    tau = 0.0
    gated = True
    xrng = None
    log = None                 # dict of lists during training

    def sample(self, counts) -> int:
        n = self.layout.n_classes
        c = np.asarray(counts, float)
        if c.sum() <= 0:
            return int(self.xrng.integers(0, n))
        if self.tau == 0:
            return int(np.argmax(c))
        return int(self.xrng.choice(n, p=softmax_probs(c, self.tau)))

    def set_gate(self, action: int):
        S = self.brain.synapses
        if not self.gated:
            S._plastic_mask = self._rm
            return
        col = torch.zeros(self.brain.N, dtype=torch.bool, device=self._rm.device)
        col[self.layout.groups[action]] = True
        S._plastic_mask = self._rm & col.unsqueeze(0)

    def trial(self, mask, target_class, reward_target=None, key=None):  # type: ignore[override]
        # PatternLoop.trial's body; the only change is `action` (sampled) in place of `choice`.
        if self.isolate_credit:
            if getattr(self.brain.synapses, 'elig', None) is not None:
                self.brain.synapses.elig.zero_()
            self.brain.modulator.dopamine, self.brain.modulator.cortisol = 1.0, 0.0
        choice_det, counts = self.present(mask)
        action = self.sample(counts)
        self.set_gate(action)
        correct = (action == target_class)
        rewarded = (action == (target_class if reward_target is None else reward_target))
        outcome = 1.0 if rewarded else 0.0
        rpe = outcome - self._expected
        self._expected += 0.05 * rpe
        self.brain.modulator.dopamine = max(0.0, 1.0 + 2.0 * self.reward_mag * rpe)
        self.last_feedback = (float(rpe), float(self.brain.modulator.dopamine))
        for _ in range(self.settle_steps):
            self.brain.step(dt=self.dt)
        if self.log is not None:
            srt = np.sort(np.asarray(counts, float))[::-1]
            self.log['det'].append(int(choice_det))
            self.log['act'].append(int(action))
            self.log['target'].append(int(target_class))
            self.log['tie'].append(bool(srt[0] > 0 and srt[0] == srt[1]))
        return dict(target=int(target_class), choice=int(action), choice_det=int(choice_det),
                    correct=bool(correct), correct_det=bool(choice_det == target_class),
                    rewarded=bool(rewarded), counts=np.asarray(counts).tolist())


def setup(trained_loop, W0: np.ndarray, cond: str, tau: float, seed: int):
    """output_stage.setup_condition(..., 'O1'), then ExploreLoop with the condition's gate."""
    if cond not in CONDITIONS:
        raise ValueError(cond)
    loop = os_.setup_condition(trained_loop, W0, 'O1')
    if type(loop) is not pb.PatternLoop:
        raise TypeError(type(loop))
    rm, _ = os_.pathway_masks(loop)
    loop.__class__ = ExploreLoop
    loop._rm = rm
    loop.tau = float(tau)
    loop.gated = GATED[cond]
    loop.xrng = np.random.default_rng([seed, EXPLORE_SEED])
    loop.log = None
    S = loop.brain.synapses
    S._plastic_mask = torch.zeros_like(rm) if loop.gated else rm   # no action before trial 0
    loop._learn_mask = rm
    return loop


def class_sequence(task: str, seed: int, n_trials: int = N_TRIALS) -> np.ndarray:
    """The stimulus stream's class sequence: train_condition's draws, in its order."""
    td = ro.taskdef(task)
    EXS = td.exemplars
    rng = np.random.default_rng(seed)
    cs = np.empty(n_trials, int)
    for i in range(n_trials):
        c = int(rng.integers(0, len(EXS)))
        x, _ = pb.draw_exemplar(EXS[c], rng)
        pb.corrupt(x, td.train_noise, rng)
        cs[i] = c
    return cs


def permuted_targets(task: str, seed: int, n_trials: int = N_TRIALS) -> np.ndarray:
    """G4: the class sequence under a fixed permutation (same class frequencies)."""
    cs = class_sequence(task, seed, n_trials)
    return cs[np.random.default_rng([seed, PERM_SEED]).permutation(n_trials)]


def train_explore(loop, task: str, seed: int, n_trials: int = N_TRIALS,
                  block_every: Optional[int] = BLOCK_EVERY,
                  reward_targets: Optional[np.ndarray] = None) -> dict:
    """
    output_stage.train_condition (stream 'O1'), line for line, with an optional
    precomputed reward-target array (G4). Blocks every `block_every` and at the end.
    """
    td = ro.taskdef(task)
    EXS = td.exemplars
    TEST = td.holdout if td.holdout is not None else EXS
    rng = np.random.default_rng(seed)                    # stimulus stream, as run_session
    curve, train_correct = [], []

    def block(i):
        r = pb.balanced_block(loop, TEST, EXS, os_.BLOCK_REPS)
        curve.append(dict(trial=i, heldout_acc=r['heldout_acc'],
                          train_sweep_acc=r['train_sweep_acc'],
                          heldout_silent=r['heldout_silent']))

    for i in range(n_trials):
        if block_every and i % block_every == 0:
            block(i)
        c = int(rng.integers(0, len(EXS)))
        x, e = pb.draw_exemplar(EXS[c], rng)
        m = pb.corrupt(x, td.train_noise, rng)
        rt = c if reward_targets is None else int(reward_targets[i])
        r = loop.trial(m, c, reward_target=rt)
        train_correct.append(r['correct'])
    block(n_trials)
    return dict(curve=curve,
                train_acc_by_500=[float(np.mean(train_correct[k:k + 500]))
                                  for k in range(0, n_trials, 500)])


def group_counts(x: Sequence[int], n: int):
    x = np.asarray(x, int)
    return [int((x == k).sum()) for k in range(n)]
