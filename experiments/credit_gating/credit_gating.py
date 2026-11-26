"""
credit_gating.py - the credit-gating test (PLAN.md, CRITERIA.md).

Reuses the output-stage test's networks, reset/freeze/masking, stimulus stream,
blocks and endpoint, and adds:

  P1   the paper's rule with P->M plastic instead of R->M
  G1   the paper's rule with winner-gated consolidation on R->M
  G2   G1 with the reward scored against a random class (as O5)
  O1r  / O3r: the output-stage O1 / O3, rerun with the noise-RNG fix

Nothing in src/ or experiments/output_stage/ is modified. The gate is the
output-stage MaskedConsolidation hook with its mask switched at each WTA decision.
"""
from __future__ import annotations
import os, sys
from typing import Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_STAGE = os.path.normpath(os.path.join(HERE, '..', 'output_stage'))
if OUTPUT_STAGE not in sys.path:
    sys.path.insert(0, OUTPUT_STAGE)
import output_stage as os_  # noqa: E402
ro, pb = os_.ro, os_.pb

CONDITIONS = ('G1', 'P1', 'O1r', 'G2', 'O3r')       # also the job order
# which output-stage trial stream each condition uses in train_condition:
#   'O1' -> reward scored against the true class, no key
#   'O5' -> reward scored against a random class from default_rng([seed, 999])
#   'O3' -> perceptron (no reward)
STREAM = {'P1': 'O1', 'O1r': 'O1', 'G1': 'O1', 'G2': 'O5', 'O3r': 'O3'}
ETA_O3 = 3e-3                                         # frozen by the output-stage pilot
N_TRIALS = os_.N_TRIALS
BLOCK_EVERY = os_.BLOCK_EVERY


class GatedLoop(pb.PatternLoop):
    """
    G1 / G2: PatternLoop with winner-gated consolidation on R->M.

    At each WTA decision (the end of present()), the consolidation mask becomes
    R->M restricted to the winning motor group's columns, or empty on a silent
    trial. It holds until the next decision, so trial t's dopamine (set right
    after present() and decaying through the settle window and trial t+1's
    presentation) converts eligibility only on synapses onto trial t's winner.
    STDP tagging, eligibility decay, dopamine, the EMA baseline and the timing
    are PatternLoop's, unchanged: trial() is inherited.

    `gate_all` (tests only) replaces the gate by all of R->M, which must
    reproduce O1 bit for bit.
    """
    gate_all = False
    gate_log = None            # a list during training: every training decision

    def set_gate(self, choice: int):
        S = self.brain.synapses
        if self.gate_all:
            S._plastic_mask = self._rm
        elif choice < 0:
            S._plastic_mask = torch.zeros_like(self._rm)
        else:
            col = torch.zeros(self.brain.N, dtype=torch.bool, device=self._rm.device)
            col[self.layout.groups[choice]] = True
            S._plastic_mask = self._rm & col.unsqueeze(0)

    def present(self, mask):                                  # type: ignore[override]
        choice, counts = super().present(mask)
        self.set_gate(choice)
        if self.gate_log is not None:
            self.gate_log.append(choice)
        return choice, counts

    def trial(self, mask, target_class, reward_target=None, key=None):  # noqa: D401
        return super().trial(mask, target_class, reward_target)


def setup(trained_loop, W0: np.ndarray, cond: str):
    """
    output_stage.setup_condition (R->M and P->M reset to trial-0, everything else
    at trained values and frozen, clean modulator state), then the condition's
    plastic pathway. Sets loop._learn_mask (the pathway allowed to change).
    """
    if cond not in CONDITIONS:
        raise ValueError(cond)
    if cond == 'O3r':
        loop = os_.setup_condition(trained_loop, W0, 'O3', eta=ETA_O3)
    else:
        loop = os_.setup_condition(trained_loop, W0, 'O1')
    S = loop.brain.synapses
    rm, pm = os_.pathway_masks(loop)
    if cond == 'P1':
        S._plastic_mask = pm
    elif cond in ('G1', 'G2'):
        if type(loop) is not pb.PatternLoop:
            raise TypeError(type(loop))
        loop.__class__ = GatedLoop
        loop._rm = rm
        loop.gate_log = None
        S._plastic_mask = torch.zeros_like(rm)                 # no winner before trial 0
    loop._learn_mask = pm if cond == 'P1' else rm
    return loop


def changed(loop, start) -> Tuple[float, float]:
    """(max |dW| outside the learning pathway, max |dW| on it) vs the start."""
    m = loop._learn_mask
    d = (loop.brain.synapses.W - start.brain.synapses.W).abs()
    return float(d[~m].max()), float(d[m].max()) if m.any() else 0.0
