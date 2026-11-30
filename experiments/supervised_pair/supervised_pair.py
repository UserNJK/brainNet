"""
supervised_pair.py - the supervised-pair test (PLAN.md, CRITERIA.md; approved 2026-11-30).

The perceptron's credit structure, built from the three-factor rule's own parts. The action
is G1's (the deterministic WTA winner; ties to the lowest group). There is NO reward event on
correct trials and no EMA baseline: the gate is closed and dopamine sits at its baseline (1.0),
so nothing consolidates. After an ERROR (action != reward target):

  240 steps  W phase: gate -> the wrongly chosen group's R->M columns; dopamine 1 - m;
             plain steps (no input). Its eligibility from the presentation is depressed.
  240 steps  T phase: gate -> the reward target's columns; dopamine 1 + m. The first 60
             steps are the window: the trial's stimulus re-presented, target group +2, the
             other groups -8 (S2 sham: all three groups -8); then 180 plain steps with the
             target still gated in. The target's eligibility is potentiated.
   90 steps  rest: gate closed, dopamine reset to 1.0 (270 steps follow the window: the
             corrective-credit carry-over fix).
(The seed-100 pilot also ran a short variant: 60 + 60, then 30 + 240 rest; PLAN.md 3.)

  S1  supervised pair
  S2  sham: the target group does not fire in the window
  S3  S1 with the reward target (the error test and the corrected group) taken from G4's
      permuted label sequence

Equal duration and equal |dopamine - 1| for the two phases, so the modulatory signal adds no
net reward (the corrective-credit run saturated because its teacher signal did). Correct
trials are 240 steps; error trials 690. present() is not overridden: probes, blocks and the
endpoint are unchanged. Nothing in src/ or in any earlier experiment folder changes.
"""
from __future__ import annotations
import os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CORRECTIVE = os.path.normpath(os.path.join(HERE, '..', 'corrective_credit'))
if CORRECTIVE not in sys.path:
    sys.path.insert(0, CORRECTIVE)
import corrective_credit as cc  # noqa: E402
ge, cg, os_, ro, pb = cc.ge, cc.cg, cc.os_, cc.ro, cc.pb

CONDITIONS = ('S1', 'S2', 'S3')
MODE = {'S1': 'drive', 'S2': 'sham', 'S3': 'drive'}
M_DEFAULT = 1.0                  # |dopamine - 1| in each phase; the paper's value at EMA 0.5
W_STEPS, T_STEPS, T_HOLD, TAIL, REST = 240, 60, 180, 0, 90     # PLAN 9.3-9.5
N_TRIALS, BLOCK_EVERY = cc.N_TRIALS, cc.BLOCK_EVERY
PHASES = ('w', 't', 'rest', 'next')


def new_log():
    return dict(det=[], act=[], target=[], rtarget=[], tie=[], error=[], wspk=[], rspk=[],
                elig_w=[], elig_t0=[], elig_t1=[], drive=[], trial_s=[])


class PairLoop(cc.CorrectLoop):
    """CorrectLoop's helpers (window input, eligibility read-out, drive logging) with the
    supervised-pair trial. `mode`: 'drive' (S1, S3), 'sham' (S2) or 'off' (no error sequence;
    tests only)."""
    m = M_DEFAULT
    w_steps, t_steps, tail_steps, rest_steps = W_STEPS, T_STEPS, TAIL, REST
    t_hold_steps = T_HOLD     # plain steps after the window with the target still gated in

    def close_gate(self):
        self.brain.synapses._plastic_mask = torch.zeros_like(self._rm)

    def trial(self, mask, target_class, reward_target=None, key=None):  # type: ignore[override]
        t0 = time.perf_counter()
        choice_det, counts = self.present(mask)              # the gate is closed here
        action = self.sample(counts)
        rt = int(target_class if reward_target is None else reward_target)
        correct = (action == target_class)
        error = (action != rt) and self.mode != 'off'           # 'off': tests only
        L = self.log
        n, o0, o1, gs = self.layout.n_classes, self._o0, self._o1, self._gs
        if L is not None:
            W0 = self._Wm()
            if self._pending is not None:
                self._pending['next'] = self._drive(W0 - self._W_open)
        wspk, rspk = np.zeros(n), 0.0
        ew = et0 = et1 = None
        W1 = W2 = None
        if error:
            # W phase: depress the wrongly chosen group's tagged synapses
            if action >= 0:
                self.set_gate(action)
            else:
                self.close_gate()
            self.brain.modulator.dopamine = max(0.0, 1.0 - self.m)
            if L is not None and action >= 0:
                ew = self.elig_onto(action)
            for _ in range(self.w_steps):
                self.brain.step(dt=self.dt)
            if L is not None:
                W1 = self._Wm()
            # T phase: the target fires on the re-presented stimulus; potentiate it
            self.set_gate(rt)
            self.brain.modulator.dopamine = 1.0 + self.m
            if L is not None:
                et0 = self.elig_onto(rt)
            I = self.window_input(mask, rt)
            for _ in range(self.t_steps):
                sp = self.brain.step(I, dt=self.dt)[0]
                if L is not None:
                    wspk += sp[o0:o1].detach().to('cpu').numpy().reshape(n, gs).sum(1)
                    rspk += float(sp[self._resv].sum())
            if L is not None:
                et1 = self.elig_onto(rt)
            for _ in range(self.t_hold_steps):               # target still gated in
                self.brain.step(dt=self.dt)
            if L is not None:
                W2 = self._Wm()
            self.close_gate()
            self.brain.modulator.dopamine = 1.0
            for _ in range(self.tail_steps + self.rest_steps):
                self.brain.step(dt=self.dt)
        else:
            self.close_gate()
            self.brain.modulator.dopamine = 1.0
            for _ in range(self.settle_steps):
                self.brain.step(dt=self.dt)
        if L is not None:
            W3 = self._Wm()
            if W1 is None:
                W1 = W2 = W0
            rec = dict(w=self._drive(W1 - W0), t=self._drive(W2 - W1),
                       rest=self._drive(W3 - W2), next=None)
            self._W_open, self._pending = W3, rec
            srt = np.sort(np.asarray(counts, float))[::-1]
            L['det'].append(int(choice_det)); L['act'].append(int(action))
            L['target'].append(int(target_class)); L['rtarget'].append(rt)
            L['tie'].append(bool(srt[0] > 0 and srt[0] == srt[1]))
            L['error'].append(bool(error))
            L['wspk'].append([int(v) for v in wspk]); L['rspk'].append(int(rspk))
            L['elig_w'].append(None if ew is None else round(ew, 5))
            L['elig_t0'].append(None if et0 is None else round(et0, 5))
            L['elig_t1'].append(None if et1 is None else round(et1, 5))
            L['drive'].append(rec)
            L['trial_s'].append(round(time.perf_counter() - t0, 5))
        return dict(target=int(target_class), choice=int(action), choice_det=int(choice_det),
                    correct=bool(correct), correct_det=bool(choice_det == target_class),
                    rewarded=bool(not error), counts=np.asarray(counts).tolist(),
                    window=bool(error))


def setup(trained_loop, W0: np.ndarray, cond: str, seed: int, m: float = M_DEFAULT,
          mode: str = None):
    """corrective_credit.setup (G1's action, the window helpers), then PairLoop with the gate
    closed before trial 0."""
    if cond not in CONDITIONS:
        raise ValueError(cond)
    loop = cc.setup(trained_loop, W0, 'C1', seed)
    loop.__class__ = PairLoop
    loop.mode = MODE[cond] if mode is None else mode
    loop.m = float(m)
    loop.silence = cc.SILENCE                                  # 8.0
    loop.rival_mode = 'silence'
    loop.close_gate()
    return loop


def bound_fractions(loop) -> dict:
    """CRITERIA 'bound fractions': the fraction of masked R->M entries at w_max (and, reported,
    at w_min), separately for excitatory and inhibitory presynaptic reservoir neurons."""
    p = loop.brain.params
    o0, o1 = loop._o0, loop._o1
    W = loop.brain.synapses.W.detach().cpu()[:, o0:o1]
    rm = loop._rm.cpu()[:, o0:o1]
    out = {}
    for name, rows in (('E', loop._rowsE_cpu), ('I', loop._rowsI_cpu)):
        w = W[rows][rm[rows]]
        out[name] = dict(n=int(w.numel()), at_wmax=float((w >= p.w_max - 1e-6).float().mean()),
                         at_wmin=float((w <= p.w_min + 1e-6).float().mean()),
                         mean=float(w.mean()))
    return out
