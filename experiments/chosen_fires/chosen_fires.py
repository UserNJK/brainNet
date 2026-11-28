"""
chosen_fires.py - the chosen-fires test (PLAN.md, CRITERIA.md).

Reuses the epsilon-greedy test unchanged (setup, the epsilon-greedy sampler, the gate, the
training loop, the permuted label sequence) and adds an EXECUTION WINDOW after the decision
on window trials (the chosen group's decode-window count is below the top count):

  G7  first 60 of the 120 settle steps: the trial's stimulus again, chosen group +2,
      the other two groups -24; then the plain settle
  G8  sham: the same window, all three groups -24 (the chosen group does not fire)
  G9  G7 with the reward scored against G4's permuted label sequence

Every trial is still 240 steps (present 120 + settle 120), so the torch noise stream stays
aligned with G5. Non-window trials make exactly G5's calls. present() is NOT overridden, so
probes / blocks / endpoint are unchanged (no window at test). Nothing in src/ or in any
earlier experiment folder is modified.
"""
from __future__ import annotations
import os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EPSILON_GREEDY = os.path.normpath(os.path.join(HERE, '..', 'epsilon_greedy'))
if EPSILON_GREEDY not in sys.path:
    sys.path.insert(0, EPSILON_GREEDY)
import epsilon_greedy as eg  # noqa: E402
ge, cg, os_, ro, pb = eg.ge, eg.cg, eg.os_, eg.ro, eg.pb

CONDITIONS = ('G7', 'G8', 'G9')
BASE = {'G7': 'G5', 'G8': 'G5', 'G9': 'G6'}            # same gate, sampler and targets
MODE = {'G7': 'drive', 'G8': 'sham', 'G9': 'drive'}
DRIVE = 2.0                                           # PLAN 9.2
SILENCE = 24.0                                        # = stim_amp; PLAN 9.4
WINDOW = 60                                           # steps; = stim_steps; PLAN 9.5
N_TRIALS = eg.N_TRIALS                                # 6000
BLOCK_EVERY = eg.BLOCK_EVERY                          # 200
TARGET_RATE = 62.0 * WINDOW / 95                      # 39.2 (premeasure.json 'target')


def is_window(counts, action) -> bool:
    """CRITERIA 'window trial': the chosen group's count is below the trial's top count."""
    c = np.asarray(counts, float)
    return bool(c[int(action)] < c.max())


def new_log():
    L = eg.new_log()
    L.update(window=[], wspk=[], rspk=[], elig_dec=[], elig_w=[], trial_s=[])
    return L


class FireLoop(eg.EpsLoop):
    """
    EpsLoop (G5's sampler and gate) whose trial() opens the execution window on window
    trials. `mode`: 'drive' (G7, G9), 'sham' (G8) or 'off' (window disabled; tests only).
    The body is ExploreLoop.trial's; the only change is the settle loop on window trials.
    """
    mode = 'drive'
    drive = DRIVE
    silence = SILENCE
    window_steps = WINDOW

    # ── helpers (read-only) ──
    def window_stim(self, mask) -> torch.Tensor:
        """The stimulus vector present() builds: the trial's pixels at stim_amp."""
        stim = torch.zeros(self.brain.N, device=self._dev)
        stim[torch.tensor(self._pixels[np.flatnonzero(mask)],
                          dtype=torch.long).to(self._dev)] = self.stim_amp
        return stim

    def window_input(self, mask, action: int) -> torch.Tensor:
        I = self.window_stim(mask)
        o0, gs = self._o0, self._gs
        for j in range(self.layout.n_classes):
            sl = slice(o0 + j * gs, o0 + (j + 1) * gs)
            if self.mode == 'drive' and j == action:
                I[sl] += self.drive
            else:
                I[sl] -= self.silence
        return I

    def elig_onto(self, g: int) -> float:
        """Summed eligibility on R->M synapses from excitatory reservoir neurons onto group g."""
        E = self.brain.synapses.elig
        if E is None:
            return 0.0
        sl = slice(self._o0 + g * self._gs, self._o0 + (g + 1) * self._gs)
        return float((E[self._rowsE, sl] * self._rmE[:, sl]).sum())

    # ── one training trial ──
    def trial(self, mask, target_class, reward_target=None, key=None):  # type: ignore[override]
        t0 = time.perf_counter()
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

        L = self.log
        window = self.mode != 'off' and is_window(counts, action)
        n, o0, o1, gs = self.layout.n_classes, self._o0, self._o1, self._gs
        if L is not None:
            e_dec = self.elig_onto(action)
        wspk = np.zeros(n)
        rspk = 0.0
        if window:
            I = self.window_input(mask, action)
            for _ in range(self.window_steps):
                sp = self.brain.step(I, dt=self.dt)[0]
                if L is not None:
                    wspk += sp[o0:o1].detach().to('cpu').numpy().reshape(n, gs).sum(1)
                    rspk += float(sp[self._resv].sum())
        else:
            for _ in range(self.window_steps):
                self.brain.step(dt=self.dt)                    # G5's call
        if L is not None:
            e_w = self.elig_onto(action)
        for _ in range(self.settle_steps - self.window_steps):
            self.brain.step(dt=self.dt)

        if L is not None:
            srt = np.sort(np.asarray(counts, float))[::-1]
            L['det'].append(int(choice_det))
            L['act'].append(int(action))
            L['target'].append(int(target_class))
            L['tie'].append(bool(srt[0] > 0 and srt[0] == srt[1]))
            L['window'].append(bool(window))
            L['wspk'].append([int(v) for v in wspk])
            L['rspk'].append(int(rspk))
            L['elig_dec'].append(round(e_dec, 5))
            L['elig_w'].append(round(e_w, 5))
            L['trial_s'].append(round(time.perf_counter() - t0, 5))
        return dict(target=int(target_class), choice=int(action), choice_det=int(choice_det),
                    correct=bool(correct), correct_det=bool(choice_det == target_class),
                    rewarded=bool(rewarded), counts=np.asarray(counts).tolist(),
                    window=bool(window))


def setup(trained_loop, W0: np.ndarray, cond: str, seed: int, mode: str = None):
    """epsilon_greedy.setup for the matching base condition (G5 / G6), then FireLoop."""
    if cond not in CONDITIONS:
        raise ValueError(cond)
    loop = eg.setup(trained_loop, W0, BASE[cond], seed)      # gate, xrng, epsilon 0.1
    if type(loop) is not eg.EpsLoop:
        raise TypeError(type(loop))
    loop.__class__ = FireLoop
    loop.mode = MODE[cond] if mode is None else mode
    L, b = loop.layout, loop.brain
    for j, g in enumerate(L.groups):                            # slices used above
        assert list(g) == list(range(loop._o0 + j * loop._gs, loop._o0 + (j + 1) * loop._gs))
    res = torch.zeros(b.N, dtype=torch.bool, device=loop._rm.device)
    res[L.reservoir] = True
    loop._resv = res
    loop._rowsE = res & ~b.population.is_inhibitory.to(res.device).bool()
    loop._rmE = loop._rm[loop._rowsE].float()
    loop.log = None
    return loop
