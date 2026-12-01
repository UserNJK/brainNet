"""
corrective_credit.py - the corrective-credit test (PLAN.md, CRITERIA.md).

The base is G1: the action is the deterministic WTA winner (gating_exploration.ExploreLoop
with tau = 0: ties to the lowest group), and the consolidation gate is R->M restricted to the
action's columns, set at each decision. After an ERROR (action != reward target), the 120
settle steps are split:

  30 steps  plain settle; the action's gate holds under the error's dopamine
  60 steps  corrective window: gate -> the reward target's columns; dopamine set to the
            teacher value 1 + 2 * reward_mag * (1 - EMA) (the EMA is not updated); the
            trial's stimulus re-presented, target group +2, the other groups -8
            (C2 sham: all three groups -8)
  30 steps  plain settle
 240 steps  plain rest (Amendment 1); the target's gate holds until the next decision

Amendment 1 (PLAN.md): the registered -24 drove the silenced groups' membranes to about
-446 mV (no floor), so they could not compete in the next decision; -8 keeps the rivals at 0
spikes, and the 240 rest steps let hyperpolarization and the target's adaptation fade.

  C1  corrective window
  C2  sham window (the target group does not fire)
  C3  C1 with the reward and the corrected group from G4's permuted label sequence

Correct trials make exactly G1's calls and are 240 steps; error trials are 480. present() is not overridden: probes, blocks and the endpoint are
unchanged (no window at test). Nothing in src/ or in any earlier experiment folder changes.
"""
from __future__ import annotations
import os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CHOSEN_FIRES = os.path.normpath(os.path.join(HERE, '..', 'chosen_fires'))
if CHOSEN_FIRES not in sys.path:
    sys.path.insert(0, CHOSEN_FIRES)
import chosen_fires as cf  # noqa: E402
eg, ge, cg, os_, ro, pb = cf.eg, cf.ge, cf.cg, cf.os_, cf.ro, cf.pb

CONDITIONS = ('C1', 'C2', 'C3')
MODE = {'C1': 'drive', 'C2': 'sham', 'C3': 'drive'}
DRIVE = cf.DRIVE                                      # +2.0, as G7
SILENCE = 8.0                                         # Amendment 1 (registered: 24.0)
RECOVER = 240                                         # Amendment 1: rest steps, error trials
ERR_STEPS, WINDOW, TAIL = 30, 60, 30                  # PLAN 9.4
N_TRIALS = cf.N_TRIALS                                # 6000
BLOCK_EVERY = cf.BLOCK_EVERY                          # 200
MANIP_THRESHOLD = 19.6                                # CRITERIA (= chosen-fires')
PHASES = ('err', 'win', 'tail', 'next')


def new_log():
    return dict(det=[], act=[], target=[], rtarget=[], tie=[], window=[], wspk=[], rspk=[],
                elig0=[], elig1=[], da_dec=[], da_win=[], drive=[], trial_s=[])


class CorrectLoop(ge.ExploreLoop):
    """
    ExploreLoop with tau = 0 (G1's action and gate) whose trial() opens the corrective window
    on error trials. `mode`: 'drive' (C1, C3), 'sham' (C2) or 'off' (G1; tests only).
    """
    mode = 'drive'
    drive = DRIVE
    silence = SILENCE
    err_steps, window_steps, tail_steps = ERR_STEPS, WINDOW, TAIL
    tail_mode = 'plain'       # 'plain' (registered) or 'silence': all motor groups -24 in the
                              # trailing steps of a window trial (carry-over measurement)
    recover_steps = RECOVER   # extra plain steps after the tail, on window trials only
    rival_mode = 'silence'    # how the window keeps the other groups quiet: 'silence'
                              # (registered: -self.silence), 'wta' (present()'s WTA inhibition,
                              # from step wta_delay of the window) or 'none'
    _W_open = None            # logging: W at the end of the previous trial's settle
    _pending = None           # logging: the previous trial's drive record, phase 'next' open

    # ── helpers (read-only) ──
    def window_stim(self, mask) -> torch.Tensor:
        stim = torch.zeros(self.brain.N, device=self._dev)
        stim[torch.tensor(self._pixels[np.flatnonzero(mask)],
                          dtype=torch.long).to(self._dev)] = self.stim_amp
        return stim

    def window_input(self, mask, target: int) -> torch.Tensor:
        I = self.window_stim(mask)
        o0, gs = self._o0, self._gs
        for j in range(self.layout.n_classes):
            sl = slice(o0 + j * gs, o0 + (j + 1) * gs)
            if self.mode == 'drive' and j == target:
                I[sl] += self.drive
            elif self.mode == 'sham' or self.rival_mode == 'silence':
                I[sl] -= self.silence
        return I

    def elig_onto(self, g: int) -> float:
        E = self.brain.synapses.elig
        if E is None:
            return 0.0
        sl = slice(self._o0 + g * self._gs, self._o0 + (g + 1) * self._gs)
        return float((E[self._rowsE, sl] * self._rmE[:, sl]).sum())

    def _Wm(self) -> torch.Tensor:
        """R->M weights (masked), [N, 3gs], a copy."""
        W = self.brain.synapses.W
        return (W[:, self._o0:self._o1] * self._rmc).detach().to('cpu').clone()

    def _drive(self, D: torch.Tensor):
        n, gs = self.layout.n_classes, self._gs
        e = D[self._rowsE_cpu].sum(0).reshape(n, gs).sum(1)
        i = D[self._rowsI_cpu].sum(0).reshape(n, gs).sum(1)
        return [round(float(x), 6) for x in (e - i)]

    def finish_log(self):
        """Close the last trial's 'next' phase (it has no next presentation)."""
        if self._pending is not None:
            self._pending['next'] = [0.0] * self.layout.n_classes
            self._pending = None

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
        rt = int(target_class if reward_target is None else reward_target)
        correct = (action == target_class)
        rewarded = (action == rt)
        outcome = 1.0 if rewarded else 0.0
        rpe = outcome - self._expected
        self._expected += 0.05 * rpe
        self.brain.modulator.dopamine = max(0.0, 1.0 + 2.0 * self.reward_mag * rpe)
        self.last_feedback = (float(rpe), float(self.brain.modulator.dopamine))
        da_dec = float(self.brain.modulator.dopamine)

        L = self.log
        n, o0, o1, gs = self.layout.n_classes, self._o0, self._o1, self._gs
        window = self.mode != 'off' and not rewarded
        if L is not None:
            W0 = self._Wm()
            if self._pending is not None:
                self._pending['next'] = self._drive(W0 - self._W_open)
        wspk = np.zeros(n)
        rspk = 0.0
        e0 = e1 = None
        da_w = None

        for _ in range(self.err_steps):                       # a. error phase / G1's steps
            self.brain.step(dt=self.dt)
        if L is not None:
            W1 = self._Wm()
        if window:                                            # b. corrective window
            self.set_gate(rt)
            da_w = 1.0 + 2.0 * self.reward_mag * (1.0 - self._expected)
            self.brain.modulator.dopamine = da_w
            if L is not None:
                e0 = self.elig_onto(rt)
            I = self.window_input(mask, rt)
            wta = self.rival_mode == 'wta' and self.mode == 'drive'
            act = np.zeros(n)
            for k in range(self.window_steps):
                Ik = I
                if wta and k >= self.wta_delay:               # present()'s WTA inhibition
                    Ik = I.clone()
                    Ik[o0:o1] -= torch.from_numpy(np.repeat(
                        self.wta_strength * (act.sum() - act), gs).astype(np.float32)).to(self._dev)
                sp = self.brain.step(Ik, dt=self.dt)[0]
                ga = sp[o0:o1].detach().to('cpu').numpy().reshape(n, gs).sum(1)
                act = 0.8 * act + 0.2 * ga
                if L is not None:
                    wspk += ga
                    rspk += float(sp[self._resv].sum())
            if L is not None:
                e1 = self.elig_onto(rt)
        else:
            for _ in range(self.window_steps):
                self.brain.step(dt=self.dt)                   # G1's calls
        if L is not None:
            W2 = self._Wm()
        if window and self.tail_mode == 'silence':            # c. trailing steps
            It = torch.zeros(self.brain.N, device=self._dev)
            It[o0:o1] -= self.silence
            for _ in range(self.tail_steps):
                self.brain.step(It, dt=self.dt)
        else:
            for _ in range(self.tail_steps):
                self.brain.step(dt=self.dt)
        if window:
            for _ in range(self.recover_steps):              # d. recovery (window trials)
                self.brain.step(dt=self.dt)

        if L is not None:
            W3 = self._Wm()
            rec = dict(err=self._drive(W1 - W0), win=self._drive(W2 - W1),
                       tail=self._drive(W3 - W2), next=None)
            self._W_open, self._pending = W3, rec
            srt = np.sort(np.asarray(counts, float))[::-1]
            L['det'].append(int(choice_det))
            L['act'].append(int(action))
            L['target'].append(int(target_class))
            L['rtarget'].append(rt)
            L['tie'].append(bool(srt[0] > 0 and srt[0] == srt[1]))
            L['window'].append(bool(window))
            L['wspk'].append([int(v) for v in wspk])
            L['rspk'].append(int(rspk))
            L['elig0'].append(None if e0 is None else round(e0, 5))
            L['elig1'].append(None if e1 is None else round(e1, 5))
            L['da_dec'].append(round(da_dec, 6))
            L['da_win'].append(None if da_w is None else round(da_w, 6))
            L['drive'].append(rec)
            L['trial_s'].append(round(time.perf_counter() - t0, 5))
        return dict(target=int(target_class), choice=int(action), choice_det=int(choice_det),
                    correct=bool(correct), correct_det=bool(choice_det == target_class),
                    rewarded=bool(rewarded), counts=np.asarray(counts).tolist(),
                    window=bool(window))


def setup(trained_loop, W0: np.ndarray, cond: str, seed: int, mode: str = None):
    """gating_exploration.setup('G3', tau = 0): G1's deterministic action and gate; then
    CorrectLoop. ExploreLoop's tau = 0 sampler is the WTA argmax (ties to the lowest group);
    it draws from xrng only on an all-silent trial."""
    if cond not in CONDITIONS:
        raise ValueError(cond)
    loop = ge.setup(trained_loop, W0, 'G3', 0.0, seed)
    if type(loop) is not ge.ExploreLoop:
        raise TypeError(type(loop))
    loop.__class__ = CorrectLoop
    loop.mode = MODE[cond] if mode is None else mode
    L, b = loop.layout, loop.brain
    for j, g in enumerate(L.groups):
        assert list(g) == list(range(loop._o0 + j * loop._gs, loop._o0 + (j + 1) * loop._gs))
    res = torch.zeros(b.N, dtype=torch.bool, device=loop._rm.device)
    res[L.reservoir] = True
    inh = b.population.is_inhibitory.to(res.device).bool()
    loop._resv = res
    loop._rowsE = res & ~inh
    loop._rmE = loop._rm[loop._rowsE].float()
    loop._rmc = loop._rm[:, loop._o0:loop._o1].float()
    loop._rowsE_cpu = (res & ~inh).to('cpu')
    loop._rowsI_cpu = (res & inh).to('cpu')
    loop._W_open = loop._pending = None
    loop.log = None
    return loop
