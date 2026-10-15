"""
lobe_gpu.py — many copies of one BrainNet lobe simulated as one batched tensor
program (GPU; also runs on the CPU, which is how it is tested).

Why. A passkey episode is thousands of steps of a ~400-neuron lobe. On the CPU
each step is a handful of tiny dense ops whose cost is mostly Python and
dispatch overhead; one lobe on the GPU is slower still (every kernel launch and
sync is paid for a few hundred numbers). Batching B independent episodes — the
SAME wiring, each with its own state and noise — turns every step into [B, N]
elementwise ops plus one [B, N] x [N, N] matmul, so the per-step overhead is
paid once for all B episodes.

What. The update mirrors core.NeuronPopulation.step expression for expression
for the configuration lobes use: current-based synapses, one compartment,
spike-frequency adaptation, no delays / NMDA / dendrite / gap junctions / AdEx,
with optional Tsodyks–Markram short-term plasticity (mirrors
SynapseMatrix.apply_stp). On the CPU with batch size 1 and the same seed it
reproduces Lobe spike for spike (tests/test_lobe_gpu.py). Weight plasticity
(STDP, inhibitory STDP, homeostatic scaling) is not implemented here: lobes
that need it raise NotImplementedError rather than run the wrong dynamics.

    template = Lobe(cfg, mu, sd)                 # builds the wiring (CPU)
    bl = BatchedLobe(template, batch=512, device='cuda', seed=1)
    C = bl.write_seq(Z)                           # Z [B, L, K] -> [B, L, n_res]
    C = bl.write_seq(Z, drive=q)                  # q [B, L]: per-token input gain
    R = bl.read_seq(Zq)                           # Zq [Lq, K]  -> [B, n_res]
    P = bl.read_ping(amp, steps)                  # uniform current on the sensory sheet
    C, S = bl.write_seq(Z, record_state=('stp_u',))   # S['stp_u'] [B, L, N], end of each token
    C = bl.write_currents(I, steps, record=True)  # raw sensory currents I [B, n_sensory] or [n_sensory]
    C = bl.run_silent(steps, record=True)         # zero input: [B, n_res] counts

cfg.code == 'kwta' selects the k largest of v = [x, -x] per row (see lobe.kwta_mask).
"""
from __future__ import annotations
from typing import Optional
import numpy as np
import torch

try:
    from .lobe import Lobe, _check_state_names
    from .pattern_battery import rng_isolated
except ImportError:                                  # flat / script use
    from lobe import Lobe, _check_state_names
    from pattern_battery import rng_isolated


class BatchedLobe:
    """B independent copies of `template`'s lobe: same weights and starting
    state, separate dynamics and noise. Writes advance every copy; reads do not."""

    _STATE = ('V', 'g_e', 'g_i', 'w_adapt', 'ref_count', 'stp_u', 'stp_x')

    def __init__(self, template: Lobe, batch: int, device=None,
                 seed: Optional[int] = None):
        cfg = template.cfg
        if cfg.stdp or cfg.homeostasis or cfg.istdp:
            raise NotImplementedError("BatchedLobe simulates fixed-weight lobes only "
                                      "(FROZEN, STP); STDP / iSTDP / homeostasis change "
                                      "weights per episode and are not implemented")
        b = template.brain
        p, pop, syn, mod = b.params, b.population, b.synapses, b.modulator
        for flag in ('conductance_based', 'enable_delays', 'enable_nmda',
                     'enable_dendrite', 'enable_gap', 'enable_exp'):
            if getattr(p, flag):
                raise NotImplementedError(f"BatchedLobe does not implement {flag}")
        if any(v is not None for v in (pop.tau_m_vec, pop.t_ref_vec,
                                       pop.b_adapt_vec, pop.V_thresh_vec)):
            raise NotImplementedError("per-neuron cell parameters are not implemented")
        if hasattr(mod, 'step'):
            raise NotImplementedError("a dynamic Neurochemistry is not implemented")

        self.cfg, self.p, self.B = cfg, p, batch
        self.dev = torch.device(device) if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.gen = None
        if seed is not None:
            self.gen = torch.Generator(device=self.dev)
            self.gen.manual_seed(int(seed))
        self.mu = torch.as_tensor(template.mu, device=self.dev)
        self.sd = torch.as_tensor(template.sd, device=self.dev)
        self.N, self.K = cfg.N, cfg.n_channels
        self.res = slice(cfg.n_sensory, cfg.N)

        # fixed weights: plasticity is off, so W*mask never changes
        self.W = (syn.W * syn.mask.float()).to(self.dev)
        self.sign = pop.sign.to(self.dev)
        # every copy starts exactly where the template stands (incl. its random V0)
        rep = lambda t: t.to(self.dev).unsqueeze(0).repeat(batch, 1).clone()
        self.V, self.g_e, self.g_i = rep(pop.V), rep(pop.g_e), rep(pop.g_i)
        self.w_adapt, self.ref_count = rep(pop.w_adapt), rep(pop.ref_count)
        self.stp_u, self.stp_x = rep(syn.stp_u), rep(syn.stp_x)
        m = getattr(syn, 'stp_mask', None)
        self.stp_mask = None if m is None else m.to(self.dev)

        # scalars exactly as core computes them each step
        self.dt_ms = cfg.dt * 1000.0
        self.serotonin, self.ne = mod.serotonin, mod.norepinephrine
        self.dec_e = float(np.exp(-self.dt_ms / p.tau_syn_e))
        self.dec_i = float(np.exp(-self.dt_ms / p.tau_syn_i))
        self.noise_scale = np.sqrt(self.dt_ms) if p.noise_sqrt_dt else self.dt_ms
        self.V_reset_t = torch.tensor(p.V_reset, device=self.dev)
        self.t_ref_t = torch.tensor(p.t_ref, device=self.dev)

    # ── input code (mirrors Lobe.encode) ───────────────────────────
    def encode(self, Zb: torch.Tensor, ping: float = 0.0) -> torch.Tensor:
        """[B, K] (or [K], broadcast) host vectors -> [B, N] input current."""
        Zb = torch.as_tensor(Zb, device=self.dev, dtype=torch.float32)
        x = (Zb - self.mu) / self.sd
        if x.dim() == 1:
            x = x.unsqueeze(0).expand(self.B, -1)
        g, b = self.cfg.gain, self.cfg.bias
        I = torch.zeros(self.B, self.N, device=self.dev)
        if self.cfg.code == 'kwta':
            # k largest of v = [x, -x] per row; a STABLE sort of -v puts ties at the lower
            # index first, exactly lobe.kwta_mask's rule
            v = torch.cat([x, -x], dim=1)                              # [B, 2K]
            top = torch.sort(-v, dim=1, stable=True).indices[:, :self.cfg.k_active]
            sel = torch.zeros(v.shape, dtype=torch.bool, device=self.dev).scatter_(1, top, True)
            on = torch.clamp(self.cfg.sel_bias + g * v, min=0.0)
            I[:, :2 * self.K] = torch.where(sel, on, torch.full_like(v, b)) + ping
            return I
        I[:, :self.K] = torch.clamp(b + g * x, min=0.0) + ping
        I[:, self.K:2 * self.K] = torch.clamp(b - g * x, min=0.0) + ping
        return I

    # ── one step (mirrors NeuronPopulation.step + SynapseMatrix.apply_stp) ──
    def _stp(self, transmit: torch.Tensor) -> torch.Tensor:
        p, dt_ms = self.p, self.dt_ms
        self.stp_x = 1.0 - (1.0 - self.stp_x) * float(np.exp(-dt_ms / p.tau_rec))
        if p.tau_facil > 0:
            self.stp_u = p.U_stp + (self.stp_u - p.U_stp) * float(np.exp(-dt_ms / p.tau_facil))
        else:
            self.stp_u = torch.full_like(self.stp_u, p.U_stp)
        fired = transmit > 0
        self.stp_u = torch.where(fired, self.stp_u + p.U_stp * (1.0 - self.stp_u), self.stp_u)
        gain = torch.where(fired, self.stp_u * self.stp_x, torch.zeros_like(self.stp_x))
        self.stp_x = torch.where(fired, self.stp_x - self.stp_u * self.stp_x, self.stp_x)
        return gain

    def step(self, I_ext: torch.Tensor) -> torch.Tensor:
        p, dt_ms = self.p, self.dt_ms
        in_ref = self.ref_count > 0
        self.ref_count = (self.ref_count - dt_ms).clamp(min=0.0)
        self.g_e = self.g_e * self.dec_e
        self.g_i = self.g_i * self.dec_i
        tau_m_eff = p.tau_m * self.serotonin
        I_leak = (p.V_rest - self.V) / tau_m_eff
        I_syn = (self.g_e - self.g_i) / p.C_m
        I_adapt = (self.w_adapt / p.C_m) if p.enable_adaptation else 0.0
        I_exp, I_gap = 0.0, 0.0
        dV_det = (I_leak + I_exp + I_syn - I_adapt + I_gap + I_ext) * dt_ms
        noise = torch.randn(self.B, self.N, device=self.dev, generator=self.gen)
        dV_noise = noise * p.noise_std * self.ne * self.noise_scale
        dV = dV_det + dV_noise
        V_new = self.V + dV
        self.V = torch.where(in_ref, self.V_reset_t, V_new)
        V_thresh_eff = p.V_thresh - (self.ne - 1.0) * 3.0
        spikes = (self.V >= V_thresh_eff) & (~in_ref)
        self.V = torch.where(spikes, self.V_reset_t, self.V)
        self.ref_count = torch.where(spikes, self.t_ref_t, self.ref_count)
        if p.enable_adaptation:
            dw = (p.a_adapt * (self.V - p.V_rest) - self.w_adapt) / p.tau_w
            self.w_adapt = self.w_adapt + dw * dt_ms + spikes.float() * p.b_adapt
        arriving = spikes.float()
        if p.enable_stp:
            gain = self._stp(arriving)
            if self.stp_mask is not None:                # axons outside the mask: no STP
                gain = torch.where(self.stp_mask, gain, arriving)
            spike_f = self.sign * gain
        else:
            spike_f = arriving * self.sign
        I_post = torch.matmul(spike_f, self.W)
        self.g_e = self.g_e + I_post.clamp(min=0)
        self.g_i = self.g_i + (-I_post).clamp(min=0)
        return spikes

    def run(self, I: Optional[torch.Tensor], steps: int, record: bool = False
            ) -> Optional[torch.Tensor]:
        if I is None:
            I = torch.zeros(self.B, self.N, device=self.dev)
        counts = torch.zeros(self.B, self.N, device=self.dev) if record else None
        for _ in range(steps):
            s = self.step(I)
            if record:
                counts += s.float()
        return counts

    # ── writes and reads (mirror Lobe.write_seq / Lobe.read_seq) ───
    def write_seq(self, Z, steps: Optional[int] = None, drive=None, record_state=None):
        """Z [B, L, K]: present each item for `steps` (default cfg.token_steps),
        then the silent gap. Returns [B, L, n_res] reservoir counts.
        `drive` ([B, L], or [L] shared; non-negative; default None = gain 1) is a
        per-item, per-episode gain on the sensory current (mirrors Lobe.write_seq:
        item t is presented as drive[:, t] * encode(Z[:, t])).
        `record_state` (default None) is a tuple of names from _STATE, e.g.
        ('stp_u',). When given, returns (counts, snaps): snaps[name] is a float32
        CPU tensor [B, L, N] holding that state at the END of each item's
        presentation (before the next item and before the final gap). Recording
        only copies; dynamics and the RNG stream are untouched."""
        Z = torch.as_tensor(Z, device=self.dev, dtype=torch.float32)
        steps = steps or self.cfg.token_steps
        if drive is not None:
            drive = torch.as_tensor(drive, device=self.dev, dtype=torch.float32)
            if drive.dim() == 1:
                drive = drive.unsqueeze(0).expand(self.B, -1)
            if tuple(drive.shape) != (self.B, Z.shape[1]):
                raise ValueError(f"drive must be [B, L] = {(self.B, Z.shape[1])} or [L], "
                                 f"got {tuple(drive.shape)}")
            if not bool((drive >= 0).all() and torch.isfinite(drive).all()):
                raise ValueError("drive must be finite and non-negative")
        names = None if record_state is None else _check_state_names(record_state)
        snaps = None if names is None else {
            n: torch.zeros(self.B, Z.shape[1], self.N, dtype=torch.float32) for n in names}
        out = torch.zeros(self.B, Z.shape[1], self.cfg.n_res, device=self.dev)
        for t in range(Z.shape[1]):
            I = self.encode(Z[:, t])
            if drive is not None:
                I = I * drive[:, t:t + 1]
            out[:, t] = self.run(I, steps, record=True)[:, self.res]
            if snaps is not None:
                for n in names:
                    snaps[n][:, t] = getattr(self, n).detach().float().cpu()
        self.run(None, self.cfg.gap_steps)
        return out if snaps is None else (out, snaps)

    def write_currents(self, I, steps: int, record: bool = False) -> Optional[torch.Tensor]:
        """Present a RAW sensory-sheet current for `steps`, with no gap after it (mirrors
        Lobe.write_currents; the same step function and noise stream as write_seq). I is
        [B, n_sensory] (one stimulus per episode) or [n_sensory] (shared); the reservoir
        gets no current. Returns [B, n_res] reservoir spike counts over the steps if
        `record`, else None. Advances every copy, like write_seq."""
        I = torch.as_tensor(I, device=self.dev, dtype=torch.float32)
        if I.dim() == 1:
            I = I.unsqueeze(0).expand(self.B, -1)
        if tuple(I.shape) != (self.B, self.cfg.n_sensory):
            raise ValueError(f"I must be [B, n_sensory] = {(self.B, self.cfg.n_sensory)} or "
                             f"[n_sensory], got {tuple(I.shape)}")
        full = torch.zeros(self.B, self.N, device=self.dev)
        full[:, :self.cfg.n_sensory] = I
        counts = self.run(full, steps, record=record)
        return counts[:, self.res] if record else None

    def run_silent(self, steps: int, record: bool = False) -> Optional[torch.Tensor]:
        """Run `steps` with zero input current (the gate's silence; mirrors Lobe.run_silent).
        Returns [B, n_res] reservoir spike counts if `record`, else None."""
        counts = self.run(None, steps, record=record)
        return counts[:, self.res] if record else None

    def _snapshot(self):
        return {k: getattr(self, k).clone() for k in self._STATE}

    def _restore(self, snap):
        for k, v in snap.items():
            setattr(self, k, v)

    def read_seq(self, Zq, steps: Optional[int] = None) -> torch.Tensor:
        """Present cue sequence Zq ([Lq, K] shared, or [B, Lq, K]) plus cfg.ping and
        return [B, n_res] summed reservoir counts; state and RNG are restored."""
        Zq = torch.as_tensor(Zq, device=self.dev, dtype=torch.float32)
        steps = steps or self.cfg.token_steps
        snap = self._snapshot()
        gstate = self.gen.get_state() if self.gen is not None else None
        try:
            with rng_isolated():
                tot = torch.zeros(self.B, self.N, device=self.dev)
                for t in range(Zq.shape[-2]):
                    z = Zq[t] if Zq.dim() == 2 else Zq[:, t]
                    tot += self.run(self.encode(z, self.cfg.ping), steps, record=True)
        finally:
            self._restore(snap)
            if gstate is not None:
                self.gen.set_state(gstate)
        return tot[:, self.res]

    def read_ping(self, amp: float, steps: Optional[int] = None) -> torch.Tensor:
        """Non-interfering PING read (mirrors Lobe.read_ping): every sensory neuron
        gets the same current `amp` for `steps` (default cfg.read_steps), no token
        content, whatever the input code. Returns [B, n_res] reservoir counts; state
        and RNG are restored."""
        steps = steps or self.cfg.read_steps
        I = torch.zeros(self.B, self.N, device=self.dev)
        I[:, :self.cfg.n_sensory] = float(amp)
        snap = self._snapshot()
        gstate = self.gen.get_state() if self.gen is not None else None
        try:
            with rng_isolated():
                tot = self.run(I, steps, record=True)
        finally:
            self._restore(snap)
            if gstate is not None:
                self.gen.set_state(gstate)
        return tot[:, self.res]
