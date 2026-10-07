"""
lobe.py — a BrainNet "lobe": a spiking reservoir that a host model can WRITE
vectors into and READ activity out of, used as an external memory.

The host (in run_passkey.py, a frozen GPT-2) turns each chunk of text into one
vector. The lobe receives it as input current on a sheet of sensory neurons,
lets it reverberate through an E/I reservoir, and keeps whatever its biology
retains between chunks: membrane and adaptation state, short-term synaptic
facilitation (Tsodyks–Markram; the "synaptic theory of working memory",
Mongillo, Barak & Tsodyks 2008), and long-term STDP weight changes. A READ
presents a cue and returns the reservoir's spike counts — the features the host
learns to decode.

    lobe = Lobe(LobeConfig(n_channels=64, n_res=300, stp=True), mu, sd)
    lobe.write(z_key)                       # one chunk
    for z in fillers: lobe.write(z)         # distractor chunks
    feats = lobe.read(z_query)              # [n_res] spike counts

Design choices, all deliberate:

* **Input code.** Each channel of the (standardised) host vector drives an ON
  neuron with max(bias + gain*z, 0) and an OFF neuron with max(bias - gain*z, 0)
  — the retina's push-pull ON/OFF pair. With bias = 0 a channel is silent until
  gain*z clears the ~15-unit rheobase, so small values (which can carry most of
  the information) never spike; a bias near rheobase gives a maintained rate
  that every value modulates. Sensory neurons are excitatory, receive no
  synapses, and project to the reservoir.
* **Top-down gain.** `write_seq(..., drive=)` scales the whole sensory current of
  each item by a per-item gain (attentional gain control of the input; reads and
  their ping are untouched), so ordinary items can be made quieter.
* **Reservoir.** Dale's law with an inhibition-dominated E/I balance and
  projections specified as expected fan-in, the two settings that keep the
  operating point stable and N-independent (see pattern_battery.build_pattern_net).
* **Plasticity is opt-in** per mechanism (`stdp`, `stp`, `homeostasis`,
  `istdp`), so the same wiring can be compared with each memory mechanism on or
  off. With every flag off the weights never change (FROZEN).
* **Reads never disturb the lobe.** `read` runs on a deep copy with the global
  RNG saved and restored, so reading at several delays inside one stream gives
  exactly the features a single read at that delay would, and the stream
  continues as if no read had happened.
* **One knob for the operating point.** `weight_scale` multiplies every synapse
  together with the weight bound and the plasticity step sizes, so mechanisms
  that change transmission (STP releases only u·x of a spike) can be matched to
  the same write-window firing rate (`calibrate_scale`) without changing their
  relative plasticity.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence
import copy
import numpy as np
import torch

try:
    from .core import BrainNet, NeuronParams
    from .pattern_battery import rng_isolated
except ImportError:                                  # flat / script use
    from core import BrainNet, NeuronParams
    from pattern_battery import rng_isolated


@dataclass
class LobeConfig:
    n_channels   : int   = 64      # host-vector channels (each -> ON + OFF sensory neuron)
    n_res        : int   = 300     # reservoir neurons
    k_in         : int   = 12      # expected sensory fan-in per reservoir neuron
    k_res        : int   = 10      # expected recurrent fan-in per reservoir neuron
    w_in         : float = 0.25    # sensory -> reservoir weight
    w_res_e      : float = 0.10    # reservoir excitatory weight
    w_res_i      : float = 0.80    # reservoir inhibitory weight (inhibition-dominated)
    inh_frac     : float = 0.20    # inhibitory fraction of the reservoir
    weight_scale : float = 1.0     # global multiplier on every weight (operating point)
    rec_scale    : float = 1.0     # extra multiplier on reservoir->reservoir weights only
    gain         : float = 12.0    # input current per unit of standardised channel value
    bias         : float = 0.0     # resting drive of every sensory neuron (rheobase ~15):
                                   # near threshold, ON/OFF rates move with any value of z
    ping         : float = 0.0     # extra uniform current on every sensory neuron during a read
    noise_std    : float = 1.5     # membrane noise (scaled by sqrt(dt))
    dt           : float = 5e-4    # 0.5 ms
    write_steps  : int   = 40      # stimulus per chunk (20 ms)
    gap_steps    : int   = 20      # silence after each chunk (10 ms)
    read_steps   : int   = 40      # cue presentation during a read (20 ms)
    token_steps  : int   = 20      # per-item presentation in sequence writes/reads (10 ms)
    stdp         : bool  = False   # pair-based STDP on every synapse
    stp          : bool  = False   # Tsodyks–Markram short-term plasticity (facilitation)
    stp_scope    : str   = 'all'   # 'all' axons, or 'reservoir' only (input stays undepressed)
    homeostasis  : bool  = False   # synaptic scaling toward target_hz
    istdp        : bool  = False   # inhibitory STDP (Vogels et al. 2011)
    target_hz    : float = 5.0
    seed         : int   = 0

    @property
    def n_sensory(self) -> int:
        return 2 * self.n_channels

    @property
    def N(self) -> int:
        return self.n_sensory + self.n_res

    @property
    def chunk_ms(self) -> float:
        """Simulated time one written chunk occupies."""
        return (self.write_steps + self.gap_steps) * self.dt * 1000.0


# Named mechanism sets used by the passkey experiment.
VARIANTS: Dict[str, Dict[str, bool]] = {
    'FROZEN':   dict(stdp=False, stp=False, homeostasis=False, istdp=False),
    'STP':      dict(stdp=False, stp=True,  homeostasis=False, istdp=False),
    # STP on the reservoir's recurrent axons only: the input pathway is the same
    # as FROZEN's, so differences come from recurrent short-term dynamics
    'STP_RES':  dict(stdp=False, stp=True,  homeostasis=False, istdp=False, stp_scope='reservoir'),
    'STDP':     dict(stdp=True,  stp=False, homeostasis=True,  istdp=True),
    'STDP_STP': dict(stdp=True,  stp=True,  homeostasis=True,  istdp=True),
}


def build_lobe(cfg: LobeConfig) -> BrainNet:
    """Wire the lobe: sensory sheet -> E/I reservoir, nothing projects back."""
    # weight_scale rescales the whole weight space — weights, the w_max bound and
    # the absolute plasticity steps — so every variant keeps the same RELATIVE
    # dynamics. (Scaling the weights alone would let the first STDP step clamp
    # anything above w_max, silently undoing the scale.)
    if cfg.stp_scope not in ('all', 'reservoir'):
        raise ValueError(f"stp_scope must be 'all' or 'reservoir', not {cfg.stp_scope!r}")
    s = cfg.weight_scale
    p = NeuronParams(
        noise_std=cfg.noise_std, noise_sqrt_dt=True,
        A_plus=0.01 * s if cfg.stdp else 0.0,
        A_minus=0.012 * s if cfg.stdp else 0.0,
        # the bound must also hold the largest scaled recurrent weight, or the
        # per-step clamp would silently cut it
        w_max=2.0 * s * max(1.0, cfg.rec_scale),
        enable_stp=cfg.stp,
        # homeo_eta is NOT scaled: synaptic scaling is multiplicative (W *= factor,
        # core.homeostatic_scale), so it is already invariant to weight_scale.
        enable_homeostasis=cfg.homeostasis, target_rate_hz=cfg.target_hz,
        homeo_interval=500, homeo_eta=0.01,
        enable_istdp=cfg.istdp, eta_istdp=0.001 * s, rho_target=cfg.target_hz,
        inhibitory_fraction=cfg.inh_frac,
        # No structural plasticity. A huge seek_interval alone is NOT enough:
        # BrainNet.step sweeps whenever step_i % seek_interval == 0, i.e. also at
        # step 0, when the spike history holds one column, so every pair of
        # neurons that fired on that first step looks perfectly correlated and
        # gets wired together (~870 synapses per episode with a near-threshold
        # input code). A correlation threshold above 1 can never be crossed.
        seek_interval=10 ** 9, prune_interval=10 ** 9, seek_corr_threshold=2.0,
    )
    brain = BrainNet(N=cfg.N, params=p, device=torch.device('cpu'), seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    sens = np.arange(cfg.n_sensory)
    res = np.arange(cfg.n_sensory, cfg.N)

    # Dale's law inside the reservoir; sensory neurons are excitatory
    is_inh = np.zeros(cfg.N, dtype=bool)
    is_inh[rng.choice(res, size=int(round(cfg.inh_frac * len(res))), replace=False)] = True
    brain.population.set_cell_params(is_inhibitory=torch.tensor(is_inh))

    brain.synapses.clear()
    pre_l, post_l, w_l = [], [], []

    def connect(src, dst, w_exc, w_inh, fanin):
        m = rng.random((len(src), len(dst))) < min(1.0, fanin / max(len(src), 1))
        si, di = np.where(m)
        pre, post = src[si], dst[di]
        keep = pre != post
        pre, post = pre[keep], post[keep]
        w = np.where(is_inh[pre], w_inh, w_exc).astype(np.float32)
        w *= rng.uniform(0.7, 1.3, len(w)) * cfg.weight_scale   # heterogeneity
        pre_l.append(pre); post_l.append(post); w_l.append(w)

    connect(sens, res, cfg.w_in, cfg.w_in, cfg.k_in)
    connect(res, res, cfg.w_res_e * cfg.rec_scale, cfg.w_res_i * cfg.rec_scale, cfg.k_res)
    # int64 explicitly: numpy defaults to int32 on Windows, which torch rejects
    brain.synapses.add_synapses_bulk(
        torch.tensor(np.concatenate(pre_l).astype(np.int64)),
        torch.tensor(np.concatenate(post_l).astype(np.int64)),
        torch.tensor(np.concatenate(w_l).astype(np.float32)))
    if cfg.stp and cfg.stp_scope == 'reservoir':
        mask = torch.zeros(cfg.N, dtype=torch.bool)
        mask[cfg.n_sensory:] = True                      # reservoir axons only
        brain.synapses.stp_mask = mask
    return brain


def _check_drive(drive, n: int) -> np.ndarray:
    """Per-item input gains as a float32 array of length n; non-negative, finite."""
    d = np.asarray(drive, np.float32)
    if d.shape != (n,):
        raise ValueError(f"drive must have shape ({n},), got {d.shape}")
    if not (np.isfinite(d).all() and (d >= 0).all()):
        raise ValueError("drive must be finite and non-negative")
    return d


class Lobe:
    """A built lobe plus the input code. Writes advance it; reads do not."""

    def __init__(self, cfg: LobeConfig, mu: Optional[np.ndarray] = None,
                 sd: Optional[np.ndarray] = None):
        self.cfg = cfg
        self.brain = build_lobe(cfg)
        K = cfg.n_channels
        self.mu = np.zeros(K, np.float32) if mu is None else np.asarray(mu, np.float32)
        self.sd = np.ones(K, np.float32) if sd is None else np.asarray(sd, np.float32)
        self.res = slice(cfg.n_sensory, cfg.N)
        self.n_written = 0

    # ── input code ──────────────────────────────────────────────
    def encode(self, z: np.ndarray, ping: float = 0.0) -> torch.Tensor:
        """Host vector -> [N] current: ON/OFF channels on the sensory sheet."""
        x = (np.asarray(z, np.float32) - self.mu) / self.sd
        I = np.zeros(self.cfg.N, np.float32)
        K = self.cfg.n_channels
        g, b = self.cfg.gain, self.cfg.bias
        I[:K] = np.maximum(b + g * x, 0.0) + ping
        I[K:2 * K] = np.maximum(b - g * x, 0.0) + ping
        return torch.from_numpy(I)

    # ── dynamics ────────────────────────────────────────────────
    def _run(self, I: Optional[torch.Tensor], steps: int, record: bool = False
             ) -> Optional[torch.Tensor]:
        counts = torch.zeros(self.cfg.N) if record else None
        for _ in range(steps):
            spikes, _ = self.brain.step(I, dt=self.cfg.dt)
            if record:
                counts += spikes.float()
        return counts

    def write(self, z: np.ndarray) -> np.ndarray:
        """Present one chunk, then a silent gap. Returns the reservoir's spike
        counts during the stimulus (diagnostic only)."""
        counts = self._run(self.encode(z), self.cfg.write_steps, record=True)
        self._run(None, self.cfg.gap_steps)
        self.n_written += 1
        return counts[self.res].numpy()

    def write_seq(self, Z: np.ndarray, steps: Optional[int] = None,
                  drive: Optional[np.ndarray] = None) -> np.ndarray:
        """Present a SEQUENCE of host vectors (e.g. one per token) back to back,
        each for `steps` (default cfg.token_steps), then the usual silent gap.
        Returns [len(Z), n_res] reservoir spike counts, one row per item.

        `drive` ([len(Z)] non-negative, default None = every item at gain 1) is a
        per-item multiplicative gain on the sensory sheet's input current: item t
        is presented as drive[t] * encode(Z[t]). Top-down (attentional) gain
        control of sensory input: a low gain lets an ordinary item perturb the
        reservoir less. It applies to writes only; a read's ping is unaffected."""
        steps = steps or self.cfg.token_steps
        if drive is not None:
            drive = _check_drive(drive, len(Z))
        out = np.zeros((len(Z), self.cfg.n_res), np.float32)
        for i, z in enumerate(Z):
            I = self.encode(z)
            if drive is not None:
                I = I * float(drive[i])          # exact float32 value; x1.0 is a no-op
            out[i] = self._run(I, steps, record=True)[self.res].numpy()
        self._run(None, self.cfg.gap_steps)
        self.n_written += 1
        return out

    def _copy(self) -> 'Lobe':
        # brain._log is an append-only metrics log nothing in the simulation
        # reads; copying it would make every read cost O(steps so far).
        log = self.brain._log
        return copy.deepcopy(self, {id(log): {k: [] for k in log}})

    def read(self, z: np.ndarray, steps: Optional[int] = None) -> np.ndarray:
        """Present cue `z` (plus `cfg.ping`) to a COPY of the lobe and return the
        reservoir's spike counts. The lobe itself, and the global RNG stream,
        are left exactly as they were."""
        with rng_isolated():
            probe = self._copy()
            counts = probe._run(probe.encode(z, self.cfg.ping),
                                steps or self.cfg.read_steps, record=True)
        return counts[self.res].numpy()

    def read_seq(self, Z: np.ndarray, steps: Optional[int] = None) -> np.ndarray:
        """Non-interfering read of a cue SEQUENCE (each item `steps`, plus
        cfg.ping): reservoir spike counts summed over the whole cue."""
        steps = steps or self.cfg.token_steps
        with rng_isolated():
            probe = self._copy()
            tot = torch.zeros(self.cfg.N)
            for z in Z:
                tot += probe._run(probe.encode(z, self.cfg.ping), steps, record=True)
        return tot[self.res].numpy()

    # ── introspection ───────────────────────────────────────────
    def weights(self) -> torch.Tensor:
        return self.brain.synapses.W.clone()      # re-read: plasticity rebinds W

    def describe(self) -> Dict:
        b = self.brain
        return dict(config=asdict(self.cfg), N=self.cfg.N,
                    n_synapses=int(b.synapses.num_synapses()),
                    n_inhibitory=int(b.population.is_inhibitory.sum()),
                    chunk_ms=self.cfg.chunk_ms)


def write_rate_hz(cfg: LobeConfig, zs: Sequence[np.ndarray], mu, sd) -> float:
    """Mean reservoir firing rate (Hz) while writing `zs`. Each item is one
    vector (a chunk, via write) or a 2-D array (a sequence, via write_seq)."""
    lobe = Lobe(cfg, mu, sd)
    spikes, secs = 0.0, 0.0
    for z in zs:
        if np.ndim(z) == 2:
            spikes += float(lobe.write_seq(z).sum(0).mean())
            secs += len(z) * cfg.token_steps * cfg.dt
        else:
            spikes += float(lobe.write(z).mean())
            secs += cfg.write_steps * cfg.dt
    return spikes / secs


def bisect_scale(rate_at, target_hz: float, lo: float = 0.25, hi: float = 64.0,
                 iters: int = 10):
    """Bisect a positive scale (on a log axis) until rate_at(scale) hits target_hz.
    The direction is measured, not assumed: scaling every weight raises the rate,
    but scaling only an inhibition-dominated reservoir's recurrent weights mostly
    scales inhibition and LOWERS it. Returns (scale, bracketed): if the target is
    outside [rate_at(lo), rate_at(hi)] the closer end is returned and bracketed is
    False, so a failed match is visible instead of silent."""
    r_lo, r_hi = rate_at(lo), rate_at(hi)
    rising = r_hi >= r_lo
    if not (min(r_lo, r_hi) <= target_hz <= max(r_lo, r_hi)):
        return (lo if abs(r_lo - target_hz) <= abs(r_hi - target_hz) else hi), False
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        below = rate_at(mid) < target_hz
        if below == rising:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi)), True


def calibrate_scale(cfg: LobeConfig, zs: Sequence[np.ndarray], mu, sd,
                    target_hz: float = 15.0, lo: float = 0.25, hi: float = 64.0,
                    iters: int = 10, field: str = 'weight_scale') -> float:
    """Bisect `field` (log scale; 'weight_scale' or 'rec_scale') until the
    write-window reservoir rate matches `target_hz`, so variants are compared
    at one operating point."""
    import dataclasses
    return bisect_scale(lambda v: write_rate_hz(dataclasses.replace(cfg, **{field: v}), zs, mu, sd),
                        target_hz, lo, hi, iters)[0]
