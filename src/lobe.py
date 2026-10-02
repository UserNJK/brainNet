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
    gain         : float = 12.0    # input current per unit of standardised channel value
    bias         : float = 0.0     # resting drive of every sensory neuron (rheobase ~15):
                                   # near threshold, ON/OFF rates move with any value of z
    ping         : float = 0.0     # extra uniform current on every sensory neuron during a read
    noise_std    : float = 1.5     # membrane noise (scaled by sqrt(dt))
    dt           : float = 5e-4    # 0.5 ms
    write_steps  : int   = 40      # stimulus per chunk (20 ms)
    gap_steps    : int   = 20      # silence after each chunk (10 ms)
    read_steps   : int   = 40      # cue presentation during a read (20 ms)
    stdp         : bool  = False   # pair-based STDP on every synapse
    stp          : bool  = False   # Tsodyks–Markram short-term plasticity (facilitation)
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
    'STDP':     dict(stdp=True,  stp=False, homeostasis=True,  istdp=True),
    'STDP_STP': dict(stdp=True,  stp=True,  homeostasis=True,  istdp=True),
}


def build_lobe(cfg: LobeConfig) -> BrainNet:
    """Wire the lobe: sensory sheet -> E/I reservoir, nothing projects back."""
    # weight_scale rescales the whole weight space — weights, the w_max bound and
    # the absolute plasticity steps — so every variant keeps the same RELATIVE
    # dynamics. (Scaling the weights alone would let the first STDP step clamp
    # anything above w_max, silently undoing the scale.)
    s = cfg.weight_scale
    p = NeuronParams(
        noise_std=cfg.noise_std, noise_sqrt_dt=True,
        A_plus=0.01 * s if cfg.stdp else 0.0,
        A_minus=0.012 * s if cfg.stdp else 0.0,
        w_max=2.0 * s,
        enable_stp=cfg.stp,
        # homeo_eta is NOT scaled: synaptic scaling is multiplicative (W *= factor,
        # core.homeostatic_scale), so it is already invariant to weight_scale.
        enable_homeostasis=cfg.homeostasis, target_rate_hz=cfg.target_hz,
        homeo_interval=500, homeo_eta=0.01,
        enable_istdp=cfg.istdp, eta_istdp=0.001 * s, rho_target=cfg.target_hz,
        inhibitory_fraction=cfg.inh_frac,
        seek_interval=10 ** 9, prune_interval=10 ** 9,   # no structural plasticity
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
    connect(res, res, cfg.w_res_e, cfg.w_res_i, cfg.k_res)
    # int64 explicitly: numpy defaults to int32 on Windows, which torch rejects
    brain.synapses.add_synapses_bulk(
        torch.tensor(np.concatenate(pre_l).astype(np.int64)),
        torch.tensor(np.concatenate(post_l).astype(np.int64)),
        torch.tensor(np.concatenate(w_l).astype(np.float32)))
    return brain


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
    """Mean reservoir firing rate (Hz) during the write window, over chunks zs."""
    lobe = Lobe(cfg, mu, sd)
    tot = 0.0
    for z in zs:
        tot += float(lobe.write(z).mean())
    return tot / len(zs) / (cfg.write_steps * cfg.dt)


def calibrate_scale(cfg: LobeConfig, zs: Sequence[np.ndarray], mu, sd,
                    target_hz: float = 15.0, lo: float = 0.25, hi: float = 64.0,
                    iters: int = 10) -> float:
    """Bisect `weight_scale` (log scale) until the write-window reservoir rate
    matches `target_hz`, so variants are compared at one operating point."""
    import dataclasses
    for _ in range(iters):
        mid = float(np.sqrt(lo * hi))
        r = write_rate_hz(dataclasses.replace(cfg, weight_scale=mid), zs, mu, sd)
        if r < target_hz:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))
