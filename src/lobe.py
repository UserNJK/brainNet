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
* **Sparse code (opt-in, `code='kwta'`).** The dense code above drives every sensory
  neuron on every token, which keeps the reservoir at ~100 Hz and facilitation at
  its ceiling. The k-winners code is the opposite regime of the synaptic theory of
  working memory: with v = [x, -x] over the 2K sensory neurons (ON then OFF), the
  k largest entries of v (ties to the lower index) are selected and driven with
  max(sel_bias + gain*v_i, 0); every other sensory neuron gets only the background
  current `bias` (set from a measured f-I curve to a couple of Hz). A read's ping
  adds to all sensory neurons in either code. `code='dense'` is the default and is
  unchanged.
* **Structured recurrence (opt-in, `clusters=C`).** The synaptic theory of working memory
  reads facilitation out because the facilitated synapses join a selective population to
  itself; a random reservoir has no such populations. With `clusters = C >= 2` the
  excitatory reservoir neurons are split into C equal clusters and the sensory sheet into C
  equal groups (cluster g <-> group g; both by a fixed random partition from a SEPARATE
  RNG, `cluster_partition`), each E neuron takes `in_sel` of its sensory fan-in from its own
  group, and extra within-cluster E->E synapses (probability `clu_p`, weight `clu_J` x
  w_res_e) are added on top of the random recurrent wiring. `clusters = 0` (the default)
  is the random reservoir, bit for bit. See `build_lobe`.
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


CODES = ('dense', 'kwta')
# per-neuron state a snapshot can record (same names as lobe_gpu.BatchedLobe._STATE)
SNAPSHOT_STATES = ('V', 'g_e', 'g_i', 'w_adapt', 'ref_count', 'stp_u', 'stp_x')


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
    code         : str   = 'dense' # input code: 'dense' (every channel, ON/OFF) or 'kwta'
    k_active     : int   = 8       # kwta: sensory neurons selected per token
    sel_bias     : float = 0.0     # kwta: baseline current of a selected neuron
    clusters     : int   = 0       # structured recurrence (opt-in): E reservoir neurons in this many
                                   # clusters, each paired with a sensory group; 0 = random reservoir
    clu_p        : float = 0.4     # clusters: within-cluster E->E connection probability
    clu_J        : float = 1.0     # clusters: within-cluster weight, in units of w_res_e
    in_sel       : float = 0.9     # clusters: share of an E neuron's sensory fan-in from its own group

    def __post_init__(self):
        if self.code not in CODES:
            raise ValueError(f"code must be one of {CODES}, not {self.code!r}")
        if self.code == 'kwta' and not 1 <= self.k_active <= 2 * self.n_channels:
            raise ValueError(f"k_active must be in [1, {2 * self.n_channels}] for code='kwta', "
                             f"not {self.k_active}")
        if not 0.0 <= self.in_sel <= 1.0:
            raise ValueError(f"in_sel must be in [0, 1], not {self.in_sel!r}")
        if not 0.0 <= self.clu_p <= 1.0:
            raise ValueError(f"clu_p must be in [0, 1], not {self.clu_p!r}")
        if not self.clu_J >= 0.0:
            raise ValueError(f"clu_J must be >= 0, not {self.clu_J!r}")
        if self.clusters != 0:
            self.check_clusters(self.clusters)

    def check_clusters(self, C) -> None:
        """Raise ValueError unless the reservoir's E neurons and the sensory sheet both split
        into C equal parts (C >= 2: with one group there is no 'other' sensory neuron)."""
        if isinstance(C, bool) or not isinstance(C, (int, np.integer)) or C < 2:
            raise ValueError(f"clusters must be 0 (off) or an integer >= 2, not {C!r}")
        if self.n_exc % C or self.n_sensory % C:
            raise ValueError(f"clusters={C} must divide both the {self.n_exc} excitatory reservoir "
                             f"neurons and the {self.n_sensory} sensory neurons")

    @property
    def n_sensory(self) -> int:
        return 2 * self.n_channels

    @property
    def N(self) -> int:
        return self.n_sensory + self.n_res

    @property
    def n_exc(self) -> int:
        """Excitatory reservoir neurons (the build marks round(inh_frac * n_res) inhibitory)."""
        return self.n_res - int(round(self.inh_frac * self.n_res))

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


# SeedSequence keys of the two cluster RNGs. Both are SEPARATE from the build's main RNG
# (default_rng(cfg.seed)), so asking for clusters never changes a single draw of the
# inhibitory assignment, the random sensory wiring or the random recurrent wiring.
_CLU_PARTITION_KEY, _CLU_WIRING_KEY = 7919, 7927


def _draw_inhibitory(cfg: LobeConfig, rng: np.random.Generator) -> np.ndarray:
    """Which of the N neurons are inhibitory: reservoir neurons only, drawn FIRST from the
    build's main RNG (sensory neurons are excitatory)."""
    res = np.arange(cfg.n_sensory, cfg.N)
    is_inh = np.zeros(cfg.N, dtype=bool)
    is_inh[rng.choice(res, size=int(round(cfg.inh_frac * len(res))), replace=False)] = True
    return is_inh


def cluster_partition(cfg: LobeConfig, C: int):
    """The fixed random partition behind `clusters=C`: returns (exc_cluster [n_res] int, -1 for
    an inhibitory neuron, else the cluster 0..C-1 of that excitatory reservoir neuron;
    sens_group [n_sensory] int, the group 0..C-1 of each sensory neuron). Group g is paired
    with cluster g. Both are balanced (n_exc / C and n_sensory / C members each).

    It depends only on (cfg.seed, C, n_res, the inhibitory assignment, n_sensory) and is drawn
    from its own RNG, so it is the same function whether or not cfg.clusters is C: a lobe
    with clusters = 0 can use cluster_partition(cfg, 16) to define stimulus groups that
    coincide with those of the clusters = 16 lobe built from the same seed."""
    cfg.check_clusters(C)
    is_inh = _draw_inhibitory(cfg, np.random.default_rng(cfg.seed))[cfg.n_sensory:]
    rng = np.random.default_rng([cfg.seed, _CLU_PARTITION_KEY, int(C)])
    exc = np.where(~is_inh)[0]
    exc_cluster = np.full(cfg.n_res, -1, np.int64)
    exc_cluster[rng.permutation(exc)] = np.repeat(np.arange(C), len(exc) // C)
    sens_group = np.empty(cfg.n_sensory, np.int64)
    sens_group[rng.permutation(cfg.n_sensory)] = np.repeat(np.arange(C), cfg.n_sensory // C)
    return exc_cluster, sens_group


def _add_clusters(cfg: LobeConfig, is_inh: np.ndarray, pre_l, post_l, w_l) -> Dict:
    """Structured recurrence (clusters = C > 0), applied to the lists build_lobe has filled:
    index 0 holds the random sensory -> reservoir synapses, index 1 the random reservoir ->
    reservoir ones. Everything the main RNG drew stays as drawn, except:

    (a) sensory -> EXCITATORY reservoir: the random synapses onto E neurons are dropped and
        redrawn by group. An E neuron of cluster g connects to each sensory neuron of group g
        with probability p_own = min(1, in_sel * k_in / |group|) and to each other sensory
        neuron with p_other = (1 - in_sel) * k_in / (n_sensory - |group|). p_own is CAPPED at
        1: for C = 16 (|group| = 8) in_sel * k_in = 10.8 > 8, so every E neuron takes all 8
        sensory neurons of its group and the realised fan-in is 8 + 1.2 = 9.2, not k_in = 12
        (describe() records the realised mean). Inhibitory neurons keep their random sensory
        input, synapse for synapse. Weights: w_in x U(0.7, 1.3) x weight_scale, as before.
    (b) ADDITIONAL within-cluster E -> E synapses: each ordered pair of distinct E neurons of
        one cluster is connected with probability clu_p, with weight
        clu_J x w_res_e x rec_scale x U(0.7, 1.3) x weight_scale (the heterogeneity and scales
        of every other synapse), onto the random recurrent wiring. A pair that the random
        wiring already connects keeps ONE synapse, the one with the larger weight (so a
        cluster synapse never lowers a random one). They are reservoir axons, so the STP mask
        (per axon) covers them.

    All cluster draws come from their own RNG (default_rng([seed, 7927, C])), after the
    partition's. Returns the partition and the realised wiring statistics."""
    C, ns, s = cfg.clusters, cfg.n_sensory, cfg.weight_scale
    exc_cluster, sens_group = cluster_partition(cfg, C)
    rng = np.random.default_rng([cfg.seed, _CLU_WIRING_KEY, int(C)])
    # (a) sensory -> E, by group
    keep = is_inh[post_l[0]]                              # inhibitory targets keep what they had
    n_inh_syn = int(keep.sum())
    pre_l[0], post_l[0], w_l[0] = pre_l[0][keep], post_l[0][keep], w_l[0][keep]
    e_loc = np.where(exc_cluster >= 0)[0]                 # reservoir-local indices of the E neurons
    gsz = ns // C
    p_own_raw = cfg.in_sel * cfg.k_in / gsz
    p_own, p_other = min(1.0, p_own_raw), (1.0 - cfg.in_sel) * cfg.k_in / (ns - gsz)
    own = sens_group[:, None] == exc_cluster[e_loc][None, :]          # [n_sensory, n_exc]
    si, di = np.where(rng.random(own.shape) < np.where(own, p_own, p_other))
    w = np.full(len(si), cfg.w_in, np.float32)
    w *= rng.uniform(0.7, 1.3, len(w)) * s
    pre_l.append(si); post_l.append(ns + e_loc[di]); w_l.append(w)
    n_own = int(own[si, di].sum())
    # (b) within-cluster E -> E
    cp, cq, n_pairs = [], [], 0
    for g in range(C):
        mem = np.where(exc_cluster == g)[0]
        m = rng.random((len(mem), len(mem))) < cfg.clu_p
        np.fill_diagonal(m, False)                        # no self-synapses
        a, b = np.where(m)
        cp.append(ns + mem[a]); cq.append(ns + mem[b])
        n_pairs += len(mem) * (len(mem) - 1)
    cp, cq = np.concatenate(cp), np.concatenate(cq)
    cw = np.full(len(cp), cfg.clu_J * cfg.w_res_e * cfg.rec_scale, np.float32)
    cw *= rng.uniform(0.7, 1.3, len(cw)) * s
    n_drawn, n_merged = len(cp), 0
    if cfg.clu_J > 0 and n_drawn:
        ek = pre_l[1].astype(np.int64) * cfg.N + post_l[1]            # unique: one synapse per pair
        order = np.argsort(ek)
        ck = cp.astype(np.int64) * cfg.N + cq
        j = np.minimum(np.searchsorted(ek[order], ck), max(len(ek) - 1, 0))
        hit = (ek[order][j] == ck) if len(ek) else np.zeros(n_drawn, bool)
        old = order[j[hit]]                                # the random synapses these pairs already have
        w_l[1][old] = np.maximum(w_l[1][old], cw[hit])     # keep the larger weight
        pre_l.append(cp[~hit]); post_l.append(cq[~hit]); w_l.append(cw[~hit])
        n_merged = int(hit.sum())
    nE = max(len(e_loc), 1)
    return dict(
        exc_cluster=exc_cluster, sens_group=sens_group, clusters=int(C),
        cluster_size_exc=int(len(e_loc) // C), group_size_sensory=int(gsz),
        p_own=float(p_own), p_other=float(p_other), p_own_capped=bool(p_own_raw > 1.0),
        sensory_fanin_exc_mean=len(si) / nE, sensory_fanin_exc_own_mean=n_own / nE,
        sensory_fanin_exc_other_mean=(len(si) - n_own) / nE,
        sensory_fanin_inh_mean=n_inh_syn / max(int(is_inh[ns:].sum()), 1),
        within_cluster_pairs=int(n_pairs), within_cluster_drawn=int(n_drawn),
        within_cluster_density_drawn=n_drawn / max(n_pairs, 1),
        within_cluster_merged_with_random=int(n_merged),
        within_cluster_weight_rule='pair already wired at random: one synapse, the larger weight')


def build_lobe(cfg: LobeConfig) -> BrainNet:
    """Wire the lobe: sensory sheet -> E/I reservoir, nothing projects back. With
    cfg.clusters = C > 0 the E neurons form C clusters (see _add_clusters)."""
    # weight_scale rescales the whole weight space — weights, the w_max bound and
    # the absolute plasticity steps — so every variant keeps the same RELATIVE
    # dynamics. (Scaling the weights alone would let the first STDP step clamp
    # anything above w_max, silently undoing the scale.)
    if cfg.stp_scope not in ('all', 'reservoir'):
        raise ValueError(f"stp_scope must be 'all' or 'reservoir', not {cfg.stp_scope!r}")
    s = cfg.weight_scale
    # the bound must also hold the largest scaled recurrent weight, or the per-step clamp
    # would silently cut it ...
    w_cap = 2.0 * s * max(1.0, cfg.rec_scale)
    if cfg.clusters:      # ... and the largest cluster synapse (it exceeds the bound above only for clu_J > 15)
        w_cap = max(w_cap, 1.3 * cfg.clu_J * cfg.w_res_e * cfg.rec_scale * s)
    p = NeuronParams(
        noise_std=cfg.noise_std, noise_sqrt_dt=True,
        A_plus=0.01 * s if cfg.stdp else 0.0,
        A_minus=0.012 * s if cfg.stdp else 0.0,
        w_max=w_cap,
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
    is_inh = _draw_inhibitory(cfg, rng)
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
    cluster_info = _add_clusters(cfg, is_inh, pre_l, post_l, w_l) if cfg.clusters else None
    # int64 explicitly: numpy defaults to int32 on Windows, which torch rejects
    brain.synapses.add_synapses_bulk(
        torch.tensor(np.concatenate(pre_l).astype(np.int64)),
        torch.tensor(np.concatenate(post_l).astype(np.int64)),
        torch.tensor(np.concatenate(w_l).astype(np.float32)))
    if cfg.stp and cfg.stp_scope == 'reservoir':
        mask = torch.zeros(cfg.N, dtype=torch.bool)
        mask[cfg.n_sensory:] = True                      # reservoir axons only (cluster synapses too)
        brain.synapses.stp_mask = mask
    if cluster_info is not None:
        brain.cluster_info = cluster_info
    return brain


def kwta_mask(x: np.ndarray, k: int) -> np.ndarray:
    """Which of the 2K sensory neurons the k-winners code selects for the
    standardised channel vector x [K]: the k largest entries of v = [x, -x] (ON
    neurons first, then OFF), ties going to the lower index (a stable sort)."""
    v = np.concatenate([x, -x])
    sel = np.zeros(len(v), bool)
    sel[np.argsort(-v, kind='stable')[:k]] = True
    return sel


def kwta_current(x: np.ndarray, k: int, bias: float, sel_bias: float, gain: float) -> np.ndarray:
    """Sensory-sheet current [2K] of the k-winners code: a selected neuron gets
    max(sel_bias + gain*v_i, 0), every other one the background current `bias`."""
    v = np.concatenate([x, -x])
    sel = kwta_mask(x, k)
    I = np.full(len(v), bias, np.float32)
    I[sel] = np.maximum(sel_bias + gain * v[sel], 0.0)
    return I


def _check_state_names(names) -> tuple:
    """Normalise a record_state argument to a tuple of known state names."""
    names = (names,) if isinstance(names, str) else tuple(names)
    bad = [n for n in names if n not in SNAPSHOT_STATES]
    if bad or not names:
        raise ValueError(f"record_state must name states from {SNAPSHOT_STATES}, got {names!r}")
    return names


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
        if self.cfg.code == 'kwta':
            I[:2 * K] = kwta_current(x, self.cfg.k_active, b, self.cfg.sel_bias, g) + ping
            return torch.from_numpy(I)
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

    def _state_vec(self, name: str) -> np.ndarray:
        """Current value of one per-neuron state variable, as float32 [N]."""
        src = self.brain.synapses if name in ('stp_u', 'stp_x') else self.brain.population
        return getattr(src, name).detach().float().cpu().numpy().copy()

    def write_seq(self, Z: np.ndarray, steps: Optional[int] = None,
                  drive: Optional[np.ndarray] = None, record_state=None):
        """Present a SEQUENCE of host vectors (e.g. one per token) back to back,
        each for `steps` (default cfg.token_steps), then the usual silent gap.
        Returns [len(Z), n_res] reservoir spike counts, one row per item.

        `drive` ([len(Z)] non-negative, default None = every item at gain 1) is a
        per-item multiplicative gain on the sensory sheet's input current: item t
        is presented as drive[t] * encode(Z[t]). Top-down (attentional) gain
        control of sensory input: a low gain lets an ordinary item perturb the
        reservoir less. It applies to writes only; a read's ping is unaffected.

        `record_state` (default None) is a tuple of state names from
        SNAPSHOT_STATES, e.g. ('stp_u',). When given, the call returns
        (counts, snaps) where snaps[name] is a float32 [len(Z), N] array: the
        state at the END of each item's presentation (before the next item and
        before the final gap). Recording only copies; the dynamics and the RNG
        stream are untouched."""
        steps = steps or self.cfg.token_steps
        if drive is not None:
            drive = _check_drive(drive, len(Z))
        names = None if record_state is None else _check_state_names(record_state)
        snaps = None if names is None else {
            n: np.zeros((len(Z), self.cfg.N), np.float32) for n in names}
        out = np.zeros((len(Z), self.cfg.n_res), np.float32)
        for i, z in enumerate(Z):
            I = self.encode(z)
            if drive is not None:
                I = I * float(drive[i])          # exact float32 value; x1.0 is a no-op
            out[i] = self._run(I, steps, record=True)[self.res].numpy()
            if snaps is not None:
                for n in names:
                    snaps[n][i] = self._state_vec(n)
        self._run(None, self.cfg.gap_steps)
        self.n_written += 1
        return out if snaps is None else (out, snaps)

    def write_currents(self, I: np.ndarray, steps: int, record: bool = False
                       ) -> Optional[np.ndarray]:
        """Present a RAW sensory-sheet current I [n_sensory] (no input code; the reservoir
        gets none) for `steps`, with no gap after it: the building block of probes that
        script their own stimulus (background, a driven group, ...). Returns the reservoir's
        [n_res] spike counts over the steps if `record`, else None. Same step function and
        noise stream as write_seq; BatchedLobe.write_currents is its batched twin."""
        I = np.asarray(I, np.float32)
        if I.shape != (self.cfg.n_sensory,):
            raise ValueError(f"I must have shape ({self.cfg.n_sensory},), got {I.shape}")
        full = torch.zeros(self.cfg.N)
        full[:self.cfg.n_sensory] = torch.from_numpy(I)
        counts = self._run(full, steps, record=record)
        return counts[self.res].numpy() if record else None

    def run_silent(self, steps: int, record: bool = False) -> Optional[np.ndarray]:
        """Run `steps` with zero input current (the gate's silence). Returns the reservoir's
        [n_res] spike counts if `record`, else None."""
        counts = self._run(None, steps, record=record)
        return counts[self.res].numpy() if record else None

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

    def read_ping(self, amp: float, steps: Optional[int] = None) -> np.ndarray:
        """Non-interfering PING read: every sensory neuron gets the same current
        `amp` for `steps` (default cfg.read_steps), no token content and whatever
        the input code, and the reservoir's spike counts are returned. Runs on a
        copy with the RNG isolated, like read / read_seq: the lobe's state and the
        global RNG stream are exactly as they were."""
        I = torch.zeros(self.cfg.N)
        I[:self.cfg.n_sensory] = float(amp)
        with rng_isolated():
            probe = self._copy()
            counts = probe._run(I, steps or self.cfg.read_steps, record=True)
        return counts[self.res].numpy()

    # ── introspection ───────────────────────────────────────────
    def weights(self) -> torch.Tensor:
        return self.brain.synapses.W.clone()      # re-read: plasticity rebinds W

    def describe(self) -> Dict:
        b = self.brain
        d = dict(config=asdict(self.cfg), N=self.cfg.N,
                 n_synapses=int(b.synapses.num_synapses()),
                 n_inhibitory=int(b.population.is_inhibitory.sum()),
                 chunk_ms=self.cfg.chunk_ms)
        if self.cfg.clusters:        # the realised wiring (p_own is capped at 1, see _add_clusters)
            d['cluster'] = {k: v for k, v in b.cluster_info.items() if not isinstance(v, np.ndarray)}
        return d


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


def bisect_scale_scan(rate_at, target_hz: float, lo: float = 0.25, hi: float = 64.0,
                      iters: int = 10, n_scan: int = 7, prefer: float = 5.0,
                      scan_bracketed: bool = True, nocross: str = 'end'):
    """bisect_scale, with the crossing rule for a rate that is flat or not monotone in the
    scale (e.g. a recurrent scale at a low firing rate, where it barely moves the rate and
    first lowers, then raises it). docs/passkey/sparse/PLAN_ADDENDUM.md item 3:

    * scan `n_scan` interior log-spaced scales (the grid is `n_scan` + 2 points with the two
      ends of [lo, hi]), bisect inside EVERY adjacent pair that brackets the target and, if
      that gives several crossings, take the one closest to `prefer` on a log scale (ties to
      the lower scale). `prefer` is 1/U, the scale at which a resting recurrent synapse has
      the efficacy it has in FROZEN (U = 0.2: 5). This is done whether or not the two ends
      bracket the target: when they do, the rate can still cross the target more than once
      in between, and then plain bisection would return whichever crossing it happened to
      converge to;
    * with scan_bracketed False and the ends bracketing the target this IS bisect_scale
      (nothing is scanned): for a scale with no preferred value, such as FROZEN's global
      weight scale;
    * if no pair brackets the target, return the closest end of [lo, hi] with bracketed
      False, as bisect_scale does (nocross='end', the default). With nocross='closest' it
      returns instead the scanned scale (the whole grid, interior points included) whose rate
      is closest to the target, the lower scale on a tie, again with bracketed False; the
      record then gains nocross='closest' and nocross_point = {scale, rate_hz, abs_err_hz}.
      With nocross='end' the record is exactly what it was before this option existed.

    Returns (scale, bracketed, scan). `scan` is a JSON-able record of what was done:
    scanned (False when only the plain bisection ran), bracketed, ends_bracket,
    scan_bracketed, target_hz, prefer, lo, hi, n_scan, scales and rates (the grid actually
    evaluated: just the two ends when nothing was scanned), crossings (a list of
    {lo, hi, scale, log_dist} for every bracketing pair, each located by bisection;
    log_dist is |ln(scale / prefer)|), chosen (the crossing returned, None when there is
    none), choice_margin (the runner-up's log_dist minus the chosen one's: how close the
    choice was to a tie; None with fewer than two crossings) and returned_scale. Limits: a
    pair holding an even number of crossings, or a dip between grid points that never
    reaches the target, is not seen. Needs a deterministic rate_at (the same scale must give
    the same rate); each scale is evaluated once."""
    if nocross not in ('end', 'closest'):
        raise ValueError(f"nocross must be 'end' or 'closest', not {nocross!r}")
    lo, hi, target_hz, prefer = float(lo), float(hi), float(target_hz), float(prefer)
    cache = {}

    def rate(v):
        v = float(v)
        if v not in cache:
            cache[v] = float(rate_at(v))
        return cache[v]

    r_lo, r_hi = rate(lo), rate(hi)
    ends_bracket = min(r_lo, r_hi) <= target_hz <= max(r_lo, r_hi)
    rec = dict(scanned=False, bracketed=False, ends_bracket=bool(ends_bracket),
               scan_bracketed=bool(scan_bracketed), target_hz=target_hz, prefer=prefer,
               lo=lo, hi=hi, n_scan=int(n_scan))
    if nocross != 'end':
        rec['nocross'] = nocross
    if ends_bracket and not scan_bracketed:
        scale, _ = bisect_scale(rate, target_hz, lo, hi, iters)
        rec.update(bracketed=True, scales=[lo, hi], rates=[r_lo, r_hi],
                   crossings=[dict(lo=lo, hi=hi, scale=float(scale),
                                   log_dist=float(abs(np.log(scale / prefer))))],
                   chosen=float(scale), choice_margin=None, returned_scale=float(scale))
        return float(scale), True, rec
    grid = [float(v) for v in np.geomspace(lo, hi, n_scan + 2)]
    rates = [rate(v) for v in grid]
    crossings = []
    for a, b, ra, rb in zip(grid[:-1], grid[1:], rates[:-1], rates[1:]):
        if min(ra, rb) <= target_hz <= max(ra, rb):
            if ra == target_hz and crossings and crossings[-1]['hi'] == a:
                continue                      # the target sits on a grid point: one crossing, not two
            s2, _ = bisect_scale(rate, target_hz, a, b, iters)
            crossings.append(dict(lo=a, hi=b, scale=float(s2),
                                  log_dist=float(abs(np.log(s2 / prefer)))))
    best = sorted(crossings, key=lambda c: (c['log_dist'], c['scale']))
    chosen = best[0]['scale'] if best else None
    margin = float(best[1]['log_dist'] - best[0]['log_dist']) if len(best) >= 2 else None
    if not best and nocross == 'closest':
        k = int(np.argmin([abs(r - target_hz) for r in rates]))      # first minimum: the lower scale
        returned = grid[k]
        rec['nocross_point'] = dict(scale=float(grid[k]), rate_hz=float(rates[k]),
                                    abs_err_hz=float(abs(rates[k] - target_hz)))
    elif not best:
        returned = lo if abs(r_lo - target_hz) <= abs(r_hi - target_hz) else hi
    else:
        returned = chosen
    rec.update(scanned=True, bracketed=chosen is not None, scales=grid, rates=rates,
               crossings=crossings, chosen=chosen, choice_margin=margin,
               returned_scale=float(returned))
    return rec['returned_scale'], rec['bracketed'], rec


def calibrate_scale(cfg: LobeConfig, zs: Sequence[np.ndarray], mu, sd,
                    target_hz: float = 15.0, lo: float = 0.25, hi: float = 64.0,
                    iters: int = 10, field: str = 'weight_scale') -> float:
    """Bisect `field` (log scale; 'weight_scale' or 'rec_scale') until the
    write-window reservoir rate matches `target_hz`, so variants are compared
    at one operating point."""
    import dataclasses
    return bisect_scale(lambda v: write_rate_hz(dataclasses.replace(cfg, **{field: v}), zs, mu, sd),
                        target_hz, lo, hi, iters)[0]
