"""
pattern_gpu.py — many pattern-study sessions stepped as ONE batched simulation.

Why. A pattern-study session is ~0.5M steps of a ~200-neuron network. One
network is too small for the GPU: each step is ~80 tiny kernels and a host
sync, so launch overhead dominates and a lone GPU network is slower than a
CPU worker. Stepping B networks together pays that overhead once for all B.

How. `run_sessions_batched` runs the UNMODIFIED `pattern_battery.run_session`
once per (condition, seed), each in its own thread, with a proxy loop
(`loop_factory` hook). The proxy forwards `warmup` / `trial` / `probe` to a
shared `_Engine`, which waits until every session has issued the same call and
then executes it for all B networks at once. Everything else a session does —
stimulus draws from its own numpy streams, test blocks, selectivity, records —
is the published code itself, so the records are built exactly as before.

State layout. With the growth cone off the connectivity mask never changes, so
weights and eligibility live on a per-network EDGE LIST [B, E] (padded to the
largest E). Every plasticity rule in core.py is elementwise per synapse, and
each is reproduced expression for expression in float32, so a synapse's weight
follows the same arithmetic as in core. Only the synaptic sum needs a dense
matrix: W_e is scattered into a [B, N, N+S] buffer (S sink columns take the
padding) and multiplied once per step.

Exactness.
  exact=True (CPU): bit-for-bit identical records to run_session on the CPU.
      Each network has its own CPU generator, seeded from the global torch
      state right after build_pattern_net (where run_session's noise stream
      starts), and the synaptic sum is the same per-network torch.matmul.
  GPU: not bit-identical to the CPU — the noise generator differs (Philox vs
      MT19937; noise='cpu' streams the exact CPU noise instead, a diagnostic)
      and cuBLAS sums the synaptic input in a different float32 order than
      MKL, so trajectories eventually diverge chaotically. With deterministic
      algorithms on, GPU runs are repeatable bit for bit, and a session's
      result does not depend on which other sessions share its batch.

Structural plasticity (grow=True, either degree_mode). The connectivity then
changes every seek_interval steps. The edge list gets spare capacity and a 0/1
mask per edge, and is repacked after every growth-cone sweep. It holds the
live synapses plus every pruned one whose eligibility tag has not yet decayed
to exactly 0: core keeps the tag for every [N, N] pair, so a synapse that grows
back before its tag is gone resumes with it. A pair off the list has W = 0 and
elig = 0 exactly, as in core. Each network keeps core's [N, 500] spike-history
ring. The sweep (core.GrowthCone.sweep: correlations, legacy capped growth or
the floor rule's top-ups, growth and pruning) runs batched between
steps, eagerly, on dense [B, N, N] views, with core's own ranking helpers on
the stacked [B*N, N] rows. In exact mode the correlation is the reference's
per-network matmul, so the CPU records stay bit-identical; on the GPU the
correlation's summation order differs from the CPU, so grown runs are
repeatable but not CPU-identical.

Not supported (NotImplementedError): keep_model, sessions whose call
schedules differ (put them in separate batches).

    from bioneuron import pattern_gpu as pg
    recs = pg.run_sessions_batched([('LEARN', s) for s in range(64)],
                                   device='cuda', n_trials=1500, taskdef=td)
"""
from __future__ import annotations

import copy
import os
import threading
from dataclasses import fields
from typing import Dict, List, Optional, Sequence

import logging

import numpy as np
import torch

from . import pattern_battery as pb
from .core import (GrowthCone, NeuromodulatorState, STRUCTURE_FROZEN,
                   _floor_protected_dense, _top_k_per_row)

# Deterministic cuBLAS needs this variable, and (at least on Windows / torch 2.6)
# it only counts if it is set before the process's first cuBLAS call, so it is
# set here, at import. It sizes cuBLAS's workspace; no CPU path is affected.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

# NeuronParams fields that may differ between networks of one batch: they
# encode the condition (FROZEN / HOMEO) and are carried as per-network values.
_PER_NET = ('neuromod_lr', 'A_plus', 'A_minus', 'enable_homeostasis', 'enable_istdp')
_UNSUPPORTED = ('conductance_based', 'enable_delays', 'enable_nmda', 'enable_dendrite',
                'enable_gap', 'enable_exp', 'enable_stp', 'sparse_synapses')
_LOOP_KW = ('dt', 'stim_steps', 'response_steps', 'settle_steps', 'reward_mag',
            'warmup_steps', 'wta_strength', 'wta_delay', 'decode_from', 'stim_amp')

PHILOX_SEED_BASE = 0x5EED0000
core_logger = logging.getLogger('bioneuron.core')   # core's growth-cone logger


class ScheduleMismatch(RuntimeError):
    """Sessions in one batch issued different calls — batch them separately."""


def _np_sum_rows(a: torch.Tensor) -> torch.Tensor:
    """Row sums of a [B, n] float64 tensor in numpy's order for a contiguous
    1-D float64 array of length n (np.add.reduce's pairwise sum): sequential
    for n < 8, eight interleaved partial sums for 8 <= n <= 128."""
    n = a.shape[1]
    if n < 8:
        s = a[:, 0] + 0.0 if n else torch.zeros(a.shape[0], dtype=a.dtype, device=a.device)
        for i in range(1, n):
            s = s + a[:, i]
        return s
    if n > 128:
        raise NotImplementedError("more than 128 output groups")
    r = [a[:, i] for i in range(8)]
    for i in range(8, n - n % 8, 8):
        r = [r[j] + a[:, i + j] for j in range(8)]
    s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    for i in range(n - n % 8, n):
        s = s + a[:, i]
    return s


# ═════════════════════════════════════════════════════════════════
#  Views that stand in for a session's brain.synapses / brain.population
# ═════════════════════════════════════════════════════════════════

class _SynView:
    def __init__(self, eng: '_Engine', slot: int, mask: torch.Tensor):
        self._eng, self._slot, self._mask = eng, slot, mask

    @property
    def W(self) -> torch.Tensor:
        return self._eng.dense_W(self._slot)

    @property
    def mask(self) -> torch.Tensor:
        # grown networks change their mask; fixed ones keep the registered one
        return self._eng.dense_mask(self._slot) if self._eng.grows else self._mask

    def num_synapses(self) -> int:
        return int(self.mask.sum().item())

    def weight_stats(self):                 # as SynapseMatrix.weight_stats
        m = self.mask
        if not bool(m.any()):
            return 0.0, 0.0
        w = self.W[m]
        return float(w.mean().item()), float(w.std().item())


class _PopView:
    def __init__(self, eng: '_Engine', slot: int, is_inh: torch.Tensor):
        self._eng, self._slot = eng, slot
        self.is_inhibitory = is_inh

    @property
    def firing_rate(self) -> torch.Tensor:
        return self._eng.row(self._slot, 'fr')


class _LoopProxy:
    """What run_session sees as its PatternLoop. Calls go to the engine."""

    def __init__(self, eng: '_Engine', slot: int, brain, layout, kw: dict,
                 fork: bool = False):
        self._eng, self._slot, self._fork = eng, slot, fork
        self.brain, self.layout = brain, layout
        for k in _LOOP_KW:
            setattr(self, k, kw[k])
        self.isolate_credit = kw['isolate_credit']
        self._expected = 0.5
        self.last_feedback = (float('nan'), float('nan'))
        self.stim_spike_tap = None

    def warmup(self):
        self._eng.request(self._slot, self, 'warmup', None)

    def trial(self, mask: np.ndarray, target_class: int,
              reward_target: Optional[int] = None) -> dict:
        rt = target_class if reward_target is None else reward_target
        tap = self.stim_spike_tap
        choice, counts, rpe, da, expected, tapsum = self._eng.request(
            self._slot, self, 'trial', (np.asarray(mask, bool), int(rt), tap is not None))
        if tap is not None:
            tap.add_(tapsum.to(tap.device))
        self._expected = expected
        self.last_feedback = (rpe, da)
        return dict(target=int(target_class), choice=choice,
                    correct=bool(choice == target_class), rewarded=bool(choice == rt),
                    counts=counts.tolist())

    def probe(self, masks: Sequence[np.ndarray]) -> List[int]:
        return [c for c, _ in self.probe_detail(masks)]

    def probe_detail(self, masks: Sequence[np.ndarray]):
        return self._eng.request(self._slot, self, 'probe',
                                 [np.asarray(m, bool) for m in masks])

    def __deepcopy__(self, memo):
        # pattern_battery.isolated() measures on a deep copy. Here the copy is
        # this network's state forked inside the engine; the original's state is
        # restored the next time the original (or its brain) is used.
        self._eng.fork(self._slot)
        c = copy.copy(self)
        c._fork = True
        c.brain = None
        c.stim_spike_tap = None
        return c


# ═════════════════════════════════════════════════════════════════
#  The batched engine
# ═════════════════════════════════════════════════════════════════

class _Engine:
    _ROWS = ('V', 'ref', 'g_e', 'g_i', 'w_adapt', 'fr', 'trace', 'itrace',
             'W_e', 'elig', 'da', 'expected')

    def __init__(self, B: int, device, exact: bool = False, noise: Optional[str] = None,
                 graphs: bool = True):
        self.B = B
        self.graphs_enabled = graphs
        self.dev = torch.device(device)
        self.exact = exact
        if exact and self.dev.type != 'cpu':
            raise ValueError("exact=True reproduces the CPU reference and runs on the CPU")
        self.noise = noise or ('cpu' if exact or self.dev.type == 'cpu' else 'philox')
        if self.noise not in ('cpu', 'philox'):
            raise ValueError("noise must be 'cpu' or 'philox'")
        self.reg: List[Optional[dict]] = [None] * B
        self.cond = threading.Condition()
        self.pending: Dict[int, tuple] = {}
        self.results: Dict[int, object] = {}
        self.generation = 0
        self.n_active = B
        self.error: Optional[BaseException] = None
        self.built = False
        self.saved: List[Optional[dict]] = [None] * B     # fork snapshots
        self.version = 0
        self._host_W = None
        self._host_lock = threading.Lock()
        self.n_steps = 0                                  # steps executed (benchmarks)
        self.grows = False                                # set in _build (grow=True)
        self.n_sweeps = 0                                 # growth-cone sweeps run

    # ── registration (called from each session's thread, serially) ──
    def register(self, slot: int, brain, layout, kw: dict) -> _LoopProxy:
        if self.reg[slot] is not None:
            raise RuntimeError(f"slot {slot} registered twice")
        syn, pop = brain.synapses, brain.population
        reg = dict(params=copy.copy(brain.params), layout=layout, kw=dict(kw),
                   rng_state=torch.get_rng_state(),      # where run_session's noise starts
                   W=(syn.W * syn.mask.float()).detach().cpu().clone(),
                   mask=syn.mask.detach().cpu().clone(),
                   V=pop.V.detach().cpu().clone(),
                   inh=pop.is_inhibitory.detach().cpu().clone(),
                   da=float(brain.modulator.dopamine), cort=float(brain.modulator.cortisol),
                   ach=float(brain.modulator.acetylcholine),
                   hist_T=int(pop.spike_history.size(1)),
                   seed=kw.get('_seed'))
        if bool(pop.spike_history.any()) or pop.history_ptr != 0:
            raise NotImplementedError("spike history is not empty at registration")
        for name in ('ref_count', 'g_e', 'g_i', 'w_adapt', 'firing_rate'):
            if bool(getattr(pop, name).abs().sum() > 0):
                raise NotImplementedError(f"population.{name} is not zero at registration")
        if bool(syn.trace_pre.abs().sum() > 0) or bool(syn.istdp_trace.abs().sum() > 0):
            raise NotImplementedError("synapse traces are not zero at registration")
        if brain.step_i != 0:
            raise NotImplementedError("network has already been stepped")
        self.reg[slot] = reg
        proxy = _LoopProxy(self, slot, brain, layout, reg['kw'])
        brain.synapses = _SynView(self, slot, reg['mask'])
        brain.population = _PopView(self, slot, reg['inh'])
        return proxy

    # ── build the batched state once every session has registered ──
    def _build(self):
        regs, B, dev = self.reg, self.B, self.dev
        p0 = regs[0]['params']
        for r in regs:
            p = r['params']
            for f in fields(p):
                if f.name not in _PER_NET and getattr(p, f.name) != getattr(p0, f.name):
                    raise ScheduleMismatch(f"NeuronParams.{f.name} differs between sessions")
            for k in _LOOP_KW + ('isolate_credit',):
                if r['kw'][k] != regs[0]['kw'][k]:
                    raise ScheduleMismatch(f"loop setting {k} differs between sessions")
            L = r['layout']
            if (L.N, L.n_classes, L.pixels, L.outputs) != (regs[0]['layout'].N,
                                                         regs[0]['layout'].n_classes,
                                                         regs[0]['layout'].pixels,
                                                         regs[0]['layout'].outputs):
                raise ScheduleMismatch("layouts differ between sessions")
        p = self.p = p0
        for flag in _UNSUPPORTED:
            if getattr(p, flag):
                raise NotImplementedError(f"batched engine does not implement {flag}")
        if not p.enable_reward_learning:
            raise NotImplementedError("batched engine implements the three-factor rule only")
        # Structural plasticity runs when core's step would sweep: every
        # seek_interval steps. A frozen floor-mode network never sweeps, not
        # even at step 0; a frozen legacy one sweeps only at step 0, which
        # _check_step0 shows to be a no-op.
        self.grows = p.seek_interval < STRUCTURE_FROZEN
        if self.grows:
            if any(r['ach'] != regs[0]['ach'] for r in regs):
                raise ScheduleMismatch("acetylcholine differs between sessions")
            if len({r['hist_T'] for r in regs}) != 1:
                raise ScheduleMismatch("spike-history lengths differ between sessions")
            # core: threshold = seek_corr_threshold / acetylcholine (Python floats)
            self.seek_thr = p.seek_corr_threshold / regs[0]['ach']
            self.hist_T = regs[0]['hist_T']
            self.prune_every = max(1, p.prune_interval // p.seek_interval)
            # core's helpers for the floor (clamping, warn-once, the safety log)
            self.cone = GrowthCone(p, NeuromodulatorState(), torch.device('cpu'))
        if p.cort_atrophy != 0 or p.C_m != 1.0:
            raise NotImplementedError("cort_atrophy / C_m != 1 not implemented")
        if any(r['cort'] != 0.0 for r in regs):
            raise NotImplementedError("non-zero cortisol not implemented")
        kw = regs[0]['kw']
        for k in _LOOP_KW:
            setattr(self, k, kw[k])
        L = regs[0]['layout']
        self.N, self.n_g = L.N, L.n_classes
        self.o0, self.o1 = L.outputs[0], L.outputs[-1] + 1
        self.gs = len(L.groups[0])
        if L.outputs != list(range(self.o0, self.o1)) or \
                any(len(g) != self.gs for g in L.groups):
            raise NotImplementedError("output groups must be contiguous and equal-sized")
        self.pixels = torch.as_tensor(np.asarray(L.pixels), dtype=torch.long)
        self.wta = self.wta_strength if self.n_g > 1 else 0.0
        self.isolate = kw['isolate_credit']
        N = self.N
        f32 = dict(device=dev, dtype=torch.float32)

        # per-network constants (condition)
        self.A_plus = torch.tensor([[r['params'].A_plus] for r in regs], **f32)
        self.lr = torch.tensor([r['params'].neuromod_lr for r in regs],
                               device=dev, dtype=torch.float64)
        self.eta_i = torch.tensor([[r['params'].eta_istdp if r['params'].enable_istdp else 0.0]
                                   for r in regs], **f32)
        self.homeo_on = torch.tensor([bool(r['params'].enable_homeostasis) for r in regs],
                                     device=dev)
        self.any_homeo = bool(self.homeo_on.any())
        self.any_istdp = any(r['params'].enable_istdp for r in regs)
        self.zero_A = torch.zeros_like(self.A_plus)
        self.zero_lr = torch.zeros_like(self.lr)
        self.zero_eta = torch.zeros_like(self.eta_i)

        # Edge lists, padded to the largest E. A padding edge points at (0, 0)
        # for its gathers; it never reaches the dense matrix, so whatever its
        # weight does is irrelevant. The dense [N, N] synaptic matrix is a
        # GATHER from [W_e, 0] through a fixed index (`dense_idx`: edge number,
        # or E -> the zero column off the mask), which is deterministic and
        # cheap, unlike a scatter under deterministic algorithms.
        edges = [torch.nonzero(r['mask'], as_tuple=True) for r in regs]
        E = max(len(e[0]) for e in edges)
        if self.grows:                   # spare capacity; doubled if ever exceeded
            E = self._capacity(E)
        self.E, self.n_edges = E, [len(e[0]) for e in edges]
        pre = torch.zeros(B, E, dtype=torch.long)
        post_g = torch.zeros(B, E, dtype=torch.long)
        dense_idx = torch.full((B, N * N), E, dtype=torch.long)
        W_e = torch.zeros(B, E)
        for b, (pi, po) in enumerate(edges):
            n = len(pi)
            pre[b, :n], post_g[b, :n] = pi, po
            dense_idx[b, pi * N + po] = torch.arange(n)
            W_e[b, :n] = regs[b]['W'][pi, po]
        self.pre, self.post = pre.to(dev), post_g.to(dev)
        self.dense_idx = dense_idx.to(dev)
        self.zero_col = torch.zeros(B, 1, **f32)
        self.edge_index = edges                            # CPU, for dense reads
        if self.grows:
            n = torch.tensor(self.n_edges, device=dev).unsqueeze(1)
            self.mask_f = (torch.arange(E, device=dev).unsqueeze(0) < n).float()  # [B, E]
            self.hist = torch.zeros(B, N, self.hist_T, dtype=torch.bool, device=dev)
            self.eye = torch.eye(N, dtype=torch.bool, device=dev)
            self.div_T = torch.tensor(float(self.hist_T), **f32)              # core's / T
            self.n_repacks_grown = 0
            self._rows = self._ROWS + ('pre', 'post', 'dense_idx', 'mask_f', 'hist')
        else:
            self._rows = self._ROWS

        # state
        self.V = torch.stack([r['V'] for r in regs]).to(dev)
        z = lambda: torch.zeros(B, N, **f32)
        self.ref, self.g_e, self.g_i, self.w_adapt, self.fr = z(), z(), z(), z(), z()
        self.trace, self.itrace = z(), z()
        self.W_e = W_e.to(dev)
        self.elig = torch.zeros(B, E, **f32)
        self.da = torch.tensor([r['da'] for r in regs], device=dev, dtype=torch.float64)
        self.expected = torch.full((B,), 0.5, device=dev, dtype=torch.float64)
        self.step_i = [0] * B
        inh = torch.stack([r['inh'] for r in regs]).to(dev)
        self.inh_f = inh.float()
        self.sign = torch.where(inh, -1.0, 1.0)
        self.V_reset_t = torch.tensor(p.V_reset, **f32)
        # Divisors as 0-dim DEVICE tensors: CUDA divides by a CPU scalar as
        # x * (1/c), which is not correctly rounded; by a tensor it divides
        # exactly, as the CPU does for both. (Same values on the CPU.)
        self.div_tau_m = torch.tensor(p.tau_m * 1.0, **f32)     # x serotonin
        self.div_tau_w = torch.tensor(p.tau_w, **f32)
        self.div_dt = torch.tensor(self.dt, **f32)
        self.div_target = torch.tensor(max(p.target_rate_hz, 1e-6), **f32)
        self.t_ref_t = torch.tensor(p.t_ref, **f32)

        # fixed input / bookkeeping buffers (CUDA graphs read fixed addresses)
        self.z_cur = z()                                    # this step's noise
        self.stim_buf, self.zero_buf, self.s_last = z(), z(), z()
        self.tapsum = z()
        self.counts = torch.zeros(B, self.n_g, device=dev, dtype=torch.float64)
        self.act = torch.zeros_like(self.counts)
        self.graphs: Dict[tuple, object] = {}
        self.use_graphs = self.dev.type == 'cuda' and self.graphs_enabled
        self.pool = torch.cuda.graph_pool_handle() if self.use_graphs else None

        # noise streams, one per network
        if self.noise == 'cpu':
            self.gens = []
            for r in regs:
                g = torch.Generator()
                g.set_state(r['rng_state'])
                self.gens.append(g)
        else:
            self.gens = []
            for r in regs:
                g = torch.Generator(device=dev)
                g.manual_seed(PHILOX_SEED_BASE + int(r['seed']))
                self.gens.append(g)
        self.built = True

    # ── the barrier ──────────────────────────────────────────────
    # Session threads only submit and wait; every batched op runs in the ONE
    # thread that calls `serve` (the caller of run_sessions_batched), so all
    # CUDA work — and CUDA-graph capture, which needs a thread with a cuBLAS
    # handle — happens on a single host thread.
    def request(self, slot: int, proxy: _LoopProxy, kind: str, payload):
        with self.cond:
            if self.error is not None:
                raise RuntimeError("batched engine failed in another session") from self.error
            self.pending[slot] = (proxy, kind, payload)
            g = self.generation
            self.cond.notify_all()
            while self.generation == g and self.error is None:
                self.cond.wait()
            if self.error is not None:
                raise RuntimeError("batched engine failed in another session") from self.error
            return self.results[slot]

    def serve(self):
        """Execute batched ops until every session has finished (or one failed)."""
        with self.cond:
            while True:
                while not (self.error is not None or self.n_active == 0
                           or (self.pending and len(self.pending) == self.n_active)):
                    self.cond.wait()
                if self.error is not None or self.n_active == 0:
                    return
                reqs, self.pending = self.pending, {}
                try:
                    self.results = self._execute(reqs)
                except BaseException as e:            # noqa: BLE001 — reported by caller
                    self.error = e
                    self.cond.notify_all()
                    return
                self.generation += 1
                self.cond.notify_all()

    def session_done(self, slot: int, exc: Optional[BaseException]):
        with self.cond:
            self.n_active -= 1
            if exc is not None and self.error is None:
                self.error = exc
            elif self.pending and self.error is None:
                self.error = ScheduleMismatch(
                    f"session {slot} finished while {len(self.pending)} others still "
                    "had calls pending: the sessions' schedules differ")
            self.cond.notify_all()

    # ── fork / restore (pattern_battery.isolated) ────────────────
    def fork(self, slot: int):
        with self.cond:
            self._ensure_live(slot)
            if not self.built:
                raise RuntimeError("fork before the engine was built")
            snap = {k: getattr(self, k)[slot].clone() for k in self._rows}
            snap['step_i'] = self.step_i[slot]
            snap['gen'] = self.gens[slot].get_state()
            self.saved[slot] = snap

    def _ensure_live(self, slot: int):
        snap = self.saved[slot]
        if snap is None:
            return
        for k in self._rows:
            getattr(self, k)[slot] = snap[k]
        self.step_i[slot] = snap['step_i']
        self.gens[slot].set_state(snap['gen'])
        self.saved[slot] = None
        self.version += 1

    # ── host reads for the analysis code ─────────────────────────
    def dense_W(self, slot: int) -> torch.Tensor:
        with self.cond:
            self._ensure_live(slot)
            with self._host_lock:
                if self._host_W is None or self._host_W[0] != self.version:
                    self._host_W = (self.version, self.W_e.detach().cpu())
                We = self._host_W[1]
        if self.grows:                       # through the slot's current edge map
            return self._dense_of(We[slot], slot)
        pi, po = self.edge_index[slot]
        W = torch.zeros(self.N, self.N)
        W[pi, po] = We[slot, :len(pi)]
        return W

    def dense_mask(self, slot: int) -> torch.Tensor:
        with self.cond:
            self._ensure_live(slot)
            return self._dense_of(self.mask_f[slot].detach().cpu(), slot) > 0

    def _dense_of(self, x_e: torch.Tensor, slot: int) -> torch.Tensor:
        """[N, N] CPU tensor of one network's per-edge values (0 off the list)."""
        idx = self.dense_idx[slot].detach().cpu()
        return torch.cat([x_e.detach().cpu(), x_e.new_zeros(1).cpu()])[idx] \
            .view(self.N, self.N).clone()

    def row(self, slot: int, name: str) -> torch.Tensor:
        with self.cond:
            self._ensure_live(slot)
            return getattr(self, name)[slot].detach().cpu().clone()

    # ── dispatch ─────────────────────────────────────────────────
    def _execute(self, reqs: Dict[int, tuple]):
        if not self.built:
            if any(r is None for r in self.reg):
                raise RuntimeError("not every session registered before stepping")
            self._build()
        kinds = {k for _, k, _ in reqs.values()}
        if len(kinds) != 1:
            raise ScheduleMismatch(f"sessions issued different calls: {sorted(kinds)}")
        kind = kinds.pop()
        for slot, (proxy, _, _) in reqs.items():
            if proxy._fork:
                if self.saved[slot] is None:
                    raise RuntimeError("call on a stale copy of a network")
            else:
                self._ensure_live(slot)
        if len(set(self.step_i)) != 1:
            raise ScheduleMismatch("sessions are at different step counts")
        self.version += 1
        if kind == 'warmup':
            self._warmup()
            return {s: None for s in reqs}
        if kind == 'trial':
            return self._trial(reqs)
        if kind == 'probe':
            return self._probe(reqs)
        raise ValueError(kind)

    def _stim(self, masks: List[np.ndarray]) -> torch.Tensor:
        st = torch.zeros(self.B, self.N)
        for b, m in enumerate(masks):
            st[b, self.pixels[torch.as_tensor(np.flatnonzero(m), dtype=torch.long)]] = \
                self.stim_amp
        return st.to(self.dev)

    def _noise(self, T: int) -> torch.Tensor:
        """[T, B, N] noise for the next T steps, from each network's own stream."""
        N = self.N
        if self.noise == 'cpu':
            # one randn(N) per step and network: the call sequence core makes
            z = torch.stack([torch.stack([torch.randn(N, generator=g) for _ in range(T)])
                             for g in self.gens], dim=1)
            return z.to(self.dev)
        return torch.stack([torch.randn(T, N, generator=g, device=self.dev)
                            for g in self.gens], dim=1)

    # ── segments ────────────────────────────────────────────────
    # A step is one of a few fixed VARIANTS (input on/off, winner-take-all
    # on/off, decode on/off, diagnostic tap, probe freeze, homeostasis tick).
    # Each variant is a function of fixed buffers only, so on the GPU it is
    # captured once as a CUDA graph and replayed; the eager path runs the same
    # function. The step counter, the variant choice and the per-step noise
    # copy stay on the host.
    def _run_step(self, z_t: torch.Tensor, kind: str, use_stim: bool = False,
                  wta: bool = False, decode: bool = False, tap: bool = False,
                  probing: bool = False):
        si = self.step_i[0]
        homeo = (not probing and self.any_homeo and si > 0
                 and si % self.p.homeo_interval == 0)
        key = (kind, use_stim, wta, decode, tap, probing, homeo)
        self.z_cur.copy_(z_t)
        if kind == 'plain':
            fn = lambda: self._step_math(self.zero_buf, probing, homeo)
        else:
            fn = lambda: self._present_step(use_stim, wta, decode, tap, probing, homeo)
        if self.use_graphs and si > 0:
            g = self.graphs.get(key)
            if g is None:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.pool):
                    fn()
                self.graphs[key] = g
            g.replay()
        else:
            fn()
        if self.grows:
            # NeuronPopulation.step: spike_history[:, ptr] = spikes, and ptr
            # advances once per step from 0, so ptr == step_i % T
            self.hist[:, :, si % self.hist_T].copy_(self.s_last > 0)
            # BrainNet.step sweeps when step_i % seek_interval == 0; a probe
            # sets seek_interval to 10**9, so it never sweeps (step_i > 0)
            if not probing and si % self.p.seek_interval == 0:
                self._sweep(si)
        elif si == 0 and self.p.degree_mode != 'floor':
            self._check_step0(self.s_last)  # core's step-0 growth sweep + prune
        for b in range(self.B):
            self.step_i[b] += 1
        self.n_steps += 1

    def _present_step(self, use_stim: bool, wta: bool, decode: bool, tap: bool,
                      probing: bool, homeo: bool):
        B, n_g, gs, o0, o1 = self.B, self.n_g, self.gs, self.o0, self.o1
        I = self.stim_buf if use_stim else self.zero_buf
        if wta:
            # PatternLoop.present: each group inhibited by its rivals' activity,
            # computed in float64 as numpy does, then cast to float32
            inh = (self.wta * (_np_sum_rows(self.act).unsqueeze(1) - self.act)).float()
            I = I.clone()
            I[:, o0:o1] = I[:, o0:o1] - inh.repeat_interleave(gs, dim=1)
        s = self._step_math(I, probing, homeo)
        if tap:
            self.tapsum.add_(s)
        ga = s[:, o0:o1].reshape(B, n_g, gs).sum(2).double()
        if decode:
            self.counts.add_(ga)
        self.act.copy_(0.8 * self.act + 0.2 * ga)

    def _warmup(self):
        T = self.warmup_steps
        z = self._noise(T)
        for t in range(T):
            self._run_step(z[t], 'plain')

    def _present(self, masks, z: torch.Tensor, probing: bool, tap: bool):
        """PatternLoop.present for all networks: returns (choice [B], counts)."""
        self.stim_buf.copy_(self._stim(masks))
        self.counts.zero_()
        self.act.zero_()
        if tap:
            self.tapsum.zero_()
        for k in range(self.stim_steps + self.response_steps):
            self._run_step(z[k], 'present', use_stim=k < self.stim_steps,
                           wta=self.wta > 0 and k >= self.wta_delay,
                           decode=k >= self.decode_from,
                           tap=tap and k < self.stim_steps, probing=probing)
        tot = self.counts.sum(1)
        choice = torch.where(tot > 0, torch.argmax(self.counts, dim=1),
                             torch.full_like(tot, -1, dtype=torch.long))
        return choice, self.counts.clone()

    def _trial(self, reqs):
        B = self.B
        order = range(B)
        masks = [reqs[b][2][0] for b in order]
        rt = torch.tensor([reqs[b][2][1] for b in order], device=self.dev)
        taps = {reqs[b][2][2] for b in order}
        if len(taps) != 1:
            raise ScheduleMismatch("diagnostic taps differ between sessions")
        tap = taps.pop()
        if self.isolate:
            self.elig.zero_()
            self.da.fill_(1.0)
        T = self.stim_steps + self.response_steps + self.settle_steps
        z = self._noise(T)
        choice, counts = self._present(masks, z, False, tap)
        # PatternLoop.trial: dopamine = baseline + reward-prediction error
        outcome = (choice == rt).double()
        rpe = outcome - self.expected
        self.expected.copy_(self.expected + 0.05 * rpe)
        self.da.copy_(torch.clamp(1.0 + 2.0 * self.reward_mag * rpe, min=0.0))
        da_fb = self.da.clone()                  # last_feedback: dopamine as delivered
        ts = self.tapsum.clone() if tap else None
        t0 = self.stim_steps + self.response_steps
        for t in range(self.settle_steps):
            self._run_step(z[t0 + t], 'plain')
        ch, cn = choice.cpu().tolist(), counts.cpu().numpy()
        rp, d, ex = rpe.cpu().tolist(), da_fb.cpu().tolist(), self.expected.cpu().tolist()
        ts = ts.cpu() if tap else None
        return {b: (ch[b], cn[b], rp[b], d[b], ex[b], None if ts is None else ts[b])
                for b in order}

    def _probe(self, reqs):
        n = {len(reqs[b][2]) for b in range(self.B)}
        if len(n) != 1:
            raise ScheduleMismatch("probe batches of different sizes")
        n = n.pop()
        da_saved = self.da.clone()
        self.da.fill_(1.0)
        out = {b: [] for b in range(self.B)}
        T = self.stim_steps + self.response_steps
        try:
            res = []
            for i in range(n):
                z = self._noise(T)
                res.append(self._present([reqs[b][2][i] for b in range(self.B)],
                                         z, True, False))
            # one host sync for the whole probe batch
            ch = torch.stack([c for c, _ in res]).cpu().tolist() if res else []
            cn = torch.stack([c for _, c in res]).cpu().numpy() if res else []
            for i in range(n):
                for b in range(self.B):
                    out[b].append((ch[i][b], cn[i][b]))
        finally:
            self.elig.zero_()
            self.da.copy_(da_saved)
        return out

    # ── one step: NeuronPopulation.step + BrainNet.step's plasticity ──
    # Reads the state buffers and writes them back IN PLACE (graph-safe). Every
    # expression is core's, in core's order and precision; the only terms
    # dropped are exact identities for this configuration (+0.0 for the AdEx /
    # gap currents, /C_m with C_m = 1, x1.0 for baseline serotonin,
    # norepinephrine and cortisol), which can change at most the sign of a zero.
    # The CPU bit-exact test (tests/test_pattern_gpu.py) is the proof.
    def _step_math(self, I_ext: torch.Tensor, probing: bool, homeo: bool):
        p = self.p
        dt = self.dt
        dt_ms = dt * 1000.0
        V, W_e = self.V, self.W_e

        # ── LIF (core.NeuronPopulation.step, single compartment, current-based) ──
        in_ref = self.ref > 0
        ref = (self.ref - dt_ms).clamp(min=0.0)
        g_e = self.g_e * float(np.exp(-dt_ms / p.tau_syn_e))
        g_i = self.g_i * float(np.exp(-dt_ms / p.tau_syn_i))
        I_leak = (p.V_rest - V) / self.div_tau_m
        I_syn = g_e - g_i
        dV_det = (I_leak + I_syn - self.w_adapt + I_ext) * dt_ms
        noise_scale = np.sqrt(dt_ms) if p.noise_sqrt_dt else dt_ms
        dV = dV_det + self.z_cur * p.noise_std * noise_scale
        V = torch.where(in_ref, self.V_reset_t, V + dV)
        spikes = (V >= p.V_thresh) & (~in_ref)
        V = torch.where(spikes, self.V_reset_t, V)
        ref = torch.where(spikes, self.t_ref_t, ref)
        s = spikes.float()
        dw = (p.a_adapt * (V - p.V_rest) - self.w_adapt) / self.div_tau_w
        w_adapt = self.w_adapt + dw * dt_ms + s * p.b_adapt
        I_post = self._propagate(s * self.sign, W_e)
        g_e = g_e + I_post.clamp(min=0)
        g_i = g_i + (-I_post).clamp(min=0)
        self.fr.copy_(0.99 * self.fr + 0.01 * s)
        self.V.copy_(V); self.ref.copy_(ref); self.w_adapt.copy_(w_adapt)
        self.g_e.copy_(g_e); self.g_i.copy_(g_i); self.s_last.copy_(s)

        # ── STDP -> eligibility (SynapseMatrix.apply_stdp, three-factor branch) ──
        A = self.zero_A if probing else self.A_plus
        trace = self.trace * float(np.exp(-dt_ms / p.tau_plus))
        s_post = torch.gather(s, 1, self.post)
        ltp = torch.gather(trace * A, 1, self.pre) * s_post
        if self.grows:                       # core: + ltp * mask
            ltp = ltp * self.mask_f
        self.elig.copy_(self.elig * float(np.exp(-dt_ms / p.tau_elig)) + ltp)
        self.trace.copy_(trace + s)

        # ── inhibitory STDP (SynapseMatrix.apply_istdp) ──
        # Applied to every edge: on an edge whose presynaptic cell is
        # excitatory both terms are exactly +0, so W is unchanged, as in core.
        # FROZEN (enable_istdp=False) carries eta=0, which also leaves W exact.
        if self.any_istdp:
            eta = self.zero_eta if probing else self.eta_i
            itr = self.itrace * float(np.exp(-dt_ms / p.tau_istdp))
            alpha = 2.0 * (p.rho_target / 1000.0) * p.tau_istdp
            t1 = torch.gather(s * self.inh_f, 1, self.pre) * \
                torch.gather(itr - alpha, 1, self.post)
            t2 = torch.gather(self.inh_f * itr, 1, self.pre) * s_post
            if self.grows:                   # core: (W + eta*(t1+t2)*mask).clamp * mask
                W_e = (W_e + eta * (t1 + t2) * self.mask_f).clamp(p.w_min, p.w_max)                     * self.mask_f
            else:
                W_e = (W_e + eta * (t1 + t2)).clamp(p.w_min, p.w_max)
            self.itrace.copy_(itr + s)

        # ── three-factor consolidation (SynapseMatrix.apply_neuromodulation) ──
        lr = self.zero_lr if probing else self.lr
        lrM = (lr * (p.da_gain * (self.da - 1.0))).float().unsqueeze(1)
        W_e = (W_e + lrM * self.elig * dt_ms).clamp(p.w_min, p.w_max)
        if self.grows:                       # core: W * mask (off-mask tags stay)
            W_e = W_e * self.mask_f

        # ── phasic dopamine decay (BrainNet.step, plain NeuromodulatorState) ──
        self.da.copy_(1.0 + (self.da - 1.0) * float(np.exp(-dt_ms / p.tau_dopamine)))

        # ── homeostatic scaling (BrainNet.step) ──
        if homeo:
            rate_hz = self.fr / self.div_dt
            factor = (1.0 + p.homeo_eta * (p.target_rate_hz - rate_hz)
                      / self.div_target).clamp(0.9, 1.1)
            Wn = W_e * torch.gather(factor, 1, self.post)
            if self.grows:                   # core: (W * mask).clamp
                Wn = Wn * self.mask_f
            Wn = Wn.clamp(p.w_min, p.w_max)
            W_e = torch.where(self.homeo_on.unsqueeze(1), Wn, W_e)
        self.W_e.copy_(W_e)
        return s

    def _propagate(self, spike_f: torch.Tensor, W_e: torch.Tensor) -> torch.Tensor:
        """I_post[b, j] = sum_i spike_f[b, i] * W_b[i, j] (core: SynapseMatrix.propagate)."""
        N = self.N
        # grown networks: pruned and padding edges carry W = 0, as core's W
        # is 0 off the mask
        Wd = torch.gather(torch.cat([W_e, self.zero_col], 1), 1,
                          self.dense_idx).view(self.B, N, N)
        if self.exact:
            # the reference's own call, per network: torch.matmul(spike_f, W * mask)
            return torch.stack([torch.matmul(spike_f[b], Wd[b]) for b in range(self.B)])
        return torch.bmm(spike_f.unsqueeze(1), Wd).squeeze(1)

    def _check_step0(self, s: torch.Tensor):
        """core runs a growth-cone sweep (and, with prune_every=1, a prune) at
        step 0 whatever seek_interval is. Both are no-ops unless >= 2 neurons
        spike on the very first step or a built weight is below the prune
        threshold; refuse rather than silently differ."""
        if bool((s.sum(1) >= 2).any()):
            raise NotImplementedError("two or more spikes on step 0: core's step-0 growth "
                                      "sweep would form synapses")
        valid = torch.arange(self.E, device=self.dev).unsqueeze(0) < \
            torch.tensor(self.n_edges, device=self.dev).unsqueeze(1)
        if bool(((self.W_e < self.p.prune_threshold) & valid).any()):
            raise NotImplementedError("a weight below prune_threshold at step 0: core's "
                                      "step-0 prune would remove it")


    # ── structural plasticity (core.GrowthCone.sweep, batched) ──────
    # Runs eagerly between steps, on the [B, N, N] views of the state. Every
    # row-wise helper is core's own, applied to the stacked [B*N, N] rows (each
    # row is one presynaptic neuron of one network, so rows never interact).
    def _rows_of(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(self.B * self.N, *x.shape[2:])

    def _limit_in(self, pick, corr, room_in):
        """core.GrowthCone._limit_in per network: per target column, keep the
        room_in[post] most correlated picks."""
        if not bool(pick.any()):
            return pick
        B, N = self.B, self.N
        t = _top_k_per_row(pick.transpose(1, 2).reshape(B * N, N),
                           corr.transpose(1, 2).reshape(B * N, N),
                           room_in.reshape(B * N))
        return t.view(B, N, N).transpose(1, 2)

    def _corr(self) -> torch.Tensor:
        """core: z-scored spike trains, corr = h h^T / T, zero diagonal."""
        h = self.hist.float()                               # [B, N, T]
        mu = h.mean(dim=2, keepdim=True)
        std = h.std(dim=2, keepdim=True).clamp(min=1e-6)
        hn = (h - mu) / std
        if self.exact:                                      # the reference's own calls
            corr = torch.stack([torch.matmul(hn[b], hn[b].t()) / self.hist_T
                                for b in range(self.B)])
        else:
            corr = torch.bmm(hn, hn.transpose(1, 2)) / self.div_T
        corr.diagonal(dim1=1, dim2=2).zero_()
        return corr

    def _sweep(self, si: int):
        if any(snap is not None for snap in self.saved):
            raise NotImplementedError("growth sweep while a forked copy is outstanding")
        p, B, N = self.p, self.B, self.N
        self.n_sweeps += 1                                  # GrowthCone.step_count
        corr = self._corr()
        thr = self.seek_thr
        eye = self.eye
        W = self._dense(self.W_e)
        mask = self._dense(self.mask_f) > 0
        elig = self._dense(self.elig)

        def add(pick, w_floor=None):
            nonlocal W, mask
            w = corr * 0.1                                  # core: corr[pre, post] * 0.1
            if w_floor is not None:
                w = w.clamp(min=w_floor)
            W = torch.where(pick, w, W)
            mask = mask | pick
            return pick.sum(dim=(1, 2))

        def prune(min_out):
            nonlocal W, mask
            dead = (W < p.prune_threshold) & mask
            if min_out > 0:
                dead = dead & ~_floor_protected_dense(
                    self._rows_of(W), self._rows_of(mask), self._rows_of(dead),
                    min_out).view(B, N, N)
            mask = mask & ~dead
            W = torch.where(dead, torch.zeros_like(W), W)

        if p.degree_mode == 'floor':
            cone = self.cone
            cone.step_count = self.n_sweeps
            floor = cone.floor_target(N)
            out_limit = cone._out_limit()
            n_out, n_in = mask.float().sum(2), mask.float().sum(1)
            room_in = (p.max_synapses_in - n_in).clamp(min=0)
            # 1. floor top-ups (none at step 0). A network whose loop in core
            # stops early (nothing needed, or nothing added) would add nothing
            # in the extra rounds either, so running all networks to the last
            # round any of them needs is the same.
            if floor > 0 and si != 0 and p.floor_topups:
                for _ in range(16):
                    need = (floor - n_out).clamp(min=0)
                    if not bool((need > 0).any()):
                        break
                    open_ = (~mask) & (~eye) & (room_in > 0).unsqueeze(1) \
                        & (need > 0).unsqueeze(2)
                    pick = _top_k_per_row(self._rows_of(open_), self._rows_of(corr),
                                          need.reshape(B * N)).view(B, N, N)
                    pick = self._limit_in(pick, corr, room_in)
                    n_top = add(pick, w_floor=p.prune_threshold)
                    cone.synapses_topped_up += int(n_top.sum())
                    n_out, n_in = mask.float().sum(2), mask.float().sum(1)
                    room_in = (p.max_synapses_in - n_in).clamp(min=0)
                    if not bool((n_top > 0).any()):
                        break
                still = n_out < floor
                if bool(still.any()):
                    open_now = (~mask) & (~eye) & (room_in > 0).unsqueeze(1)
                    stuck = still & ~open_now.any(dim=2)
                    if bool(stuck.any()):
                        cone._warn_once('floor_in', f"{int(stuck.sum())} neuron(s) cannot "
                                        f"reach the out-degree floor {floor}: every "
                                        f"remaining target is at max_synapses_in="
                                        f"{p.max_synapses_in}.")
            # 2. growth above the correlation threshold, under the out limit
            cand = (corr > thr) & (~mask) & (~eye)
            if out_limit is not None:
                room_out = (out_limit - n_out).clamp(min=0)
                want = cand.sum(dim=2).float()
                cand = _top_k_per_row(self._rows_of(cand), self._rows_of(corr),
                                      room_out.reshape(B * N)).view(B, N, N)
                safety = p.max_synapses_per_neuron_safety
                if safety is not None and (p.max_out_degree is None
                                           or safety < p.max_out_degree):
                    hit = want > room_out
                    if bool(hit.any()):
                        cone.safety_limit_hits += 1
                        h = cone.safety_limit_hits
                        if h == 1 or h % 100 == 0:
                            core_logger.warning(
                                "RESOURCE LIMIT (not biology): growth cut off for %d "
                                "neuron(s) across %d network(s) at "
                                "max_synapses_per_neuron_safety=%d (sweep %d, %d sweeps "
                                "hit so far).", int(hit.sum()), int(hit.any(1).sum()),
                                safety, self.n_sweeps, h)
            cand = self._limit_in(cand, corr, room_in)
            add(cand)
            # 3. pruning (never below the floor only if floor_protects_pruning)
            if self.n_sweeps % self.prune_every == 0:
                prune(floor if p.floor_protects_pruning else 0)
        else:
            # legacy_cap: counts from before the sweep cap growth (soft cap),
            # w = float(corr) * 0.1 in Python floats, stored as float32
            n_out, n_in = mask.float().sum(2), mask.float().sum(1)
            cand = (corr > thr) & (~mask) & (~eye)
            cand = cand & ~(n_out >= p.max_synapses_out).unsqueeze(2) \
                & ~(n_in >= p.max_synapses_in).unsqueeze(1)
            W = torch.where(cand, (corr.double() * 0.1).float(), W)
            mask = mask | cand
            if self.n_sweeps % self.prune_every == 0:
                prune(0)

        self._repack(W, mask, elig)

    def _dense(self, x_e: torch.Tensor) -> torch.Tensor:
        """[B, N, N] view of per-edge values (0 off the edge list)."""
        return torch.gather(torch.cat([x_e, torch.zeros_like(x_e[:, :1])], 1), 1,
                            self.dense_idx).view(self.B, self.N, self.N)

    def _capacity(self, need: int) -> int:
        """Edge slots for `need` edges: 25% headroom (padding slots are computed
        every step), a multiple of 256, <= N*N."""
        return min(self.N * self.N, -(-(5 * max(need, 1)) // 1024) * 256)

    def _repack(self, W, mask, elig):
        """Rebuild every network's edge list after a sweep: the live synapses
        plus the pruned pairs whose eligibility is not exactly 0, in row-major
        pair order. Everything off the list is W = 0, elig = 0, as in core."""
        B, NN = self.B, self.N * self.N
        keep = (mask | (elig != 0)).view(B, NN)
        counts = keep.sum(1)
        need = int(counts.max())
        if need > self.E:                    # grow the buffers; graphs re-capture
            self.E = self._capacity(need)
            dev = self.dev
            self.pre = torch.zeros(B, self.E, dtype=torch.long, device=dev)
            self.post = torch.zeros_like(self.pre)
            self.W_e = torch.zeros(B, self.E, device=dev)
            self.elig = torch.zeros_like(self.W_e)
            self.mask_f = torch.zeros_like(self.W_e)
            # the captured graphs read the old buffers: re-capture, in a fresh
            # pool (the old graphs' pool cannot take new captures once freed)
            self.graphs = {}
            if self.use_graphs:
                self.pool = torch.cuda.graph_pool_handle()
            self.n_repacks_grown += 1
        E = self.E
        # stable sort puts each row's kept pairs first, in pair order
        order = torch.sort((~keep).to(torch.int32), dim=1, stable=True).indices[:, :E]
        valid = torch.arange(E, device=self.dev).unsqueeze(0) < counts.unsqueeze(1)
        zero = torch.zeros((), device=self.dev)
        take = lambda x: torch.where(valid, torch.gather(x.reshape(B, NN), 1, order), zero)
        self.pre.copy_(torch.where(valid, order // self.N, 0))
        self.post.copy_(torch.where(valid, order % self.N, 0))
        self.W_e.copy_(take(W))
        self.elig.copy_(take(elig))
        self.mask_f.copy_(take(mask.float()))
        rank = keep.long().cumsum(1) - 1
        self.dense_idx.copy_(torch.where(keep, rank, torch.full_like(rank, E)))


# ═════════════════════════════════════════════════════════════════
#  Public entry point
# ═════════════════════════════════════════════════════════════════

def _deterministic_cuda(device):
    """Switch on deterministic CUDA; returns the previous settings for _restore."""
    prev = (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:                                    # cuBLAS checks the variable lazily
        a = torch.ones(1, 2, 2, device=device)
        torch.bmm(a, a)
    except RuntimeError as e:
        _restore(prev)
        raise RuntimeError(
            "deterministic cuBLAS is unavailable in this process: CUDA matmuls ran "
            "before CUBLAS_WORKSPACE_CONFIG was set. Import bioneuron.pattern_gpu "
            "(or set CUBLAS_WORKSPACE_CONFIG=:4096:8) before any CUDA work, or pass "
            "deterministic=False.") from e
    return prev


def _restore(prev):
    torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev[2], prev[3]


def run_sessions_batched(specs: Sequence, device='cuda', exact: bool = False,
                         noise: Optional[str] = None, deterministic: bool = True,
                         graphs: bool = True, return_engine: bool = False, **kw):
    """
    Run `pattern_battery.run_session` for every spec as one batched simulation.

    specs   [(condition, seed)] or [(condition, seed, extra_kw)]; `kw` is shared
            run_session kwargs. Every session must issue the same sequence of
            calls (same task, n_trials, block schedule, diagnostics) — mixed
            conditions and seeds are fine.
    device  'cuda' (default) or 'cpu'.
    exact   CPU only: reproduce run_session bit for bit (validation mode).
    noise   'philox' (GPU default: one CUDA generator per network, seeded from
            the session seed, so conditions at one seed share noise as on the
            CPU) or 'cpu' (the reference's CPU stream, copied to the device).
    graphs  GPU: replay each step variant as a captured CUDA graph (default)
            rather than launching its ~70 kernels one by one. Same results.
    Returns the list of session records, in spec order (and the engine if
    return_engine).
    """
    if kw.get('keep_model'):
        raise NotImplementedError("keep_model is not available from the batched engine")
    if 'device' in kw or 'loop_factory' in kw:
        raise TypeError("pass `device` to run_sessions_batched itself, not as a session kwarg")
    dev = torch.device(device)
    specs = [tuple(s) for s in specs]
    if not specs:
        return []
    prev = _deterministic_cuda(dev) if dev.type == 'cuda' and deterministic else None
    try:
        return _run_batched(specs, dev, exact, noise, graphs, return_engine, kw)
    finally:
        if prev is not None:
            _restore(prev)


def _run_batched(specs, dev, exact, noise, graphs, return_engine, kw):
    B = len(specs)
    eng = _Engine(B, dev, exact=exact, noise=noise, graphs=graphs)
    out: List[Optional[dict]] = [None] * B
    errs: List[Optional[BaseException]] = [None] * B
    threads = []
    for b, spec in enumerate(specs):
        cond, seed = spec[0], int(spec[1])
        extra = dict(spec[2]) if len(spec) > 2 else {}
        registered = threading.Event()

        def factory(brain, layout, _b=b, _ev=registered, _seed=seed, **lkw):
            proxy = eng.register(_b, brain, layout, dict(lkw, _seed=_seed))
            _ev.set()
            return proxy

        def work(_b=b, _cond=cond, _seed=seed, _extra=extra, _f=factory):
            exc = None
            try:
                out[_b] = pb.run_session(_cond, seed=_seed, device=torch.device('cpu'),
                                         loop_factory=_f, **dict(kw, **_extra))
            except BaseException as e:            # noqa: BLE001 — re-raised below
                exc = e
                errs[_b] = e
            finally:
                eng.session_done(_b, exc)

        th = threading.Thread(target=work, name=f"pattern-gpu-{b}", daemon=True)
        th.start()
        threads.append(th)
        # Sessions build one at a time: build_pattern_net reseeds and draws from
        # the GLOBAL torch RNG, and the engine records that state for the
        # session's noise stream at registration.
        while not registered.wait(0.05):
            if not th.is_alive():
                break
    eng.serve()                      # all batched work runs here, in this thread
    for th in threads:
        th.join()
    # the root cause (the other sessions only report "failed in another session")
    if eng.error is not None:
        raise eng.error
    first = next((e for e in errs if e is not None), None)
    if first is not None:
        raise first
    return (out, eng) if return_engine else out
