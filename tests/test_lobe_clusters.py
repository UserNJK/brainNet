"""
Tests for the structured-recurrence (clustered lobe) pieces registered in
docs/passkey/clusters/PLAN.md: the `clusters` option of src/lobe.py (config, the separate-RNG
partition, the cluster wiring, describe), write_currents / run_silent on Lobe and BatchedLobe
(src/lobe_gpu.py), --calib-nocross (lobe.bisect_scale_scan) and the cluster-memory probe /
gate options of src/run_passkey.py.

Run directly (`python tests/test_lobe_clusters.py`) or with pytest. All of it is CPU only except the
real-GPU gate test; a test that cannot run says so (SKIP, counted separately from PASS), and
`--require-gpu` (or REQUIRE_GPU=1) makes a skip a failure.
"""
import os, sys, io, json, hashlib, tempfile, contextlib, dataclasses

import pytest
import numpy as np
import torch
from lobe import Lobe, LobeConfig, VARIANTS, build_lobe, cluster_partition, bisect_scale_scan
from lobe_gpu import BatchedLobe
import run_passkey as rp


class Skipped(Exception):
    """A test that could not run here (e.g. no CUDA): reported as SKIP, never as PASS."""


def _skip(why):
    if 'pytest' in sys.modules:
        sys.modules['pytest'].skip(why)
    raise Skipped(why)


SMALL = dict(n_channels=8, n_res=60, k_in=6, k_res=6)            # 16 sensory, 48 E + 12 I
FULL = dict(clu_J=4.0, weight_scale=1.3, rec_scale=2.0)           # default size: 128 sensory, 240 E + 60 I


def _build(**kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_lobe(LobeConfig(**kw))


def _lobe(**kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return Lobe(LobeConfig(**kw))


def _digest(brain):
    """sha256 of W, the mask, the inhibitory flags, the stp_mask and the torch / numpy global RNG
    states, w_max, the synapse count, and the sum and sum of squares of the initial V (float64).

    V is summarised, not hashed: it is V_rest + 2 * torch.randn(N), and CPU randn's vectorised
    Box-Muller (log / cos) differs by up to ~1e-6 in the last bits between SIMD paths (AVX2 vs
    AVX-512 vs ATEN_CPU_CAPABILITY=default) from the same generator state. A different draw would
    move the V sum by ~2 * sqrt(N), four orders of magnitude above that."""
    h = hashlib.sha256()
    syn, pop = brain.synapses, brain.population
    for t in (syn.W, syn.mask, pop.is_inhibitory):
        h.update(t.numpy().tobytes())
    if getattr(syn, 'stp_mask', None) is not None:
        h.update(syn.stp_mask.numpy().tobytes())
    h.update(torch.get_rng_state().numpy().tobytes())
    h.update(np.random.get_state()[1].tobytes())
    V = pop.V.double()
    return (h.hexdigest(), float(brain.params.w_max), int(syn.mask.sum()),
            float(V.sum()), float((V * V).sum()))


# ── 1. clusters = 0 is today's lobe, bit for bit ─────────────────────────────

# Digests (see _digest) of the build as src/lobe.py made it BEFORE clusters existed (HEAD 3efeba9).
# The first pins hashed V's raw bytes as well, which tied them to the CPU's SIMD path (they held on
# AVX2, not on CI's AVX-512 runners); these were regenerated on an AVX2 machine where the old
# full-byte pins still held, so they describe the same build.
# They pin numpy's PCG64 streams (Generator.choice / random / uniform); if a numpy upgrade ever
# changes those streams, this test fails and the pins must be regenerated from the old code, while
# test_clusters_draw_nothing_from_the_main_rng below still checks the property itself.
LEGACY = {
    'default': (dict(),
                '6f2e5b55546f2cd43e7b62f220f541c4a758b13db0beeb3f061bf0a487435219', 2.0, 6668,
                -29895.790672302246, 2089878.9263889294),
    'small_stp_res': (dict(**SMALL, weight_scale=1.3, rec_scale=3.0, seed=2, **VARIANTS['STP_RES']),
                      '129604c4bbdbf0780255e260a8ce52e006fac3f62d05bd7ffda3a6290173f361', 7.800000000000001, 704,
                      -5322.169731140137, 372973.61560023885),
    'kwta_k8': (dict(code='kwta', k_active=8, bias=0.15, gain=3.0, sel_bias=3.0, weight_scale=1.112, seed=0),
                '94e4aa4bca5f2cd1b67d7142a054597f947c3f6022c6d327557a76a0948fae42', 2.224, 6668,
                -29895.790672302246, 2089878.9263889294),
}


def test_clusters_zero_build_is_identical_to_the_pre_cluster_build():
    for name, (kw, dig, w_max, n_syn, v_sum, v_sq) in LEGACY.items():
        for extra in ({}, dict(clusters=0, clu_p=0.9, clu_J=7.0, in_sel=0.2)):   # the other fields are inert
            got = _digest(_build(**kw, **extra))
            ok = (got[:3] == (dig, w_max, n_syn) and abs(got[3] - v_sum) < 0.05
                  and abs(got[4] - v_sq) < 1e-6 * abs(v_sq))
            assert ok, f"{name} {extra}: the clusters = 0 build changed: {got}"
    assert 'cluster' not in _lobe().describe() and not hasattr(_build(), 'cluster_info')


def test_clusters_draw_nothing_from_the_main_rng():
    """The property behind the digests, independent of numpy's stream layout: with clusters = C the
    inhibitory assignment, the random sensory input of inhibitory neurons, the random recurrent wiring
    and the global RNG states are exactly the clusters = 0 lobe's of the same seed; only the sensory
    input of E neurons and the in-cluster E->E block differ."""
    for C in (8, 16):
        b0, bc = _build(seed=3, **FULL), _build(seed=3, clusters=C, **FULL)
        assert torch.equal(b0.population.is_inhibitory, bc.population.is_inhibitory)
        assert torch.equal(b0.population.V, bc.population.V)
        ns = 128
        inh = b0.population.is_inhibitory.numpy()
        exc_cl, grp = cluster_partition(LobeConfig(seed=3, **FULL), C)
        changed = torch.zeros(428, 428, dtype=torch.bool)
        changed[:ns, ns:][:, torch.as_tensor(~inh[ns:])] = True              # sensory -> E columns
        for g in range(C):
            m = ns + np.where(exc_cl == g)[0]
            changed[np.ix_(m, m)] = True                                    # the in-cluster E->E block
        same = ~changed
        assert torch.equal(b0.synapses.mask[same], bc.synapses.mask[same])
        assert torch.equal(b0.synapses.W[same], bc.synapses.W[same]), f"C={C}: an unchanged synapse moved"
        assert not torch.equal(b0.synapses.mask[changed], bc.synapses.mask[changed])
    # and the global generators end where the clusters = 0 build leaves them (BrainNet seeds them)
    _build(seed=3, **FULL); t0, n0 = torch.get_rng_state(), np.random.get_state()[1].copy()
    _build(seed=3, clusters=8, **FULL); t1, n1 = torch.get_rng_state(), np.random.get_state()[1].copy()
    assert torch.equal(t0, t1) and np.array_equal(n0, n1), "the cluster draws touched the global RNGs"


def test_config_validation():
    ok = LobeConfig(clusters=8)
    assert (ok.clusters, ok.clu_p, ok.clu_J, ok.in_sel) == (8, 0.4, 1.0, 0.9) and ok.n_exc == 240
    assert LobeConfig().clusters == 0 and LobeConfig(clusters=16).clusters == 16
    bad = [dict(clusters=7), dict(clusters=1), dict(clusters=-8), dict(clusters=8.0), dict(clusters=True),
           dict(clusters=32),                                 # divides 128 but not the 240 E neurons
           dict(clusters=7, n_res=100),                       # 80 E neurons are not divisible by 7
           dict(clusters=16, n_channels=60),                  # 120 sensory neurons are not divisible by 16
           dict(in_sel=1.1), dict(in_sel=-0.1), dict(clu_p=1.5), dict(clu_p=-0.2), dict(clu_J=-1.0),
           dict(clu_J=float('nan')), dict(in_sel=float('nan'))]
    for kw in bad:
        try:
            LobeConfig(**kw)
        except ValueError:
            continue
        raise AssertionError(f"{kw} should be refused")
    for C in (2, 4, 8, 16):
        LobeConfig(clusters=C)                               # all divide 240 and 128
    try:
        cluster_partition(LobeConfig(), 7)
    except ValueError:
        pass
    else:
        raise AssertionError("cluster_partition must refuse a C that does not divide")


# ── 2. the partition ─────────────────────────────────────────────────────────

def test_cluster_partition_is_balanced_deterministic_and_independent():
    cfg = LobeConfig(seed=5)
    inh = _build(seed=5).population.is_inhibitory.numpy()[128:]
    for C in (2, 8, 16):
        ec, sg = cluster_partition(cfg, C)
        assert ec.shape == (300,) and sg.shape == (128,)
        assert np.array_equal(ec < 0, inh), "inhibitory neurons are -1 and only they"
        assert np.array_equal(np.bincount(ec[ec >= 0], minlength=C), np.full(C, 240 // C))
        assert np.array_equal(np.bincount(sg, minlength=C), np.full(C, 128 // C))
        ec2, sg2 = cluster_partition(cfg, C)
        assert np.array_equal(ec, ec2) and np.array_equal(sg, sg2), "not deterministic"
    # the partition is a function of (seed, C, n_res, inhibitory assignment, n_sensory) only
    t0, n0 = torch.get_rng_state(), np.random.get_state()[1].copy()
    ref = cluster_partition(cfg, 16)
    for other in (dict(k_in=3, k_res=20, w_in=0.1, weight_scale=9.0, rec_scale=3.0, bias=5.0,
                       gain=1.0, stp=True, stdp=True, clusters=16, clu_J=9.0, clu_p=0.1, in_sel=0.3),
                  dict(clusters=0), dict(clusters=8)):
        got = cluster_partition(dataclasses.replace(cfg, **other), 16)
        assert all(np.array_equal(a, b) for a, b in zip(ref, got)), other
    assert torch.equal(t0, torch.get_rng_state()) and np.array_equal(n0, np.random.get_state()[1]), \
        "cluster_partition touched a global RNG"
    # it moves with the seed, and the clusters = 0 control's groups ARE the clusters = 16 lobe's
    assert not np.array_equal(ref[0], cluster_partition(LobeConfig(seed=6), 16)[0])
    assert not np.array_equal(ref[1], cluster_partition(LobeConfig(seed=6), 16)[1])
    b16 = _build(seed=5, clusters=16)
    assert np.array_equal(b16.cluster_info['exc_cluster'], ref[0])
    assert np.array_equal(b16.cluster_info['sens_group'], ref[1])
    # it uses n_res and the inhibitory assignment: another size is another partition
    assert cluster_partition(LobeConfig(seed=5, n_res=320), 16)[0].shape == (320,)


# ── 3. the wiring ────────────────────────────────────────────────────────────

def _blocks(b, C, seed):
    """(W, mask, E-neuron global indices by cluster, sensory indices by group) of a built lobe."""
    ec, sg = cluster_partition(LobeConfig(seed=seed), C)
    e_by = [128 + np.where(ec == g)[0] for g in range(C)]
    s_by = [np.where(sg == g)[0] for g in range(C)]
    return b.synapses.W.numpy(), b.synapses.mask.numpy(), e_by, s_by, ec, sg


def test_within_cluster_synapses_density_and_weights():
    """In-cluster E->E density is clu_p (on top of the sparse random wiring) and their weights are
    clu_J * w_res_e * rec_scale * weight_scale * U(0.7, 1.3), the heterogeneity of every other synapse.
    clu_J = 4 makes the two weight populations disjoint (random E->E: 0.182-0.338, cluster: 0.728-1.352
    at weight_scale 1.3, rec_scale 2), so they can be told apart by weight."""
    C, J, ws, rec = 8, 4.0, 1.3, 2.0
    lo, hi = 0.7 * J * 0.1 * rec * ws, 1.3 * J * 0.1 * rec * ws
    rnd_hi = 1.3 * 0.1 * rec * ws
    assert rnd_hi < lo
    n_cl = n_pair = n_drawn = 0
    ws_all = []
    for seed in (0, 1, 2):
        b = _build(seed=seed, clusters=C, **FULL)
        W, M, e_by, _, ec, _ = _blocks(b, C, seed)
        info = b.cluster_info
        got = 0
        for m in e_by:
            sub, msk = W[np.ix_(m, m)], M[np.ix_(m, m)]
            assert not msk.diagonal().any(), "a self-synapse"
            cl = msk & (sub > 0.5)
            ws_all.append(sub[cl])
            got += int(cl.sum())
            assert (sub[msk & ~cl] <= rnd_hi * (1 + 1e-5)).all()
            n_pair += len(m) * (len(m) - 1)
        n_cl += got
        n_drawn += info['within_cluster_drawn']
        assert got == info['within_cluster_drawn'], "every drawn pair must hold a cluster-weight synapse"
        assert info['within_cluster_pairs'] == len(e_by) * 30 * 29
        # E->E synapses between clusters are untouched: random-range weights only
        E = np.where(ec >= 0)[0] + 128
        ee = W[np.ix_(E, E)] * M[np.ix_(E, E)]
        cross = ec[E - 128][:, None] != ec[E - 128][None, :]
        assert (ee[cross] <= rnd_hi * (1 + 1e-5)).all()
    w = np.concatenate(ws_all)
    assert w.min() >= lo * (1 - 1e-5) and w.max() <= hi * (1 + 1e-5), (w.min(), w.max(), lo, hi)
    assert abs(w.mean() / (J * 0.1 * rec * ws) - 1) < 0.02, w.mean()
    assert abs(n_drawn / n_pair - 0.4) < 0.015, n_drawn / n_pair          # the drawn density is clu_p
    assert n_cl == n_drawn
    # the merge rule: a pair that was already wired keeps ONE synapse, the larger weight
    b = _build(seed=0, clusters=C, **FULL)
    assert b.cluster_info['within_cluster_merged_with_random'] > 0, "need an overlap to test the rule"
    plain = _build(seed=0, **FULL)
    ec, _ = cluster_partition(LobeConfig(seed=0), C)
    n_checked = 0
    for g in range(C):
        m = 128 + np.where(ec == g)[0]
        old = plain.synapses.mask.numpy()[np.ix_(m, m)]
        new = b.synapses.W.numpy()[np.ix_(m, m)]
        was = plain.synapses.W.numpy()[np.ix_(m, m)]
        assert (new[old] >= was[old] - 1e-7).all(), "a cluster synapse lowered a random one"
        n_checked += int(old.sum())
    assert n_checked > 0
    # a smaller J than the heterogeneity range: merged pairs may keep the random weight (the larger)
    b1 = _build(seed=0, clusters=C, clu_J=1.0)
    p1 = _build(seed=0)
    for g in range(C):
        m = 128 + np.where(ec == g)[0]
        o = p1.synapses.mask.numpy()[np.ix_(m, m)]
        assert (b1.synapses.W.numpy()[np.ix_(m, m)][o] >= p1.synapses.W.numpy()[np.ix_(m, m)][o] - 1e-7).all()
    # clu_J = 0 or clu_p = 0 adds no synapse at all
    for kw in (dict(clu_J=0.0), dict(clu_p=0.0)):
        z = _build(seed=0, clusters=C, **kw)
        for g in range(C):
            m = 128 + np.where(ec == g)[0]
            assert np.array_equal(z.synapses.mask.numpy()[np.ix_(m, m)], p1.synapses.mask.numpy()[np.ix_(m, m)])


def test_sensory_input_selectivity():
    """E neurons take in_sel of their sensory fan-in from their own group; p_own is capped at 1 (C = 16),
    which lowers the realised fan-in; inhibitory neurons keep the random sensory input, synapse for synapse."""
    ns = 128
    for C, p_own, p_other, fan in ((8, 0.675, 1.2 / 112, 12.0), (16, 1.0, 1.2 / 120, 9.2)):
        own_n, oth_n, n_w = [], [], 0
        for seed in (0, 1, 2):
            L = _lobe(seed=seed, clusters=C, **FULL)
            W, M, e_by, s_by, ec, sg = _blocks(L.brain, C, seed)
            o, x = [], []
            for g in range(C):
                for e in e_by[g]:
                    col = M[:ns, e]
                    o.append(int(col[s_by[g]].sum())); x.append(int(col.sum()) - o[-1])
                    w = W[:ns, e][col]                       # w_in * weight_scale * U(0.7, 1.3)
                    assert (w >= 0.7 * 0.25 * 1.3 * (1 - 1e-5)).all() and (w <= 1.3 * 0.25 * 1.3 * (1 + 1e-5)).all()
                    n_w += len(w)
            own_n += o; oth_n += x
            info = L.describe()['cluster']                   # the realised fan-in is recorded
            assert abs(info['p_own'] - p_own) < 1e-12 and abs(info['p_other'] - p_other) < 1e-12
            assert info['p_own_capped'] is (C == 16)
            assert abs(info['sensory_fanin_exc_own_mean'] - np.mean(o)) < 1e-9
            assert abs(info['sensory_fanin_exc_mean'] - (np.mean(o) + np.mean(x))) < 1e-9
            assert abs(info['sensory_fanin_inh_mean'] - 12.0) < 1.0
        own_n, oth_n = np.array(own_n), np.array(oth_n)
        assert n_w > 5000
        assert abs(own_n.mean() - (128 // C) * p_own) < 0.35, (C, own_n.mean())
        assert abs(oth_n.mean() - (128 - 128 // C) * p_other) < 0.15, (C, oth_n.mean())
        assert abs(own_n.mean() + oth_n.mean() - fan) < 0.45, (C, own_n.mean() + oth_n.mean())
        assert abs(own_n.sum() / (own_n.sum() + oth_n.sum()) - (0.9 if C == 8 else 8 / 9.2)) < 0.02
        if C == 16:
            assert (own_n == 8).all(), "p_own = 1: every E neuron takes ALL of its group"
    # another in_sel: the own share follows it
    own = oth = 0
    for seed in (0, 1):
        b = _build(seed=seed, clusters=8, in_sel=0.5, **FULL)
        W, M, e_by, s_by, _, _ = _blocks(b, 8, seed)
        for g in range(8):
            for e in e_by[g]:
                a = int(M[:ns, e][s_by[g]].sum()); own += a; oth += int(M[:ns, e].sum()) - a
    assert abs(own / (own + oth) - 0.5) < 0.03, own / (own + oth)
    b = _build(seed=0, clusters=8, in_sel=1.0, **FULL)                    # in_sel = 1: no outside input
    W, M, e_by, s_by, _, _ = _blocks(b, 8, 0)
    assert all(M[:ns, e].sum() == M[:ns, e][s_by[g]].sum() for g in range(8) for e in e_by[g])
    # inhibitory sensory input: identical to the random reservoir's of the same seed (so, a fortiori,
    # unchanged in distribution), ~k_in per neuron
    p0, pc = _build(seed=1, **FULL), _build(seed=1, clusters=8, **FULL)
    inh = np.where(p0.population.is_inhibitory.numpy())[0]
    assert np.array_equal(p0.synapses.W.numpy()[:ns, inh], pc.synapses.W.numpy()[:ns, inh])
    assert np.array_equal(p0.synapses.mask.numpy()[:ns, inh], pc.synapses.mask.numpy()[:ns, inh])
    assert abs(pc.synapses.mask.numpy()[:ns, inh].sum(0).mean() - 12.0) < 1.0


def test_stp_mask_covers_the_new_synapses_and_w_max_holds_the_largest_weight():
    ns = 128
    for name in ('STP_RES', 'FROZEN', 'STP'):
        b = _build(seed=0, clusters=8, **FULL, **VARIANTS[name])
        m = getattr(b.synapses, 'stp_mask', None)
        if name == 'STP_RES':
            assert m is not None and not m[:ns].any() and m[ns:].all(), "reservoir axons (cluster synapses too)"
            pre = np.where(b.synapses.mask.numpy())[0]
            ec, _ = cluster_partition(LobeConfig(seed=0), 8)
            W, M = b.synapses.W.numpy(), b.synapses.mask.numpy()
            for g in range(8):
                mm = ns + np.where(ec == g)[0]
                ii, jj = np.where(M[np.ix_(mm, mm)] & (W[np.ix_(mm, mm)] > 0.5))
                assert len(ii) > 0 and m[mm[ii]].all()
        else:
            assert m is None, f"{name}: stp_mask must stay unset"
    # w_max: the formula is unchanged until a cluster synapse could exceed it (clu_J > 15)
    for C, J, rec in ((0, 4.0, 2.0), (8, 4.0, 2.0), (8, 8.0, 5.0), (8, 15.0, 1.0)):
        b = _build(seed=0, clusters=C, clu_J=J, weight_scale=1.3, rec_scale=rec)
        assert b.params.w_max == 2.0 * 1.3 * max(1.0, rec), (C, J, rec)
        assert float(b.synapses.W.max()) <= b.params.w_max
    b = _build(seed=0, clusters=8, clu_J=40.0, weight_scale=1.3, rec_scale=2.0)
    assert b.params.w_max >= 1.3 * 40.0 * 0.1 * 2.0 * 1.3 and float(b.synapses.W.max()) <= b.params.w_max
    assert float(b.synapses.W.max()) > 2.0 * 1.3 * 2.0, "the case must exceed the old bound to mean anything"


# ── 4. raw-current writes and silent runs: batch-1 CPU parity ────────────────

PING_AMP = 20.0


def _scripted(cfg_kw, C=4):
    """(cfg, I_bg, I_stim, steps) of a small scripted episode on a clustered lobe."""
    cfg = LobeConfig(**SMALL, clusters=C, clu_J=4.0, seed=2, **cfg_kw)
    _, grp = cluster_partition(cfg, C)
    bg = np.full(cfg.n_sensory, 0.3, np.float32)
    st = bg.copy(); st[grp == 1] = 40.0
    return cfg, bg, st


def test_write_currents_and_run_silent_batch_of_one_reproduce_lobe_spike_for_spike():
    for name, kw in (('FROZEN', dict(weight_scale=4.0)),
                     ('STP_RES', dict(weight_scale=4.0, rec_scale=3.0))):
        cfg, bg, st = _scripted({**kw, **VARIANTS[name]})
        with contextlib.redirect_stdout(io.StringIO()):
            tmpl = Lobe(cfg)
        ref = tmpl._copy(); torch.manual_seed(7)
        r = [ref.write_currents(bg, 40, record=True), ref.write_currents(st, 40, record=True),
             ref.run_silent(100, record=True)]
        assert ref.write_currents(bg, 5) is None and ref.run_silent(5) is None       # record off: nothing returned
        rp_ = ref.read_ping(PING_AMP, 40)
        r += [ref.run_silent(20, record=True), rp_]
        for stim in (st[None], st):                                                  # [1, ns] and shared / [ns]
            bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(7)
            b = [bl.write_currents(bg, 40, record=True), bl.write_currents(stim, 40, record=True),
                 bl.run_silent(100, record=True)]
            assert bl.write_currents(bg, 5) is None and bl.run_silent(5) is None
            pg = bl.read_ping(PING_AMP, 40)
            b += [bl.run_silent(20, record=True), pg]
            for i, (x, y) in enumerate(zip(r, b)):
                assert np.array_equal(x, y.numpy()[0]), f"{name}: stage {i} differs"
            pop = ref.brain.population
            for k in ('V', 'g_e', 'g_i', 'w_adapt', 'ref_count'):
                assert torch.equal(getattr(pop, k), getattr(bl, k)[0]), f"{name}: {k} differs"
            if name == 'STP_RES':
                assert torch.equal(ref.brain.synapses.stp_u, bl.stp_u[0]) and torch.equal(
                    ref.brain.synapses.stp_x, bl.stp_x[0])
        tot = sum(float(x.sum()) for x in r)
        assert r[1].sum() > 20 and r[2].sum() > 0 and r[4].sum() > 0 and tot > 100, \
            f"{name}: the stimulus, silence or ping did nothing: test is vacuous ({[x.sum() for x in r]})"
        assert not np.array_equal(r[1], r[0]), "the stimulus changed nothing"
        if name == 'STP_RES':
            assert float(ref.brain.synapses.stp_u.max()) > 0.25, "u never moved: STP is not exercised"


def test_write_currents_rows_are_independent_and_validated():
    cfg, bg, _ = _scripted(dict(weight_scale=4.0, noise_std=0.0, **VARIANTS['STP_RES'], rec_scale=3.0))
    _, grp = cluster_partition(cfg, 4)
    I = np.stack([np.where(grp == g, 40.0, 0.3).astype(np.float32) for g in (0, 1, 2)])
    with contextlib.redirect_stdout(io.StringIO()):
        tmpl = Lobe(cfg)
    together = BatchedLobe(tmpl, batch=3, device='cpu')
    ct = together.write_currents(I, 40, record=True).numpy()
    st = together.run_silent(60, record=True).numpy()
    for i in range(3):
        alone = BatchedLobe(tmpl, batch=1, device='cpu')
        assert np.array_equal(ct[i], alone.write_currents(I[i], 40, record=True).numpy()[0]), i
        assert np.array_equal(st[i], alone.run_silent(60, record=True).numpy()[0]), i
    assert not np.array_equal(ct[0], ct[1]), "different stimulus groups gave identical output"
    # a shared [ns] current equals the same current stacked, under the same engine seed
    a = BatchedLobe(tmpl, batch=3, device='cpu', seed=4).write_currents(bg, 30, record=True)
    b = BatchedLobe(tmpl, batch=3, device='cpu', seed=4).write_currents(np.tile(bg, (3, 1)), 30, record=True)
    assert torch.equal(a, b)
    for bad in (np.zeros(5), np.zeros((2, 16)), np.zeros((3, 17)), np.zeros((3, 3, 16))):
        for obj in (together, tmpl):
            try:
                obj.write_currents(bad, 5)
            except ValueError:
                continue
            raise AssertionError(f"{type(obj).__name__}: shape {np.shape(bad)} should be refused")


# ── 5. --calib-nocross ────────────────────────────────────────────────────────

def _no_crossing(v):
    """Always above a 3 Hz target; lowest near v = 9.2. The ends differ (7.7 and 7.3 Hz): 'end' returns
    256, the closest point of the scan grid (0.25 ... 256, 9 points) to the minimum is 8."""
    return 5.0 + 0.1 * (np.log2(v) - 3.2) ** 2


def _two_roots(v):
    x = np.log2(v)
    return 3.0 + (x - 0.9) * (x - 3.6) * 0.5


def test_calib_nocross_closest_takes_the_scanned_point_with_the_closest_rate():
    s_end, ok, rec = bisect_scale_scan(_no_crossing, 3.0, 0.25, 256.0)
    assert (s_end, ok) == (256.0, False) and rec['crossings'] == [] and rec['chosen'] is None
    assert 'nocross' not in rec and 'nocross_point' not in rec, "the default record must be what it was"
    assert bisect_scale_scan(_no_crossing, 3.0, 0.25, 256.0, nocross='end')[2] == rec
    s, ok, rec = bisect_scale_scan(_no_crossing, 3.0, 0.25, 256.0, nocross='closest')
    assert ok is False and rec['bracketed'] is False and rec['chosen'] is None
    assert abs(s - 8.0) < 1e-9 and rec['returned_scale'] == s and rec['nocross'] == 'closest'
    k = int(np.argmin([abs(r - 3.0) for r in rec['rates']]))
    assert rec['scales'][k] == s and rec['nocross_point'] == dict(
        scale=s, rate_hz=rec['rates'][k], abs_err_hz=abs(rec['rates'][k] - 3.0))
    # the closest point can be an END (then it equals the old answer), and ties go to the lower scale
    s2, ok2, _ = bisect_scale_scan(lambda v: 10.0 + 0.0 * v, 3.0, 0.25, 256.0, nocross='closest')
    assert (s2, ok2) == (0.25, False)
    s3, _, r3 = bisect_scale_scan(lambda v: 1.0 + 0.5 * np.log2(v), 99.0, 0.25, 256.0, nocross='closest')
    assert s3 == 256.0 and r3['nocross_point']['scale'] == 256.0
    # with a crossing the option changes nothing but the record's flag
    a = bisect_scale_scan(_two_roots, 3.0, 0.25, 256.0, iters=30)
    c = bisect_scale_scan(_two_roots, 3.0, 0.25, 256.0, iters=30, nocross='closest')
    assert a[:2] == c[:2] and a[1] is True and c[2]['nocross'] == 'closest' and 'nocross_point' not in c[2]
    try:
        bisect_scale_scan(_no_crossing, 3.0, 0.25, 256.0, nocross='nearest')
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown nocross rule must be refused")
    # and through run_passkey._gpu_calibrate (the rate is stubbed)
    saved = rp._gpu_rate
    stp_res = LobeConfig(**SMALL, **VARIANTS['STP_RES'])
    try:
        rp._gpu_rate = lambda cfg, Zc, mu, sd: float(_no_crossing(cfg.rec_scale))
        assert rp._gpu_calibrate(stp_res, None, None, None, 3.0, scan=True)[:2] == (256.0, False)
        s, ok, rec = rp._gpu_calibrate(stp_res, None, None, None, 3.0, scan=True, nocross='closest')
        assert (round(s, 9), ok) == (8.0, False) and rec['nocross_point']['scale'] == s
        line = rp._scan_line('STP_RES', rec)
        assert 'closest scanned point 8.000' in line and 'no crossing' in line
        assert 'closest end' in rp._scan_line('STP_RES', rp._gpu_calibrate(
            stp_res, None, None, None, 3.0, scan=True)[2])
    finally:
        rp._gpu_rate = saved


# ── 6. the cluster-memory probe ───────────────────────────────────────────────

@pytest.mark.slow
def test_cluster_probe_windows_rates_and_split_match_a_scripted_lobe_run():
    """Without membrane noise an episode is deterministic, so the probe's accounting can be checked against
    the same episode scripted by hand on a Lobe: the baseline / stimulus / last-window rates, the silence
    trace, the u at ping onset and the stimulated-vs-other ping response."""
    C, E = 4, 16
    cfg = LobeConfig(**SMALL, clusters=C, clu_J=4.0, seed=2, noise_std=0.0, bias=17.0, weight_scale=4.0,
                     rec_scale=3.0, **VARIANTS['STP_RES'])
    labels = np.arange(E) % C
    sp = dict(train=np.arange(0, 8), val=np.arange(8, 12), test=np.arange(12, 16))
    delay, base_ms, stim_ms, ping_ms, amp, cur = 0.6, 10.0, 20.0, 10.0, 6.0, 40.0
    with contextlib.redirect_stdout(io.StringIO()):
        tmpl = Lobe(cfg)
        out = rp._gpu_cluster_probe(cfg, None, None, labels, sp, [delay], C, cur, stim_ms, amp,
                                    ping_ms, base_ms, batch=8, seed=3, template=tmpl, device='cpu')
    got = out[str(delay)]
    ec, grp = cluster_partition(cfg, C)
    exc = ec >= 0
    n_exc = int(exc.sum())
    nb, ns_, np_, nsil = 20, 40, 20, 1200
    nlast = 1000                                              # min(500 ms, 600 ms) = 500 ms
    base, stim, last, ping_own, ping_oth, u_own, u_oth = [], [], [], [], [], [], []
    trace = []
    for c in range(C):
        L = tmpl._copy()
        bg = np.full(cfg.n_sensory, cfg.bias, np.float32)
        st = np.where(grp == c, np.float32(cur), bg).astype(np.float32)
        base.append(float(L.write_currents(bg, nb, record=True)[exc].sum()))
        stim.append(float(L.write_currents(st, ns_, record=True)[exc].sum()))
        bins = [200] + [200] * 5                              # 200 first, then the last 1000 in 100 ms bins
        tr = [float(L.run_silent(m, record=True)[exc].sum()) for m in bins]
        trace.append(tr)
        u = L.brain.synapses.stp_u[cfg.n_sensory:].numpy().astype(np.float32)
        pg = L.read_ping(amp, np_)
        own = ec == c
        ping_own.append(float(pg[own].mean())); ping_oth.append(float(pg[exc & ~own].mean()))
        u_own.append(float(u[own].mean())); u_oth.append(float(u[exc & ~own].mean()))
    trace = np.array(trace)
    rate = lambda cnt, n: float(np.mean(cnt) / (n_exc * n * cfg.dt))
    assert abs(got['rates_hz']['baseline'] - rate(base, nb)) < 1e-9
    assert abs(got['rates_hz']['stimulus'] - rate(stim, ns_)) < 1e-9
    assert abs(got['rates_hz']['silence_last'] - rate(trace[:, 1:].sum(1), nlast)) < 1e-9
    assert got['rates_hz']['silence_last_ms'] == 500.0 and got['rates_hz']['baseline_ms'] == 10.0
    tr = got['rates_hz']['silence_trace']
    assert tr['t_end_ms'] == [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    assert np.allclose(tr['rate_hz'], [rate(trace[:, k], 200) for k in range(6)], atol=1e-9)
    assert abs(got['rates_hz']['silence_over_baseline'] - rate(trace[:, 1:].sum(1), nlast) / rate(base, nb)) < 1e-9
    pr = got['ping_response']
    assert pr['defined_by'].startswith('wired')
    assert abs(pr['stimulated_spikes_per_neuron'] - np.mean(ping_own)) < 1e-9
    assert abs(pr['other_spikes_per_neuron'] - np.mean(ping_oth)) < 1e-9
    assert abs(pr['stimulated_u'] - np.mean(u_own)) < 1e-6 and abs(pr['other_u'] - np.mean(u_oth)) < 1e-6
    assert got['delay_steps'] == nsil and got['ping']['chance'] == 0.25 and got['ping']['n_test'] == 4
    assert 0.0 <= got['ping']['acc'] <= 1.0 and not got['u_probe']['constant']
    # vacuity guards: the stimulus drove the net, the groups differ, the ping was seen, u moved
    assert np.mean(stim) > 10 and np.ptp(ping_own) >= 0 and np.mean(ping_own) > 0
    assert trace.sum() > 0 and got['u_probe']['mean_u'] > 0.2 + 1e-4
    # FROZEN: u is the same in every episode -> flagged as a degenerate probe
    cf = dataclasses.replace(cfg, **VARIANTS['FROZEN'])
    with contextlib.redirect_stdout(io.StringIO()):
        of = rp._gpu_cluster_probe(cf, None, None, labels, sp, [0.05], C, cur, stim_ms, amp, ping_ms,
                                   base_ms, batch=16, seed=3, device='cpu')['0.05']
    assert of['u_probe']['constant'] is True and of['delay_steps'] == 100
    assert of['rates_hz']['silence_last_ms'] == 50.0, "last window = min(500 ms, delay)"
    # the control (no clusters): same groups from the seeded partition, split flagged as a null
    c0 = dataclasses.replace(cfg, clusters=0)
    with contextlib.redirect_stdout(io.StringIO()):
        o0 = rp._gpu_cluster_probe(c0, None, None, labels, sp, [0.05], C, cur, stim_ms, amp, ping_ms,
                                   base_ms, batch=16, seed=3, device='cpu')['0.05']
    assert o0['ping_response']['defined_by'].startswith('seeded partition')
    # delays are separate fresh lobes: a second delay does not change the first
    with contextlib.redirect_stdout(io.StringIO()):
        two = rp._gpu_cluster_probe(cfg, None, None, labels, sp, [delay, 0.1], C, cur, stim_ms, amp,
                                    ping_ms, base_ms, batch=8, seed=3, template=tmpl, device='cpu')
    assert two[str(delay)] == got and '0.1' in two


# ── 7. the gate's options ─────────────────────────────────────────────────────

class _Stop(Exception):
    """Raised by the stubbed GPT-2 loader: the option checks passed."""


def _gate_args(argv, out):
    return rp.build_parser().parse_args(['gate', '--out', out] + argv)


def test_gate_refuses_bad_cluster_options_before_loading_gpt2():
    saved = rp.load_gpt2
    tmp = tempfile.TemporaryDirectory()
    out = os.path.join(tmp.name, 'out')

    def stop(device):
        raise _Stop()
    rp.load_gpt2 = stop
    kw = ['--code', 'kwta', '--bias', '0.15', '--gain', '3', '--engine', 'gpu']
    try:
        bad = [
            ['--clusters', '7'], ['--clusters', '1'], ['--clusters', '-8'], ['--clusters', '32'],
            ['--clusters', '16', '--n-res', '110'], ['--clusters', '16', '--channels', '60'],
            ['--clusters', '8', '--in-sel', '1.2'], ['--clusters', '8', '--clu-p', '-0.1'],
            ['--clusters', '8', '--clu-J', '-2'],
            ['--cluster-probe', '--engine', 'cpu'],                          # the probe is a GPU measurement
            ['--cluster-probe', '--engine', 'gpu', '--cluster-groups', '7'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-groups', '1'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-delays', '0,1'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-delays', ''],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-stim-ms', '0'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-ping-ms', '-5'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-baseline-ms', '0'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-ping-amp', '-1'],
            ['--cluster-probe', '--engine', 'gpu', '--cluster-stim-current', '-1'],
            ['--calib-nocross', 'closest', '--engine', 'gpu'],               # dense gate: scan off by default
            ['--calib-nocross', 'closest'] + kw + ['--no-calib-scan'],
            ['--calib-nocross', 'closest', '--engine', 'cpu'],
            ['--calib-nocross', 'nearest'],
        ]
        for argv in bad:
            try:
                with contextlib.redirect_stderr(io.StringIO()):              # argparse prints its usage
                    rp.gate(_gate_args(argv + ['--variants', 'FROZEN,STP_RES'], out))
            except (SystemExit, ValueError):                                 # argparse errors are SystemExit
                continue
            except _Stop:
                raise AssertionError(f"{argv} was accepted")
            raise AssertionError(f"{argv}: neither refused nor stopped")
        good = [
            ['--clusters', '8'], ['--clusters', '16', '--clu-J', '4', '--clu-p', '0.3', '--in-sel', '0.8'],
            ['--clusters', '8', '--engine', 'cpu'],
            ['--engine', 'gpu', '--cluster-probe'],                          # the control: 16 groups
            ['--engine', 'gpu', '--cluster-probe', '--clusters', '8', '--cluster-delays', '0.5,1,2'],
            ['--engine', 'gpu', '--cluster-probe', '--clusters', '8', '--cluster-groups', '16'],
            ['--calib-nocross', 'closest'] + kw,
            ['--calib-nocross', 'closest', '--engine', 'gpu', '--calib-scan'],
            ['--calib-nocross', 'end'],
        ]
        for argv in good:
            a = _gate_args(argv + ['--variants', 'FROZEN,STP_RES'], out)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rp.gate(a)
            except _Stop:
                pass
            except SystemExit as e:
                raise AssertionError(f"{argv} refused: {e}")
        a = _gate_args([], out)
        assert (a.clusters, a.clu_J, a.clu_p, a.in_sel, a.calib_nocross, a.cluster_probe) == (0, 1.0, 0.4, 0.9, 'end', False)
        assert (a.cluster_delays, a.cluster_groups, a.cluster_stim_current, a.cluster_stim_ms, a.cluster_ping_amp,
                a.cluster_ping_ms, a.cluster_baseline_ms) == ('0.5,1,2', None, 5.5, 100.0, 1.65, 50.0, 100.0)
    finally:
        rp.load_gpt2 = saved
        tmp.cleanup()


def _stub_gpt2(n_vocab=300, d=768, key_base=100, fill_base=200, n_fill=40, lq=6):
    """Replacements for load_gpt2 / make_text / token_states: a fixed random embedding of the token id."""
    emb = np.random.default_rng(7).standard_normal((n_vocab, d)).astype(np.float32)

    def make_text(tok, n_ep, n_keys, L, dmax, n_pool, seed):
        rng = np.random.default_rng(seed)
        keys = (np.arange(n_ep) % n_keys).astype(np.int64)
        rng.shuffle(keys)
        ids = fill_base + rng.integers(0, n_fill, size=(n_ep, L))
        kp = rng.integers(2, L - 6, size=n_ep)
        for e in range(n_ep):
            ids[e, kp[e]] = ids[e, kp[e] + 3] = key_base + keys[e]
        return dict(keys=keys, key_ids=ids.astype(np.int64), key_end=(kp + 4).astype(np.int64),
                    pool_ids=(fill_base + rng.integers(0, n_fill, size=(n_pool, L))).astype(np.int64),
                    fill_idx=np.zeros((n_ep, dmax), np.int64),
                    query_ids=(fill_base + rng.integers(0, n_fill, size=lq)).astype(np.int64),
                    key_tok=(key_base + np.arange(n_keys)).astype(np.int64))

    return ((lambda device: ('tok', 'model')), make_text,
            (lambda model, ids, layer, device, batch=64: emb[np.asarray(ids)]))


def _run_gate_stubbed(out, argv):
    saved = rp.load_gpt2, rp.make_text, rp.token_states
    rp.load_gpt2, rp.make_text, rp.token_states = _stub_gpt2()
    try:
        a = rp.build_parser().parse_args(['gate', '--out', out, '--engine', 'gpu', '--episodes', '100',
                                          '--chunk', '14', '--pool', '20', '--channels', '8', '--n-res', '60',
                                          '--token-steps', '20', '--batch', '100', '--calib-batch', '16',
                                          '--calib-n', '4', '--calib-tokens', '3'] + argv)
        with contextlib.redirect_stdout(io.StringIO()):
            rp.gate(a)
    finally:
        rp.load_gpt2, rp.make_text, rp.token_states = saved
    with open(os.path.join(out, 'gate.json')) as f:
        return json.load(f), a


def _fake_gpu_variant(cfg, Z, Zq, kpos, mu, sd, batch, seed, offsets=(), hidden=False, drive=None,
                      u_offsets=(), ping_amps=(), ping_steps=100):
    E = len(Z)
    z = np.zeros((E, cfg.n_res), np.float32)
    return z, z.copy(), z.copy(), np.zeros(E), np.full((E, len(offsets), cfg.n_res), np.nan, np.float32), \
        None, dict(uoff=None, uend=None, ping={})


def test_gate_default_records_no_cluster_fields_and_nocross_closest_end_to_end_without_a_gpu():
    """No GPU: stand-in rates. A default gate has no cluster_probe / wiring entries (clusters 0, nocross
    'end' recorded in config); a clustered gate records the wiring; --calib-nocross closest takes the scanned
    point nearest the target where 'end' takes the end of the range (STP_RES's rate has no crossing)."""
    saved = rp._gpu_rate, rp._gpu_gate_variant
    rp._gpu_rate = lambda cfg, Zc, mu, sd: float(_no_crossing(cfg.rec_scale)) if cfg.stp else 4.0 * cfg.weight_scale
    rp._gpu_gate_variant = _fake_gpu_variant
    kw = ['--variants', 'FROZEN,STP_RES', '--target-hz', '3', '--calib-scan']
    try:
        with tempfile.TemporaryDirectory() as d:
            res, a = _run_gate_stubbed(d, kw)
            c = res['config']
            assert (c['clusters'], c['clu_J'], c['clu_p'], c['in_sel'], c['calib_nocross']) == (0, 1.0, 0.4, 0.9, 'end')
            assert c['cluster_probe'] is None
            for r in res['lobes'].values():
                assert 'cluster_probe' not in r and 'wiring' not in r
            st = res['lobes']['STP_RES']
            assert st['calibration']['bracketed'] is False and st['rec_scale'] == rp.CALIB_HI
            assert 'nocross' not in st['calibration']['scan'] and 'nocross_point' not in st['calibration']['scan']
        with tempfile.TemporaryDirectory() as d:
            res, a = _run_gate_stubbed(d, kw + ['--calib-nocross', 'closest', '--clusters', '4', '--clu-J', '2'])
            st, fr = res['lobes']['STP_RES'], res['lobes']['FROZEN']
            sc = st['calibration']['scan']
            assert st['calibration']['bracketed'] is False and sc['nocross'] == 'closest'
            assert abs(st['rec_scale'] - 8.0) < 1e-6 and sc['nocross_point']['scale'] == st['rec_scale']
            assert res['config']['calib_nocross'] == 'closest' and res['config']['clusters'] == 4
            assert res['config']['clu_J'] == 2.0
            for r in (fr, st):
                w = r['wiring']
                assert w['clusters'] == 4 and w['cluster_size_exc'] == 12 and w['group_size_sensory'] == 4
                assert w['p_own_capped'] is True and abs(w['sensory_fanin_exc_mean'] - (4 + 0.1 * 6 / 12 * 12)) < 2.5
    finally:
        rp._gpu_rate, rp._gpu_gate_variant = saved


@pytest.mark.slow
def test_gate_cluster_probe_end_to_end_on_the_gpu_with_stubbed_gpt2():
    if not torch.cuda.is_available():
        _skip("no CUDA: the real-GPU cluster-probe gate wiring was NOT tested")
    kw = ['--variants', 'FROZEN,STP_RES', '--code', 'kwta', '--k-active', '3', '--bias', '0.3', '--gain', '8',
          '--sel-bias', '18', '--target-hz', '5', '--cluster-probe', '--cluster-delays', '0.05,0.1',
          '--cluster-stim-ms', '20', '--cluster-baseline-ms', '10', '--cluster-ping-ms', '10',
          '--calib-nocross', 'closest']
    for extra, C, G in (([ '--clusters', '4', '--clu-J', '4'], 4, 4), (['--clusters', '0', '--cluster-groups', '4'], 0, 4)):
        with tempfile.TemporaryDirectory() as d:
            res, a = _run_gate_stubbed(d, kw + extra)
            cc = res['config']['cluster_probe']
            assert cc['groups'] == G and cc['delays_s'] == [0.05, 0.1] and cc['stim_current'] == 5.5
            assert cc['ping_amp'] == 1.65 and cc['stim_ms'] == 20.0 and cc['baseline_ms'] == 10.0
            assert cc['split'] == dict(train=60, val=20, test=20) and cc['n_labels_per_group'] == 100 // G
            assert res['config']['clusters'] == C and res['config']['calib_nocross'] == 'closest'
            for v in ('FROZEN', 'STP_RES'):
                r = res['lobes'][v]
                assert sorted(r['cluster_probe']) == ['0.05', '0.1'] and ('wiring' in r) == (C > 0)
                for dl, p in r['cluster_probe'].items():
                    assert p['ping']['chance'] == 1.0 / G and p['ping']['n_test'] == 20
                    assert 0.0 <= p['ping']['acc'] <= 1.0 and 0.0 <= p['u_probe']['acc'] <= 1.0
                    assert p['u_probe']['constant'] is (v == 'FROZEN')
                    assert p['delay_s'] == float(dl) and p['rates_hz']['stimulus'] > p['rates_hz']['baseline']
                    assert p['ping_response']['defined_by'].startswith('wired' if C else 'seeded')
                    assert p['rates_hz']['silence_last_ms'] == float(dl) * 1000.0     # delay < 500 ms: all of it
                    assert np.isclose(sum(p['rates_hz']['silence_trace']['t_end_ms'][-1:]), float(dl) * 1000.0)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed, skipped = 0, []
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}")
        except Skipped as e:
            skipped.append(t.__name__); print(f"  SKIP  {t.__name__}: {e}")
        except Exception as e:
            import traceback
            failed += 1; print(f"  FAIL  {t.__name__}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    print(f"\n{len(tests) - failed - len(skipped)}/{len(tests)} passed, {len(skipped)} skipped, {failed} failed")
    if skipped and ('--require-gpu' in sys.argv or os.environ.get('REQUIRE_GPU') == '1'):
        print(f"FAIL: --require-gpu, but {len(skipped)} test(s) were skipped: {', '.join(skipped)}")
        failed += len(skipped)
    elif skipped:
        print(f"NOTE: {len(skipped)} test(s) skipped, so this run did NOT cover: {', '.join(skipped)} "
              "(pass --require-gpu to fail on a skip)")
    return failed


if __name__ == '__main__':
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()) as buf:   # BrainNet is chatty
        n_failed = _run_all()
    print('\n'.join(l for l in buf.getvalue().splitlines() if not l.startswith('[BrainNet]') and l.strip()))
    sys.exit(1 if n_failed else 0)
