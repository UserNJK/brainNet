"""
Tests for the sparse (k-winners) input code and the measurements built on it:
the kwta encode in src/lobe.py and src/lobe_gpu.py, per-token state snapshots
(record_state), the ping read, and the input-ceiling / option helpers of
src/run_passkey.py.

Run directly (`python tests/test_lobe_sparse.py`) or with pytest. Almost all of it is CPU only
(a GPU cross-check of the tie rule and the real-GPU gate test run if CUDA is present). A test
that cannot run says so (SKIP, counted separately from PASS); `--require-gpu` (or the
environment variable REQUIRE_GPU=1) makes a skipped test a failure, which is how a registered
run should call this file.
"""
import os, sys, io, json, tempfile, contextlib, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
from lobe import (Lobe, LobeConfig, VARIANTS, CODES, SNAPSHOT_STATES, kwta_mask, kwta_current,
                  bisect_scale, bisect_scale_scan)
from lobe_gpu import BatchedLobe
import run_passkey as rp
from run_passkey import (input_ceiling, input_vectors, parse_num_list, primary_amp, rows_constant,
                         ridge_probe, ridge_probe_ex, DEFAULT_BIAS, DEFAULT_GAIN)

class Skipped(Exception):
    """A test that could not run here (e.g. no CUDA): reported as SKIP, never as PASS."""


def _skip(why):
    if 'pytest' in sys.modules:
        sys.modules['pytest'].skip(why)
    raise Skipped(why)


SMALL = dict(n_channels=8, n_res=60, k_in=6, k_res=6)
# a sparse code that makes a small lobe fire: 3 of 16 sensory neurons driven hard
KW = dict(SMALL, code='kwta', k_active=3, bias=0.3, sel_bias=18.0, gain=8.0, token_steps=20)
LAB = {'FROZEN': dict(weight_scale=4.0), 'STP_RES': dict(weight_scale=4.0, rec_scale=3.0)}


def _seq(L, k=8, seed=0, ints=False):
    rng = np.random.default_rng(seed)
    if ints:                                        # integer values: plenty of exact ties
        return rng.integers(-2, 3, size=(L, k)).astype(np.float32)
    return rng.standard_normal((L, k)).astype(np.float32)


def _cfg(name, **over):
    return LobeConfig(**{**KW, **VARIANTS[name], **LAB[name], 'seed': 2, **over})


def _state(lobe):
    b = lobe.brain
    pop, syn = b.population, b.synapses
    return dict(V=pop.V.clone(), g_e=pop.g_e.clone(), g_i=pop.g_i.clone(),
                w_adapt=pop.w_adapt.clone(), ref=pop.ref_count.clone(), fr=pop.firing_rate.clone(),
                stp_u=syn.stp_u.clone(), stp_x=syn.stp_x.clone(), W=syn.W.clone(),
                step_i=torch.tensor(b.step_i), rng=torch.get_rng_state())


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def _reference_topk(v, k):
    """Pure-python reference: k largest of v, ties to the lower index."""
    chosen = []
    for _ in range(k):
        best = None
        for i, x in enumerate(v):
            if i in chosen:
                continue
            if best is None or x > v[best]:        # strict >: the first (lowest) index wins ties
                best = i
        chosen.append(best)
    return sorted(chosen)


# ── 1. the kwta encode ───────────────────────────────────────────

def test_kwta_selects_exactly_k_and_drives_the_rest_at_background():
    mu, sd = np.full(8, 1.0, np.float32), np.full(8, 2.0, np.float32)
    lobe = Lobe(LobeConfig(**KW), mu, sd)
    rng = np.random.default_rng(1)
    for _ in range(40):
        z = (rng.standard_normal(8) * 2 + 1).astype(np.float32)
        x = (z - mu) / sd
        v = np.concatenate([x, -x])
        I = lobe.encode(z).numpy()
        sel = kwta_mask(x, 3)
        assert sel.sum() == 3 and v[sel].min() >= v[~sel].max(), "not the 3 largest of [x, -x]"
        assert np.allclose(I[:16][~sel], 0.3) and np.all(I[:16][~sel] == np.float32(0.3))
        assert np.allclose(I[:16][sel], np.maximum(18.0 + 8.0 * v[sel], 0.0), rtol=1e-6)
        assert not I[16:].any(), "a reservoir neuron got input current"
        assert list(np.where(sel)[0]) == _reference_topk(list(v), 3)
    # a read's ping goes to every sensory neuron, selected or not, and never to the reservoir
    z = rng.standard_normal(8).astype(np.float32)
    I0, I2 = lobe.encode(z).numpy(), lobe.encode(z, ping=2.0).numpy()
    assert np.array_equal(I2[:16], I0[:16] + np.float32(2.0)) and not I2[16:].any()


def test_kwta_selected_current_is_clamped_at_zero():
    """max(sel_bias + gain*v, 0): a selected neuron with a very negative drive is silent
    (the background of the others is the bias itself, never clamped)."""
    cfg = LobeConfig(**{**KW, 'k_active': 16, 'sel_bias': -1.0, 'gain': 4.0, 'bias': 0.5})
    lobe = Lobe(cfg)
    z = np.array([2, 1, 0.1, 0, 0, -0.1, -1, -2], np.float32)
    I = lobe.encode(z).numpy()                    # k = 16: everything selected
    v = np.concatenate([z, -z])
    assert np.allclose(I[:16], np.maximum(-1.0 + 4.0 * v, 0.0)) and (I[:16] == 0).any()
    assert (I[:16] > 0).any() and not np.any(I[:16] == 0.5), "no neuron should be at background"


def test_kwta_ties_go_to_the_lower_index():
    cases = [np.zeros(8), np.array([2, -2, 2, -2, 0, 0, 0, 0]), np.array([1, 1, 1, 1, 0, 0, 0, 0]),
             np.array([-1, -1, 0, 0, 1, 1, 0, 0]), np.array([3, 3, 3, 3, 3, 3, 3, 3])]
    cases += [c for c in _seq(40, seed=5, ints=True)]
    for x in cases:
        x = x.astype(np.float32)
        v = list(np.concatenate([x, -x]))
        for k in (1, 2, 3, 5, 8, 16):
            assert list(np.where(kwta_mask(x, k))[0]) == _reference_topk(v, k), (x, k)
    # the explicit cases the rule is about
    assert list(np.where(kwta_mask(np.zeros(8, np.float32), 3))[0]) == [0, 1, 2], \
        "all tied: ON neurons first, lowest indices"
    x = np.array([2, -2, 0, 0, 0, 0, 0, 0], np.float32)       # v[0] = 2 (ON 0) ties v[9] = 2 (OFF 1)
    assert list(np.where(kwta_mask(x, 1))[0]) == [0] and list(np.where(kwta_mask(x, 2))[0]) == [0, 9]
    # the batched engine picks the same set, also on tie-heavy input
    X = np.stack(cases).astype(np.float32)
    for k in (1, 3, 7):
        bl = BatchedLobe(Lobe(LobeConfig(**{**KW, 'k_active': k})), batch=len(X), device='cpu')
        I = bl.encode(torch.from_numpy(X)).numpy()[:, :16]
        for b in range(len(X)):
            sel = I[b] > 5.0
            assert list(np.where(sel)[0]) == list(np.where(kwta_mask(X[b], k))[0]), (X[b], k)
    if torch.cuda.is_available():
        cfg = LobeConfig(**KW)
        tm = Lobe(cfg)
        c = BatchedLobe(tm, batch=len(X), device='cpu').encode(torch.from_numpy(X))
        g = BatchedLobe(tm, batch=len(X), device='cuda').encode(torch.from_numpy(X)).cpu()
        assert torch.equal(c, g), "the tie rule differs between CPU and GPU"


def test_unknown_codes_and_bad_k_are_refused():
    assert set(CODES) == {'dense', 'kwta'}
    for bad in ('foo', '', 'KWTA', None):
        try:
            LobeConfig(**SMALL, code=bad)
        except ValueError:
            continue
        raise AssertionError(f"code {bad!r} should be refused")
    for k in (0, -1, 17):
        try:
            LobeConfig(**SMALL, code='kwta', k_active=k)
        except ValueError:
            continue
        raise AssertionError(f"k_active {k} should be refused for kwta (16 sensory neurons)")
    LobeConfig(**SMALL, code='kwta', k_active=16)                      # k = all is allowed
    LobeConfig(**SMALL, code='dense', k_active=0)                      # ignored by the dense code
    try:
        dataclasses.replace(LobeConfig(**SMALL), code='nope')
    except ValueError:
        pass
    else:
        raise AssertionError("dataclasses.replace must validate too")
    d = LobeConfig()
    assert (d.code, d.k_active, d.sel_bias) == ('dense', 8, 0.0), "defaults must stay dense"


# ── 2. the dense code is untouched ───────────────────────────────

def _legacy_encode(cfg, mu, sd, z, ping=0.0):
    """The dense encode exactly as it was before the sparse code existed."""
    x = (np.asarray(z, np.float32) - mu) / sd
    I = np.zeros(cfg.N, np.float32)
    K = cfg.n_channels
    g, b = cfg.gain, cfg.bias
    I[:K] = np.maximum(b + g * x, 0.0) + ping
    I[K:2 * K] = np.maximum(b - g * x, 0.0) + ping
    return torch.from_numpy(I)


def test_dense_default_is_bit_identical():
    mu, sd = np.full(8, 0.5, np.float32), np.full(8, 1.5, np.float32)
    for name in ('FROZEN', 'STP_RES'):
        base = dict(SMALL, **VARIANTS[name], **LAB[name], bias=18.0, gain=16.0, token_steps=10, seed=2)
        plain = LobeConfig(**base)
        explicit = LobeConfig(**base, code='dense', k_active=1, sel_bias=99.0)    # ignored fields
        a, b = Lobe(plain, mu, sd), Lobe(explicit, mu, sd)
        Z, Zq = _seq(5, seed=1), _seq(2, seed=2)
        for z in Z:
            for ping in (0.0, 3.0):
                ref = _legacy_encode(plain, mu, sd, z, ping)
                assert torch.equal(a.encode(z, ping), ref) and torch.equal(b.encode(z, ping), ref)
        # a whole write + read: same counts as driving the lobe with the legacy currents
        torch.manual_seed(7); Ca, Ra = a._copy().write_seq(Z), None
        ref = a._copy(); torch.manual_seed(7)
        rows = []
        for z in Z:
            rows.append(ref._run(_legacy_encode(plain, mu, sd, z), 10, record=True)[ref.res].numpy())
        ref._run(None, plain.gap_steps)
        assert Ca.sum() > 0 and np.array_equal(Ca, np.stack(rows)), f"{name}: dense write changed"
        torch.manual_seed(7); Cb = b._copy().write_seq(Z)
        assert np.array_equal(Ca, Cb), f"{name}: explicit code='dense' differs from the default"
        # the batched dense encode is the legacy formula, too
        bl = BatchedLobe(a, batch=3, device='cpu')
        Zb = torch.from_numpy(np.stack([_seq(1, seed=s)[0] for s in (4, 5, 6)]))
        xb = (Zb - torch.as_tensor(mu)) / torch.as_tensor(sd)
        exp = torch.zeros(3, plain.N)
        exp[:, :8] = torch.clamp(18.0 + 16.0 * xb, min=0.0) + 1.0
        exp[:, 8:16] = torch.clamp(18.0 - 16.0 * xb, min=0.0) + 1.0
        assert torch.equal(bl.encode(Zb, ping=1.0), exp), f"{name}: batched dense encode changed"


def test_encoding_draws_no_random_numbers():
    """No extra RNG draws: neither code touches the torch or numpy global generators."""
    for code in ('dense', 'kwta'):
        lobe = Lobe(LobeConfig(**{**KW, 'code': code}))
        bl = BatchedLobe(lobe, batch=2, device='cpu', seed=3)
        t0, n0 = torch.get_rng_state(), np.random.get_state()[1].copy()
        g0 = bl.gen.get_state()
        lobe.encode(_seq(1)[0]); bl.encode(torch.from_numpy(_seq(2, seed=4)), ping=1.0)
        assert torch.equal(t0, torch.get_rng_state()) and np.array_equal(n0, np.random.get_state()[1])
        assert torch.equal(g0, bl.gen.get_state())


# ── 3. batch-1 parity with kwta ──────────────────────────────────

def test_batch_of_one_reproduces_lobe_spike_for_spike_with_kwta():
    for name in ('FROZEN', 'STP_RES'):
        for ints in (False, True):                                 # the second is tie-heavy
            tmpl = Lobe(_cfg(name))
            Z, Zq = _seq(8, seed=1, ints=ints), _seq(2, seed=2, ints=ints)
            ref = tmpl._copy(); torch.manual_seed(7)
            Cr, Rr = ref.write_seq(Z), ref.read_seq(Zq)
            bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(7)
            Cb, Rb = bl.write_seq(Z[None]).numpy()[0], bl.read_seq(Zq).numpy()[0]
            assert Cr.sum() > 50, f"{name}: too few spikes ({Cr.sum()}): test is vacuous"
            assert np.array_equal(Cr, Cb), f"{name} ints={ints}: write counts differ"
            assert np.array_equal(Rr, Rb), f"{name} ints={ints}: read counts differ"
            pop = ref.brain.population
            for k in ('V', 'g_e', 'g_i', 'w_adapt', 'ref_count'):
                assert torch.equal(getattr(pop, k), getattr(bl, k)[0]), f"{name}: {k} differs"
            if name == 'STP_RES':
                assert torch.equal(ref.brain.synapses.stp_u, bl.stp_u[0]), "stp_u differs"
                assert torch.equal(ref.brain.synapses.stp_x, bl.stp_x[0]), "stp_x differs"
    # and with a per-token drive, which multiplies the whole sensory current
    tmpl = Lobe(_cfg('FROZEN'))
    Z, drive = _seq(6, seed=3), np.array([1.0, 0.5, 0.0, 0.25, 1.0, 2.0], np.float32)
    ref = tmpl._copy(); torch.manual_seed(5); Cr = ref.write_seq(Z, drive=drive)
    bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(5)
    assert np.array_equal(Cr, bl.write_seq(Z[None], drive=drive).numpy()[0])


def test_the_sparse_code_differs_from_the_dense_one():
    """Guard against the kwta branch silently falling back to the dense code."""
    z = _seq(1, seed=9)[0]
    dense = Lobe(LobeConfig(**{**KW, 'code': 'dense'})).encode(z).numpy()
    sparse = Lobe(LobeConfig(**KW)).encode(z).numpy()
    assert not np.array_equal(dense, sparse)
    assert int((sparse[:16] > 1.0).sum()) <= 3 and int((sparse[:16] == np.float32(0.3)).sum()) >= 13


# ── 4. per-token state snapshots ─────────────────────────────────

def test_record_state_snapshots():
    Z = np.stack([_seq(6, seed=s) for s in (10, 11, 12)])
    for name in ('FROZEN', 'STP_RES'):
        tmpl = Lobe(_cfg(name))
        plain = BatchedLobe(tmpl, batch=3, device='cpu', seed=4)
        rec = BatchedLobe(tmpl, batch=3, device='cpu', seed=4)
        C = plain.write_seq(Z)
        assert torch.is_tensor(C), "the default return must stay a plain tensor"
        out = rec.write_seq(Z, record_state=('stp_u', 'V'))
        assert isinstance(out, tuple) and len(out) == 2
        C2, S = out
        assert torch.equal(C, C2), "recording changed the dynamics"
        assert torch.equal(plain.gen.get_state(), rec.gen.get_state()), "recording consumed random numbers"
        assert all(torch.equal(getattr(plain, k), getattr(rec, k)) for k in BatchedLobe._STATE)
        assert set(S) == {'stp_u', 'V'}
        for k, arr in S.items():
            assert arr.shape == (3, 6, tmpl.cfg.N) and arr.dtype == torch.float32 and arr.device.type == 'cpu'
        assert float(C.sum()) > 50
        u = S['stp_u'].numpy()
        if name == 'STP_RES':
            assert np.ptp(u[:, :, tmpl.cfg.n_sensory:], axis=1).max() > 1e-4, "u never moved"
            assert not np.array_equal(u[0], u[1]), "episodes with different inputs share a u trajectory"
            assert rows_constant(u[:, 2, tmpl.cfg.n_sensory:]) is False
        else:                                                    # no STP: u is a constant
            assert np.all(u == u[0, 0]) and rows_constant(u[:, 2, tmpl.cfg.n_sensory:]) is True
        # the last snapshot is the state after the last token, before the silent gap: the final
        # state of the same stream run with no gap at all
        nogap = Lobe(dataclasses.replace(tmpl.cfg, gap_steps=0))
        bg = BatchedLobe(nogap, batch=3, device='cpu', seed=4)
        bg.write_seq(Z)
        assert torch.equal(S['V'][:, -1], bg.V.cpu()) and torch.equal(S['stp_u'][:, -1], bg.stp_u.cpu())
        # ... and with gap_steps = 0 the last snapshot IS the final state
        bg2 = BatchedLobe(nogap, batch=3, device='cpu', seed=4)
        _, S2 = bg2.write_seq(Z, record_state='stp_u')           # a bare name is accepted
        assert torch.equal(S2['stp_u'][:, -1], bg2.stp_u.cpu())
        # a later token's snapshot is not an earlier one (the state evolves)
        assert not torch.equal(S['V'][:, 0], S['V'][:, 1])
        for bad in ((), ('nope',), ('stp_u', 'x')):
            try:
                BatchedLobe(tmpl, batch=3, device='cpu').write_seq(Z, record_state=bad)
            except ValueError:
                continue
            raise AssertionError(f"record_state={bad!r} should be refused")


def test_lobe_side_snapshots_match_the_batched_engine():
    """Lobe.write_seq(record_state=) is the CPU reference of the batched snapshots: at batch 1
    with the same seed they agree exactly, and recording leaves the Lobe's dynamics alone."""
    for name in ('FROZEN', 'STP_RES'):
        tmpl = Lobe(_cfg(name))
        Z = _seq(7, seed=3)
        ref = tmpl._copy(); torch.manual_seed(9)
        C0 = ref.write_seq(Z)
        rec = tmpl._copy(); torch.manual_seed(9)
        C, S = rec.write_seq(Z, record_state=('stp_u', 'stp_x', 'V', 'g_e'))
        assert np.array_equal(C0, C) and _same(_state(ref), _state(rec)), "recording changed the lobe"
        bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(9)
        Cb, Sb = bl.write_seq(Z[None], record_state=('stp_u', 'stp_x', 'V', 'g_e'))
        assert np.array_equal(C, Cb.numpy()[0])
        for k, arr in S.items():
            assert arr.shape == (7, tmpl.cfg.N) and arr.dtype == np.float32
            assert np.array_equal(arr, Sb[k].numpy()[0]), f"{name}: snapshot of {k} differs"
        # the final state after the gap differs from the last snapshot only by the gap's dynamics
        assert not np.array_equal(S['V'][-1], rec.brain.population.V.numpy())
    assert set(SNAPSHOT_STATES) == set(BatchedLobe._STATE)
    try:
        tmpl.write_seq(Z, record_state=('nope',))
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown state name should be refused")


# ── 5. the ping read ─────────────────────────────────────────────

def test_ping_read_leaves_the_lobe_and_the_rng_alone():
    for name in ('FROZEN', 'STP_RES'):
        lobe = Lobe(_cfg(name)); torch.manual_seed(3)
        lobe.write_seq(_seq(5, seed=1))
        before = _state(lobe)
        counts = lobe.read_ping(3.0, 30)
        assert _same(before, _state(lobe)), f"{name}: Lobe.read_ping changed the lobe or the RNG"
        assert counts.shape == (60,) and counts.sum() > 0
        bl = BatchedLobe(Lobe(_cfg(name)), batch=3, device='cpu', seed=1)
        bl.write_seq(np.stack([_seq(5, seed=s) for s in range(3)]))
        snap = {k: getattr(bl, k).clone() for k in BatchedLobe._STATE}
        g, t = bl.gen.get_state(), torch.get_rng_state()
        P = bl.read_ping(3.0, 30)
        assert P.shape == (3, 60) and float(P.sum()) > 0
        for k, v in snap.items():
            assert torch.equal(v, getattr(bl, k)), f"{name}: BatchedLobe.read_ping changed {k}"
        assert torch.equal(g, bl.gen.get_state()) and torch.equal(t, torch.get_rng_state())


def test_ping_read_is_a_uniform_sensory_current_whatever_the_code():
    """read_ping(amp) presents `amp` to every sensory neuron and nothing to the reservoir;
    the input code plays no part, so dense and kwta lobes with one wiring give one answer."""
    cfg = _cfg('FROZEN')
    lobe = Lobe(cfg); torch.manual_seed(2)
    lobe.write_seq(_seq(4, seed=2))
    rng = torch.get_rng_state()
    got = lobe.read_ping(2.5, 25)
    torch.set_rng_state(rng)
    I = torch.zeros(cfg.N); I[:cfg.n_sensory] = 2.5
    direct = lobe._copy()._run(I, 25, record=True)[lobe.res].numpy()
    assert np.array_equal(got, direct), "read_ping differs from presenting the uniform current"
    dense = Lobe(dataclasses.replace(cfg, code='dense'))
    dense.brain.population.V = lobe.brain.population.V.clone()      # same state, other code
    for k in ('g_e', 'g_i', 'w_adapt', 'ref_count'):
        setattr(dense.brain.population, k, getattr(lobe.brain.population, k).clone())
    torch.set_rng_state(rng)
    assert np.array_equal(dense.read_ping(2.5, 25), got), "the ping depends on the input code"
    # more current, more spikes; none at all well below rheobase
    torch.manual_seed(0); lo = lobe.read_ping(0.0, 100).sum()
    torch.manual_seed(0); hi = lobe.read_ping(6.0, 100).sum()
    assert hi > lo + 50, f"ping amplitude has no effect ({lo} -> {hi})"


def test_ping_read_batch_of_one_reproduces_lobe_spike_for_spike():
    for name in ('FROZEN', 'STP_RES'):
        tmpl = Lobe(_cfg(name))
        Z, Zq = _seq(6, seed=1), _seq(2, seed=2)
        ref = tmpl._copy(); torch.manual_seed(7)
        ref.write_seq(Z)
        Pr = [ref.read_ping(a, 40) for a in (1.0, 3.0)]
        Rr = ref.read_seq(Zq)                                  # pings did not disturb the stream
        bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(7)
        bl.write_seq(Z[None])
        Pb = [bl.read_ping(a, 40).numpy()[0] for a in (1.0, 3.0)]
        Rb = bl.read_seq(Zq).numpy()[0]
        assert Pr[1].sum() > 20, f"{name}: ping read is vacuous"
        for a, b in zip(Pr, Pb):
            assert np.array_equal(a, b), f"{name}: ping counts differ"
        assert np.array_equal(Rr, Rb), f"{name}: a ping read disturbed the later question read"
        # and a ping read does not change what the stream does next
        ref2 = tmpl._copy(); torch.manual_seed(7)
        ref2.write_seq(Z)
        assert np.array_equal(ref2.read_seq(Zq), Rr)


# ── 6. the input-ceiling helper and option parsing ───────────────

def _synthetic(n=500, K=16, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    proto = rng.standard_normal((10, K)).astype(np.float32)
    y = np.arange(n) % 10
    rng.shuffle(y)
    Z = (proto[y] + noise * rng.standard_normal((n, K))).astype(np.float32)
    perm = rng.permutation(n)
    sp = dict(train=perm[:300], val=perm[300:400], test=perm[400:])
    return Z, y.astype(np.int64), sp


def test_input_ceiling_on_synthetic_data():
    Z, y, sp = _synthetic()
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    cfg = LobeConfig(n_channels=16, n_res=20, bias=0.3, gain=3.0, sel_bias=3.0)
    cfgs = {'configured': dataclasses.replace(cfg, code='kwta', k_active=8),
            'dense_default': dataclasses.replace(cfg, code='dense', bias=DEFAULT_BIAS, gain=DEFAULT_GAIN)}
    out = input_ceiling(Z, y, sp, 10, mu, sd, cfgs)
    assert set(out) == {'configured', 'dense_default'}
    for name, r in out.items():
        assert r['n_features'] == 32 and r['n_test'] == 100 and 0 <= r['val_acc'] <= 1
        assert r['acc'] > 0.9, f"{name}: separable data should be decodable, got {r['acc']}"
    assert out['configured']['code'] == 'kwta' and out['configured']['k_active'] == 8
    assert out['dense_default']['code'] == 'dense' and out['dense_default']['k_active'] is None
    assert out['dense_default']['bias'] == DEFAULT_BIAS == 18.0 and out['dense_default']['gain'] == DEFAULT_GAIN == 16.0
    # the features are exactly what Lobe.encode presents (sensory sheet only)
    X = input_vectors(cfgs['configured'], Z[:5], mu, sd)
    lobe = Lobe(cfgs['configured'], mu, sd)
    assert X.shape == (5, 32)
    for i in range(5):
        assert np.array_equal(X[i], lobe.encode(Z[i]).numpy()[:32])
    # a wider code carries more of a noisy key than a one-neuron code
    Zn, yn, spn = _synthetic(noise=2.0, seed=3)
    mun, sdn = Zn.mean(0), Zn.std(0) + 1e-6
    lo = input_ceiling(Zn, yn, spn, 10, mun, sdn, {'c': dataclasses.replace(cfg, code='kwta', k_active=1)})['c']['acc']
    hi = input_ceiling(Zn, yn, spn, 10, mun, sdn, {'c': dataclasses.replace(cfg, code='kwta', k_active=16)})['c']['acc']
    assert hi > lo + 0.1, f"k=16 ({hi:.2f}) should carry more than k=1 ({lo:.2f}) on noisy data"
    # labels unrelated to the data: chance (0.1; SE 0.03)
    shuffled = np.random.default_rng(1).permutation(y)
    ch = input_ceiling(Z, shuffled, sp, 10, mu, sd, {'c': cfgs['configured']})['c']['acc']
    assert ch < 0.25, f"shuffled labels decoded at {ch:.2f}"


def test_ridge_probe_ex_matches_ridge_probe():
    Z, y, sp = _synthetic(noise=1.0, seed=2)
    a = ridge_probe(Z[sp['train']], y[sp['train']], Z[sp['val']], y[sp['val']], Z[sp['test']], y[sp['test']], 10)
    b = ridge_probe_ex(Z[sp['train']], y[sp['train']], Z[sp['val']], y[sp['val']], Z[sp['test']], y[sp['test']], 10)
    assert a == b[:2] and 0.0 <= b[2] <= 1.0 and len(a) == 2


def test_option_helpers():
    assert parse_num_list('', int, '--x') == [] and parse_num_list(' ', float, '--x') == []
    assert parse_num_list('4,0, 2,2', int, '--u-offsets') == [0, 2, 4]
    assert parse_num_list('3.3,0.8,1.65', float, '--ping-amps') == [0.8, 1.65, 3.3]
    for spec, kind in (('a', int), ('1.5', int), ('1,-2', int), ('x', float)):
        try:
            parse_num_list(spec, kind, '--flag')
        except SystemExit:
            continue
        raise AssertionError(f"{spec!r} should be refused")
    # the primary ping amplitude is chosen on validation; ties go to the smaller amplitude
    assert primary_amp([0.8, 1.65, 3.3], {0.8: 0.2, 1.65: 0.5, 3.3: 0.4}) == 1.65
    assert primary_amp([3.3, 0.8, 1.65], {0.8: 0.5, 1.65: 0.5, 3.3: 0.5}) == 0.8
    F = np.array([[1.0, 2.0], [1.0, 2.0], [np.nan, 1.0]])
    assert rows_constant(F) and not rows_constant(np.array([[1.0, 2.0], [1.0, 3.0]]))
    assert rows_constant(np.full((3, 2), np.nan))


def _two_crossings(a, b, level=3.0, depth=0.3):
    """A rate that sits above `level` at both ends of the usual scale range and dips below it between
    the scales 2**a and 2**b: a non-monotone rate with exactly two crossings of `level`, at 2**a and 2**b."""
    return lambda v: level + depth * (np.log2(v) - a) * (np.log2(v) - b)


def test_bisect_scale_scan_handles_a_flat_or_non_monotone_rate():
    """STP_RES at a few Hz: the rate barely moves with the recurrent scale, falls and then
    rises, so the ends of the range do not bracket the target. The scan finds an interior
    crossing; where the plain bisection already brackets, it changes nothing."""
    peak = lambda v: 20.0 - (np.log2(v) - 2.0) ** 2           # 4 at both ends of [0.25, 64]
    s0, ok0 = bisect_scale(peak, 15.0, 0.25, 64.0)
    assert not ok0, "test needs a target the ends do not bracket"
    s1, ok1, rec1 = bisect_scale_scan(peak, 15.0, 0.25, 64.0, iters=30)
    assert ok1 and rec1['scanned'] and abs(peak(s1) - 15.0) < 1e-3, f"missed the target: {peak(s1)}"
    assert len(rec1['crossings']) == 2 and rec1['chosen'] == s1 == rec1['returned_scale']
    # scan_bracketed=False (FROZEN's weight scale): a bracketed target is the plain bisection, nothing scanned
    s2, ok2, rec2 = bisect_scale_scan(lambda v: 10.0 * v, 37.0, 0.25, 64.0, iters=30, scan_bracketed=False)
    s3, ok3 = bisect_scale(lambda v: 10.0 * v, 37.0, 0.25, 64.0, iters=30)
    assert (s2, ok2) == (s3, ok3) and ok2, "a bracketed target must give the plain bisection's answer"
    assert rec2['scanned'] is False and rec2['bracketed'] and rec2['scales'] == [0.25, 64.0]
    assert rec2['ends_bracket'] is True and rec2['scan_bracketed'] is False
    assert [c['scale'] for c in rec2['crossings']] == [s2] and rec2['chosen'] == s2
    # default (the PLAN_ADDENDUM rule): scanned even though the ends bracket it; one crossing -> same answer
    s2b, ok2b, rec2b = bisect_scale_scan(lambda v: 10.0 * v, 37.0, 0.25, 64.0, iters=30)
    assert ok2b and rec2b['scanned'] and rec2b['ends_bracket'] and rec2b['scan_bracketed']
    assert len(rec2b['crossings']) == 1 and abs(s2b - 3.7) < 1e-6 and len(rec2b['scales']) == 9
    # a target sitting exactly on a grid point is one crossing, not two
    grid = np.geomspace(0.25, 64.0, 9)
    s2c, ok2c, rec2c = bisect_scale_scan(lambda v: 10.0 * v, float(10.0 * grid[3]), 0.25, 64.0, iters=30)
    assert ok2c and len(rec2c['crossings']) == 1 and abs(np.log(s2c / grid[3])) < 1e-3, rec2c['crossings']
    s4, ok4, rec4 = bisect_scale_scan(lambda v: 5.0 + 0 * v, 37.0, 0.25, 64.0)
    assert not ok4 and rec4['scanned'] and s4 in (0.25, 64.0), "an unreachable target must stay flagged"
    assert rec4['chosen'] is None and rec4['crossings'] == [] and rec4['returned_scale'] == s4 \
        and rec4['bracketed'] is False
    s5, ok5, _ = bisect_scale_scan(peak, 30.0, 0.25, 64.0)
    assert not ok5, "a target above the peak is unreachable"


def test_bisect_scale_scan_takes_the_crossing_closest_to_one_over_u_on_a_log_scale():
    """PLAN_ADDENDUM item 3: several crossings -> the one closest to 1/U = 5 on a LOG scale.
    The cases tell the rule from 'the first crossing' (the earlier implementation), from 'the
    lowest / highest', and from 'closest on a linear scale'."""
    # roots at log2 scale a, b; log2(5) = 2.32: (0.9, 3.6) -> 1.42 below vs 1.28 above -> the upper one
    # (linear distance would say the lower one); (0.9, 3.9) -> 1.42 vs 1.58 -> the lower one
    # (-1.0, 1.0): both below 5 -> the nearer, upper one; (3.2, 5.0): both above 5 -> the nearer, lower one
    for a, b, pick in ((0.9, 3.6, 3.6), (0.9, 3.9, 0.9), (-1.0, 1.0, 1.0), (3.2, 5.0, 3.2)):
        rate = _two_crossings(a, b)
        calls = {}

        def counted(v, rate=rate):
            calls[v] = calls.get(v, 0) + 1
            return rate(v)
        s, ok, rec = bisect_scale_scan(counted, 3.0, 0.25, 256.0, iters=30)
        assert ok and rec['scanned'] and rec['bracketed'] and not rec['ends_bracket'], (a, b, rec)
        assert abs(np.log2(s) - pick) < 1e-6, f"roots {a}, {b}: took 2^{np.log2(s):.3f}, expected 2^{pick}"
        # the record shows how the choice was made: |ln(scale / 1/U)| per crossing and the margin to the runner-up
        ds = sorted(abs(np.log(c['scale'] / 5.0)) for c in rec['crossings'])
        assert np.allclose(sorted(c['log_dist'] for c in rec['crossings']), ds)
        assert abs(rec['choice_margin'] - (ds[1] - ds[0])) < 1e-9 and rec['choice_margin'] >= 0
        assert [round(float(np.log2(c['scale'])), 6) for c in rec['crossings']] == sorted([a, b]), rec['crossings']
        assert rec['chosen'] == s == rec['returned_scale'] and rec['prefer'] == 5.0
        # the record is the scan that was done: 7 interior scales + the 2 ends, their rates, the brackets
        assert len(rec['scales']) == len(rec['rates']) == 9 and rec['scales'][0] == 0.25 and rec['scales'][-1] == 256.0
        assert np.allclose(rec['rates'], [rate(v) for v in rec['scales']])
        assert all(c['lo'] < c['scale'] < c['hi'] for c in rec['crossings'])
        assert max(calls.values()) == 1, "every scale is evaluated once (rates are deterministic)"
        assert json.loads(json.dumps(rec)) == rec, "the record must survive gate.json"
    # another preferred scale moves the choice
    s_hi, _, _ = bisect_scale_scan(_two_crossings(0.9, 3.9), 3.0, 0.25, 256.0, iters=30, prefer=64.0)
    assert abs(np.log2(s_hi) - 3.9) < 1e-6
    # a single crossing has no margin
    _, _, rec1 = bisect_scale_scan(lambda v: 10.0 * v, 37.0, 0.25, 64.0, iters=30)
    assert rec1['choice_margin'] is None


def _three_crossings(level=3.0, depth=0.05, roots=(-1.5, 3.6, 6.0), sign=1.0):
    """A rate that is below `level` at 0.25, above it at 256 (sign -1: the other way round), so the ends of
    [0.25, 256] BRACKET the target, and that crosses `level` three times, at 2**roots."""
    a, b, c = roots
    return lambda v: level + sign * depth * (np.log2(v) - a) * (np.log2(v) - b) * (np.log2(v) - c)


def test_bisect_scale_scan_applies_the_crossing_rule_when_the_ends_bracket_the_target():
    """Review 2: with a rising rate that wiggles, the ends bracket the target but there are several
    crossings (STP_RES at the 6 Hz contingency could be such a case). PLAN_ADDENDUM item 3 still says:
    the crossing closest to 1/U = 5 on a log scale. Plain bisection returns whichever it converges to."""
    for sign in (1.0, -1.0):                                   # a rising and a falling rate
        rate = _three_crossings(sign=sign)
        assert min(rate(0.25), rate(256.0)) < 3.0 < max(rate(0.25), rate(256.0)), "the ends must bracket the target"
        s, ok, rec = bisect_scale_scan(rate, 3.0, 0.25, 256.0, iters=30)
        assert ok and rec['scanned'] and rec['ends_bracket'] and rec['bracketed']
        assert [round(float(np.log2(c['scale'])), 6) for c in rec['crossings']] == [-1.5, 3.6, 6.0]
        assert abs(np.log2(s) - 3.6) < 1e-6 and rec['chosen'] == s == rec['returned_scale'], np.log2(s)
        ds = sorted(abs(np.log(c['scale'] / 5.0)) for c in rec['crossings'])         # 3 crossings: 3.6 is nearest 1/U
        assert abs(rec['choice_margin'] - (ds[1] - ds[0])) < 1e-9 and rec['choice_margin'] > 0.5
        plain, ok_p, rec_p = bisect_scale_scan(rate, 3.0, 0.25, 256.0, iters=30, scan_bracketed=False)
        assert ok_p and rec_p['scanned'] is False and abs(np.log2(plain) - 3.6) > 0.5, \
            "the plain bisection must not already return the rule's crossing (the case would prove nothing)"
    # a target no scale reaches: the CLOSER end comes back, flagged as not bracketed
    slow = lambda v: 5.0 + 0.1 * np.log2(v)                           # 4.8 at 0.25, 5.8 at 256
    for target, end in ((37.0, 256.0), (0.0, 0.25)):
        s4, ok4, rec4 = bisect_scale_scan(slow, target, 0.25, 256.0)
        assert not ok4 and rec4['scanned'] and rec4['chosen'] is None and rec4['crossings'] == []
        assert s4 == rec4['returned_scale'] == end, (target, s4)


# ── 7. the gate's option handling and wiring (GPT-2 stubbed out) ─────────────────

class _Stop(Exception):
    """Raised by the stubbed GPT-2 loader: the option checks passed."""


def _gate_args(argv, out):
    return rp.build_parser().parse_args(['gate', '--out', out] + argv)


def test_stp_res_weight_scale_rule():
    """STP_RES keeps its own global weight_scale (the registered reading: only rec_scale is
    matched); only the opt-in inherit takes FROZEN's, and only for reservoir-only STP."""
    stp_res = LobeConfig(**{**SMALL, **VARIANTS['STP_RES']})
    frozen = LobeConfig(**{**SMALL, **VARIANTS['FROZEN']})
    stp_all = LobeConfig(**{**SMALL, **VARIANTS['STP']})
    assert stp_res.weight_scale == 1.0
    for ws in (None, 1.0, 1.105):
        assert rp.stp_res_weight_scale(stp_res, ws, False) is stp_res, "default must not touch the config"
    assert rp.stp_res_weight_scale(stp_res, None, True) is stp_res, "FROZEN not set yet: nothing to inherit"
    got = rp.stp_res_weight_scale(stp_res, 1.105, True)
    assert got.weight_scale == 1.105 and dataclasses.replace(got, weight_scale=1.0) == stp_res
    for other in (frozen, stp_all):
        assert rp.stp_res_weight_scale(other, 1.105, True) is other, "only reservoir-only STP inherits"


def test_gate_refuses_unsafe_option_combinations_before_loading_gpt2():
    saved = rp.load_gpt2
    tmp = tempfile.TemporaryDirectory()
    out = os.path.join(tmp.name, 'out')

    def stop(device):
        raise _Stop()
    rp.load_gpt2 = stop
    try:
        bad = [
            ['--code', 'kwta', '--k-active', '8'],                                  # dense bias/gain defaults
            ['--code', 'kwta', '--bias', '0.15'],                                   # no gain
            ['--code', 'kwta', '--gain', '3.0'],                                    # no bias
            ['--code', 'kwta', '--bias', '0.15', '--gain', '3', '--k-active', '0'],
            ['--code', 'kwta', '--bias', '0.15', '--gain', '3', '--k-active', '129'],
            ['--engine', 'cpu', '--calib-scan'],                                    # GPU-only options
            ['--engine', 'cpu', '--calib-hi', '100'],
            ['--engine', 'cpu', '--calib-lo', '0.5'],
            ['--engine', 'cpu', '--code', 'kwta', '--bias', '0.15', '--gain', '3', '--calib-scan'],
            ['--engine', 'cpu', '--target-hz', '3'],
            ['--engine', 'cpu', '--u-offsets', '0,1'],
            ['--engine', 'cpu', '--ping-amps', '1.0'],
            ['--engine', 'gpu', '--calib-lo', '5', '--calib-hi', '2'],
            ['--engine', 'gpu', '--target-hz', '3', '--fixed-scale', 'FROZEN=1.2'],
            ['--engine', 'gpu', '--ping-ms', '0'],
        ]
        for argv in bad:
            try:
                rp.gate(_gate_args(argv + ['--variants', 'FROZEN,STP_RES'], out))
            except SystemExit:
                continue
            except _Stop:
                raise AssertionError(f"{argv} was accepted")
            raise AssertionError(f"{argv}: neither refused nor stopped")
        # accepted: every one gets as far as loading GPT-2
        # (argv, calib_scan, inherit_weight_scale) as resolved: PLAN_ADDENDUM items 2-3 are the kwta operating point,
        # so a kwta run has both ON unless it says otherwise (the scan only on the GPU engine); the dense gate has both OFF
        kw = ['--code', 'kwta', '--bias', '0.15', '--gain', '3']
        good = [
            ([], False, False),
            (['--engine', 'gpu'], False, False),
            (kw + ['--sel-bias', '3'], False, True),                                  # CPU engine: no scan
            (['--engine', 'gpu'] + kw, True, True),
            (['--engine', 'gpu'] + kw + ['--no-calib-scan'], False, True),
            (['--engine', 'gpu'] + kw + ['--no-inherit-weight-scale'], True, False),
            (['--engine', 'gpu'] + kw + ['--no-calib-scan', '--no-inherit-weight-scale'], False, False),
            (['--engine', 'gpu', '--target-hz', '3', '--calib-scan', '--calib-hi', '100',
              '--u-offsets', '0,4', '--ping-amps', '0.8,3.3', '--inherit-weight-scale'], True, True),   # dense, opt in
            (['--engine', 'gpu', '--calib-scan'], True, False),
            (['--engine', 'cpu', '--no-calib-scan'], False, False),
            (['--engine', 'cpu'] + kw + ['--input-ceiling'], False, True),
        ]
        for argv, scan, inherit in good:
            a = _gate_args(argv + ['--variants', 'FROZEN,STP_RES'], out)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rp.gate(a)
            except _Stop:
                pass
            except SystemExit as e:
                raise AssertionError(f"{argv} refused: {e}")
            assert (a.calib_scan, a.inherit_weight_scale) == (scan, inherit), (argv, a.calib_scan, a.inherit_weight_scale)
            if '--code' not in argv:                  # the dense code resolves to its unchanged defaults
                assert (a.bias, a.gain) == (18.0, 16.0) == (DEFAULT_BIAS, DEFAULT_GAIN)
    finally:
        rp.load_gpt2 = saved
        tmp.cleanup()


def _stub_gpt2(n_vocab=300, d=768, key_base=100, fill_base=200, n_fill=40, lq=6):
    """Replacements for load_gpt2 / make_text / token_states: 'token states' are a fixed random
    embedding of the token id, so the digit (key_base + key) is what identifies the key."""
    emb = np.random.default_rng(7).standard_normal((n_vocab, d)).astype(np.float32)

    def make_text(tok, n_ep, n_keys, L, dmax, n_pool, seed):
        rng = np.random.default_rng(seed)
        keys = (np.arange(n_ep) % n_keys).astype(np.int64)
        rng.shuffle(keys)
        ids = fill_base + rng.integers(0, n_fill, size=(n_ep, L))
        kp = rng.integers(2, L - 6, size=n_ep)                 # first appearance of the digit
        for e in range(n_ep):
            ids[e, kp[e]] = ids[e, kp[e] + 3] = key_base + keys[e]    # appears twice, like the real text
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
                                          '--chunk', '14', '--pool', '20', '--n-res', '60',
                                          '--token-steps', '20', '--batch', '100', '--calib-batch', '16',
                                          '--calib-n', '4', '--calib-tokens', '3'] + argv)   # short: GPU time
        with contextlib.redirect_stdout(io.StringIO()):          # the gate prints its progress
            rp.gate(a)
    finally:
        rp.load_gpt2, rp.make_text, rp.token_states = saved
    with open(os.path.join(out, 'gate.json')) as f:
        return json.load(f), a


def test_gate_end_to_end_wiring_with_stubbed_gpt2():
    """The new gate options end to end on a small synthetic chunk set (GPU): the calibration
    record, the weight-scale rule, the constant-u flag, u-probe n_test, the H1 probe, the ping
    primary and the input ceiling. It checks the wiring and the records, not any result."""
    if not torch.cuda.is_available():
        _skip("no CUDA: the real-GPU gate wiring (calibration, u-probe, ping) was NOT tested")
    L, E = 14, 100
    kw = ['--variants', 'FROZEN,STP_RES', '--code', 'kwta', '--k-active', '4', '--bias', '0.15',
          '--gain', '3', '--sel-bias', '3', '--target-hz', '5', '--u-offsets', '0,1,3,8',
          '--ping-amps', '0.8,1.65,3.3', '--ping-ms', '25', '--input-ceiling', '--hidden-probe']
    with tempfile.TemporaryDirectory() as d:
        res, a = _run_gate_stubbed(d, kw)
        # the same text and split, to know which test episodes a late offset drops
        T = _stub_gpt2()[1](None, E, 10, L, 1, 20, 0)
        y = T['keys']
        kpos = np.array([int(np.where(T['key_ids'][e] == T['key_tok'][y[e]])[0][0]) for e in range(E)])
        te = np.random.default_rng(2).permutation(E)[int(0.6 * E) + int(0.2 * E):]
        c = res['config']
        assert (c['code'], c['k_active'], c['bias'], c['gain'], c['sel_bias']) == ('kwta', 4, 0.15, 3.0, 3.0)
        assert c['target_hz'] == 5.0 and c['u_offsets'] == [0, 1, 3, 8] and c['ping_amps'] == [0.8, 1.65, 3.3]
        # --code kwta turns --calib-scan and --inherit-weight-scale ON by default (PLAN_ADDENDUM items 2-3)
        assert c['inherit_weight_scale'] is True and c['calib_scan'] is True
        assert c['ping_ms'] == 25.0 and c['ping_steps'] == 50
        assert c['unlabeled_inputs']['labels_used'] is False
        # the rate-matching window: the first tokens of a chunk (--calib-tokens 3 here, to keep the GPU time down;
        # the default window rule is checked in the stand-in test below)
        assert c['calib_window']['tokens'] == 3 and abs(c['calib_window']['ms'] - 3 * 10.0) < 1e-9
        fr, st = res['lobes']['FROZEN'], res['lobes']['STP_RES']
        # --target-hz calibrates FROZEN's weight_scale; STP_RES inherits it and matches rec_scale, by the scan
        cal = fr['calibration']
        assert cal['field'] == 'weight_scale' and cal['requested_target_hz'] == 5.0 and cal['scale'] == fr['weight_scale']
        if cal['bracketed']:
            assert abs(cal['rate_hz'] - 5.0) < 0.5, f"bracketed but {cal['rate_hz']} Hz for a 5 Hz target"
        assert st['weight_scale'] == fr['weight_scale'] and st['calibration']['field'] == 'rec_scale'
        assert st['calibration']['target_hz'] == cal['rate_hz'] and isinstance(st['calibration']['bracketed'], bool)
        assert cal['scan']['scan_bracketed'] is False and st['calibration']['scan']['scan_bracketed'] is True
        assert st['calibration']['scan']['scanned'] is True and len(st['calibration']['scan']['scales']) == 9
        # u-probe: FROZEN's u never moves (flagged); STP_RES's does
        assert fr['u_probe'] and all(v['constant'] for v in fr['u_probe'].values())
        assert fr['u_end_of_chunk']['constant'] and not st['u_end_of_chunk']['constant']
        assert not any(v['constant'] for v in st['u_probe'].values())
        for r in (fr, st):
            assert sorted(r['u_probe'], key=int) == ['0', '1', '3', '8']
            for k in (0, 1, 3, 8):
                n_exp = int(sum(kpos[e] + k < L for e in te))
                assert r['u_probe'][str(k)]['n_test'] == n_exp, (k, r['u_probe'][str(k)]['n_test'], n_exp)
                assert 0.0 <= r['u_probe'][str(k)]['acc'] <= 1.0
            assert r['u_probe']['0']['n_test'] == len(te) and r['u_probe']['8']['n_test'] < len(te), \
                "test needs an offset that drops episodes"
            assert r['u_end_of_chunk']['n_test'] == len(te)
        # H1 needs only --u-offsets: u_end_of_chunk is the same state as the hidden probe's u
        for r in (fr, st):
            assert r['u_end_of_chunk']['acc'] == r['hidden_state_end_of_chunk']['stp_u'], \
                "u_end_of_chunk and the hidden probe must read the same end-of-chunk u"
        # ping: all amplitudes reported; the primary is the best on VALIDATION, smaller on a tie
        for r in (fr, st):
            p = r['ping']
            assert p['ms'] == 25.0 and p['steps'] == 50 and sorted(p['amps'], key=float) == ['0.8', '1.65', '3.3']
            val = {float(q): v['val_acc'] for q, v in p['amps'].items()}
            best = max(sorted(val), key=lambda q: val[q])
            assert p['primary']['amp'] == best and p['primary']['selected_on'] == 'validation'
            assert p['primary']['acc'] == p['amps'][str(best)]['acc']
        # input ceiling: configured code and the dense default, no simulation
        ic = res['input_ceiling']
        assert ic['configured']['code'] == 'kwta' and ic['configured']['k_active'] == 4
        assert ic['dense_default']['code'] == 'dense' and ic['dense_default']['bias'] == 18.0 \
            and ic['dense_default']['gain'] == 16.0
        assert all(v['n_test'] == len(te) and 0 <= v['acc'] <= 1 for v in ic.values())
        assert ic['dense_default']['acc'] > 0.8, "a random embedding per key is separable by the dense code"


def test_gpu_calibrate_returns_the_scan_record():
    """_gpu_calibrate with a stand-in rate (no GPU): scan off keeps the old behaviour (closest end,
    bracketed False, no record); scan on returns the interior crossing closest to 5 and its record."""
    saved = rp._gpu_rate
    stp_res = LobeConfig(**{**SMALL, **VARIANTS['STP_RES']})
    frozen = LobeConfig(**{**SMALL, **VARIANTS['FROZEN']})
    two = _two_crossings(0.9, 3.6)
    try:
        rp._gpu_rate = lambda cfg, Zc, mu, sd: float(two(cfg.rec_scale))
        s0, ok0, rec0 = rp._gpu_calibrate(stp_res, None, None, None, 3.0)
        assert (s0, ok0, rec0) == (rp.CALIB_LO, False, None), (s0, ok0, rec0)
        s1, ok1, rec1 = rp._gpu_calibrate(stp_res, None, None, None, 3.0, scan=True, iters=30)
        assert ok1 and rec1['scanned'] and abs(np.log2(s1) - 3.6) < 1e-6 and rec1['chosen'] == s1
        assert rec1['prefer'] == rp.STP_PREFER_SCALE == 5.0 and len(rec1['crossings']) == 2
        # a narrower range [0.25, 2] holds only the lower root and its ends bracket the target: the
        # plain bisection answers and nothing is scanned
        # holds only the lower root and its ends bracket the target: STP_RES is scanned anyway (the rule is
        # applied whether or not the ends bracket), with one crossing, so the same answer
        s2, ok2, rec2 = rp._gpu_calibrate(stp_res, None, None, None, 3.0, lo=0.25, hi=2.0, scan=True, iters=30)
        assert ok2 and rec2['scanned'] and rec2['ends_bracket'] and abs(np.log2(s2) - 0.9) < 1e-6
        assert len(rec2['crossings']) == 1
        # FROZEN is matched through weight_scale, and a monotone rate needs no scan
        rp._gpu_rate = lambda cfg, Zc, mu, sd: 4.0 * cfg.weight_scale
        s3, ok3, rec3 = rp._gpu_calibrate(frozen, None, None, None, 3.0, scan=True)
        assert ok3 and rec3['scanned'] is False and abs(s3 - 0.75) < 0.01
        s4, ok4, rec4 = rp._gpu_calibrate(frozen, None, None, None, 3.0)
        assert ok4 and rec4 is None and s4 == s3
        # ends that bracket a target the rate crosses three times: rec_scale gets the rule (closest to 5), the
        # global weight scale (FROZEN) has no preferred value and keeps the plain bisection
        three = _three_crossings()
        rp._gpu_rate = lambda cfg, Zc, mu, sd: float(three(cfg.rec_scale if cfg.stp else cfg.weight_scale))
        s5, ok5, rec5 = rp._gpu_calibrate(stp_res, None, None, None, 3.0, scan=True, iters=30)
        assert ok5 and rec5['scanned'] and rec5['ends_bracket'] and abs(np.log2(s5) - 3.6) < 1e-6
        assert len(rec5['crossings']) == 3 and rec5['choice_margin'] > 0
        s6, ok6, rec6 = rp._gpu_calibrate(frozen, None, None, None, 3.0, scan=True, iters=30)
        assert ok6 and rec6['scanned'] is False and rec6['ends_bracket'] and rec6['scan_bracketed'] is False
        assert abs(np.log2(s6) - 3.6) > 0.5 and abs(three(s6) - 3.0) < 1e-3, "plain bisection, a crossing but not the rule's"
    finally:
        rp._gpu_rate = saved


def _fake_gpu_variant(cfg, Z, Zq, kpos, mu, sd, batch, seed, offsets=(), hidden=False, drive=None,
                      u_offsets=(), ping_amps=(), ping_steps=100):
    """Stand-in for the batched GPU run: right shapes, no simulation (the real one is covered by the
    end-to-end test above)."""
    E = len(Z)
    z = np.zeros((E, cfg.n_res), np.float32)
    return z, z.copy(), z.copy(), np.zeros(E), np.full((E, len(offsets), cfg.n_res), np.nan, np.float32), \
        None, dict(uoff=None, uend=None, ping={})


def test_gate_records_the_calibration_scan_and_the_weight_scale_rule_without_a_gpu():
    """--target-hz and --calib-scan end to end through gate() with stand-in rates (FROZEN: 4 Hz per
    unit of weight_scale; STP_RES: a rate with two crossings of FROZEN's rate in rec_scale, none at the
    ends of the range). Checks what lands in gate.json, on any machine."""
    saved = rp._gpu_rate, rp._gpu_gate_variant
    two = _two_crossings(0.9, 3.6)
    rp._gpu_rate = lambda cfg, Zc, mu, sd: float(two(cfg.rec_scale)) if cfg.stp else 4.0 * cfg.weight_scale
    rp._gpu_gate_variant = _fake_gpu_variant
    try:
        base = ['--variants', 'FROZEN,STP_RES', '--target-hz', '3']
        with tempfile.TemporaryDirectory() as d:                       # default: the closest end, no scan
            res, a = _run_gate_stubbed(d, base)
            fr, st = res['lobes']['FROZEN'], res['lobes']['STP_RES']
            assert fr['calibration']['bracketed'] and abs(fr['weight_scale'] - 0.75) < 0.01
            assert 'scan' not in fr['calibration'] and 'scan' not in st['calibration']
            assert st['calibration']['bracketed'] is False and st['rec_scale'] == rp.CALIB_LO
            assert res['config']['calib_scan'] is False and st['weight_scale'] == 1.0
        # the default window: >= 600 ms (about 3 tau_rec) of the chunk's first tokens, at most the chunk
        for extra, tokens in ((['--calib-tokens', '0'], 14),                          # 600 ms / 10 ms = 60, chunk of 14
                              (['--calib-tokens', '0', '--token-steps', '200'], 6),   # 600 ms / 100 ms
                              (['--calib-tokens', '0', '--token-steps', '1000'], 4),  # never fewer than 4
                              ([], 3)):                                               # explicit
            with tempfile.TemporaryDirectory() as d:
                res, a = _run_gate_stubbed(d, base + extra)
                w = res['config']['calib_window']
                assert w['tokens'] == tokens and abs(w['ms'] - tokens * a.token_steps * 0.5) < 1e-9, (extra, w)
        with tempfile.TemporaryDirectory() as d:                       # --calib-scan
            res, a = _run_gate_stubbed(d, base + ['--calib-scan', '--inherit-weight-scale'])
            fr, st = res['lobes']['FROZEN'], res['lobes']['STP_RES']
            assert fr['calibration']['scan']['scanned'] is False and fr['calibration']['bracketed']
            c, sc = st['calibration'], st['calibration']['scan']
            assert c['bracketed'] and sc['bracketed'] and sc['scanned'] and len(sc['crossings']) == 2
            assert c['scale'] == st['rec_scale'] == sc['chosen'] == sc['returned_scale']
            assert abs(np.log2(c['scale']) - 3.6) < 0.05, "the crossing nearer 1/U on a log scale"
            assert abs(c['rate_hz'] - c['target_hz']) < 0.05 and c['target_hz'] == fr['calibration']['rate_hz']
            assert len(sc['scales']) == len(sc['rates']) == 9 and sc['prefer'] == 5.0 and sc['target_hz'] == c['target_hz']
            assert res['config']['calib_scan'] is True and res['config']['stp_prefer_scale'] == 5.0
            assert st['weight_scale'] == fr['weight_scale'] != 1.0, "--inherit-weight-scale: STP_RES takes FROZEN's"
        # a default (dense) run with a fixed FROZEN scale: the new records are empty, STP_RES keeps weight_scale 1
        # unless --inherit-weight-scale is given (PLAN_ADDENDUM item 2), and then takes FROZEN's (recorded)
        for inherit in (False, True):
            with tempfile.TemporaryDirectory() as d:
                res, a = _run_gate_stubbed(d, ['--variants', 'FROZEN,STP_RES', '--fixed-scale', 'FROZEN=1.7']
                                           + (['--inherit-weight-scale'] if inherit else []))
                fr, st = res['lobes']['FROZEN'], res['lobes']['STP_RES']
                assert res['config']['code'] == 'dense' and res['config']['bias'] == 18.0 and res['config']['gain'] == 16.0
                assert 'input_ceiling' not in res and res['config']['input_ceiling'] is False
                for r in (fr, st):
                    assert r['u_probe'] is None and r['u_end_of_chunk'] is None and r['ping'] is None
                assert fr['weight_scale'] == 1.7 and fr['calibration'] == dict(field='weight_scale', scale=1.7, fixed=True)
                assert st['weight_scale'] == (1.7 if inherit else 1.0), f"inherit={inherit}: {st['weight_scale']}"
                assert st['calibration']['field'] == 'rec_scale'
                assert res['config']['inherit_weight_scale'] is inherit
    finally:
        rp._gpu_rate, rp._gpu_gate_variant = saved


def test_kwta_gate_defaults_to_the_registered_operating_point_flags_end_to_end():
    """Review 2: --calib-scan and --inherit-weight-scale are the registered kwta operating point (PLAN_ADDENDUM
    items 2-3), so forgetting them must not run the superseded reading. With the stand-in rates of the test above:
    a kwta gate has both on, records them, and --no-... turns each off; the dense gate has both off."""
    saved = rp._gpu_rate, rp._gpu_gate_variant
    two = _two_crossings(0.9, 3.6)
    rp._gpu_rate = lambda cfg, Zc, mu, sd: float(two(cfg.rec_scale)) if cfg.stp else 4.0 * cfg.weight_scale
    rp._gpu_gate_variant = _fake_gpu_variant
    kw = ['--variants', 'FROZEN,STP_RES', '--target-hz', '3', '--code', 'kwta', '--bias', '0.15', '--gain', '3']
    try:
        with tempfile.TemporaryDirectory() as d:                              # nothing said: both on
            res, a = _run_gate_stubbed(d, kw)
            fr, st = res['lobes']['FROZEN'], res['lobes']['STP_RES']
            assert res['config']['calib_scan'] is True and res['config']['inherit_weight_scale'] is True
            assert st['weight_scale'] == fr['weight_scale'] != 1.0
            sc = st['calibration']['scan']
            assert sc['scanned'] and len(sc['crossings']) == 2 and abs(np.log2(st['rec_scale']) - 3.6) < 0.05
            assert fr['calibration']['scan']['scanned'] is False              # FROZEN: ends bracket, plain bisection
        with tempfile.TemporaryDirectory() as d:                              # the superseded reading, asked for
            res, a = _run_gate_stubbed(d, kw + ['--no-calib-scan', '--no-inherit-weight-scale'])
            fr, st = res['lobes']['FROZEN'], res['lobes']['STP_RES']
            assert res['config']['calib_scan'] is False and res['config']['inherit_weight_scale'] is False
            assert st['weight_scale'] == 1.0 and 'scan' not in st['calibration'] and st['calibration']['bracketed'] is False
        with tempfile.TemporaryDirectory() as d:                              # the dense gate: both off, as it was
            res, a = _run_gate_stubbed(d, ['--variants', 'FROZEN,STP_RES', '--target-hz', '3'])
            assert res['config']['calib_scan'] is False and res['config']['inherit_weight_scale'] is False
            assert res['lobes']['STP_RES']['weight_scale'] == 1.0 and 'scan' not in res['lobes']['STP_RES']['calibration']
    finally:
        rp._gpu_rate, rp._gpu_gate_variant = saved


# ── 8. the probe rules (PLAN.md line 40, PLAN_ADDENDUM item 5) ───────────────────

_LAMS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def _ridge_case(seed, n_tr=60, n_va=40, n_te=100, K=40, noise=3.0):
    """Noisy prototypes: few samples, many features, so lambda matters. The test rows carry a mean shift, so
    standardising with them would show."""
    rng = np.random.default_rng(seed)
    proto = rng.standard_normal((10, K))

    def part(n, shift):
        y = np.arange(n) % 10
        rng.shuffle(y)
        return proto[y] * 0.5 + noise * rng.standard_normal((n, K)) + shift, y.astype(np.int64)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = part(n_tr, 0.0), part(n_va, 0.0), part(n_te, 2.0)
    return Xtr, ytr, Xva, yva, Xte, yte


def _dual_ridge(X, y, lam):
    """Ridge by the DUAL (n x n) solve, so it shares no code with run_passkey.ridge_fit's primal one."""
    return X.T @ np.linalg.solve(X @ X.T + lam * len(X) * np.eye(len(X)), np.eye(10)[y])


def _reference_probe(Xtr, ytr, Xva, yva, Xte, yte, select='val', refit='trainval', stdz='train'):
    """The registered rule written out again: standardise on train, choose lambda on validation (first
    maximum), refit on train + validation, score on test. The keywords break one rule at a time."""
    S = {'train': Xtr, 'trainval': np.r_[Xtr, Xva], 'all': np.r_[Xtr, Xva, Xte]}[stdz]
    mu, sd = S.mean(0), S.std(0) + 1e-6
    f = lambda X: (X - mu) / sd
    acc = lambda X, y, W: float(np.mean(np.argmax(f(X) @ W, 1) == y))
    Xs, ys = (Xva, yva) if select == 'val' else (Xte, yte)
    sc = {l: acc(Xs, ys, _dual_ridge(f(Xtr), ytr, l)) for l in _LAMS}
    best = max(_LAMS, key=sc.get)
    Xf, yf = (np.r_[Xtr, Xva], np.r_[ytr, yva]) if refit == 'trainval' else (Xtr, ytr)
    return acc(Xte, yte, _dual_ridge(f(Xf), yf, best)), best, sc[best]


def test_ridge_probe_ex_follows_the_registered_probe_rules():
    """Every probe of the gate goes through ridge_probe_ex. Its rules are registered: lambda is chosen on
    VALIDATION, the final fit is on TRAIN + VALIDATION, the standardisation is from TRAIN, and the test episodes
    never enter a fit or the choice of lambda. The data are chosen so that each wrong rule gives a different
    answer on many of them (a test that cannot tell the rules apart would prove nothing)."""
    n_diff = dict(select_on_test=0, refit_on_train_only=0, standardise_on_all=0)
    for seed in range(20):
        d = _ridge_case(seed)
        good = _reference_probe(*d)
        got = ridge_probe_ex(*d, 10)
        assert abs(got[0] - good[0]) < 1e-12 and got[1] == good[1] and abs(got[2] - good[2]) < 1e-12, (seed, got, good)
        assert ridge_probe(*d, 10) == got[:2]
        for name, kw in (('select_on_test', dict(select='test')), ('refit_on_train_only', dict(refit='train')),
                         ('standardise_on_all', dict(stdz='all'))):
            bad = _reference_probe(*d, **kw)
            n_diff[name] += int((bad[0], bad[1]) != (good[0], good[1]))
    assert all(v >= 5 for v in n_diff.values()), f"the datasets must separate the rules: {n_diff}"


def test_ridge_probe_ex_fits_only_what_the_rules_allow():
    """White box: record what ridge_fit is given. The lambda-selection fits see standardised TRAIN rows only; the final
    fit sees standardised TRAIN + VALIDATION rows (standardisation still from train) with the validation-chosen
    lambda; and nothing the probe fits or chooses depends on the test rows or labels."""
    saved = rp.ridge_fit
    calls = []

    def recording(X, y, n_cls, lam):
        calls.append((np.array(X), np.array(y), float(lam)))
        return saved(X, y, n_cls, lam)
    try:
        rp.ridge_fit = recording
        for seed in range(6):
            Xtr, ytr, Xva, yva, Xte, yte = _ridge_case(seed)
            calls.clear()
            acc, lam, va = ridge_probe_ex(Xtr, ytr, Xva, yva, Xte, yte, 10)
            first = [c for c in calls]
            assert len(first) == len(_LAMS) + 1
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            for (X, y, l), want in zip(first[:-1], _LAMS):
                assert l == want and X.shape == Xtr.shape and np.allclose(X, (Xtr - mu) / sd) and np.array_equal(y, ytr), \
                    "selection fits must be on standardised train rows only"
            Xf, yf, lf = first[-1]
            assert Xf.shape == (len(Xtr) + len(Xva), Xtr.shape[1]), "the final fit must be on train + validation"
            assert np.allclose(Xf, (np.r_[Xtr, Xva] - mu) / sd), "train-only standardisation"
            assert np.array_equal(yf, np.r_[ytr, yva])
            # lambda is the first validation maximum, computed independently
            want_lam, want_va = _reference_probe(Xtr, ytr, Xva, yva, Xte, yte)[1:]
            assert lf == lam == want_lam and abs(va - want_va) < 1e-12
            # change the test rows and labels beyond recognition: no fit, no lambda and no validation score moves
            rng = np.random.default_rng(100 + seed)
            calls.clear()
            acc2, lam2, va2 = ridge_probe_ex(Xtr, ytr, Xva, yva, 50.0 * rng.standard_normal(Xte.shape),
                                             rng.permutation(yte), 10)
            assert (lam2, va2) == (lam, va), "the choice of lambda depends on the test episodes"
            assert len(calls) == len(first) and all(
                np.array_equal(c[0], f[0]) and np.array_equal(c[1], f[1]) and c[2] == f[2]
                for c, f in zip(calls, first)), "a fit depends on the test episodes"
    finally:
        rp.ridge_fit = saved


# ── 9. the batched gate run: which token's state is reported ─────────────────

def test_gate_variant_reports_the_state_after_the_right_token():
    """Review 2: u-probe(k) must read the facilitation u at the END of token kpos + k (PLAN), u_end_of_chunk the u
    after the closing gap. _gpu_gate_variant (CPU engine) is compared with an independent run that steps the same
    lobe token by token and records the state itself: an off-by-one index (kpos + k - 1) or a wrong window moves
    these numbers. Also the encode / end / decay windows and the read."""
    L, E = 12, 5
    mu, sd = np.zeros(8, np.float32), np.ones(8, np.float32)
    Z = np.stack([_seq(L, seed=20 + e) for e in range(E)])
    Zq = _seq(3, seed=99)
    kpos = np.array([1, 3, 6, 10, 0])
    u_off, offs, seed = (0, 1, 2, 4, 8), (0, 1, 4), 5
    for name in ('FROZEN', 'STP_RES'):
        cfg = _cfg(name)
        ENC, END, READ, rates, DEC, HID, extra = rp._gpu_gate_variant(
            cfg, Z, Zq, kpos, mu, sd, batch=E, seed=seed, offsets=offs, u_offsets=u_off, device='cpu')
        with rp._quiet():
            tmpl = Lobe(cfg, mu, sd)
        bl = BatchedLobe(tmpl, batch=E, device='cpu', seed=seed * 100_003)       # same lobe, same noise stream
        C, U = [], []
        for t in range(L):                                    # token by token, recording the state after each
            C.append(bl.run(bl.encode(torch.as_tensor(Z[:, t])), cfg.token_steps, record=True)[:, bl.res].numpy())
            U.append(bl.stp_u[:, bl.res].numpy().copy())
        bl.run(None, cfg.gap_steps)                           # the silent gap that closes the chunk
        U_end = bl.stp_u[:, bl.res].numpy().copy()
        R = bl.read_seq(Zq).numpy()
        C, U = np.stack(C, 1), np.stack(U, 1)                 # [E, L, n_res]
        want = np.full((E, len(u_off), cfg.n_res), np.nan, np.float32)
        for e in range(E):
            for i, k in enumerate(u_off):
                if kpos[e] + k < L:
                    want[e, i] = U[e, kpos[e] + k]
        assert np.isnan(want).any() and not np.isnan(want[:, 0]).any(), "need offsets that run past the chunk"
        uoff = extra['uoff']
        assert np.array_equal(np.isnan(uoff), np.isnan(want)), f"{name}: the dropped (kpos + k >= L) episodes differ"
        assert np.array_equal(uoff, want, equal_nan=True), f"{name}: u-probe(k) is not the state after token kpos + k"
        assert np.array_equal(extra['uend'], U_end), f"{name}: u_end_of_chunk is not the u after the closing gap"
        if name == 'STP_RES':
            # the test must be able to tell the neighbouring tokens apart (u evolves), or an off-by-one would pass
            for e in range(E):
                for i, k in enumerate(u_off):
                    t = kpos[e] + k
                    if 1 <= t < L:
                        assert not np.array_equal(U[e, t], U[e, t - 1]), (e, k)
                        assert not np.array_equal(uoff[e, i], U[e, t - 1])
            assert not np.array_equal(U_end, U[:, -1]), "the gap must move u, so the end-of-chunk state is its own"
        else:
            assert rows_constant(extra['uend']) and all(rows_constant(uoff[:, i]) for i in range(len(u_off)))
        # the other windows of the same function
        for e in range(E):
            p = kpos[e]
            assert np.array_equal(ENC[e], C[e, p:p + 4].sum(0)), (name, e)
            for i, k in enumerate(offs):
                if p + k + 2 <= L:
                    assert np.array_equal(DEC[e, i], C[e, p + k:p + k + 2].sum(0)), (name, e, k)
                else:
                    assert np.isnan(DEC[e, i]).all()
        assert np.array_equal(END, C[:, -4:].sum(1)) and np.array_equal(READ, R)
        assert np.allclose(rates, C.sum(1).mean(1) / (L * cfg.token_steps * cfg.dt))
        assert float(C.sum()) > 50, "a silent lobe would make every comparison trivial"


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed, skipped = 0, []
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}")
        except Skipped as e:
            skipped.append(t.__name__); print(f"  SKIP  {t.__name__}: {e}")
        except Exception as e:
            failed += 1; print(f"  FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed - len(skipped)}/{len(tests)} passed, {len(skipped)} skipped, {failed} failed")
    if skipped and ('--require-gpu' in sys.argv or os.environ.get('REQUIRE_GPU') == '1'):
        print(f"FAIL: --require-gpu, but {len(skipped)} test(s) were skipped: {', '.join(skipped)}")
        failed += len(skipped)
    elif skipped:
        print(f"NOTE: {len(skipped)} test(s) skipped, so this run did NOT cover: {', '.join(skipped)} "
              "(pass --require-gpu to fail on a skip)")
    return failed


if __name__ == '__main__':
    import contextlib, io
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()) as buf:   # BrainNet is chatty
        n_failed = _run_all()
    print('\n'.join(l for l in buf.getvalue().splitlines() if not l.startswith('[BrainNet]') and l.strip()))
    sys.exit(1 if n_failed else 0)
