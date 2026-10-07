"""
Tests for src/lobe.py — the BrainNet memory lobe used by run_passkey.py.

Run directly (`python tests/test_lobe.py`) or with pytest.
"""
import os, sys, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
from lobe import Lobe, LobeConfig, VARIANTS, build_lobe, bisect_scale

SMALL = dict(n_channels=8, n_res=60, k_in=6, k_res=6)


def _zs(n, k=8, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(k).astype(np.float32) for _ in range(n)]


def _state(lobe):
    """Everything a later write could depend on, as plain tensors."""
    b = lobe.brain
    pop, syn = b.population, b.synapses
    return dict(W=syn.W.clone(), V=pop.V.clone(), g_e=pop.g_e.clone(), g_i=pop.g_i.clone(),
                w_adapt=pop.w_adapt.clone(), fr=pop.firing_rate.clone(),
                stp_u=syn.stp_u.clone(), stp_x=syn.stp_x.clone(),
                tp=syn.trace_pre.clone(), tq=syn.trace_post.clone(),
                step_i=torch.tensor(b.step_i), rng=torch.get_rng_state())


def _equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_build_layout_and_dale():
    """Sensory neurons are excitatory and receive nothing; the reservoir obeys Dale."""
    cfg = LobeConfig(**SMALL)
    b = build_lobe(cfg)
    assert b.N == cfg.N == 2 * 8 + 60
    inh = b.population.is_inhibitory
    assert not inh[:cfg.n_sensory].any(), "a sensory neuron is inhibitory"
    assert int(inh[cfg.n_sensory:].sum()) == round(0.2 * 60)
    assert torch.equal(b.population.sign, torch.where(inh, -1.0, 1.0))
    into_sensory = b.synapses.mask[:, :cfg.n_sensory]
    assert not into_sensory.any(), "a synapse targets a sensory neuron"
    assert b.synapses.mask[:cfg.n_sensory, cfg.n_sensory:].any(), "no input projection"


def test_encode_on_off():
    """ON neuron carries max(z,0), OFF neuron max(-z,0), after standardisation."""
    cfg = LobeConfig(**SMALL, gain=10.0)
    mu, sd = np.full(8, 1.0, np.float32), np.full(8, 2.0, np.float32)
    lobe = Lobe(cfg, mu, sd)
    z = np.array([3, -1, 1, 5, -3, 1, 1, 1], np.float32)      # standardised: 1,-1,0,2,-2,0,0,0
    I = lobe.encode(z).numpy()
    assert np.allclose(I[:8], [10, 0, 0, 20, 0, 0, 0, 0])
    assert np.allclose(I[8:16], [0, 10, 0, 0, 20, 0, 0, 0])
    assert np.allclose(I[16:], 0)
    assert np.allclose(lobe.encode(z, ping=2.0).numpy()[:16], np.r_[I[:8], I[8:16]] + 2.0)
    # push-pull with a resting bias: ON = max(b + g x, 0), OFF = max(b - g x, 0)
    lb = Lobe(LobeConfig(**SMALL, gain=10.0, bias=15.0), mu, sd)
    Ib = lb.encode(z).numpy()                        # x = 1,-1,0,2,-2,0,0,0
    assert np.allclose(Ib[:8], [25, 5, 15, 35, 0, 15, 15, 15])
    assert np.allclose(Ib[8:16], [5, 25, 15, 0, 35, 15, 15, 15])


def test_frozen_weights_never_change():
    """Also at a large weight_scale: the w_max bound must scale with the weights,
    or the library's per-step clamp would silently cut every scaled synapse."""
    for scale in (1.0, 4.0):
        lobe = Lobe(LobeConfig(**SMALL, **VARIANTS['FROZEN'], weight_scale=scale))
        W0 = lobe.weights()
        assert float(W0.max()) > 2.0 or scale == 1.0, "test needs weights above the default w_max"
        for z in _zs(5):
            lobe.write(z)
        assert torch.equal(W0, lobe.weights()), f"weights changed at weight_scale={scale}"


def test_wiring_never_changes():
    """No synapse is ever formed or removed in a lobe. Regression: BrainNet's
    growth cone sweeps at step 0 (step_i % seek_interval == 0) and used to wire
    together every pair of neurons that fired on that first step. The negative
    control shows the test catches that: with the library's default threshold
    the same input does grow synapses."""
    for name in ('FROZEN', 'STP'):
        for threshold, should_change in ((None, False), (0.35, True)):
            cfg = LobeConfig(**SMALL, **VARIANTS[name], bias=18.0, gain=40.0,
                             weight_scale=4.0 if name == 'STP' else 1.0)
            lobe = Lobe(cfg)
            if threshold is not None:                    # negative control: old behaviour
                lobe.brain.params.seek_corr_threshold = threshold
            m0 = lobe.brain.synapses.mask.clone()
            torch.manual_seed(0)
            s, _ = lobe.brain.step(lobe.encode(_zs(1)[0]), dt=cfg.dt)   # step 0
            assert int(s.sum()) > 1, "test needs several neurons firing on step 0"
            for z in _zs(2):
                lobe.write(z)
            changed = int((m0 != lobe.brain.synapses.mask).sum())
            if should_change:
                assert changed > 0, f"{name}: negative control grew no synapses"
            else:
                assert changed == 0, f"{name}: {changed} synapses changed"


def test_reservoir_only_stp():
    """STP_RES: the STP mask covers reservoir axons only, and rec_scale scales
    reservoir->reservoir weights only, within the weight bound."""
    base = LobeConfig(**SMALL, seed=8)
    f = Lobe(base).weights()
    r = Lobe(LobeConfig(**SMALL, seed=8, **VARIANTS['STP_RES'], rec_scale=3.0))
    m = r.brain.synapses.stp_mask
    assert m is not None and not m[:base.n_sensory].any() and m[base.n_sensory:].all()
    W = r.weights()
    s = base.n_sensory
    assert torch.equal(W[:s], f[:s]), "input weights must not change"
    assert torch.allclose(W[s:, s:], 3.0 * f[s:, s:]), "recurrent weights must scale by rec_scale"
    assert float(W.max()) <= r.brain.params.w_max, "scaled weights exceed w_max"
    assert Lobe(LobeConfig(**SMALL, **VARIANTS['STP'])).brain.synapses.stp_mask is None


def test_bisect_scale_finds_either_direction():
    """Rate can rise with the scale (all weights) or fall with it (recurrent
    inhibition); calibration must hit the target either way, and report when the
    target is out of reach instead of silently returning a bound."""
    for f in (lambda v: 10.0 * v, lambda v: 100.0 / v):
        s, ok = bisect_scale(f, 37.0, 0.25, 64.0, iters=30)
        assert ok and abs(f(s) - 37.0) < 1e-3, f"missed target: {f(s)}"
    s, ok = bisect_scale(lambda v: 5.0 + 0 * v, 37.0, 0.25, 64.0)
    assert not ok and s in (0.25, 64.0)


def test_mechanisms_leave_their_trace():
    """STDP moves weights; STP moves facilitation; FROZEN moves neither."""
    for name, flags in VARIANTS.items():
        scale = 4.0 if flags['stp'] else 1.0                 # STP needs more weight to fire
        lobe = Lobe(LobeConfig(**SMALL, **flags, weight_scale=scale))
        W0, u0 = lobe.weights(), lobe.brain.synapses.stp_u.clone()
        for z in _zs(5):
            lobe.write(z)
        moved_w = not torch.equal(W0, lobe.weights())
        moved_u = not torch.equal(u0, lobe.brain.synapses.stp_u)
        assert moved_w == flags['stdp'], f"{name}: weights moved={moved_w}"
        assert moved_u == flags['stp'], f"{name}: facilitation moved={moved_u}"


def test_read_does_not_disturb_the_lobe():
    """A read leaves every state tensor, the step counter and the RNG untouched,
    so the stream continues exactly as if no read had happened."""
    for name in ('FROZEN', 'STDP_STP'):
        flags = VARIANTS[name]
        scale = 4.0 if flags['stp'] else 1.0
        cfg = LobeConfig(**SMALL, **flags, weight_scale=scale, seed=3)
        zs, cue = _zs(6, seed=1), _zs(1, seed=9)[0]

        a = Lobe(cfg); torch.manual_seed(0)
        for z in zs[:3]: a.write(z)
        before = _state(a)
        feats = a.read(cue)
        assert _equal(before, _state(a)), f"{name}: read changed the lobe"
        for z in zs[3:]: a.write(z)

        b = Lobe(cfg); torch.manual_seed(0)
        for z in zs: b.write(z)
        assert _equal(_state(a), _state(b)), f"{name}: stream diverged after a read"
        assert feats.shape == (60,) and feats.sum() >= 0


def test_read_matches_a_real_presentation():
    """A read returns what presenting the cue to the lobe itself would return."""
    cfg = LobeConfig(**SMALL, **VARIANTS['STDP'], seed=5)
    zs, cue = _zs(3, seed=2), _zs(1, seed=4)[0]
    a = Lobe(cfg)
    for z in zs: a.write(z)
    rng = torch.get_rng_state()
    via_read = a.read(cue)
    torch.set_rng_state(rng)
    direct = a._run(a.encode(cue), cfg.read_steps, record=True)[a.res].numpy()
    assert np.array_equal(via_read, direct)


def test_sequence_write_and_read():
    """write_seq of one item for write_steps equals write(); read_seq never
    disturbs the lobe and returns the counts a real presentation would."""
    cfg = LobeConfig(**SMALL, **VARIANTS['STDP'], seed=7, token_steps=40)   # = write_steps
    z = _zs(1, seed=3)[0]
    a, b = Lobe(cfg), Lobe(cfg)
    torch.manual_seed(0); ca = a.write(z)
    torch.manual_seed(0); cb = b.write_seq(z[None])
    assert cb.shape == (1, 60) and np.array_equal(ca, cb[0])
    assert _equal(_state(a), _state(b)), "write_seq([z]) diverged from write(z)"

    seq, cue = np.stack(_zs(5, seed=4)), np.stack(_zs(3, seed=5))
    c = Lobe(cfg); torch.manual_seed(1)
    per_token = c.write_seq(seq)
    assert per_token.shape == (5, 60)
    before = _state(c)
    got = c.read_seq(cue)
    assert _equal(before, _state(c)), "read_seq changed the lobe"
    rng = torch.get_rng_state()
    direct = sum(c._run(c.encode(z), cfg.token_steps, record=True) for z in cue)[c.res].numpy()
    torch.set_rng_state(rng)
    assert np.array_equal(got, direct), "read_seq differs from presenting the cue"


DRIVE = dict(SMALL, bias=18.0, gain=16.0, token_steps=10)     # near-threshold, spikes at gain 1


def test_write_seq_drive_of_ones_is_the_plain_path():
    """drive=None is the unmodified path, and a drive of all ones changes nothing:
    identical counts and a bit-identical state afterwards (x1.0 is exact)."""
    for name, scale in (('FROZEN', 1.0), ('STP', 4.0)):
        cfg = LobeConfig(**DRIVE, **VARIANTS[name], weight_scale=scale, seed=6)
        seq = np.stack(_zs(5, seed=3))
        a, b = Lobe(cfg), Lobe(cfg)
        torch.manual_seed(2); ca = a.write_seq(seq)
        torch.manual_seed(2); cb = b.write_seq(seq, drive=np.ones(5))
        assert ca.sum() > 0, f"{name}: no spikes, test is vacuous"
        assert np.array_equal(ca, cb), f"{name}: drive of ones changed the counts"
        assert _equal(_state(a), _state(b)), f"{name}: drive of ones changed the state"
        c = Lobe(cfg)
        torch.manual_seed(2); cc = c.write_seq(seq, drive=0.5 * np.ones(5))
        assert not np.array_equal(ca, cc), f"{name}: halving the drive changed nothing"


def test_write_seq_drive_scales_the_sensory_current():
    """Item t is presented as drive[t] * encode(z_t): drive 0 gives the sensory
    sheet no input current at all, and the sheet then fires at noise level only."""
    cfg = LobeConfig(**DRIVE, seed=1)
    lobe = Lobe(cfg)
    seq, dr = np.stack(_zs(4, seed=8)), np.array([1.0, 0.0, 0.5, 2.0], np.float32)
    seen = []
    orig = lobe._run

    def spy(I, steps, record=False):
        seen.append(None if I is None else I.clone())
        return orig(I, steps, record)
    lobe._run = spy
    torch.manual_seed(0)
    lobe.write_seq(seq, drive=dr)
    assert len(seen) == 5 and seen[4] is None, "expected 4 items then the silent gap"
    for t in range(4):
        assert torch.equal(seen[t], lobe.encode(seq[t]) * float(dr[t])), f"item {t}: wrong current"
        assert not seen[t][2 * cfg.n_channels:].any(), "reservoir neurons must get no input"
    assert not seen[1].any(), "drive 0 must leave no input current"
    assert seen[0].any() and seen[3].any()
    # dynamics: a silent item leaves the sensory sheet at noise level
    torch.manual_seed(1); full = orig(lobe.encode(seq[0]), 10, record=True)[:cfg.n_sensory].sum()
    torch.manual_seed(1); none = orig(seen[1], 10, record=True)[:cfg.n_sensory].sum()
    assert full > 20 and none <= 0.05 * full, f"sensory spikes: {int(full)} at gain 1, {int(none)} at 0"


def test_write_seq_drive_is_validated():
    lobe = Lobe(LobeConfig(**DRIVE))
    seq = np.stack(_zs(3))
    for bad in (np.ones(2), np.ones((3, 1)), np.array([1.0, -0.1, 1.0]), np.array([1.0, np.nan, 1.0])):
        try:
            lobe.write_seq(seq, drive=bad)
        except ValueError:
            continue
        raise AssertionError(f"drive {bad.tolist()} should be refused")


def test_deterministic_given_seed():
    cfg = LobeConfig(**SMALL, **VARIANTS['STDP'], seed=11)
    outs = []
    for _ in range(2):
        torch.manual_seed(0)
        lobe = Lobe(cfg)
        outs.append(np.concatenate([lobe.write(z) for z in _zs(4)] + [lobe.read(_zs(1)[0])]))
    assert np.array_equal(outs[0], outs[1])


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t(); print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == '__main__':
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()) as buf:   # BrainNet is chatty
        n_failed = _run_all()
    print('\n'.join(l for l in buf.getvalue().splitlines() if not l.startswith('[BrainNet]') and l.strip()))
    sys.exit(1 if n_failed else 0)
