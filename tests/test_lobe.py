"""
Tests for src/lobe.py — the BrainNet memory lobe used by run_passkey.py.

Run directly (`python tests/test_lobe.py`) or with pytest.
"""
import os, sys, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
from lobe import Lobe, LobeConfig, VARIANTS, build_lobe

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
