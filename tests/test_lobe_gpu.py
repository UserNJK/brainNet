"""
Tests for src/lobe_gpu.py — the batched lobe engine must reproduce Lobe.

Run directly (`python tests/test_lobe_gpu.py`) or with pytest.
"""
import os, sys, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import torch
from lobe import Lobe, LobeConfig, VARIANTS
from lobe_gpu import BatchedLobe

SMALL = dict(n_channels=8, n_res=60, k_in=6, k_res=6, bias=18.0, gain=16.0, token_steps=10)


def _seq(L, k=8, seed=0):
    return np.random.default_rng(seed).standard_normal((L, k)).astype(np.float32)


def test_batch_of_one_reproduces_lobe_spike_for_spike():
    """CPU, batch 1, same global seed: identical counts for writes and reads."""
    for name, scale, rec in (('FROZEN', 1.0, 1.0), ('STP', 4.0, 1.0), ('STP_RES', 1.0, 3.0)):
        cfg = LobeConfig(**SMALL, **VARIANTS[name], weight_scale=scale, rec_scale=rec, seed=2)
        tmpl = Lobe(cfg)
        Z, Zq = _seq(6, seed=1), _seq(2, seed=2)
        ref = tmpl._copy(); torch.manual_seed(7)
        Cr, Rr = ref.write_seq(Z), ref.read_seq(Zq)
        bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(7)
        Cb, Rb = bl.write_seq(Z[None]).numpy()[0], bl.read_seq(Zq).numpy()[0]
        assert Cr.sum() > 0, f"{name}: no spikes, test is vacuous"
        assert np.array_equal(Cr, Cb), f"{name}: write counts differ"
        assert np.array_equal(Rr, Rb), f"{name}: read counts differ"
        # and the full state after the stream
        pop = ref.brain.population
        for k in ('V', 'g_e', 'g_i', 'w_adapt', 'ref_count'):
            assert torch.equal(getattr(pop, k), getattr(bl, k)[0]), f"{name}: {k} differs"


def test_batch_elements_are_independent():
    """Noise off: each element evolves exactly as it would alone."""
    cfg = LobeConfig(**SMALL, **VARIANTS['STP'], weight_scale=4.0, noise_std=0.0, seed=3)
    tmpl = Lobe(cfg)
    Z = np.stack([_seq(5, seed=s) for s in (10, 11, 12)])        # [3, L, K]
    together = BatchedLobe(tmpl, batch=3, device='cpu').write_seq(Z).numpy()
    for i in range(3):
        alone = BatchedLobe(tmpl, batch=1, device='cpu').write_seq(Z[i:i + 1]).numpy()[0]
        assert np.array_equal(together[i], alone), f"element {i} depends on its batch-mates"
    assert not np.array_equal(together[0], together[1]), "different inputs gave identical output"


DRIVE = np.array([1.0, 0.5, 0.0, 0.25, 1.0, 2.0], np.float32)     # a non-trivial gain profile


def test_batch_of_one_reproduces_lobe_with_a_drive():
    """CPU, batch 1, same seed, a per-token input gain: identical counts, reads and
    state to Lobe.write_seq(drive=). A [L] drive broadcasts to the batch."""
    for name, scale, rec in (('FROZEN', 1.0, 1.0), ('STP_RES', 1.0, 3.0)):
        cfg = LobeConfig(**SMALL, **VARIANTS[name], weight_scale=scale, rec_scale=rec, seed=2)
        tmpl = Lobe(cfg)
        Z, Zq = _seq(6, seed=1), _seq(2, seed=2)
        ref = tmpl._copy(); torch.manual_seed(7)
        Cr, Rr = ref.write_seq(Z, drive=DRIVE), ref.read_seq(Zq)
        for dr in (DRIVE[None], DRIVE):                    # [1, L] and [L]
            bl = BatchedLobe(tmpl, batch=1, device='cpu'); torch.manual_seed(7)
            Cb, Rb = bl.write_seq(Z[None], drive=dr).numpy()[0], bl.read_seq(Zq).numpy()[0]
            assert Cr.sum() > 0, f"{name}: no spikes, test is vacuous"
            assert np.array_equal(Cr, Cb), f"{name}: write counts differ"
            assert np.array_equal(Rr, Rb), f"{name}: read counts differ"
            pop = ref.brain.population
            for k in ('V', 'g_e', 'g_i', 'w_adapt', 'ref_count'):
                assert torch.equal(getattr(pop, k), getattr(bl, k)[0]), f"{name}: {k} differs"
        plain = tmpl._copy(); torch.manual_seed(7)
        assert not np.array_equal(Cr, plain.write_seq(Z)), f"{name}: the drive changed nothing"


def test_drive_none_equals_ones_and_rows_are_independent():
    """drive=None is bit-identical to a drive of ones (same engine seed); with
    noise off, each row evolves with its own drive exactly as it would alone."""
    cfg = LobeConfig(**SMALL, **VARIANTS['FROZEN'], seed=3)
    tmpl, Z = Lobe(cfg), np.stack([_seq(6, seed=s) for s in (10, 11, 12)])
    a = BatchedLobe(tmpl, batch=3, device='cpu', seed=4).write_seq(Z).numpy()
    b = BatchedLobe(tmpl, batch=3, device='cpu', seed=4).write_seq(Z, drive=np.ones((3, 6))).numpy()
    assert a.sum() > 0 and np.array_equal(a, b), "drive of ones differs from drive=None"

    quiet = LobeConfig(**SMALL, **VARIANTS['STP'], weight_scale=4.0, noise_std=0.0, seed=3)
    tq = Lobe(quiet)
    D = np.stack([DRIVE, DRIVE[::-1], np.full(6, 0.5, np.float32)])
    together = BatchedLobe(tq, batch=3, device='cpu').write_seq(Z, drive=D).numpy()
    for i in range(3):
        alone = BatchedLobe(tq, batch=1, device='cpu').write_seq(Z[i:i + 1], drive=D[i:i + 1]).numpy()[0]
        assert np.array_equal(together[i], alone), f"row {i} depends on its batch-mates"
    plain = BatchedLobe(tq, batch=3, device='cpu').write_seq(Z).numpy()
    assert not np.array_equal(together, plain), "the per-row drive changed nothing"


def test_drive_is_validated():
    bl = BatchedLobe(Lobe(LobeConfig(**SMALL)), batch=2, device='cpu')
    Z = np.stack([_seq(4, seed=s) for s in (0, 1)])
    for bad in (np.ones((2, 3)), np.ones((3, 4)), np.ones(5),
                np.array([[1, 1, -1, 1]] * 2, np.float32), np.full((2, 4), np.nan, np.float32)):
        try:
            bl.write_seq(Z, drive=bad)
        except ValueError:
            continue
        raise AssertionError(f"drive of shape {bad.shape} should be refused")


def test_read_does_not_disturb():
    cfg = LobeConfig(**SMALL, **VARIANTS['STP'], weight_scale=4.0, seed=4)
    bl = BatchedLobe(Lobe(cfg), batch=4, device='cpu', seed=1)
    bl.write_seq(np.stack([_seq(4, seed=s) for s in range(4)]))
    snap = {k: getattr(bl, k).clone() for k in BatchedLobe._STATE}
    g = bl.gen.get_state()
    bl.read_seq(_seq(3, seed=9))
    for k, v in snap.items():
        assert torch.equal(v, getattr(bl, k)), f"read changed {k}"
    assert torch.equal(g, bl.gen.get_state()), "read advanced the engine's RNG"


def test_weight_plasticity_is_refused():
    for name in ('STDP', 'STDP_STP'):
        try:
            BatchedLobe(Lobe(LobeConfig(**SMALL, **VARIANTS[name])), batch=2, device='cpu')
        except NotImplementedError:
            continue
        raise AssertionError(f"{name} should raise NotImplementedError")


def test_gpu_matches_cpu_without_noise():
    """Noise off, same inputs: the GPU run matches the CPU run. Float summation
    order can differ between devices, so allow a tiny fraction of differences."""
    if not torch.cuda.is_available():
        print("    (no CUDA: skipped)"); return
    cfg = LobeConfig(**SMALL, **VARIANTS['FROZEN'], noise_std=0.0, seed=5)
    tmpl = Lobe(cfg)
    Z = np.stack([_seq(8, seed=s) for s in range(16)])
    c = BatchedLobe(tmpl, batch=16, device='cpu').write_seq(Z).numpy()
    g = BatchedLobe(tmpl, batch=16, device='cuda').write_seq(Z).cpu().numpy()
    assert c.sum() > 0
    frac = np.abs(c - g).sum() / c.sum()
    assert frac < 0.01, f"GPU and CPU spike counts differ by {frac:.3%}"
    D = np.random.default_rng(1).uniform(0, 1.5, (16, 8)).astype(np.float32)   # per-token gain
    c = BatchedLobe(tmpl, batch=16, device='cpu').write_seq(Z, drive=D).numpy()
    g = BatchedLobe(tmpl, batch=16, device='cuda').write_seq(Z, drive=D).cpu().numpy()
    frac = np.abs(c - g).sum() / c.sum()
    assert frac < 0.01, f"with a drive, GPU and CPU spike counts differ by {frac:.3%}"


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
