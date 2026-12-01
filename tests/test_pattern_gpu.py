"""
Tests for bioneuron.pattern_gpu — the batched pattern-study engine.

  CPU, exact=True   records identical, bit for bit, to pattern_battery.run_session
                    (the published path), for mixed conditions and seeds in one
                    batch. This is the proof that the batched step is core's step.
  GPU               repeatable bit for bit; a session's record does not depend on
                    the batch it shares; CUDA-graph replay == eager launches; with
                    the reference's CPU noise streamed in, the GPU reproduces the
                    CPU records. With grow=True the correlation's summation order
                    differs from the CPU, so grown GPU runs are repeatable but
                    are not compared with the CPU bit for bit.

Run directly (`python tests/test_pattern_gpu.py`) or with pytest; GPU tests skip
without CUDA. The CPU reference is necessarily run on the CPU.
"""
import json
import math

import pytest
import torch

from bioneuron import pattern_battery as pb
from bioneuron import pattern_gpu as pg

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# Small but complete: warmup (300) + one trial crosses step 500, so homeostatic
# scaling runs; two legacy blocks, a 6-trial analysis batch and the exemplar sweep.
TINY = dict(N=150, n_trials=8, n_test_blocks=2, probes_per_noise=2, batch=6,
            exemplar_reps=1, verbose=False)
MIXED = [('LEARN', 0), ('SHUFFLED', 1), ('FROZEN', 0), ('HOMEO', 2)]


def _same(a, b, path='rec'):
    """Exact equality of two records (NaN == NaN), with the first difference named."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {set(a) ^ set(b)}"
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), f"{path}: nan vs {b!r}"
    else:
        assert type(a) is type(b) and a == b, f"{path}: {a!r} vs {b!r}"


def _J(r):
    return json.dumps(r, sort_keys=True)


def _reference(specs, **kw):
    torch.set_num_threads(1)
    return [pb.run_session(c, seed=s, device=torch.device('cpu'), **kw) for c, s in specs]


# ── CPU: bit-exact against the published path ────────────────────────

def test_cpu_exact_reproduces_run_session_mixed_conditions():
    kw = dict(TINY, taskdef=pb.task_def('shapes'))
    ref = _reference(MIXED[:2] + MIXED[2:3], **kw)
    got = pg.run_sessions_batched(MIXED[:2] + MIXED[2:3], device='cpu', exact=True, **kw)
    for r, g in zip(ref, got):
        assert sum(r['train_curve']) > 0 or r['test_blocks'], "vacuous session"
        _same(r, g, f"{r['condition']}/s{r['seed']}")


@pytest.mark.slow
def test_cpu_exact_reproduces_run_session_balanced_diagnostics():
    """Balanced blocks run on forked copies (pattern_battery.isolated) and turn on
    the per-batch diagnostics (stimulus tap, last_feedback, projection stats)."""
    kw = dict(TINY, taskdef=pb.task_def('shapes'), block_mode='balanced', block_reps=1,
              block_every=4)
    ref = _reference(MIXED, **kw)
    got = pg.run_sessions_batched(MIXED, device='cpu', exact=True, **kw)
    for r, g in zip(ref, got):
        _same(r, g, f"{r['condition']}/s{r['seed']}")


@pytest.mark.slow
def test_cpu_exact_reproduces_run_session_published_task_isolate_credit():
    """The study's default task (36-pixel random templates, N=200), and the
    isolate_credit diagnostic."""
    td = pb.task_def('random')
    for extra in (dict(), dict(isolate_credit=True)):
        kw = dict(TINY, N=200, taskdef=td, **extra)
        specs = [('LEARN', 3), ('FROZEN', 4)]
        ref = _reference(specs, **kw)
        got = pg.run_sessions_batched(specs, device='cpu', exact=True, **kw)
        for r, g in zip(ref, got):
            _same(r, g, f"{r['condition']}/s{r['seed']} {extra}")


@pytest.mark.parametrize('mode', ['legacy_cap', 'floor'])
def test_cpu_exact_reproduces_grown_sessions(mode):
    """Structural plasticity (grow=True) in both out-degree modes: the batched
    growth-cone sweep forms and prunes the same synapses, with the same weights,
    as core's GrowthCone, so the records stay identical."""
    kw = dict(TINY, taskdef=pb.task_def('shapes'), grow=True, degree_mode=mode)
    specs = [('LEARN', 0), ('SHUFFLED', 1), ('FROZEN', 0)]
    ref = _reference(specs, **kw)
    got = pg.run_sessions_batched(specs, device='cpu', exact=True, **kw)
    for r, g in zip(ref, got):
        assert r['end_struct']['n_grown'] > 0, "nothing grew: vacuous"
        _same(r, g, f"{mode} {r['condition']}/s{r['seed']}")


@pytest.mark.parametrize('topups,protect', [(True, True), (False, True),
                                            (True, False), (False, False)])
def test_cpu_exact_reproduces_grown_floor_with_cap(topups, protect):
    """Floor mode with an out-degree cap (max_out_degree), with and without
    each part of the floor rule (top-ups, protected pruning): the records stay
    identical."""
    kw = dict(TINY, taskdef=pb.task_def('shapes'), grow=True, degree_mode='floor',
              max_out_degree=50, floor_topups=topups, floor_protects_pruning=protect)
    specs = [('LEARN', 0), ('SHUFFLED', 1)]
    ref = _reference(specs, **kw)
    got = pg.run_sessions_batched(specs, device='cpu', exact=True, **kw)
    for r, g in zip(ref, got):
        assert r['end_struct']['n_grown'] > 0, "nothing grew: vacuous"
        _same(r, g, f"floor+cap t{topups}p{protect} {r['condition']}/s{r['seed']}")


@pytest.mark.slow
@pytest.mark.parametrize('mode', ['legacy_cap', 'floor'])
def test_cpu_exact_grown_balanced_blocks_and_pruning(mode):
    """Longer grown sessions (pruning removes built synapses) with balanced
    blocks, which probe forked copies between growth sweeps."""
    kw = dict(TINY, N=200, taskdef=pb.task_def('random'), n_trials=40, batch=10,
              grow=True, degree_mode=mode, block_mode='balanced', block_reps=1,
              block_every=20)
    specs = [('LEARN', 0), ('HOMEO', 1)]
    ref = _reference(specs, **kw)
    got = pg.run_sessions_batched(specs, device='cpu', exact=True, **kw)
    for r, g in zip(ref, got):
        _same(r, g, f"{mode} {r['condition']}/s{r['seed']}")


def test_default_run_session_is_unchanged_by_the_hook():
    """loop_factory=None is the published call; passing PatternLoop explicitly is too."""
    kw = dict(TINY, n_trials=2, n_test_blocks=1, taskdef=pb.task_def('shapes'))
    a = pb.run_session('LEARN', seed=5, **kw)
    b = pb.run_session('LEARN', seed=5, loop_factory=pb.PatternLoop, **kw)
    _same(a, b)


def test_unsupported_configurations_refuse():
    kw = dict(TINY, taskdef=pb.task_def('shapes'))
    with pytest.raises(NotImplementedError):
        pg.run_sessions_batched([('LEARN', 0)], device='cpu', keep_model=True, **kw)
    # different call schedules cannot share a batch
    with pytest.raises(pg.ScheduleMismatch):
        pg.run_sessions_batched([('LEARN', 0), ('LEARN', 1, dict(n_trials=4))],
                                device='cpu', **kw)


def test_np_sum_rows_matches_numpy():
    import numpy as np
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4, 7, 8, 9, 17, 33):
        a = rng.random((5, n)) * rng.choice([1e-3, 1.0, 1e3], size=(5, n))
        got = pg._np_sum_rows(torch.tensor(a)).numpy()
        assert all(got[i] == a[i].sum() for i in range(5)), n


# ── GPU ──────────────────────────────────────────────────────────────

@cuda
def test_gpu_repeatable_and_batch_independent():
    kw = dict(TINY, taskdef=pb.task_def('random'), N=200)
    a = pg.run_sessions_batched(MIXED, device='cuda', **kw)
    b = pg.run_sessions_batched(MIXED, device='cuda', **kw)
    assert [_J(x) for x in a] == [_J(x) for x in b], "two identical GPU runs differ"
    alone = pg.run_sessions_batched([MIXED[1]], device='cuda', **kw)[0]
    assert _J(alone) == _J(a[1]), "a session's result depends on its batch"
    rev = pg.run_sessions_batched(MIXED[::-1], device='cuda', **kw)
    assert [_J(x) for x in rev[::-1]] == [_J(x) for x in a], "batch order matters"
    # the deterministic switch is restored for the rest of the process
    assert not torch.are_deterministic_algorithms_enabled()


@cuda
def test_gpu_graphs_equal_eager():
    kw = dict(TINY, taskdef=pb.task_def('shapes'), block_mode='balanced', block_reps=1,
              block_every=4)
    g = pg.run_sessions_batched(MIXED, device='cuda', **kw)
    e = pg.run_sessions_batched(MIXED, device='cuda', graphs=False, **kw)
    assert [_J(x) for x in g] == [_J(x) for x in e]


@cuda
@pytest.mark.parametrize('mode', ['legacy_cap', 'floor'])
def test_gpu_grown_repeatable_and_graphs_equal_eager(mode):
    kw = dict(TINY, taskdef=pb.task_def('random'), N=200, grow=True, degree_mode=mode)
    a = pg.run_sessions_batched(MIXED, device='cuda', **kw)
    b = pg.run_sessions_batched(MIXED, device='cuda', **kw)
    e = pg.run_sessions_batched(MIXED, device='cuda', graphs=False, **kw)
    assert [_J(x) for x in a] == [_J(x) for x in b], "two identical GPU runs differ"
    assert [_J(x) for x in a] == [_J(x) for x in e], "graph replay != eager"
    assert all(x['end_struct']['n_grown'] > 0 for x in a)


@cuda
def test_gpu_with_cpu_noise_reproduces_reference():
    """With the reference's own CPU noise, the only remaining difference is the
    float32 summation order of the synaptic input (cuBLAS vs MKL), a last-bit
    effect on V that, over this run, flips no spike: the records are equal."""
    kw = dict(TINY, taskdef=pb.task_def('random'), N=200)
    specs = [('LEARN', 0), ('FROZEN', 1)]
    ref = _reference(specs, **kw)
    got = pg.run_sessions_batched(specs, device='cuda', noise='cpu', **kw)
    for r, g in zip(ref, got):
        _same(r, g, f"{r['condition']}/s{r['seed']}")


if __name__ == '__main__':
    import sys
    sys.exit(pytest.main([__file__, '-v', '-m', 'slow or not slow']))
