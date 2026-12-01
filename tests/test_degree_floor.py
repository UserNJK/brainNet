"""
Out-degree rule: `degree_mode="floor"` (min_out_degree is a floor, no
biological cap) versus `degree_mode="legacy_cap"` (the published rule, where
max_synapses_out caps growth).

Floor-mode tests run on CUDA (CPU only when no GPU is present) and assert
properties (floor held, caps respected, structure frozen), not exact counts:
CUDA kernels are not deterministic by default, so two identical GPU runs can
form slightly different synapses.
"""
import hashlib
import logging
import warnings

import numpy as np
import pytest
import torch

from bioneuron.core import BrainNet, NeuronParams, SynapseMatrix
from bioneuron.sparse_synapses import SparseSynapses
from bioneuron.pattern_battery import build_pattern_net, PatternLoop

CPU = torch.device('cpu')
# Floor-mode tests run on the GPU; CPU only when no GPU is present.
DEVICES = ['cuda' if torch.cuda.is_available() else 'cpu']


@pytest.fixture(params=DEVICES)
def device(request):
    return torch.device(request.param)


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]


def _drive(b: BrainNet, n_steps: int, group: int, amp: float = 6.0):
    """Common drive to the first `group` neurons -> correlated spike trains."""
    traj = []
    for _ in range(n_steps):
        I = torch.zeros(b.N, device=b.device); I[:group] = amp
        b.step(I, dt=1e-4)
        traj.append(b.synapses.num_synapses())
    return traj


def _random_synapses(cls, device=CPU, N=100, deg=70, seed=0):
    """Every neuron gets `deg` outgoing synapses with weights all BELOW the
    prune threshold, so an unprotected prune would remove every one."""
    g = torch.Generator().manual_seed(seed)
    p = NeuronParams(prune_threshold=0.5)
    s = cls(N, p, device)
    pre, post = [], []
    for i in range(N):
        tgt = torch.randperm(N - 1, generator=g)[:deg]
        tgt = tgt + (tgt >= i).long()                   # skip self
        pre.append(torch.full((deg,), i)); post.append(tgt)
    pre, post = torch.cat(pre), torch.cat(post)
    w = torch.rand(pre.numel(), generator=g) * 0.4     # all < 0.5
    s.add_synapses_bulk(pre, post, w)
    return s


# ── 1. pruning never drops a neuron below the floor ──────────────────

@pytest.mark.parametrize('cls', [SynapseMatrix, SparseSynapses])
def test_prune_never_goes_below_floor(cls, device):
    s = _random_synapses(cls, device)
    if cls is SynapseMatrix:
        W_before = s.W.clone(); mask_before = s.mask.clone()
    n = s.prune(min_out=50)
    out = s.num_synapses_out()
    assert n == 100 * (70 - 50)
    assert int(out.min()) == 50 and int(out.max()) == 50
    if cls is SynapseMatrix:                            # the strongest 50 are kept
        for i in range(0, 100, 17):
            w_row = W_before[i][mask_before[i]]
            kept = s.W[i][s.mask[i]]
            assert torch.equal(kept.sort().values, w_row.sort(descending=True).values[:50].sort().values)
    # no floor = old behaviour: everything below threshold goes
    s2 = _random_synapses(cls, device)
    assert s2.prune() == 100 * 70


def test_neuron_already_below_floor_is_not_pruned_further(device):
    s = _random_synapses(SynapseMatrix, device, deg=30)
    assert s.prune(min_out=50) == 0
    assert int(s.num_synapses_out().min()) == 30


def test_pruning_in_a_running_floor_net_keeps_every_neuron_at_the_floor(device):
    # prune_threshold far above any weight: legacy pruning would strip the net
    # eager growth pushes neurons past the floor; every sweep then prunes
    # (all weights < prune_threshold) and must stop exactly at the floor.
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=20,
                     prune_interval=20, prune_threshold=5.0, min_out_degree=30,
                     seek_corr_threshold=0.05, floor_protects_pruning=True)
    b = BrainNet(N=150, params=p, device=device, seed=0)
    b.modulator.acetylcholine = 3.0
    _drive(b, 21, group=90)                             # sweeps at steps 0 and 20
    for _ in range(4):
        _drive(b, 20, group=90)                         # one more sweep each
        out = b.synapses.num_synapses_out()
        assert int(out.min()) == 30 and int(out.max()) == 30
    assert b.growth.synapses_formed - b.growth.synapses_topped_up > 0
    assert b.growth.synapses_pruned > 0


def test_floor_is_opt_in_and_its_defaults():
    """legacy_cap is the default (a plain BrainNet() grows as before the floor); the
    floor is opt-in. Its own defaults come from experiments/degree_floor:
    unprotected pruning (protection kept weak top-ups alive and lowered
    learning) and an out-degree cap of 50 (a safety limit against runaway
    growth)."""
    p = NeuronParams()
    assert p.degree_mode == 'legacy_cap'
    assert p.floor_topups and not p.floor_protects_pruning
    assert p.max_out_degree == 50


def test_unprotected_pruning_ignores_the_floor(device):
    """floor_protects_pruning=False (the default): pruning strips neurons below
    the floor. Every weight is under the prune threshold and nothing can grow
    back (no top-ups, unreachable correlation threshold), so the net empties."""
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=20,
                     prune_interval=20, prune_threshold=5.0, seek_corr_threshold=2.0,
                     floor_topups=False, floor_protects_pruning=False)
    b = BrainNet(N=150, params=p, device=device, seed=0)
    assert b.synapses.num_synapses() > 0
    _drive(b, 21, group=90)
    assert b.synapses.num_synapses() == 0
    assert b.growth.synapses_pruned > 0


# ── 2. an under-floor neuron reaches the floor through growth ────────

@pytest.mark.parametrize('sparse', [False, True])
def test_under_floor_neuron_reaches_floor(sparse, device):
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=20,
                     prune_interval=10 ** 6, sparse_synapses=sparse)
    b = BrainNet(N=150, params=p, device=device, seed=1)
    out0 = b.synapses.num_synapses_out()
    assert int(out0.max()) < 50, "the default random net starts below the floor"
    _drive(b, 20, group=40)                             # steps 0-19: no top-up at 0
    assert torch.equal(b.synapses.num_synapses_out(), out0)
    _drive(b, 1, group=40)                              # step 20 sweep
    out = b.synapses.num_synapses_out()
    assert int(out.min()) >= 50
    assert b.growth.synapses_topped_up > 0
    # top-up weights are born at or above the prune threshold
    W = b.synapses.to_dense() if sparse else b.synapses.W
    assert float(W[b.synapses.mask].min()) >= p.prune_threshold - 1e-7


def test_topups_off_leaves_under_floor_neurons_alone(device):
    """floor_topups=False (ablation): no top-ups; with the correlation threshold
    out of reach nothing grows, and the protected prune removes nothing from
    neurons that are already below the floor."""
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=20,
                     prune_interval=20, seek_corr_threshold=2.0, floor_topups=False,
                     floor_protects_pruning=True)
    b = BrainNet(N=150, params=p, device=device, seed=1)
    out0 = b.synapses.num_synapses_out()
    assert int(out0.max()) < 50
    _drive(b, 41, group=40)                             # sweeps at 0, 20, 40
    assert torch.equal(b.synapses.num_synapses_out(), out0)
    assert b.growth.synapses_topped_up == 0


def test_stripped_neuron_is_topped_up_to_its_most_correlated_targets(device):
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=20,
                     prune_interval=10 ** 6, min_out_degree=10,
                     seek_corr_threshold=5.0)               # no threshold growth
    b = BrainNet(N=80, params=p, device=device, seed=2)
    _drive(b, 200, group=20)                                # steps 0-199
    b.synapses.mask[0] = False; b.synapses.W[0] = 0.0       # strip neuron 0
    mask_before = b.synapses.mask.clone()
    _drive(b, 1, group=20)                                  # step 200: one sweep
    new = b.synapses.mask[0].nonzero().flatten()
    assert new.numel() == 10
    # the sweep's own correlations (history is recorded before the sweep)
    h = b.population.spike_history.float()
    hn = (h - h.mean(1, keepdim=True)) / h.std(1, keepdim=True).clamp(min=1e-6)
    corr0 = (hn @ hn.t() / h.size(1))[0].clone()
    corr0[0] = float('-inf')
    full = mask_before.sum(0) >= p.max_synapses_in
    corr0[full] = float('-inf')
    top = torch.sort(corr0, descending=True, stable=True).indices[:10]
    assert set(new.tolist()) == set(top.tolist())


# ── 3. no cap: a neuron can grow past 50 ─────────────────────────────

def _eager_growth(device, **kw):
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=20,
                     seek_corr_threshold=0.05, prune_interval=10 ** 6, **kw)
    b = BrainNet(N=200, params=p, device=device, seed=0)
    b.modulator.acetylcholine = 3.0
    _drive(b, 81, group=120)
    return b


def test_no_cap_lets_a_neuron_grow_past_50(device):
    b = _eager_growth(device, max_out_degree=None)
    assert int(b.synapses.num_synapses_out().max()) > 50


def test_max_out_degree_is_enforced_per_synapse(device):
    b = _eager_growth(device, max_out_degree=60)
    out = b.synapses.num_synapses_out()
    assert int(out.max()) <= 60 and int(out.min()) >= 50


def test_safety_limit_caps_and_logs_a_warning(caplog, device):
    # without the limit this run reaches out-degree 62 (see the test above)
    with caplog.at_level(logging.WARNING, logger='bioneuron.core'):
        b = _eager_growth(device, max_out_degree=None, max_synapses_per_neuron_safety=55)
    assert int(b.synapses.num_synapses_out().max()) <= 55
    assert b.growth.safety_limit_hits > 0
    assert any('RESOURCE LIMIT' in r.message for r in caplog.records)


# ── 4. legacy_cap reproduces the pre-change code bit for bit ─────────

# Reference recorded from the unmodified `packaging` branch (commit 9156fcf),
# torch 2.6.0 CPU. The cap binds in this run (854 formed; 972 without it).
# Structure (trajectory, counts, out-degrees, mask) must match exactly on every
# platform. The weights' last float bits differ between torch builds (CI's
# torch 2.14 on Linux vs 2.6 on Windows), so their exact hash is checked only
# on the reference build; everywhere, their sums are checked to 1e-4.
LEGACY_REF = dict(
    traj=[698, 705, 906, 905, 939, 1019, 1021, 1085, 1119, 1115,
          1158, 1171, 1183, 1172, 1218, 1159, 1250, 1137, 1291, 1131],
    formed=854, pruned=421,
    outdeg_sha='9bfc21bab283917a', mask_sha='5d1aa6890f701fe9',
    W_sha='6a03dcb50e7bf05f', W_torch='2.6.',
    W_sum=56.53931429423392, W_sumsq=3.8530573144241442)


@pytest.mark.parametrize('mode', [{'degree_mode': 'legacy_cap'}, {}],
                         ids=['explicit', 'library-default'])
def test_legacy_cap_is_bit_for_bit(mode):
    """The pre-floor growth rule, both when asked for and as the library default
    (the floor is opt-in): bit for bit on the reference torch build, and with
    identical structure everywhere (see LEGACY_REF)."""
    p = NeuronParams(**mode, noise_std=1.5, noise_sqrt_dt=True,
                     seek_interval=20, seek_corr_threshold=0.05,
                     prune_interval=40, max_synapses_out=15)
    b = BrainNet(N=120, params=p, device=CPU, seed=0)
    b.modulator.acetylcholine = 3.0
    traj = _drive(b, 400, group=70)[19::20]
    assert traj == LEGACY_REF['traj']
    assert b.growth.synapses_formed == LEGACY_REF['formed']
    assert b.growth.synapses_pruned == LEGACY_REF['pruned']
    assert _sha(b.synapses.num_synapses_out().to(torch.int64)) == LEGACY_REF['outdeg_sha']
    assert _sha(b.synapses.mask) == LEGACY_REF['mask_sha']
    W = b.synapses.W.double()
    assert float(W.sum()) == pytest.approx(LEGACY_REF['W_sum'], rel=1e-4)
    assert float((W * W).sum()) == pytest.approx(LEGACY_REF['W_sumsq'], rel=1e-4)
    if torch.__version__.startswith(LEGACY_REF['W_torch']):
        assert _sha(b.synapses.W) == LEGACY_REF['W_sha']


def test_paper_builders_are_pinned_to_legacy():
    b, _ = build_pattern_net(N=200, seed=0, grow=True)
    assert b.params.degree_mode == 'legacy_cap'


def test_old_pickled_params_load_as_legacy():
    p = NeuronParams(degree_mode='floor')
    state = dict(p.__dict__); del state['degree_mode']   # as pickled before
    q = NeuronParams.__new__(NeuronParams); q.__setstate__(state)
    assert q.degree_mode == 'legacy_cap'


def test_unknown_degree_mode_is_rejected():
    with pytest.raises(ValueError):
        NeuronParams(degree_mode='cap')


# ── 5. synapse counts do not change during a probe ──────────────────

@pytest.mark.parametrize('mode', ['floor', 'legacy_cap'])
def test_probe_freezes_structure(mode, device):
    torch.manual_seed(0)
    b, L = build_pattern_net(N=200, seed=0, grow=True, degree_mode=mode,
                             device=device)
    loop = PatternLoop(b, L)
    rng = np.random.default_rng(0)
    masks = [rng.random(len(L.pixels)) < 0.3 for _ in range(3)]
    loop.trial(masks[0], 0)                             # growth is live here
    formed, pruned = b.growth.synapses_formed, b.growth.synapses_pruned
    topped = getattr(b.growth, 'synapses_topped_up', 0)
    mask0, step0 = b.synapses.mask.clone(), b.step_i
    loop.probe(masks)
    assert b.step_i - step0 > 2 * 50, "probe should span several sweep intervals"
    assert torch.equal(b.synapses.mask, mask0)
    assert (b.growth.synapses_formed, b.growth.synapses_pruned,
            b.growth.synapses_topped_up) == (formed, pruned, topped)
    assert b.params.seek_interval == 50                 # restored afterwards


def test_frozen_floor_net_never_changes_structure(device):
    """seek_interval=10**9 (fixed-structure nets): not even the step-0 sweep
    may top up or prune in floor mode."""
    p = NeuronParams(degree_mode='floor', seek_interval=10 ** 9, prune_interval=10 ** 9,
                     prune_threshold=5.0, noise_std=1.5, noise_sqrt_dt=True)
    b = BrainNet(N=100, params=p, device=device, seed=0)
    mask0 = b.synapses.mask.clone()
    _drive(b, 50, group=30)
    assert torch.equal(b.synapses.mask, mask0)


# ── 6. fewer possible targets than the floor ─────────────────────────

def test_small_network_clamps_floor_and_warns_once(device):
    p = NeuronParams(degree_mode='floor', noise_std=1.5, noise_sqrt_dt=True, seek_interval=10,
                     prune_interval=10, prune_threshold=5.0)   # floor 50 > N-1
    b = BrainNet(N=20, params=p, device=device, seed=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        _drive(b, 60, group=10)
    msgs = [x for x in w if 'possible targets' in str(x.message)]
    assert len(msgs) == 1, "warn once, not every sweep"
    out = b.synapses.num_synapses_out()
    assert int(out.min()) == 19 and int(out.max()) == 19   # fully connected, kept
    assert not bool(b.synapses.mask.diagonal().any())
