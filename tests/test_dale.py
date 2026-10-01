"""
Dale's-law regression tests: a neuron's transmission sign must always follow its
cell identity (`population.is_inhibitory`).

Background: `NeuronPopulation.sign` used to be a cached tensor, refreshed only in
__init__ and set_cell_params(). An in-place identity edit
(`population.is_inhibitory[idx] = False`, as desire_battery.build() does) left the
cache stale, so neurons flagged excitatory still transmitted as inhibitory.
`sign` is now a read-only property derived from is_inhibitory on every access.

Run directly (`python tests/test_dale.py`) or with pytest.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
from core import BrainNet, NeuronParams

CPU = torch.device('cpu')


def _expected_sign(is_inh: torch.Tensor) -> torch.Tensor:
    return torch.where(is_inh, torch.tensor(-1.0), torch.tensor(1.0))


def _assert_consistent(pop, where=''):
    s = pop.sign
    assert s.dtype == torch.float32, f"{where}: sign dtype {s.dtype}, expected float32"
    assert s.device == pop.is_inhibitory.device, f"{where}: sign on {s.device}"
    assert torch.equal(s, _expected_sign(pop.is_inhibitory.cpu()).to(s.device)), \
        f"{where}: {int((s != _expected_sign(pop.is_inhibitory.cpu())).sum())} " \
        f"neurons have a sign that disagrees with is_inhibitory"


def test_sign_matches_identity_at_construction():
    """Right after construction: sign = -1 for inhibitory, +1 for excitatory, exactly."""
    for seed in (0, 1, 7):
        b = BrainNet(N=200, params=NeuronParams(), device=CPU, seed=seed)
        pop = b.population
        _assert_consistent(pop, f'seed {seed}')
        assert int(pop.is_inhibitory.sum()) == 40          # 20% GABAergic
        assert set(pop.sign.unique().tolist()) == {-1.0, 1.0}


def test_sign_follows_inplace_identity_edit():
    """An in-place write to is_inhibitory (the desire_battery pattern) updates sign."""
    b = BrainNet(N=200, params=NeuronParams(), device=CPU, seed=2)
    pop = b.population
    inh = torch.where(pop.is_inhibitory)[0]
    exc = torch.where(~pop.is_inhibitory)[0]
    assert len(inh) > 0 and len(exc) > 0
    pop.is_inhibitory[inh[:10]] = False                    # inhibitory -> excitatory
    _assert_consistent(pop, 'after inh->exc in-place flip')
    assert bool((pop.sign[inh[:10]] == 1.0).all())
    pop.is_inhibitory[exc[:10]] = True                     # excitatory -> inhibitory
    _assert_consistent(pop, 'after exc->inh in-place flip')
    assert bool((pop.sign[exc[:10]] == -1.0).all())


def test_sign_follows_set_cell_params():
    """set_cell_params(is_inhibitory=...) and plain reassignment both update sign."""
    b = BrainNet(N=120, params=NeuronParams(), device=CPU, seed=0)
    pop = b.population
    new = torch.zeros(120, dtype=torch.bool); new[::3] = True
    pop.set_cell_params(is_inhibitory=new)
    _assert_consistent(pop, 'after set_cell_params')
    assert torch.equal(pop.sign, _expected_sign(new))
    pop.is_inhibitory = torch.ones(120, dtype=torch.bool)  # wholesale reassignment
    _assert_consistent(pop, 'after reassignment')
    assert bool((pop.sign == -1.0).all())


def test_sign_is_read_only():
    """sign cannot be assigned — it can never again be cached out of sync."""
    b = BrainNet(N=20, params=NeuronParams(), device=CPU, seed=0)
    try:
        b.population.sign = torch.ones(20)
    except AttributeError:
        return
    raise AssertionError("assigning population.sign should raise AttributeError")


def _transmit(pre_is_inh: bool, start_inh: bool, sparse: bool, stp: bool):
    """
    Two-neuron line 0 -> 1. Neuron 0's identity is first set to `start_inh` via
    set_cell_params (which also refreshed the old cache), then flipped IN PLACE to
    `pre_is_inh`. Neuron 0 is driven to fire once; returns the change in neuron
    1's excitatory and inhibitory conductance and its net synaptic drive.
    """
    p = NeuronParams(noise_std=0.0, sparse_synapses=sparse, enable_stp=stp,
                     A_plus=0.0, A_minus=0.0,
                     seek_interval=10**9, prune_interval=10**9)
    b = BrainNet(N=2, params=p, device=CPU, seed=0)
    pop = b.population
    pop.set_cell_params(is_inhibitory=torch.tensor([start_inh, False]))
    pop.is_inhibitory[0] = pre_is_inh                      # in-place identity edit
    b.synapses.clear()
    b.synapses.add_synapses_bulk(torch.tensor([0]), torch.tensor([1]),
                                 torch.tensor([0.5]))
    ge0, gi0 = float(pop.g_e[1]), float(pop.g_i[1])
    I = torch.tensor([1.0e4, 0.0])                        # suprathreshold drive to 0 only
    spikes = pop.step(I, b.synapses, 1e-4)
    assert bool(spikes[0]) and not bool(spikes[1]), "only neuron 0 should fire"
    dge, dgi = float(pop.g_e[1]) - ge0, float(pop.g_i[1]) - gi0
    return dge, dgi, dge - dgi                             # I_syn ∝ g_e − g_i (current-based)


def test_transmission_follows_inplace_flip():
    """Functional Dale check: after an in-place flip, an inhibitory-flagged neuron's
    spike LOWERS its target's synaptic drive and an excitatory one RAISES it — on
    both backends, with and without short-term plasticity."""
    for sparse in (False, True):
        for stp in (False, True):
            tag = f"sparse={sparse} stp={stp}"
            # cache-era start: inhibitory, then flipped to excitatory in place
            dge, dgi, net = _transmit(pre_is_inh=False, start_inh=True, sparse=sparse, stp=stp)
            assert dge > 0 and dgi == 0 and net > 0, \
                f"{tag}: excitatory-flagged spike must raise target drive (dge={dge}, dgi={dgi})"
            # cache-era start: excitatory, then flipped to inhibitory in place
            dge, dgi, net = _transmit(pre_is_inh=True, start_inh=False, sparse=sparse, stp=stp)
            assert dgi > 0 and dge == 0 and net < 0, \
                f"{tag}: inhibitory-flagged spike must lower target drive (dge={dge}, dgi={dgi})"


def test_desire_battery_pathway_is_excitatory():
    """desire_battery.build() flags the 100 cue/ctrl/action/ctrl_out neurons excitatory
    in place; every neuron's sign must agree with is_inhibitory (seeds 0-2)."""
    import desire_battery as db
    for seed in (0, 1, 2):
        brain, cue, action, ctrl, ctrl_out = db.build(160, CPU, seed)
        pop = brain.population
        path = cue + ctrl + action + ctrl_out
        assert len(set(path)) == 100
        _assert_consistent(pop, f'desire build seed {seed}')
        assert int(pop.is_inhibitory[path].sum()) == 0
        assert bool((pop.sign[path] == 1.0).all()), \
            f"seed {seed}: {int((pop.sign[path] < 0).sum())} pathway neurons transmit as inhibitory"


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t(); print(f"  PASS {t.__name__}")
        except AssertionError as e:
            failed += 1; print(f"  FAIL {t.__name__}: {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} passed")
    return failed


if __name__ == '__main__':
    raise SystemExit(1 if _run_all() else 0)
