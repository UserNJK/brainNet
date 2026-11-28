"""The same seed gives the same spikes; a different seed gives different ones.

BrainNet seeds torch and numpy in its constructor, and the membrane noise is
drawn from those generators every step, so a run is a pure function of the seed.
Small networks, CPU, a few hundred steps.
"""
import pytest
import torch

from bioneuron import BrainNet, NeuronParams

CPU = torch.device("cpu")
N, STEPS = 60, 300


def raster(seed, sparse=False):
    p = NeuronParams(noise_std=2.0, noise_sqrt_dt=True, sparse_synapses=sparse)
    b = BrainNet(N=N, params=p, device=CPU, seed=seed)
    drive = torch.zeros(N)
    drive[:20] = 4.0
    out = torch.zeros(STEPS, N, dtype=torch.bool)
    for t in range(STEPS):
        out[t] = b.step(drive, dt=1e-4)[0]
    return out, b.synapses


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_same_seed_same_spikes(sparse):
    a, syn_a = raster(seed=7, sparse=sparse)
    b, syn_b = raster(seed=7, sparse=sparse)
    assert int(a.sum()) > 0, "the network never fired; the test would be vacuous"
    assert torch.equal(a, b)
    if sparse:
        assert torch.equal(syn_a.w, syn_b.w)
    else:
        assert torch.equal(syn_a.W, syn_b.W)


def test_different_seed_different_spikes():
    a, _ = raster(seed=7)
    b, _ = raster(seed=8)
    assert not torch.equal(a, b)
