"""Unit checks for the credit-gating test (PLAN.md §5). Run: python test_credit_gating.py"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import credit_gating as cg  # noqa: E402
os_, ro, pb = cg.os_, cg.ro, cg.pb

_cache = {}


def saved(task='T2', seed=0):
    """The saved trained network (output_stage/nets) and its trial-0 W."""
    if (task, seed) not in _cache:
        torch.set_num_threads(1)
        z = torch.load(os.path.join(cg.OUTPUT_STAGE, 'nets', f'{task}_s{seed}.pt'),
                       weights_only=False)
        _cache[(task, seed)] = (z['loop'], z['W0'])
    return _cache[(task, seed)]


def stream(n, seed=3):
    td = ro.taskdef('T2')
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = int(rng.integers(0, 3)); x, _ = pb.draw_exemplar(td.exemplars[c], rng)
        out.append((pb.corrupt(x, td.train_noise, rng), c))
    return out


def test_gate_all_equals_O1():
    loop0, W0 = saved()
    a = os_.setup_condition(loop0, W0, 'O1')
    b = cg.setup(loop0, W0, 'G1')
    b.gate_all = True
    b.brain.synapses._plastic_mask = b._rm
    c = cg.setup(loop0, W0, 'O1r')
    trials = stream(15)
    for lp in (a, b, c):
        torch.manual_seed(11)
        for x, k in trials:
            lp.trial(x, k, reward_target=k)
    assert torch.equal(a.brain.synapses.W, b.brain.synapses.W)
    assert torch.equal(a.brain.synapses.W, c.brain.synapses.W)
    assert not torch.equal(a.brain.synapses.W, os_.setup_condition(loop0, W0, 'O1').brain.synapses.W)


def test_one_gated_trial_changes_only_winner_columns():
    loop0, W0 = saved()
    g = cg.setup(loop0, W0, 'G1')
    S = g.brain.synapses
    W_before = S.W.clone()
    (x, k), = stream(1)
    torch.manual_seed(5)
    r = g.trial(x, k, reward_target=k)
    assert r['choice'] >= 0, 'expected a non-silent T2 trial'
    dW = (S.W - W_before).abs()
    allowed = g._rm.clone()
    col = torch.zeros(g.brain.N, dtype=torch.bool); col[g.layout.groups[r['choice']]] = True
    allowed &= col.unsqueeze(0)
    assert float(dW[~allowed].max()) == 0.0
    assert float(dW[allowed].max()) > 0.0
    assert torch.equal(S._plastic_mask, allowed)


def test_silent_gate_blocks_consolidation():
    loop0, W0 = saved()
    g = cg.setup(loop0, W0, 'G1')
    S, b = g.brain.synapses, g.brain
    for _, k in zip(range(3), range(3)):                     # build some eligibility
        g.trial(stream(1, seed=k)[0][0], k, reward_target=k)
    assert S.elig is not None and float(S.elig[g._rm].abs().max()) > 0
    g.set_gate(-1)
    b.modulator.dopamine = 2.0
    W_before = S.W.clone()
    for _ in range(50):
        b.step(dt=g.dt)
    assert torch.equal(S.W, W_before)
    g.set_gate(0)                                           # sanity: an open gate does move W
    b.modulator.dopamine = 2.0
    for _ in range(50):
        b.step(dt=g.dt)
    assert not torch.equal(S.W, W_before)


def test_P1_masking():
    loop0, W0 = saved()
    p = cg.setup(loop0, W0, 'P1')
    rm, pm = os_.pathway_masks(p)
    assert torch.equal(p._learn_mask, pm)
    W = p.brain.synapses.W
    W0t = torch.tensor(W0, dtype=W.dtype)
    assert torch.equal(W[rm], W0t[rm]) and torch.equal(W[pm], W0t[pm])
    start = pb.probe_copy(p)
    os_.train_condition(p, 'T2', 0, cg.STREAM['P1'], 40, None)
    outside, on = cg.changed(p, start)
    assert outside == 0.0, outside
    assert on > 0.0


def test_G2_stream_and_masking():
    loop0, W0 = saved()
    g = cg.setup(loop0, W0, 'G2')
    start = pb.probe_copy(g)
    g.gate_log = []
    os_.train_condition(g, 'T2', 0, cg.STREAM['G2'], 30, None)
    outside, on = cg.changed(g, start)
    assert outside == 0.0 and on > 0.0
    assert len(g.gate_log) == 30                            # probes never touch the original


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name, flush=True)
