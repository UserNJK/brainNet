"""Unit checks for the gating + exploration test (PLAN.md §6). Run: python test_gating_exploration.py"""
import copy, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gating_exploration as ge  # noqa: E402
cg, os_, ro, pb = ge.cg, ge.os_, ge.ro, ge.pb

_cache = {}


def saved(seed=0):
    if seed not in _cache:
        torch.set_num_threads(1)
        z = torch.load(os.path.join(cg.OUTPUT_STAGE, 'nets', f'T2_s{seed}.pt'), weights_only=False)
        _cache[seed] = (z['loop'], z['W0'])
    return _cache[seed]


def stream(n, seed=3):
    td = ro.taskdef('T2')
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = int(rng.integers(0, 3)); x, _ = pb.draw_exemplar(td.exemplars[c], rng)
        out.append((pb.corrupt(x, td.train_noise, rng), c))
    return out


def test_greedy_limit_is_G1_and_O1r():
    loop0, W0 = saved()
    pairs = [(cg.setup(loop0, W0, 'G1'), ge.setup(loop0, W0, 'G3', 0.0, 0)),
             (cg.setup(loop0, W0, 'O1r'), ge.setup(loop0, W0, 'E0', 0.0, 0))]
    trials = stream(15)
    for old, new in pairs:
        for lp in (old, new):
            torch.manual_seed(11)
            for x, k in trials:
                r = lp.trial(x, k, reward_target=k)
                assert r['choice'] >= 0, 'expected no silent T2 trial'
        assert torch.equal(old.brain.synapses.W, new.brain.synapses.W)
        assert not torch.equal(new.brain.synapses.W, ge.setup(loop0, W0, 'G3', 0.0, 0).brain.synapses.W)


def test_one_trial_changes_only_sampled_columns():
    loop0, W0 = saved()
    g = ge.setup(loop0, W0, 'G3', 2.0, 0)
    g.sample = lambda counts: (int(np.argmax(counts)) + 1) % 3     # force action != det winner
    S = g.brain.synapses
    W_before = S.W.clone()
    (x, k), = stream(1)
    torch.manual_seed(5)
    r = g.trial(x, k, reward_target=k)
    assert r['choice'] != r['choice_det'] and r['choice_det'] >= 0
    col = torch.zeros(g.brain.N, dtype=torch.bool); col[g.layout.groups[r['choice']]] = True
    allowed = g._rm & col.unsqueeze(0)
    dW = (S.W - W_before).abs()
    assert float(dW[~allowed].max()) == 0.0
    assert float(dW[allowed].max()) > 0.0
    assert torch.equal(S._plastic_mask, allowed)


def test_sampler():
    loop0, W0 = saved()
    g = ge.setup(loop0, W0, 'G3', 4.0, 0)
    counts = np.array([30.0, 26.0, 20.0])
    p = ge.softmax_probs(counts, 4.0)
    f = np.bincount([g.sample(counts) for _ in range(30000)], minlength=3) / 30000
    assert np.abs(f - p).max() < 0.012, (f, p)
    f0 = np.bincount([g.sample(np.zeros(3)) for _ in range(30000)], minlength=3) / 30000
    assert np.abs(f0 - 1 / 3).max() < 0.012, f0
    g.tau = 0.0
    assert g.sample(np.array([5.0, 5.0, 1.0])) == 0                # np.argmax tie rule


def test_G4_stream():
    cs = ge.class_sequence('T2', 0, 300)
    rt = ge.permuted_targets('T2', 0, 300)
    assert np.array_equal(np.bincount(cs, minlength=3), np.bincount(rt, minlength=3))
    assert not np.array_equal(cs, rt)
    loop0, W0 = saved()
    g = ge.setup(loop0, W0, 'G4', 2.0, 0)
    g.log = dict(det=[], act=[], target=[], tie=[])
    ge.train_explore(g, 'T2', 0, 30, None, reward_targets=rt)
    assert g.log['target'] == cs[:30].tolist()                     # stimuli as G3's


def test_train_loop_matches_train_condition():
    loop0, W0 = saved()
    a = cg.setup(loop0, W0, 'G1')
    b = ge.setup(loop0, W0, 'G3', 0.0, 0)
    torch.manual_seed(7)
    ra = os_.train_condition(a, 'T2', 0, 'O1', 40, 20)
    torch.manual_seed(7)
    rb = ge.train_explore(b, 'T2', 0, 40, 20)
    assert ra == rb, (ra, rb)
    assert torch.equal(a.brain.synapses.W, b.brain.synapses.W)


def test_masking():
    loop0, W0 = saved()
    for cond in ('G3', 'E0'):
        g = ge.setup(loop0, W0, cond, 2.0, 0)
        start = pb.probe_copy(g)
        ge.train_explore(g, 'T2', 0, 30, None)
        outside, on = cg.changed(g, start)
        assert outside == 0.0 and on > 0.0, (cond, outside, on)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name, flush=True)
