"""Unit checks for the epsilon-greedy test (PLAN.md 5). Run: python test_epsilon_greedy.py"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epsilon_greedy as eg  # noqa: E402
ge, cg, os_, ro, pb = eg.ge, eg.cg, eg.os_, eg.ro, eg.pb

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


def test_eps0_is_G1_and_O1r():
    """On a stream with no ties (random tie-breaking is the one intended difference)."""
    loop0, W0 = saved()
    checked = 0
    for oc, nc in (('G1', 'G5'), ('O1r', 'E1')):
        for sseed in range(3, 40):
            old, new = cg.setup(loop0, W0, oc), eg.setup(loop0, W0, nc, 0, epsilon=0.0)
            new.log = eg.new_log()
            trials = stream(15, sseed)
            for lp in (old, new):
                torch.manual_seed(11)
                for x, k in trials:
                    r = lp.trial(x, k, reward_target=k)
                    assert r['choice'] >= 0, 'expected no silent T2 trial'
            if any(new.log['tie']):
                continue                                   # try the next stream
            assert new.log['act'] == new.log['det']
            assert torch.equal(old.brain.synapses.W, new.brain.synapses.W), (oc, sseed)
            assert not torch.equal(new.brain.synapses.W,
                                   eg.setup(loop0, W0, nc, 0).brain.synapses.W)
            checked += 1
            print(f'   eps=0 {nc} == {oc} on tie-free stream {sseed}', flush=True)
            break
    assert checked == 2


def test_sampler():
    loop0, W0 = saved()
    g = eg.setup(loop0, W0, 'G5', 0)
    K = 60000
    for counts in ([30.0, 26.0, 20.0], [5.0, 5.0, 1.0], [0.0, 0.0, 0.0], [3.0, 9.0, 9.0]):
        p = eg.eps_probs(counts, 0.1)
        f = np.bincount([g.sample(np.array(counts)) for _ in range(K)], minlength=3) / K
        assert np.abs(f - p).max() < 0.01, (counts, f, p)
    assert np.allclose(eg.eps_probs([30, 26, 20], 0.1), [0.9 + 0.1 / 3, 0.1 / 3, 0.1 / 3])
    assert np.allclose(eg.eps_probs([5, 5, 1], 0.1), [0.45 + 0.1 / 3, 0.45 + 0.1 / 3, 0.1 / 3])
    # exactly two draws per call, whatever the counts
    a = eg.setup(loop0, W0, 'G5', 3); b = eg.setup(loop0, W0, 'E1', 3)
    for _ in range(50):
        a.sample(np.array([0.0, 0.0, 0.0])); b.sample(np.array([40.0, 1.0, 2.0]))
    assert a.xrng.random() == b.xrng.random()
    ref = np.random.default_rng([3, ge.EXPLORE_SEED]); ref.random(100)
    c = eg.setup(loop0, W0, 'G6', 3)
    for _ in range(50):
        c.sample(np.array([7.0, 7.0, 7.0]))
    assert c.xrng.random() == ref.random()


def test_explored_trial_changes_only_chosen_columns():
    loop0, W0 = saved()
    (x, k), = stream(1)
    for cond in ('G5', 'E1'):
        g = eg.setup(loop0, W0, cond, 0)
        g.sample = lambda counts: (int(np.argmax(counts)) + 1) % 3       # force off-winner action
        S = g.brain.synapses
        W_before = S.W.clone()
        torch.manual_seed(5)
        r = g.trial(x, k, reward_target=k)
        assert r['choice'] != r['choice_det'] and r['choice_det'] >= 0
        if cond == 'G5':
            col = torch.zeros(g.brain.N, dtype=torch.bool); col[g.layout.groups[r['choice']]] = True
            allowed = g._rm & col.unsqueeze(0)
        else:
            allowed = g._rm
        dW = (S.W - W_before).abs()
        assert float(dW[~allowed].max()) == 0.0, cond
        assert float(dW[allowed].max()) > 0.0, cond
        assert torch.equal(S._plastic_mask, allowed), cond


def test_G6_stream():
    rt = ge.permuted_targets('T2', 0, 300)
    cs = ge.class_sequence('T2', 0, 300)
    assert np.array_equal(np.bincount(cs, minlength=3), np.bincount(rt, minlength=3))
    loop0, W0 = saved()
    g = eg.setup(loop0, W0, 'G6', 0)
    g.log = eg.new_log()
    ge.train_explore(g, 'T2', 0, 30, None, reward_targets=rt)
    assert g.log['target'] == cs[:30].tolist()                            # stimuli as G5's
    assert len(g.log['explore']) == 30
    # G4 used the same targets: its saved run stores them
    import json
    m = json.load(open(os.path.join(ge.HERE, 'runs', 'T2_G4_s0.json')))
    assert m['reward_targets'][:300] == ge.permuted_targets('T2', 0, 6000)[:300].tolist()


def test_masking():
    loop0, W0 = saved()
    for cond in ('G5', 'E1'):
        g = eg.setup(loop0, W0, cond, 0)
        start = pb.probe_copy(g)
        ge.train_explore(g, 'T2', 0, 30, None)
        outside, on = cg.changed(g, start)
        assert outside == 0.0 and on > 0.0, (cond, outside, on)


def test_diag_is_inert():
    loop0, W0 = saved()
    res = []
    for use in (False, True):
        g = eg.setup(loop0, W0, 'G5', 0)
        g.log = eg.new_log()
        if use:
            D = eg.install_diag(g)
        else:
            eg.remove_diag()
        torch.manual_seed(2000); np.random.seed(2000)
        tr = ge.train_explore(g, 'T2', 0, 20, 10)
        res.append((g.brain.synapses.W.clone(), dict(g.log), tr))
        if use:
            assert len(D.trial_s) == 20 and len(D.trial_spikes) == 20
            assert D.n['BrainNet.step'] > 0 and D.t_other.get('BrainNet.step', 0) > 0
            assert all(s > 0 for s in D.trial_spikes)
        eg.remove_diag()
    assert torch.equal(res[0][0], res[1][0])
    assert res[0][1] == res[1][1]
    assert res[0][2] == res[1][2]


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name, flush=True)
