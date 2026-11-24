"""Unit checks for the output-stage test. Run: python test_output_stage.py"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import output_stage as os_  # noqa: E402
ro, pb = os_.ro, os_.pb
CPU = torch.device('cpu')

_cache = {}


def base(task='T2', seed=0):
    """An untrained, warmed-up loop; its own W stands in for 'W0' (scrambled R->M)."""
    if (task, seed) not in _cache:
        torch.set_num_threads(1)
        _, model, W0, _ = ro.run_net(task, seed, 0, CPU)
        _cache[(task, seed)] = (model['loop'], W0)
    return _cache[(task, seed)]


def test_reset_and_masking():
    loop0, W0 = base()
    W0x = W0.copy()
    rm, pm = os_.pathway_masks(loop0)
    W0x[rm.numpy()] = 0.5; W0x[pm.numpy()] = 0.3            # distinctive reset values
    loop = os_.setup_condition(loop0, W0x, 'O1')
    W = loop.brain.synapses.W
    assert torch.all(W[rm] == 0.5) and torch.all(W[pm] == 0.3)
    start = pb.probe_copy(loop)
    os_.train_condition(loop, 'T2', 0, 'O1', 40, None)
    outside, on = os_.changed_outside(loop, start)
    assert outside == 0.0, outside
    assert on > 0.0
    # the original loop is untouched by setup
    assert not torch.equal(loop0.brain.synapses.W, loop.brain.synapses.W)


def test_o2_with_one_key_equals_o1():
    loop0, W0 = base()
    a = os_.setup_condition(loop0, W0, 'O1')
    b = os_.setup_condition(loop0, W0, 'O2')
    td = ro.taskdef('T2')
    rng = np.random.default_rng(3)
    trials = []
    for _ in range(15):
        c = int(rng.integers(0, 3)); x, e = pb.draw_exemplar(td.exemplars[c], rng)
        trials.append((x, c))
    torch.manual_seed(11)
    for x, c in trials:
        a.trial(x, c, reward_target=c)
    torch.manual_seed(11)
    for x, c in trials:
        b.trial(x, c, reward_target=c, key='same')
    assert torch.equal(a.brain.synapses.W, b.brain.synapses.W)
    assert abs(a._expected - b.exp_by_key['same']) < 1e-12


def test_o2_keys_are_separate():
    loop0, W0 = base()
    b = os_.setup_condition(loop0, W0, 'O2')
    td = ro.taskdef('T2')
    b.trial(td.exemplars[0][0], 0, reward_target=0, key=(0, 0))
    assert set(b.exp_by_key) == {(0, 0)} and b.exp_by_key[(0, 0)] != 0.5


def test_perceptron_signs():
    loop0, W0 = base()
    loop = os_.setup_condition(loop0, W0, 'O3', eta=1e-3)
    S, L = loop.brain.synapses, loop.layout
    rm = S._plastic_mask
    td = ro.taskdef('T2')
    inh = loop.brain.population.is_inhibitory.numpy()
    for i in range(200):                                    # until a non-silent error
        c = i % 3
        x = td.exemplars[c][i % len(td.exemplars[c])]
        W_before = S.W.clone()
        r = loop.trial(x, c)
        if not r['correct'] and r['choice'] >= 0:
            break
    else:
        raise AssertionError('no non-silent error in 200 trials')
    dW = (S.W - W_before).numpy()
    assert np.all(dW[~rm.numpy()] == 0)
    res = np.array(L.reservoir)
    tg, ch = L.groups[c], L.groups[r['choice']]
    sub = lambda g, sel: dW[np.ix_(res[sel], g)][rm.numpy()[np.ix_(res[sel], g)]]
    exc, inh_r = ~inh[res], inh[res]
    assert sub(tg, exc).min() >= 0 and sub(tg, exc).max() > 0
    assert sub(ch, exc).max() <= 0 and sub(ch, exc).min() < 0
    assert sub(tg, inh_r).max() <= 0 and sub(ch, inh_r).min() >= 0


def test_endpoint_is_reproducible_and_matches_D_plan():
    loop0, W0 = base()
    r1 = os_.record_endpoint(loop0, 'T2', 0)
    r2 = os_.record_endpoint(loop0, 'T2', 0)
    assert np.array_equal(r1['decision'], r2['decision'])
    z = np.load(os.path.join(os_.READOUT, 'features', 'T2_s0.npz'))
    assert np.array_equal(r1['y'], z['T_test_y']) and np.array_equal(r1['exemplar'], z['T_test_exemplar'])
    loop1, _ = base('T1', 0)
    r = os_.record_endpoint(loop1, 'T1', 0)
    z1 = np.load(os.path.join(os_.READOUT, 'features', 'T1_s0.npz'))
    assert np.array_equal(r['y'], z1['T_test_y']) and np.array_equal(r['exemplar'], z1['T_test_exemplar'])
    s = os_.score(r)
    assert 'driven' in s and s['n_driven'] == 90


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name, flush=True)
