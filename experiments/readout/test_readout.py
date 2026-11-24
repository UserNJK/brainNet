"""Unit checks for the readout test (PLAN 5). Run: python test_readout.py"""
import os, sys, random
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import readout as ro  # noqa: E402

CPU = torch.device('cpu')


def _rng_state():
    return (torch.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())


def test_record_leaves_network_and_rng_untouched():
    _, model, _, _ = ro.run_net('T1', 0, 0, CPU)
    s = model['brain'].synapses
    W, M = s.W.detach().clone(), s.mask.detach().clone()
    elig = s.elig.detach().clone() if getattr(s, 'elig', None) is not None else None
    step = getattr(model['brain'], 't', None)
    r0 = _rng_state()
    td = model['taskdef']
    ro.record(model['loop'], td.exemplars, [(0, 0), (1, 0), (0, 1), (1, 1)] * 3)
    r1 = _rng_state()
    assert torch.equal(s.W, W) and torch.equal(s.mask, M)
    if elig is not None:
        assert torch.equal(s.elig, elig)
    assert getattr(model['brain'], 't', None) == step
    assert torch.equal(r0[0], r1[0]) and np.array_equal(r0[1], r1[1]) and r0[2] == r1[2]


def test_untrained_is_trial0_network():
    _, um, uW0, uM0 = ro.run_net('T0', 3, 0, CPU)
    _, tm, tW0, tM0 = ro.run_net('T0', 3, 5, CPU)
    assert np.array_equal(uW0, tW0) and np.array_equal(uM0, tM0)
    # and the untrained network is exactly that state
    assert np.array_equal(um['brain'].synapses.W.detach().cpu().numpy(), uW0)


def test_recording_shapes_and_signal():
    _, model, _, _ = ro.run_net('T0', 0, 0, CPU)
    R = ro.record_net('T0', model)
    n = 2 * ro.REPS_SMALL
    assert R['train_X'].shape[0] + R['test_X'].shape[0] == n
    assert R['train_X'].shape[1] == model['brain'].N
    # every pattern equally split
    for k in ('train', 'test'):
        assert np.bincount(R[f'{k}_y']).tolist() == [ro.REPS_SMALL // 2] * 2
    # the white pixel neuron fires in the stimulus window, the black one does not
    p = R['idx_pixels'][0]
    X, y = R['train_X'], R['train_y']
    assert X[y == 1, p].mean() > 1 and X[y == 0, p].mean() < X[y == 1, p].mean() / 5


def test_order_is_not_cyclic():
    o = ro.presentation_plan('T1')['all']
    prev = np.array([c for c, _ in o[:-1]]); cur = np.array([c for c, _ in o[1:]])
    agree = (prev == cur).mean()
    assert 0.35 < agree < 0.65, agree


def test_logreg_on_pixels():
    # XOR on clean pixels: no linear readout beats chance by symmetry -> 0.5
    X = np.array([[0, 0], [1, 1], [0, 1], [1, 0]] * 30, float)
    y = np.array([0, 0, 1, 1] * 30)
    acc, _ = ro.fit_logreg(X[:60], y[:60], X[60:], y[60:])
    assert abs(acc - 0.5) < 0.01, acc
    # row-count held-out from pixels: linearly separable -> 1.0
    td = ro.taskdef('T2')
    Xtr = np.concatenate(td.exemplars).astype(float)
    ytr = np.concatenate([[c] * len(E) for c, E in enumerate(td.exemplars)])
    Xte = np.concatenate(td.holdout).astype(float)
    yte = np.concatenate([[c] * len(E) for c, E in enumerate(td.holdout)])
    acc, _ = ro.fit_logreg(Xtr, ytr, Xte, yte, groups=np.arange(len(ytr)))
    assert acc == 1.0, acc


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name, flush=True)
