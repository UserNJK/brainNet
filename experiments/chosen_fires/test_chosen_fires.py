"""Checks before the main run (PLAN.md 6). Run: python test_chosen_fires.py"""
import importlib.util, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chosen_fires as cf  # noqa: E402
eg, ge, cg, os_, ro, pb = cf.eg, cf.ge, cf.cg, cf.os_, cf.ro, cf.pb
_s = importlib.util.spec_from_file_location('cf_run', os.path.join(HERE, 'run.py'))
cf_run = importlib.util.module_from_spec(_s); _s.loader.exec_module(cf_run)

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


class StepCounter:
    """Instance-level wrapper on brain.step (no deep copies happen inside trial())."""
    def __init__(self, brain):
        self.f, self.n, self.inputs = brain.step, 0, []
        brain.step = self

    def __call__(self, I=None, *a, **k):
        self.n += 1
        if len(self.inputs) < 1 and I is not None:
            self.inputs.append(I.clone())
        return self.f(I, *a, **k)


def test_window_off_is_G5():
    """1. With the window disabled, FireLoop reproduces G5 bit for bit (det, act, W)."""
    loop0, W0 = saved()
    g5 = eg.setup(loop0, W0, 'G5', 0); g5.log = eg.new_log()
    off = cf.setup(loop0, W0, 'G7', 0, mode='off'); off.log = cf.new_log()
    trials = stream(150, 5)
    for lp in (g5, off):
        torch.manual_seed(11); np.random.seed(11)
        for x, k in trials:
            lp.trial(x, k, reward_target=k)
    assert g5.log['det'] == off.log['det'] and g5.log['act'] == off.log['act']
    assert g5.log['explore'] == off.log['explore']
    assert torch.equal(g5.brain.synapses.W, off.brain.synapses.W)
    assert not any(off.log['window'])
    assert sum(off.log['explore']) > 0
    print(f'   window off == G5 over 150 trials ({sum(off.log["explore"])} explore trials)')


def test_predicate():
    """2. Window iff counts[action] < max(counts); ties and silent trials do not open it."""
    assert cf.is_window([5, 3, 1], 1) and cf.is_window([5, 3, 1], 2)
    assert not cf.is_window([5, 3, 1], 0)
    assert not cf.is_window([4, 4, 1], 0) and not cf.is_window([4, 4, 1], 1)
    assert cf.is_window([4, 4, 1], 2)
    assert not any(cf.is_window([0, 0, 0], a) for a in range(3))


def run_until_windows(mode, n_windows=3, eps=1.0, seed=0, sseed=7):
    loop0, W0 = saved(seed)
    lp = cf.setup(loop0, W0, 'G7', seed, mode=mode); lp.log = cf.new_log(); lp.epsilon = eps
    sc = StepCounter(lp.brain)
    steps, stims = [], []
    torch.manual_seed(13)
    for x, k in stream(60, sseed):
        sc.n, sc.inputs = 0, []
        r = lp.trial(x, k, reward_target=k)
        steps.append(sc.n)
        stims.append((x, sc.inputs[0], r))
        if sum(lp.log['window']) >= n_windows:
            break
    return lp, steps, stims


def test_window_currents_and_steps():
    """3 + 5. Stimulus equals present()'s; chosen +2, rivals -24; rivals silent, chosen fires;
    every trial is 240 steps with or without a window."""
    lp, steps, stims = run_until_windows('drive', n_windows=4)
    assert all(s == 240 for s in steps), steps
    L = lp.log
    assert sum(L['window']) >= 4 and not all(L['window'])
    for (x, I0, r), w, ws, a in zip(stims, L['window'], L['wspk'], L['act']):
        assert torch.equal(I0, lp.window_stim(x)), 'present() first-step input != window stim'
        Iw = lp.window_input(x, a)
        d = Iw - lp.window_stim(x)
        o0, gs = lp._o0, lp._gs
        for j in range(3):
            sl = slice(o0 + j * gs, o0 + (j + 1) * gs)
            assert torch.all(d[sl] == (2.0 if j == a else -24.0))
        d[o0:o0 + 3 * gs] = 0
        assert torch.all(d == 0)
        if w:
            assert ws[a] > 0 and all(ws[j] == 0 for j in range(3) if j != a), ws
        else:
            assert ws == [0, 0, 0]
    ch = [ws[a] for ws, a, w in zip(L['wspk'], L['act'], L['window']) if w]
    print(f'   drive: {len(ch)} windows, chosen spikes {ch}; steps/trial {set(steps)}')


def test_sham_silent():
    """4. Sham: no motor spikes in the window; 240 steps per trial."""
    lp, steps, _ = run_until_windows('sham', n_windows=4)
    assert all(s == 240 for s in steps)
    L = lp.log
    assert sum(L['window']) >= 4
    for w, ws, rs in zip(L['window'], L['wspk'], L['rspk']):
        assert ws == [0, 0, 0]
    rs = [r for r, w in zip(L['rspk'], L['window']) if w]
    assert all(r > 0 for r in rs), rs                     # the stimulus is on
    print(f'   sham: {sum(L["window"])} windows, motor spikes 0, reservoir spikes {rs}')


def test_draws():
    """6. Exactly two exploration draws per trial (xrng matches G5's)."""
    loop0, W0 = saved()
    lp = cf.setup(loop0, W0, 'G7', 3); lp.log = cf.new_log()
    torch.manual_seed(5)
    K = 25
    for x, k in stream(K, 9):
        lp.trial(x, k, reward_target=k)
    ref = np.random.default_rng([3, ge.EXPLORE_SEED]); ref.random(2 * K)
    assert lp.xrng.random() == ref.random()


def test_masking():
    """7. While the gate holds, only R->M in the chosen columns changes."""
    loop0, W0 = saved()
    lp = cf.setup(loop0, W0, 'G7', 0); lp.log = cf.new_log(); lp.epsilon = 1.0
    rm = lp._rm
    torch.manual_seed(17)
    prev = None
    n_win = 0
    for x, k in stream(20, 11):
        W_before = lp.brain.synapses.W.clone()
        r = lp.trial(x, k, reward_target=k)
        d = (lp.brain.synapses.W - W_before) != 0
        allowed = torch.zeros_like(rm)
        for g in ([r['choice']] + ([prev] if prev is not None else [])):
            allowed[:, list(lp.layout.groups[g])] = True
        allowed &= rm
        assert not torch.any(d & ~allowed)
        assert torch.any(d)
        n_win += r['window']
        prev = r['choice']
    assert n_win > 0
    print(f'   masking holds over 20 trials ({n_win} windows)')


def test_G9_targets():
    """8. G9's reward targets equal G4's / G6's permuted label sequence."""
    G6 = json.load(open(os.path.join(cf.EPSILON_GREEDY, 'runs', 'T2_G6_s0.json')))
    t = cf_run.reward_targets('G9', 0, 6000)
    assert t is not None and t.tolist() == G6['reward_targets']
    assert cf_run.reward_targets('G7', 0, 6000) is None
    assert cf_run.reward_targets('G8', 0, 6000) is None


def test_logging_inert():
    """9. The final W is the same with and without logging."""
    loop0, W0 = saved()
    out = []
    for logged in (True, False):
        lp = cf.setup(loop0, W0, 'G7', 0); lp.epsilon = 1.0
        lp.log = cf.new_log() if logged else None
        torch.manual_seed(19)
        for x, k in stream(20, 13):
            lp.trial(x, k, reward_target=k)
        out.append(lp.brain.synapses.W.clone())
    assert torch.equal(out[0], out[1])


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        print(t.__name__, flush=True)
        t()
        print('   ok', flush=True)
    print(f'all {len(tests)} tests pass')
