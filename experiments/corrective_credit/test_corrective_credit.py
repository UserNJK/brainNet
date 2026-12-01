"""Checks before the main run (PLAN.md 6). Run: python test_corrective_credit.py
Check 6 (carry-over) is reported, not pass/fail; its numbers go to carryover.json."""
import copy, importlib.util, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corrective_credit as cc  # noqa: E402
ge, cg, os_, ro, pb, eg = cc.ge, cc.cg, cc.os_, cc.ro, cc.pb, cc.eg
_s = importlib.util.spec_from_file_location('cc_run', os.path.join(HERE, 'run.py'))
cc_run = importlib.util.module_from_spec(_s); _s.loader.exec_module(cc_run)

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


class Steps:
    """Instance-level wrapper on brain.step: counts steps, keeps the first input, and
    snapshots W after the given in-trial step counts."""
    def __init__(self, brain, at=()):
        self.b, self.f, self.n, self.inputs, self.at, self.snaps = brain, brain.step, 0, [], at, {}
        self.motor = None
        brain.step = self

    def reset(self):
        self.n, self.inputs, self.snaps = 0, [], {}

    def __call__(self, I=None, *a, **k):
        out = self.f(I, *a, **k)
        self.n += 1
        if len(self.inputs) < 1 and I is not None:
            self.inputs.append(I.clone())
        if self.n in self.at:
            self.snaps[self.n] = self.b.synapses.W.detach().clone()
        return out


def cols_changed(W1, W2, lp):
    d = (W2 - W1) != 0
    groups = [bool(d[:, list(g)].any()) for g in lp.layout.groups]
    return groups, bool((d & ~lp._rm).any())


def test_base_is_G1():
    """1. With windows off, CorrectLoop reproduces credit_gating's G1 bit for bit."""
    loop0, W0 = saved()
    g1 = cg.setup(loop0, W0, 'G1')
    off = cc.setup(loop0, W0, 'C1', 0, mode='off'); off.log = cc.new_log()
    trials = stream(150, 5)
    out = []
    for lp in (g1, off):
        torch.manual_seed(11); np.random.seed(11)
        out.append([lp.trial(x, k, reward_target=k)['choice'] for x, k in trials])
    assert out[0] == out[1]
    assert torch.equal(g1.brain.synapses.W, off.brain.synapses.W)
    assert not any(off.log['window'])
    assert sum(np.array(out[1]) != np.array([k for _, k in trials])) > 0   # errors happened
    print(f'   off == G1 over 150 trials ({sum(np.array(out[1]) != np.array([k for _, k in trials]))} errors)')


def run_some(mode, n=40, seed=0, sseed=7, rts=None, at=()):
    loop0, W0 = saved(seed)
    lp = cc.setup(loop0, W0, 'C1', seed, mode=mode); lp.log = cc.new_log()
    sc = Steps(lp.brain, at)
    steps, firsts, snaps = [], [], []
    torch.manual_seed(13)
    for i, (x, k) in enumerate(stream(n, sseed)):
        sc.reset()
        lp.trial(x, k, reward_target=k if rts is None else int(rts[i]))
        steps.append(sc.n); firsts.append((x, sc.inputs[0])); snaps.append(sc.snaps)
    lp.finish_log()
    return lp, steps, firsts, snaps


def test_predicate():
    """2. A window opens iff action != reward target."""
    lp, _, _, _ = run_some('drive', 30)
    L = lp.log
    assert L['window'] == [a != r for a, r in zip(L['act'], L['rtarget'])]
    assert any(L['window']) and not all(L['window'])


def test_currents_and_timing():
    """3. Window stimulus = present()'s; target +2, others -8 (sham: all -8; Amendment 1);
    the target fires, rivals do not (sham: no motor spikes); correct trials are 240 steps,
    error trials 480 (240 rest steps, Amendment 1)."""
    for mode in ('drive', 'sham'):
        lp, steps, firsts, _ = run_some(mode, 30)
        L = lp.log
        assert lp.silence == 8.0 and lp.recover_steps == 240
        assert steps == [240 + 240 * int(w) for w in L['window']], steps
        for (x, I0), w, ws, r in zip(firsts, L['window'], L['wspk'], L['rtarget']):
            assert torch.equal(I0, lp.window_stim(x))
            d = lp.window_input(x, r) - lp.window_stim(x)
            for j in range(3):
                sl = slice(lp._o0 + j * lp._gs, lp._o0 + (j + 1) * lp._gs)
                want = 2.0 if (mode == 'drive' and j == r) else -8.0
                assert torch.all(d[sl] == want)
            d[lp._o0:lp._o1] = 0
            assert torch.all(d == 0)
            if w and mode == 'drive':
                assert ws[r] > 0 and all(ws[j] == 0 for j in range(3) if j != r), ws
            else:
                assert ws == [0, 0, 0], ws
        ch = [ws[r] for ws, r, w in zip(L['wspk'], L['rtarget'], L['window']) if w]
        print(f'   {mode}: {sum(L["window"])} windows, target spikes {ch[:8]}')


def test_gate_and_dopamine():
    """4. Error phase: only the action's R->M columns change; window start -> next decision:
    only the target's. Dopamine at the window start = 1 + 2(1 - EMA); EMA not updated by it."""
    lp, _, _, snaps = run_some('drive', 30, at=(120, 150, 240))
    L = lp.log
    n_checked = 0
    for t in range(len(L['act']) - 1):
        if not L['window'][t]:
            continue
        a, r = L['act'][t], L['rtarget'][t]
        g, out = cols_changed(snaps[t][120], snaps[t][150], lp)
        assert not out and g[a] and all(not g[j] for j in range(3) if j != a), (t, g)
        g, out = cols_changed(snaps[t][150], snaps[t + 1][120], lp)
        assert not out and g[r] and all(not g[j] for j in range(3) if j != r), (t, g)
        n_checked += 1
    assert n_checked >= 3
    ema, ok = 0.5, True
    for t in range(len(L['act'])):
        rew = float(L['act'][t] == L['rtarget'][t])
        ema += 0.05 * (rew - ema)
        if L['window'][t]:
            ok &= abs(L['da_win'][t] - round(1.0 + 2.0 * (1.0 - ema), 6)) < 1e-6
    assert ok and abs(lp._expected - ema) < 1e-12
    print(f'   gate checked on {n_checked} error trials; EMA rebuilt from outcomes only')


def test_C3_targets():
    """5. C3's reward targets equal G6's permuted sequence; the window drives that target."""
    G6 = json.load(open(os.path.join(cf_dir(), '..', 'epsilon_greedy', 'runs', 'T2_G6_s0.json')))
    t = cc_run.reward_targets('C3', 0, 6000)
    assert t is not None and t.tolist() == G6['reward_targets']
    assert cc_run.reward_targets('C1', 0, 6000) is None and cc_run.reward_targets('C2', 0, 6000) is None
    rts = np.array([2, 0, 1] * 10)
    lp, _, _, _ = run_some('drive', 30, rts=rts)
    L = lp.log
    assert L['rtarget'] == rts.tolist()
    for w, ws, r in zip(L['window'], L['wspk'], L['rtarget']):
        if w:
            assert int(np.argmax(ws)) == r and ws[r] > 0


def cf_dir():
    return cc.CHOSEN_FIRES


def test_carryover_report():
    """6. Reported: after a corrective window (vs G1's plain settle) on the trial-0 network,
    motor spikes in the first 25 steps of the next presentation and how often the next
    decision goes to the previous target. Paired copies, same noise seed."""
    res = {}
    for seed in range(8):
        loop0, W0 = saved(seed)
        base = cc.setup(loop0, W0, 'C1', seed)
        tr = stream(40, 100 + seed)
        rows = []
        for i in range(0, len(tr) - 1):
            (x, k), (x2, k2) = tr[i], tr[i + 1]
            out = {}
            for mode in ('drive', 'off'):
                lp = copy.deepcopy(base); lp.mode = mode
                torch.manual_seed(1000 * seed + i)
                r = lp.trial(x, k, reward_target=k)
                if mode == 'drive' and not r['window']:
                    break
                early = np.zeros(3)
                orig = lp.brain.step
                cnt = {'n': 0}

                def step(I=None, *a, _o=orig, _lp=lp, **kw):
                    o = _o(I, *a, **kw)
                    if cnt['n'] < 25:
                        early[:] += o[0][_lp._o0:_lp._o1].detach().to('cpu').numpy().reshape(3, -1).sum(1)
                    cnt['n'] += 1
                    return o
                lp.brain.step = step
                choice, counts = lp.present(x2)
                out[mode] = dict(early=early.tolist(), choice=int(choice), prev_target=int(k),
                                 prev_action=int(r['choice']))
            if len(out) == 2:
                rows.append(out)
        res[seed] = rows
    f = lambda m, key: [r[m] for rs in res.values() for r in rs]
    A, B = f('drive', 0), f('off', 0)
    summ = dict(n_pairs=len(A),
                early_target_spikes=dict(window=float(np.mean([a['early'][a['prev_target']] for a in A])),
                                         plain=float(np.mean([b['early'][b['prev_target']] for b in B]))),
                early_motor_spikes=dict(window=float(np.mean([sum(a['early']) for a in A])),
                                        plain=float(np.mean([sum(b['early']) for b in B]))),
                next_choice_is_prev_target=dict(window=float(np.mean([a['choice'] == a['prev_target'] for a in A])),
                                                plain=float(np.mean([b['choice'] == b['prev_target'] for b in B]))),
                next_choice_differs=float(np.mean([a['choice'] != b['choice'] for a, b in zip(A, B)])))
    json.dump(dict(summary=summ, per_seed=res), open(os.path.join(HERE, 'carryover.json'), 'w'),
              indent=1)
    print('   carry-over (reported):', json.dumps(summ))


def test_masking():
    """7. Only R->M changes."""
    lp, _, _, _ = run_some('drive', 20)
    loop0, W0 = saved()
    start = cc.setup(loop0, W0, 'C1', 0)
    outside, on = cg.changed(lp, start)
    assert outside == 0 and on > 0


def test_logging():
    """8. Logging leaves W unchanged; the four phases add up to the total drive change."""
    loop0, W0 = saved()
    out = []
    for logged in (True, False):
        lp = cc.setup(loop0, W0, 'C1', 0)
        lp.log = cc.new_log() if logged else None
        W_start = lp._Wm()
        torch.manual_seed(19)
        for x, k in stream(25, 13):
            lp.trial(x, k, reward_target=k)
        if logged:
            lp.finish_log()
            tot = np.zeros(3)
            for rec in lp.log['drive']:
                for p in cc.PHASES:
                    tot += np.array(rec[p])
            want = np.array(lp._drive(lp._Wm() - W_start))
            assert np.allclose(tot, want, atol=1e-3), (tot, want)
        out.append(lp.brain.synapses.W.clone())
    assert torch.equal(out[0], out[1])


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        print(t.__name__, flush=True)
        t()
        print('   ok', flush=True)
    print(f'all {len(tests)} tests pass')
