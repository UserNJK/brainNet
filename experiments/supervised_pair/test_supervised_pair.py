"""Checks before the main run (PLAN.md 6). Run: python test_supervised_pair.py
Check 6 (carry-over) is reported, not pass/fail; its numbers go to carryover.json."""
import copy, importlib.util, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supervised_pair as sp  # noqa: E402
from test_corrective_credit import saved, stream, Steps, cols_changed  # noqa: E402
cc, ge, cg, pb = sp.cc, sp.ge, sp.cg, sp.pb
_s = importlib.util.spec_from_file_location('sp_run', os.path.join(HERE, 'run.py'))
sp_run = importlib.util.module_from_spec(_s); _s.loader.exec_module(sp_run)

DEC = 120                                   # in-trial step count at the decision
W_END = DEC + sp.W_STEPS                     # 360
T_END = W_END + sp.T_STEPS + sp.T_HOLD       # 600
ERR_LEN = T_END + sp.TAIL + sp.REST          # 690


class DaSteps(Steps):
    """Steps that also records the dopamine level seen by each step call."""
    def reset(self):
        super().reset(); self.da = {}

    def __call__(self, I=None, *a, **k):
        self.da[self.n + 1] = float(self.b.modulator.dopamine)
        return super().__call__(I, *a, **k)


def run_some(cond='S1', n=30, seed=0, sseed=7, rts=None, at=(), m=None, mode=None):
    loop0, W0 = saved(seed)
    lp = sp.setup(loop0, W0, cond, seed, mode=mode, **({} if m is None else dict(m=m)))
    lp.log = sp.new_log()
    sc = DaSteps(lp.brain, at); sc.da = {}
    steps, firsts, snaps, das = [], [], [], []
    torch.manual_seed(13)
    for i, (x, k) in enumerate(stream(n, sseed)):
        sc.reset()
        lp.trial(x, k, reward_target=k if rts is None else int(rts[i]))
        steps.append(sc.n); firsts.append((x, sc.inputs[0])); snaps.append(sc.snaps)
        das.append(dict(sc.da))
    lp.finish_log()
    return lp, steps, firsts, snaps, das


def test_no_learning_without_errors():
    """1. m = 0: W never changes. With m = 1: correct trials, the rest and the next
    presentation never change W."""
    loop0, W0 = saved()
    lp, _, _, _, _ = run_some('S1', 25, m=0.0)
    ref = sp.setup(loop0, W0, 'S1', 0)
    assert torch.equal(lp.brain.synapses.W, ref.brain.synapses.W)
    assert sum(lp.log['error']) > 0
    lp, _, _, _, _ = run_some('S1', 30)
    for r, e in zip(lp.log['drive'], lp.log['error']):
        assert all(v == 0 for v in r['rest'] + r['next'])
        if not e:
            assert all(v == 0 for q in sp.PHASES for v in r[q])


def test_predicate():
    """2. The error sequence runs iff action != reward target."""
    lp, steps, _, _, _ = run_some('S1', 30)
    L = lp.log
    assert L['error'] == [a != r for a, r in zip(L['act'], L['rtarget'])]
    assert any(L['error']) and not all(L['error'])


def test_currents_and_timing():
    """3. Window stimulus = present()'s; target +2, rivals -8 (sham: all -8); the target fires,
    rivals do not (sham: none); correct trials 240 steps, error trials 690."""
    for cond in ('S1', 'S2'):
        lp, steps, firsts, _, _ = run_some(cond, 30)
        L = lp.log
        assert steps == [ERR_LEN if e else 240 for e in L['error']], steps
        for (x, I0), e, ws, r in zip(firsts, L['error'], L['wspk'], L['rtarget']):
            assert torch.equal(I0, lp.window_stim(x))
            d = lp.window_input(x, r) - lp.window_stim(x)
            for j in range(3):
                sl = slice(lp._o0 + j * lp._gs, lp._o0 + (j + 1) * lp._gs)
                want = 2.0 if (cond == 'S1' and j == r) else -8.0
                assert torch.all(d[sl] == want)
            d[lp._o0:lp._o1] = 0
            assert torch.all(d == 0)
            if e and cond == 'S1':
                assert ws[r] > 0 and all(ws[j] == 0 for j in range(3) if j != r), ws
            else:
                assert ws == [0, 0, 0], ws
        ch = [ws[r] for ws, r, e in zip(L['wspk'], L['rtarget'], L['error']) if e]
        print(f'   {cond}: {sum(L["error"])} errors, target spikes {ch[:8]}')


def test_gate_and_dopamine():
    """4. W phase: only the action's R->M columns change; T phase: only the target's; from the
    T end to the next decision nothing changes. Dopamine 1 - m at the W start, 1 + m at the T
    start."""
    lp, _, _, snaps, das = run_some('S1', 30, at=(DEC, W_END, T_END, ERR_LEN, 240))
    L = lp.log
    n = 0
    for t in range(len(L['act']) - 1):
        if not L['error'][t]:
            continue
        a, r = L['act'][t], L['rtarget'][t]
        g, out = cols_changed(snaps[t][DEC], snaps[t][W_END], lp)
        assert not out and g[a] and all(not g[j] for j in range(3) if j != a), (t, g)
        g, out = cols_changed(snaps[t][W_END], snaps[t][T_END], lp)
        assert not out and g[r] and all(not g[j] for j in range(3) if j != r), (t, g)
        assert torch.equal(snaps[t][T_END], snaps[t + 1][DEC])          # rest + next present
        assert abs(das[t][DEC + 1] - 0.0) < 1e-12 and abs(das[t][W_END + 1] - 2.0) < 1e-12
        n += 1
    for t in range(len(L['act']) - 1):
        if not L['error'][t]:
            assert torch.equal(snaps[t][DEC], snaps[t][240])
    assert n >= 3
    print(f'   gate and dopamine checked on {n} error trials')


def test_S3_targets():
    """5. S3's reward targets equal G6's permuted sequence; the window drives that target."""
    G6 = json.load(open(os.path.join(cc.CHOSEN_FIRES, '..', 'epsilon_greedy', 'runs',
                                     'T2_G6_s0.json')))
    t = sp_run.reward_targets('S3', 0, 6000)
    assert t is not None and t.tolist() == G6['reward_targets']
    assert sp_run.reward_targets('S1', 0, 6000) is None and sp_run.reward_targets('S2', 0, 6000) is None
    rts = np.array([2, 0, 1] * 10)
    lp, _, _, _, _ = run_some('S3', 30, rts=rts)
    L = lp.log
    assert L['rtarget'] == rts.tolist()
    for e, ws, r in zip(L['error'], L['wspk'], L['rtarget']):
        if e:
            assert int(np.argmax(ws)) == r and ws[r] > 0


def test_carryover_report():
    """6. Reported: on the trial-0 networks, after an error sequence (vs no sequence, with the
    same number of steps), how often the next decision goes to the previous target."""
    res = []
    for seed in range(8):
        loop0, W0 = saved(seed)
        base = sp.setup(loop0, W0, 'S1', seed)
        tr = stream(40, 100 + seed)
        for i in range(len(tr) - 1):
            (x, k), (x2, k2) = tr[i], tr[i + 1]
            out = {}
            for mode in ('drive', 'off'):
                lp = copy.deepcopy(base); lp.mode = mode
                torch.manual_seed(1000 * seed + i)
                r = lp.trial(x, k, reward_target=k)
                if mode == 'drive' and not r['window']:
                    break
                if mode == 'off':
                    for _ in range(ERR_LEN - 240):
                        lp.brain.step(dt=lp.dt)
                choice, counts = lp.present(x2)
                out[mode] = dict(choice=int(choice), prev_target=int(k), next_class=int(k2))
            if len(out) == 2:
                res.append(out)
    A, B = [r['drive'] for r in res], [r['off'] for r in res]
    summ = dict(n_pairs=len(res),
                next_is_prev_target=dict(sequence=float(np.mean([a['choice'] == a['prev_target'] for a in A])),
                                         none=float(np.mean([b['choice'] == b['prev_target'] for b in B]))),
                next_correct=dict(sequence=float(np.mean([a['choice'] == a['next_class'] for a in A])),
                                  none=float(np.mean([b['choice'] == b['next_class'] for b in B]))))
    json.dump(dict(summary=summ, pairs=res), open(os.path.join(HERE, 'carryover.json'), 'w'),
              indent=1)
    print('   carry-over (reported):', json.dumps(summ))


def test_masking():
    """7. Only R->M changes."""
    lp, _, _, _, _ = run_some('S1', 20)
    loop0, W0 = saved()
    start = sp.setup(loop0, W0, 'S1', 0)
    outside, on = cg.changed(lp, start)
    assert outside == 0 and on > 0


def test_logging():
    """8. Logging leaves W unchanged; the four phases add up to the total drive change."""
    loop0, W0 = saved()
    out = []
    for logged in (True, False):
        lp = sp.setup(loop0, W0, 'S1', 0)
        lp.log = sp.new_log() if logged else None
        W_start = lp._Wm()
        torch.manual_seed(19)
        for x, k in stream(25, 13):
            lp.trial(x, k, reward_target=k)
        if logged:
            lp.finish_log()
            tot = np.zeros(3)
            for rec in lp.log['drive']:
                for q in sp.PHASES:
                    tot += np.array(rec[q])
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
