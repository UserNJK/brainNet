"""
Tests for the baselines below recognition (pattern_battery association /
naive-Bayes / pixel-information / reward-bandit baselines, the held-out option
of logreg_ceiling, and the 'association-solvable' preflight verdict).

Run directly (`python tests/test_pattern_baselines.py`) or with pytest. Pure
numpy apart from importing the battery: no network is simulated.
"""
import os, sys, dataclasses, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pattern_battery as pb
from agents import REGISTRY, AgentSpec, calibrate, preflight, validate


# ── reference: _readout_ceiling exactly as it stood at d669bd4 ──
def _readout_ceiling_d669bd4(T, noise_levels, featurize, seed, n_train, n_test,
                             train_noise, iters):
    rng = np.random.default_rng(10_000 + seed)
    EXS = pb.as_exemplar_sets(T)
    n_cls = len(EXS)

    def batch(n, noise):
        y = rng.integers(0, n_cls, size=n)
        X = np.stack([pb.corrupt(pb.draw_exemplar(EXS[c], rng)[0], noise, rng)
                      for c in y]).astype(float)
        return featurize(X), y

    Xtr, ytr = batch(n_train, train_noise)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Wm = np.zeros((Xtr.shape[1], n_cls)); b = np.zeros(n_cls)
    Y = np.eye(n_cls)[ytr]
    for _ in range(iters):
        Z = Xtr @ Wm + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(ytr)
        Wm -= 0.5 * (Xtr.T @ G); b -= 0.5 * G.sum(0)
    out = {}
    for nu in noise_levels:
        Xte, yte = batch(n_test, nu)
        pred = ((Xte - mu) / sd @ Wm + b).argmax(1)
        out[f"{nu:.2f}"] = float((pred == yte).mean())
    return out


# Stored meta['logreg_ceiling'] values (docs/pattern_study8.json,
# docs/lr_sweep_random.json, docs/rowcount_study.json), all computed by
# run_pattern_study's call logreg_ceiling(td.exemplars, td.noise_levels).
STORED_LOGREG = {
    'shapes':   {'0.00': 1.0, '0.33': 0.6475, '0.67': 0.2025},
    'random':   {'0.00': 1.0, '0.15': 1.0, '0.25': 1.0, '0.40': 0.9325, '0.55': 0.4325},
    'rowcount': {'0.00': 1.0},
}


def test_rowcount_association_and_naive_bayes_solve_heldout():
    """A fixed per-pixel vote and Bernoulli NB both score 1.0 on held-out rowcount."""
    td = pb.task_def('rowcount')
    a = pb.association_baseline(td)
    nb = pb.naive_bayes_baseline(td)
    assert a['eval_split'] == 'holdout' and nb['eval_split'] == 'holdout'
    assert a['n_eval_exemplars'] == 18, a['n_eval_exemplars']
    assert a['by_noise']['0.00'] == 1.0, f"association {a['by_noise']}"
    assert nb['by_noise']['0.00'] == 1.0, f"naive Bayes {nb['by_noise']}"
    assert a['solved'] is True


def test_rowcount_router_at_chance():
    """The private-pixel router sits at chance (1/3) on rowcount by construction."""
    td = pb.task_def('rowcount')
    r = pb.routing_baseline(td.exemplars, td.noise_levels)['0.00']
    assert abs(r - 1 / 3) < 0.03, f"router {r:.3f} not near chance"


def test_rowcount_pixels_individually_informative():
    """No private pixel, but every pixel leans toward its own row's class."""
    td = pb.task_def('rowcount')
    info = pb.pixel_class_information(td)
    P = np.asarray(info['p_class_given_on'])                  # [9, 3]
    own_row = np.repeat(np.arange(3), 3)
    assert (P.argmax(1) == own_row).all(), "a pixel's best class is not its row"
    assert (P[np.arange(9), own_row] > 0.5).all(), P
    assert min(info['mi_bits']) > 0.05, info['mi_bits']
    # over all 54 exemplars the exact values are P = 2/3 and MI = 0.1788 bits
    tr, te = pb.make_rowcount_sets()
    full = pb.pixel_class_information([np.concatenate([a, b]) for a, b in zip(tr, te)])
    assert np.allclose(np.asarray(full['p_class_given_on'])[np.arange(9), own_row], 2 / 3)
    assert np.allclose(full['mi_bits'], 0.1788, atol=1e-4), full['mi_bits']


def test_posinv_has_no_marginal_information():
    """posinv negative control: zero pixel MI, every association baseline at chance."""
    td = pb.task_def('posinv')
    info = pb.pixel_class_information(td)
    assert info['max_mi_bits'] < 1e-12, info['max_mi_bits']
    assert np.allclose(info['p_class_given_on'], 0.5)
    a = pb.association_baseline(td)
    nb = pb.naive_bayes_baseline(td)
    for k, v in a['by_noise'].items():
        assert v == 0.5, f"association {k}: {v}"
        assert a['tie_frac'][k] == 1.0, "every posinv input should be an exact tie"
    for k, v in nb['by_noise'].items():
        assert v == 0.5, f"naive Bayes {k}: {v}"
    assert a['solved'] is False


def test_preflight_verdicts():
    """rowcount -> association-solvable; posinv and orientation-4 keep their verdicts."""
    rc = preflight(REGISTRY.spec('row-count'))
    assert rc['verdict'] == 'association-solvable', rc['verdict']
    assert rc['baseline_eval_split'] == 'holdout'
    assert rc['association_baseline']['0.00'] == 1.0
    assert rc['logreg_ceiling_holdout']['0.00'] >= 0.95, rc['logreg_ceiling_holdout']
    pi = preflight(REGISTRY.spec('orientation-invariant'))
    assert pi['verdict'] == 'requires-nonlinear', pi['verdict']
    assert pi['association_baseline']['0.00'] == 0.5
    o4 = preflight(REGISTRY.spec('orientation-4'))
    assert o4['verdict'] == 'routing-solvable', o4['verdict']
    assert 'logreg_ceiling_holdout' not in o4          # no split, no held-out key


def test_rowcount_agent_spec_matches_task():
    """The row-count agent compiles to the same split rowcount_study trained on."""
    spec = REGISTRY.spec('row-count')
    assert validate(spec) == {'errors': [], 'warnings': []}, validate(spec)
    td, ref = spec.to_taskdef(), pb.task_def('rowcount')
    for A, B in zip(td.exemplars + td.holdout, ref.exemplars + ref.holdout):
        assert np.array_equal(A, B)
    assert td.noise_levels == [0.0] and td.train_noise == 0.0
    # an agent without a split still compiles to holdout=None (old behaviour)
    assert REGISTRY.spec('orientation-4').to_taskdef().holdout is None


def test_validate_rejects_heldout_pattern_seen_in_training():
    """'Unseen' must be true: a held-out pattern that is also a training one is an error."""
    spec = REGISTRY.spec('row-count')
    bad_hold = (spec.holdout[0] + (spec.classes[0][1][0],),) + spec.holdout[1:]
    bad = dataclasses.replace(spec, holdout=bad_hold)
    errs = validate(bad)['errors']
    assert any('also a training pattern' in e for e in errs), errs


def test_logreg_holdout_none_reproduces_old_value():
    """holdout=None is bit-identical to the d669bd4 estimator and the stored numbers."""
    for task, stored in STORED_LOGREG.items():
        td = pb.task_def(task)
        new = pb.logreg_ceiling(td.exemplars, td.noise_levels)
        old = _readout_ceiling_d669bd4(td.exemplars, td.noise_levels, lambda X: X,
                                       0, 2000, 400, pb.TRAIN_NOISE, 600)
        assert new == old, f"{task}: {new} != reference {old}"
        assert new == stored, f"{task}: {new} != stored {stored}"


def test_logreg_holdout_is_actually_scored_on_holdout():
    """With labels of the held-out sets rotated, a held-out-scored fit must fail."""
    td = pb.task_def('rowcount')
    h = pb.logreg_ceiling(td.exemplars, [0.0], train_noise=0.0, holdout=td.holdout)
    rot = [td.holdout[1], td.holdout[2], td.holdout[0]]
    r = pb.logreg_ceiling(td.exemplars, [0.0], train_noise=0.0, holdout=rot)
    assert h['0.00'] >= 0.95, h
    assert r['0.00'] <= 0.05, f"rotated labels still scored {r}: holdout ignored?"


def test_bandit_deterministic_and_learns():
    """Same seed -> identical curves; lr=0 never moves; it learns rowcount."""
    kw = dict(n_trials=200, lrs=(0.0, 0.2), n_inits=12, checkpoints=(0, 100, 200))
    a = pb.reward_bandit_baseline('rowcount', seed=3, **kw)
    b = pb.reward_bandit_baseline('rowcount', seed=3, **kw)
    c = pb.reward_bandit_baseline('rowcount', seed=4, **kw)
    assert a == b, "bandit is not deterministic for a fixed seed"
    assert a != c, "seed has no effect"
    assert a['eval_split'] == 'holdout' and a['n_weights'] == 27
    g0 = [s['mean'] for s in a['curves']['0']['greedy']]
    assert g0[0] == g0[-1], "lr=0 changed the policy"
    g = [s['mean'] for s in a['curves']['0.2']['greedy']]
    assert g[-1] > g[0] + 0.2, f"no learning at lr 0.2: {g}"


def test_bandit_is_reward_only():
    """An unrewarded (wrong) trial must leave the weights exactly unchanged.

    One trial, one init, 60 seeds: the first choice is right with p ~ 1/3, so a
    reward-only rule (W moves only when r = 1) leaves the policy bit-identical
    in ~2/3 of runs. A label-supervised update (onehot(label) - pi), or
    REINFORCE with a reward baseline (r - b), moves W on EVERY trial and would
    leave none unchanged; a learner that never updates would leave all 60.
    """
    unchanged = 0
    for s in range(60):
        b = pb.reward_bandit_baseline('rowcount', n_trials=1, lrs=(0.5,), n_inits=1,
                                      seed=s, checkpoints=(0, 1))
        p = b['curves']['0.5']['policy']
        unchanged += p[0]['mean'] == p[1]['mean']
    assert 25 <= unchanged <= 55, f"{unchanged}/60 one-trial runs left the policy unchanged"


def test_preflight_association_needs_separability():
    """'association-solvable' only on a separable task; a vote can witness separability.

    Two synthetic 2-class 4x4 tasks, no private pixel, 14 train / 6 held-out
    exemplars per class whose 3 of 4 active pixels sit in the class's own region.
    'xor' adds an XOR quartet on pixels 0-3 (same padding {4, 10}), which makes
    the TRAINING set not linearly separable while the per-pixel vote still
    scores 1.0 on the held-out split: it must stay 'requires-nonlinear'. The
    plain task has no scipy LP here (linear bound unavailable), but the vote
    classifying every training exemplar is itself a linear separation.
    """
    A = [tuple(sorted(c + (10 + i % 6,)))
         for i, c in enumerate(itertools.combinations(range(4, 10), 3))]
    B = [tuple(sorted(c + (4 + i % 6,)))
         for i, c in enumerate(itertools.combinations(range(10, 16), 3))]

    def spec(xor):
        trA, trB = A[:14], B[:14]
        if xor:
            trA = trA + [(0, 2, 4, 10), (1, 3, 4, 10)]
            trB = trB + [(0, 3, 4, 10), (1, 2, 4, 10)]
        return AgentSpec(name='synthetic', purpose='test', grid=(4, 4),
                         classes=(('a', tuple(trA)), ('b', tuple(trB))),
                         train_swaps=0, test_swaps=(0,), novel=((0, 1, 2, 3),),
                         holdout=(tuple(A[14:]), tuple(B[14:])))

    for xor, want in ((False, 'association-solvable'), (True, 'requires-nonlinear')):
        s = spec(xor)
        assert validate(s)['errors'] == [], validate(s)
        pf = preflight(s)
        assert pf['private_pixels'] == [0, 0], pf['private_pixels']
        assert pf['association_baseline']['0.00'] >= pb.ASSOCIATION_SOLVED, pf
        assert pf['verdict'] == want, f"xor={xor}: {pf['verdict']} (want {want})"
        assert (pf['association_train_clean'] == 1.0) != xor, pf['association_train_clean']


def test_calibrate_skips_identical_class_pathways():
    """row-count: every class spans all 9 pixels, so the per-class bias is a uniform gain."""
    rc = calibrate(REGISTRY.spec('row-count'), verdict='association-solvable')
    assert rc['skipped'] is True and 'uniform gain' in rc['reason'], rc

    class Reached(Exception):
        pass

    def stop(*a, **k):
        raise Reached
    # agents with private pixels must still reach the simulation
    saved = pb.build_pattern_net
    pb.build_pattern_net = stop
    try:
        for name in ('orientation-4', 'overlap-36', 'axis-2'):
            try:
                calibrate(REGISTRY.spec(name), verdict='routing-solvable')
                raise AssertionError(f"{name}: calibrate returned without simulating")
            except Reached:
                pass
    finally:
        pb.build_pattern_net = saved


def test_eval_split_selection_and_bare_arrays():
    """eval_on overrides the split; bare arrays are a clean-only, split-free task."""
    td = pb.task_def('rowcount')
    tr = pb.association_baseline(td, eval_on='train')
    assert tr['eval_split'] == 'train' and tr['n_eval_exemplars'] == 36
    try:
        pb.association_baseline('posinv', eval_on='holdout')
        raise AssertionError("eval_on='holdout' on a task without a split did not raise")
    except ValueError:
        pass
    bare = pb.association_baseline(td.exemplars)
    assert bare['eval_split'] == 'train' and list(bare['by_noise']) == ['0.00']
    assert pb.reward_bandit_baseline(td.exemplars, n_trials=2, lrs=(0.1,), n_inits=2,
                                     checkpoints=(0, 2))['train_noise'] == 0.0


def test_analyze_controls_sentence_branches():
    """The auto-generated context sentence states the right relation in every branch."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'docs'))
    from analyze_controls import baseline_context as ctx
    S = pb.ASSOCIATION_SOLVED
    s = ctx(0.70, 1.00, 1.00, S)                           # orientation-4
    assert 'does NOT beat the router' in s, s
    s = ctx(0.7292, 0.323, 1.00, S)                        # rowcount
    assert 'is below the association baseline (1.000)' in s, s
    assert 'cannot be distinguished from per-pixel association' in s, s
    assert 'measures' not in s, s
    s = ctx(0.98, 0.33, 0.96, S)                           # above a vote that solves
    assert 'exceeds the router (0.330) and the association baseline (0.960)' in s, s
    assert 'not exceed' not in s and 'below' not in s, s
    assert 'no evidence of feature combination' in s, s
    s = ctx(0.96, 0.96 - 0.01, 0.96, S)                    # equal to it
    assert 'matches the association baseline' in s, s
    s = ctx(0.80, 0.33, 0.60, S)                           # above a vote that does not
    assert 'neither from' in s and 'counted per-pixel vote' in s, s
    s = ctx(0.500, 0.491, 0.5, S)                          # posinv
    assert 'but not the association baseline (0.500)' in s, s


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
