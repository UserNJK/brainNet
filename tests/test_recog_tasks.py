"""
Tests for the three recognition candidates hv4, adjpair3, adjpair4 (docs/recog/
PLAN.md) and for the scipy-free exact linear bound they depend on.

Run directly (`python tests/test_recog_tasks.py`) or with pytest. Apart from the
two smoke tests at the end (a 20-trial session and the study meta) nothing is
simulated.

What is checked, per new task:
  * structure   2 classes, constant number of active pixels, no exemplar in both
                classes, every pixel used by both classes with the SAME rate
  * criterion 1 routing baseline <= chance + 0.05
  * criterion 2 counted per-pixel vote and Bernoulli naive Bayes <= chance + 0.05
                (here exactly chance, every input a tie), zero pixel information
  * criterion 3 not linearly separable: equal class means (an exact certificate)
                and the exact linear bound below the total, with an explicit
                hyperplane that reaches the bound
  * criterion 4 pairwise-product readout >= 0.99 (fitted) and a hand-built
                pair-count readout that scores exactly 1.0
and that the four pre-existing tasks' task_def output is unchanged.
"""
import os, hashlib, json, itertools, types
HERE = os.path.dirname(os.path.abspath(__file__))

import pytest
import numpy as np
from bioneuron import pattern_battery as pb
from agents import AgentSpec, preflight, validate

NEW = ('hv4', 'adjpair3', 'adjpair4')


def _idx(E):
    return [[int(i) for i in np.flatnonzero(r)] for r in np.atleast_2d(E)]


def _digest(obj):
    return hashlib.sha1(json.dumps(obj).encode()).hexdigest()[:12]


# ── the existing tasks, as computed BEFORE the recog edits (hard-coded) ──
# (name, n_pixels, k_on, exemplars per class, noise_levels, train_noise, stim_amp,
#  net_kw, labels, sha1[:12] of the exemplar index lists, of the novel patterns,
#  of the held-out split)
OLD = {
    'random': dict(name='random', npix=36, k=12, per_class=[1, 1, 1, 1],
                   noise=[0.0, 0.15, 0.25, 0.4, 0.55], train=0.25, amp=12.0,
                   net={}, labels=None, ex='6dee1b793b34', novel='6a2244f99b1d',
                   holdout=None),
    'shapes': dict(name='shapes/orient4', npix=9, k=3, per_class=[1, 1, 1, 1],
                   noise=[0.0, 1 / 3, 2 / 3], train=1 / 3, amp=24.0,
                   net={'w_pix_out': 0.8, 'p_pix_out': 1.0},
                   labels=['0:horizontal', '1:vertical', '2:diagonal-\\', '3:diagonal-/'],
                   ex='4339c3eb1fe2', novel='1ef70fb8a107', holdout=None),
    'rowcount': dict(name='rowcount', npix=9, k=3, per_class=[12, 12, 12],
                     noise=[0.0], train=0.0, amp=24.0,
                     net={'w_pix_out': 0.8, 'p_pix_out': 1.0},
                     labels=['0:top-heavy', '1:middle-heavy', '2:bottom-heavy'],
                     ex='00806c442611', novel='d1b71a5db904', holdout='2c4369b21e48'),
    'posinv': dict(name='posinv/hv', npix=9, k=3, per_class=[3, 3],
                   noise=[0.0, 1 / 3], train=0.0, amp=24.0,
                   net={'w_pix_out': 0.8, 'p_pix_out': 1.0, 'p_pix_res': 0.5, 'w_ff': 0.4},
                   labels=['0:horizontal', '1:vertical'], ex='5223025d4d61',
                   novel='6a1413fe0d59', holdout=None),
}
OLD_SHAPES_EX = [[[3, 4, 5]], [[1, 4, 7]], [[0, 4, 8]], [[2, 4, 6]]]
OLD_POSINV_EX = [[[0, 1, 2], [3, 4, 5], [6, 7, 8]], [[0, 3, 6], [1, 4, 7], [2, 5, 8]]]
OLD_POSINV_NOVEL = [[3, 4, 6], [3, 4, 8]]


def test_existing_tasks_unchanged():
    """task_def for random / shapes / rowcount / posinv equals its pre-edit value."""
    for task, want in OLD.items():
        td = pb.task_def(task)
        assert td.name == want['name'], (task, td.name)
        assert (td.n_pixels, td.k_on) == (want['npix'], want['k']), task
        assert [len(E) for E in td.exemplars] == want['per_class'], task
        assert td.noise_levels == want['noise'], (task, td.noise_levels)
        assert td.train_noise == want['train'] and td.stim_amp == want['amp'], task
        assert td.net_kw == want['net'], (task, td.net_kw)
        assert td.labels == want['labels'], (task, td.labels)
        assert _digest([_idx(E) for E in td.exemplars]) == want['ex'], f"{task}: exemplars"
        assert _digest(_idx(td.novel)) == want['novel'], f"{task}: novel patterns"
        if want['holdout'] is None:
            assert td.holdout is None, task
        else:
            assert _digest([_idx(E) for E in td.holdout]) == want['holdout'], f"{task}: holdout"
    assert _idx(pb.task_def('shapes').novel) == [[3, 4, 6], [3, 4, 8], [2, 3, 7], [3, 6, 7]]
    assert [_idx(E) for E in pb.task_def('shapes').exemplars] == OLD_SHAPES_EX
    assert [_idx(E) for E in pb.task_def('posinv').exemplars] == OLD_POSINV_EX
    assert _idx(pb.task_def('posinv').novel) == OLD_POSINV_NOVEL
    # the override path of posinv still merges onto POSINV_NET
    td = pb.task_def('posinv', posinv_net={'w_ff': 0.6, 'p_pix_out': 0.0})
    assert td.net_kw == {'w_pix_out': 0.8, 'p_pix_out': 0.0, 'p_pix_res': 0.5, 'w_ff': 0.6}
    try:
        pb.task_def('nonesuch')
        raise AssertionError("unknown task did not raise")
    except ValueError as e:
        assert 'hv4' in str(e)


def test_structure_of_new_tasks():
    want = {'hv4': (16, 4, [4, 4]), 'adjpair3': (9, 2, [9, 9]), 'adjpair4': (16, 2, [16, 16])}
    for t in NEW:
        td = pb.task_def(t)
        npix, k, per = want[t]
        assert (td.n_pixels, td.k_on, td.n_classes) == (npix, k, 2), t
        assert [len(E) for E in td.exemplars] == per, t
        assert td.holdout is None and td.train_noise == 0.0 and td.name == t
        assert td.noise_levels[0] == 0.0
        # constant drive: every exemplar of both classes has exactly k active pixels
        assert all((E.sum(1) == k).all() for E in td.exemplars), t
        # no exemplar belongs to both classes, and none repeats
        keys = [frozenset(np.flatnonzero(r)) for E in td.exemplars for r in E]
        assert len(set(keys)) == len(keys) == sum(per), t
        # every pixel is used by BOTH classes, at the same rate
        rate = np.stack([E.mean(0) for E in td.exemplars])
        assert (rate > 0).all(), f"{t}: a class does not use every pixel"
        assert np.array_equal(rate[0], rate[1]) and np.ptp(rate[0]) == 0.0, t
        # no pixel is exclusive to a class
        assert all(len(e) == 0 for e in pb.exclusive_pixels(td.class_union())), t
        # novel patterns: k active pixels, in neither class
        assert td.novel.shape == (2, npix) and (td.novel.sum(1) == k).all(), t
        assert not (set(map(frozenset, map(np.flatnonzero, td.novel))) & set(keys)), t
        # net: posinv's operating point, the k-adapted motor weight, same stim drive
        assert td.stim_amp == pb.SMALL_SHEET_AMP
        assert td.net_kw['p_pix_res'] == 0.5 and td.net_kw['w_ff'] == 0.4
        assert td.net_kw['p_pix_out'] == 1.0
        assert abs(td.net_kw['w_pix_out'] * k - 2.4) < 1e-12, (t, td.net_kw)
        o = pb.task_def(t, posinv_net={'p_pix_res': 0.7, 'p_pix_out': 0.0})
        assert o.net_kw['p_pix_res'] == 0.7 and o.net_kw['p_pix_out'] == 0.0
        assert o.net_kw['w_pix_out'] == td.net_kw['w_pix_out']


def test_pixel_rates_are_exactly_marginal_free():
    """The per-pixel rate is 1/4 (hv4), 2/9 (adjpair3), 2/16 (adjpair4) in both classes."""
    for t, r in (('hv4', 1 / 4), ('adjpair3', 2 / 9), ('adjpair4', 2 / 16)):
        td = pb.task_def(t)
        for E in td.exemplars:
            assert np.allclose(E.mean(0), r, atol=1e-12), (t, E.mean(0))
    # the lattice facts behind it: in hv4 each pixel is in one row + one column,
    # in adjpair each pixel is in exactly two horizontal and two vertical pairs
    td = pb.task_def('hv4')
    assert all((E.sum(0) == 1).all() for E in td.exemplars)
    for t in ('adjpair3', 'adjpair4'):
        td = pb.task_def(t)
        assert all((E.sum(0) == 2).all() for E in td.exemplars), t


def test_baselines_at_chance_criteria_1_and_2():
    """PLAN criteria 1-2: routing, graded vote and naive Bayes <= chance + 0.05."""
    for t in NEW:
        td = pb.task_def(t)
        r = pb.routing_baseline(td.exemplars, td.noise_levels)
        assert max(r.values()) <= 0.5 + 0.05, f"{t}: routing {r}"
        assert abs(r['0.00'] - 0.5) < 0.05, f"{t}: router {r['0.00']} not near chance"
        a = pb.association_baseline(td)
        nb = pb.naive_bayes_baseline(td)
        for name, b in (('association', a), ('naive Bayes', nb)):
            for k, v in b['by_noise'].items():
                assert v <= 0.5 + 0.05, f"{t} {name} {k}: {v}"
        # clean inputs are exact ties for the vote and for naive Bayes
        assert a['by_noise']['0.00'] == 0.5 and nb['by_noise']['0.00'] == 0.5, t
        assert a['tie_frac']['0.00'] == 1.0 and a['solved'] is False, t
        info = pb.pixel_class_information(td)
        assert info['max_mi_bits'] < 1e-12, (t, info['max_mi_bits'])
        assert np.allclose(info['p_class_given_on'], 0.5), t


def _score(E0, E1, w, t, class0_if_above):
    s0, s1 = E0.astype(int) @ w, E1.astype(int) @ w
    if class0_if_above:
        return int((s0 > t).sum() + (s1 <= t).sum())
    return int((s0 <= t).sum() + (s1 > t).sum())


# explicit hyperplanes that reach each task's linear bound (lower bound proof);
# the exact solver supplies the matching upper bound
HYPERPLANES = {
    # right-hand column weighted; class 0 iff score > 0.5
    'hv4': (np.array([0, 0, 0, 1] * 4), 0.5, True, 7),
    # found by grid search over weights in [-2, 2]^9; class 0 iff score > -0.5
    'adjpair3': (np.array([-2, -2, -2, -1, -1, 1, 0, 0, 0]), -0.5, True, 13),
    # alternating columns +1,-1,+1,-1: horizontal pairs all score 0, vertical +-2;
    # class 0 iff score <= 1
    'adjpair4': (np.array([1, -1, 1, -1] * 4), 1.0, False, 24),
}


def test_not_linearly_separable_criterion_3():
    """Equal class means (certificate) and the exact linear bound < total."""
    want = {'hv4': (7, 8), 'adjpair3': (13, 18), 'adjpair4': (24, 32)}
    for t in NEW:
        td = pb.task_def(t)
        E0, E1 = td.exemplars
        # exact certificate: identical class sums, so the class hulls meet and no
        # hyperplane can put all of class 0 above and all of class 1 below it
        assert np.array_equal(E0.sum(0) * len(E1), E1.sum(0) * len(E0)), t
        best, total = pb.linear_bound_exact(td.exemplars)
        assert (best, total) == want[t], f"{t}: {(best, total)}"
        assert best < total
        w, thr, above, reach = HYPERPLANES[t]
        assert _score(E0, E1, w, thr, above) == reach == best, \
            f"{t}: explicit hyperplane scores {_score(E0, E1, w, thr, above)} vs bound {best}"
    # linear_bound (scipy) agrees when it is available (-1 marks 'unavailable').
    # It searches exemplar subsets with one LP each, exponential in the number
    # of exemplars: instant for hv4 (8), hours for adjpair4 (32). The other two
    # tasks are cross-checked in the slow test below.
    lb = pb.linear_bound(pb.task_def('hv4').exemplars)
    assert lb[0] == -1 or lb == want['hv4'], lb


@pytest.mark.slow
def test_scipy_linear_bound_agrees_on_every_new_task():
    """scipy's subset-search linear_bound against the exact bound, for every
    new task (adjpair4 takes hours: millions of LPs)."""
    pytest.importorskip('scipy')
    want = {'hv4': (7, 8), 'adjpair3': (13, 18), 'adjpair4': (24, 32)}
    for t in NEW:
        assert pb.linear_bound(pb.task_def(t).exemplars) == want[t], t


def test_linear_bound_exact_matches_known_and_brute_force():
    # posinv: the stored LP-verified value (docs/posinv_full.json meta.linear_bound)
    assert pb.linear_bound_exact(pb.task_def('posinv').exemplars) == (5, 6)
    # a linearly separable pair of exemplar sets: everything is classified
    ex = pb.make_exemplar_sets([[[3, 4, 5], [1, 4, 7]], [[0, 4, 8], [2, 4, 6]]])
    assert pb.linear_bound_exact(ex) == (4, 4)
    # three classes: same convention as linear_bound
    assert pb.linear_bound_exact(pb.task_def('rowcount').exemplars) == (36, 36)
    # random small sets against a brute-force search over integer weights/thresholds
    rng = np.random.default_rng(1)
    d = 4
    pts = [p for p in itertools.product([0, 1], repeat=d)]
    W = np.array(list(itertools.product(range(-3, 4), repeat=d)), float)

    def brute(E0, E1):
        X = np.vstack([E0, E1]).astype(float)
        y = np.r_[np.ones(len(E0)), np.zeros(len(E1))]
        S = W @ X.T                                         # [weights, exemplars]
        best = 0
        for t in np.arange(-9.5, 13.0):
            pred = S > t
            best = max(best, int(((pred == (y > 0)).sum(1)).max()),
                       int(((pred != (y > 0)).sum(1)).max()))
        return best

    for _ in range(14):
        n0, n1 = int(rng.integers(3, 6)), int(rng.integers(3, 6))
        sel = rng.choice(len(pts), n0 + n1, replace=False)
        E0 = np.array([pts[i] for i in sel[:n0]]); E1 = np.array([pts[i] for i in sel[n0:]])
        got, tot = pb.linear_bound_exact([E0, E1])
        assert tot == n0 + n1
        assert got == brute(E0, E1), f"exact {got} vs brute force {brute(E0, E1)}"


@pytest.mark.slow
def test_pairwise_product_readout_criterion_4():
    """The fitted quadratic ceiling is >= 0.99 clean, and a hand-built pair count is 1.0."""
    for t in NEW:
        td = pb.task_def(t)
        q = pb.nonlinear_ceiling(td.exemplars, [0.0], train_noise=0.0)
        assert q['0.00'] >= 0.99, f"{t}: quadratic ceiling {q}"
        # hand-built: count the active pairs that occur inside a class-0 exemplar
        # (resp. class-1); no fitting, no tie on any exemplar
        pairs = [set(itertools.combinations(np.flatnonzero(r), 2))
                 for E in td.exemplars for r in E]
        n0 = len(td.exemplars[0])
        P0 = set().union(*pairs[:n0]); P1 = set().union(*pairs[n0:])
        assert not (P0 & P1), f"{t}: a pixel pair occurs in both classes"
        for c, E in enumerate(td.exemplars):
            for r in E:
                on = set(itertools.combinations(np.flatnonzero(r), 2))
                s0, s1 = len(on & P0), len(on & P1)
                assert (s0 > s1) == (c == 0) and s0 != s1, (t, c, np.flatnonzero(r))


@pytest.mark.slow
def test_preflight_verdict_requires_nonlinear():
    """agents.preflight: no router, vote at chance, not separable -> requires-nonlinear."""
    for t in NEW:
        td = pb.task_def(t)
        k = td.k_on
        spec = AgentSpec(
            name=f'recog-{t}', purpose='test', grid=(int(np.sqrt(td.n_pixels)),) * 2,
            classes=tuple((lab, tuple(tuple(int(i) for i in np.flatnonzero(r)) for r in E))
                          for lab, E in zip(('horizontal', 'vertical'), td.exemplars)),
            train_swaps=0, test_swaps=(0,),
            novel=tuple(tuple(int(i) for i in np.flatnonzero(r)) for r in td.novel),
            N=200, net=dict(td.net_kw), stim_amp=td.stim_amp)
        v = validate(spec)
        assert v['errors'] == [] and v['warnings'] == [], (t, v)
        pf = preflight(spec)
        assert pf['verdict'] == 'requires-nonlinear', (t, pf['verdict'])
        assert pf['private_pixels'] == [0, 0] and pf['disjoint_pairs'] == 0
        assert pf['routing_baseline']['0.00'] <= 0.55
        assert pf['association_baseline']['0.00'] == 0.5
        assert pf['naive_bayes_baseline']['0.00'] == 0.5
        assert pf['association_train_clean'] == 0.5
        assert pf['nonlinear_ceiling']['0.00'] >= 0.99
        lb = pf['linear_bound']
        assert lb.split('/')[0] in ('-1',) + tuple(str(x) for x in range(33)), lb


@pytest.mark.slow
def test_session_and_study_meta_smoke():
    """A short balanced session runs on hv4 and adjpair3; the study meta is right on all three."""
    import torch
    torch.set_num_threads(1)
    import run_pattern_study as rps
    n_ex_all = {'hv4': 8, 'adjpair3': 18, 'adjpair4': 32}
    for t in NEW:
        td = pb.task_def(t)
        if t == 'adjpair4':                    # no simulation: a stand-in session record
            r = dict(chance=0.5, n_synapses=0)
        else:
            r = pb.run_session('LEARN', n_trials=6, N=150, seed=0, taskdef=td,
                               n_test_blocks=1, verbose=False, block_mode='balanced',
                               block_reps=1, exemplar_reps=1)
            n_ex = n_ex_all[t]
            assert r['n_exemplars'] == n_ex and len(r['exemplar_acc']) == n_ex, t
            assert r['task'] == t and r['chance'] == 0.5
            assert 'heldout_acc' in r['test_blocks'][-1]
        a = types.SimpleNamespace(task=t, N=150, trials=6, arm='', grow=False,
                                  extra_random=0, lr=0.005)
        meta = rps.build_meta(a, td, [('LEARN', 0)], ['LEARN'], [r])
        best, total = {'hv4': (7, 8), 'adjpair3': (13, 18), 'adjpair4': (24, 32)}[t]
        assert meta['linear_bound'] == {'best': best, 'total': total,
                                        'clean_accuracy': best / total}, meta['linear_bound']
        assert meta['nonlinear_ceiling']['0.00'] >= 0.99
        b = meta['recog_baselines']
        assert b['association']['0.00'] == 0.5 and b['naive_bayes']['0.00'] == 0.5
        assert b['max_pixel_mi_bits'] < 1e-12 and b['routing']['0.00'] <= 0.55
        assert meta['task'] == t and meta['net_kw'] == td.net_kw
        json.dumps(meta)                                   # serialisable


def _run_all():
    import time
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t(); print(f"  PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except AssertionError as e:
            failed += 1; print(f"  FAIL {t.__name__}: {e}")
        except Exception as e:                              # a crash is a failure too
            failed += 1; print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} passed")
    return failed


if __name__ == '__main__':
    raise SystemExit(1 if _run_all() else 0)
