"""
analyze.py -- registered analysis of the recog study (docs/recog/PLAN.md).

Reads the per-session files of the study (default docs/recog/study/sessions/*.json,
written by `src/run_pattern_study.py --out-dir ...`) and writes docs/recog/results.json.

Task: hv4 (4x4 sheet, horizontal vs vertical line of 4; 8 clean exemplars, 4 per class),
conditions LEARN / SHUFFLED / FROZEN, 8 paired network seeds, 600 trials.

REGISTERED (PLAN.md, applied as written)
  Endpoint   clean accuracy in the final test block (= session['final_test']['0.00'], the
             class-balanced accuracy over 8 exemplars x 10 presentations at trial 600).
  Secondary  (a) the mean of the last two test blocks (trials 480 and 600);
             (b) exemplars solved out of 8 (per-exemplar clean accuracy > 0.5 over the
                 20-presentation end-of-session sweep; session['exemplars_solved']).
  Tests      LEARN - SHUFFLED and LEARN - FROZEN on the endpoint, paired by seed, exact
             sign-flip over all 2^8 sign assignments (two-sided, as in
             docs/analyze_controls.py), Holm over the two.
  Bars       Learned: both contrasts positive with p_Holm < 0.05.
             Beyond a linear readout of pixels: LEARN's mean endpoint exceeds the task's
             linear bound (7/8 = 0.875) AND LEARN solves more exemplars than that bound
             (more than 7, i.e. 8 of 8) in at least 7 of the 8 seeds.
             Only both together support a recognition (feature-combination) claim;
             "Learned" alone is reported as partial learning below the linear bound.

Everything under results['posthoc'] is NOT registered and is labelled so.

    python docs/recog/analyze.py [--study-dir docs/recog/study] [--out docs/recog/results.json]
                                 [--allow-partial]
"""
from __future__ import annotations
import os, sys, json, glob, argparse, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = ('LEARN', 'SHUFFLED', 'FROZEN')
N_SEEDS = 8
CHANCE = 0.5
BOUND_BEST, BOUND_TOTAL = 7, 8                  # PLAN: linear bound of hv4 (checked against meta)
BOUND_ACC = BOUND_BEST / BOUND_TOTAL            # 0.875
EXPECTED_BLOCK_TRIALS = [0, 120, 240, 360, 480, 600]
ALPHA = 0.05


# ── statistics ───────────────────────────────────────────────────────────────
def exact_signflip(d, sides='two'):
    """Exact paired permutation test on the mean of d over all 2^n sign assignments."""
    d = np.asarray(d, float)
    n = len(d)
    signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    means = (signs * d).mean(axis=1)
    obs = d.mean()
    if sides == 'two':
        return float((np.abs(means) >= abs(obs) - 1e-12).mean())
    if sides == 'greater':
        return float((means >= obs - 1e-12).mean())
    raise ValueError(sides)


def holm(pvals):
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p, kind='stable')
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return [float(v) for v in adj]


def boot_ci(d, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = rng.choice(d, size=(reps, len(d)), replace=True).mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def msd(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else float('nan'),
                min=float(x.min()), max=float(x.max()), n=int(len(x)))


def contrast(a, b, name, sides=('two',)):
    d = np.asarray(a, float) - np.asarray(b, float)
    out = dict(contrast=name, per_seed_diff=[float(v) for v in d], mean_diff=float(d.mean()),
               sd_diff=float(d.std(ddof=1)), n_positive=int((d > 0).sum()),
               n_negative=int((d < 0).sum()), n_zero=int((d == 0).sum()),
               ci95_boot=boot_ci(d), p_two_sided=exact_signflip(d, 'two'),
               p_one_sided_greater=exact_signflip(d, 'greater'))
    sd = d.std(ddof=1)
    out['dz'] = float(d.mean() / sd) if sd > 0 else None
    return out


# ── loading ──────────────────────────────────────────────────────────────────
def load_sessions(study_dir, allow_partial):
    files = sorted(glob.glob(os.path.join(study_dir, 'sessions', '*.json')))
    sess = {}
    for f in files:
        with open(f) as fh:
            r = json.load(fh)
        sess[(r['condition'], int(r['seed']))] = r
    missing = [(c, s) for c in CONDS for s in range(N_SEEDS) if (c, s) not in sess]
    if missing and not allow_partial:
        raise SystemExit(f"missing sessions: {missing}")
    return sess, missing


def session_metrics(r):
    blocks = r['test_blocks']
    trials = [b['trial'] for b in blocks]
    acc = [float(b['heldout_acc']) for b in blocks]
    tie = [float(b['heldout_acc_tie_credit']) for b in blocks]
    # registered endpoint: final_test['0.00'] must be the last block's held-out accuracy
    end = float(r['final_test']['0.00'])
    assert abs(end - acc[-1]) < 1e-12, (r['condition'], r['seed'], end, acc[-1])
    ca = blocks[-1]['heldout_class_acc']
    ex_acc = r['exemplar_acc']
    return dict(
        block_trials=trials, block_acc=acc, block_acc_tie_credit=tie,
        endpoint=end, endpoint_tie_credit=tie[-1],
        last2=float(np.mean(acc[-2:])), last2_tie_credit=float(np.mean(tie[-2:])),
        solved=int(r['exemplars_solved']), n_exemplars=int(r['n_exemplars']),
        exemplar_acc=ex_acc,
        class_acc_final=[float(v) for v in ca],
        silent_final=int(blocks[-1]['heldout_silent']), tied_final=int(blocks[-1]['heldout_tied']),
        n_heldout=int(blocks[-1]['n_heldout']),
        w_exc_mean=float(r['end_struct']['w_exc_mean']), w_inh_mean=float(r['end_struct']['w_inh_mean']),
        n_synapses=int(r['end_struct']['n_synapses']),
        wall_s=float(r.get('wall_s', float('nan'))),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study-dir', default=os.path.join(HERE, 'study'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results.json'))
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()

    sess, missing = load_sessions(a.study_dir, a.allow_partial)
    agg_path = os.path.join(a.study_dir, 'aggregate.json')
    agg = json.load(open(agg_path)) if os.path.exists(agg_path) else None
    seeds = sorted({s for (_, s) in sess})
    M = {c: {s: session_metrics(sess[(c, s)]) for s in seeds if (c, s) in sess} for c in CONDS}

    # ── integrity checks ────────────────────────────────────────────────────
    checks = {}
    cfgs = {json.dumps(sess[k].get('run_config'), sort_keys=True) for k in sess}
    checks['single_run_config'] = len(cfgs) == 1
    checks['n_trials_all_600'] = all(sess[k]['n_trials'] == 600 for k in sess)
    checks['task_hv4'] = all(sess[k]['task'] == 'hv4' for k in sess)
    checks['n_exemplars_all_8'] = all(sess[k]['n_exemplars'] == 8 for k in sess)
    checks['block_trials_expected'] = all(m['block_trials'] == EXPECTED_BLOCK_TRIALS
                                          for c in CONDS for m in M[c].values())
    checks['n_heldout_all_80'] = all(m['n_heldout'] == 80 for c in CONDS for m in M[c].values())
    # paired design: block 0 (the untrained network) must be identical across conditions per seed
    b0 = {}
    for s in seeds:
        v = [M[c][s]['block_acc'][0] for c in CONDS if s in M[c]]
        b0[s] = v
    checks['block0_identical_across_conditions_per_seed'] = all(len(set(v)) == 1 for v in b0.values())
    meta = (agg or {}).get('meta', {})
    lb = meta.get('linear_bound')
    checks['linear_bound_in_meta_is_7_of_8'] = bool(lb and lb.get('best') == BOUND_BEST
                                                    and lb.get('total') == BOUND_TOTAL)
    if agg:
        agg_ok = True
        for c in CONDS:
            g = agg['agg'].get(c)
            if g is None or not M[c]:
                agg_ok = False
                continue
            e = np.mean([M[c][s]['endpoint'] for s in M[c]])
            agg_ok &= abs(g['final_by_noise']['0.00'][0] - e) < 1e-9 and g['n_seeds'] == len(M[c])
        checks['aggregate_matches_sessions'] = bool(agg_ok)
        checks['no_failures_in_aggregate'] = not meta.get('failures')
        checks['sessions_missing_in_aggregate_meta'] = meta.get('sessions_missing', None)
    res = dict(
        design=dict(task='hv4', conditions=list(CONDS), seeds=seeds, n_trials=600,
                    chance=CHANCE, linear_bound=dict(best=BOUND_BEST, total=BOUND_TOTAL, acc=BOUND_ACC),
                    block_trials=EXPECTED_BLOCK_TRIALS,
                    endpoint='final_test[0.00]: class-balanced clean accuracy, trial-600 block, 8 exemplars x 10 presentations',
                    tests='exact sign-flip over all 2^8 sign assignments, two-sided; Holm over the two contrasts'),
        missing_sessions=[list(m) for m in missing], integrity_checks=checks,
    )

    # ── per-seed table and condition summaries ──────────────────────────────
    res['per_seed'] = {c: {str(s): {k: v for k, v in M[c][s].items()} for s in M[c]} for c in CONDS}
    complete = not missing
    if not complete:
        res['note'] = 'PARTIAL: analysis skipped (missing sessions)'
        json.dump(res, open(a.out, 'w'), indent=1)
        print('partial; wrote', a.out)
        return

    def vec(c, key):
        return np.array([M[c][s][key] for s in seeds], float)

    NB = len(M['LEARN'][seeds[0]]['block_acc'])
    BT = M['LEARN'][seeds[0]]['block_trials']
    summ = {}
    for c in CONDS:
        summ[c] = dict(
            endpoint=msd(vec(c, 'endpoint')),
            endpoint_tie_credit=msd(vec(c, 'endpoint_tie_credit')),
            last2=msd(vec(c, 'last2')),
            last2_tie_credit=msd(vec(c, 'last2_tie_credit')),
            solved=msd(vec(c, 'solved')),
            solved_each=[int(v) for v in vec(c, 'solved')],
            block_mean=[float(np.mean([M[c][s]['block_acc'][i] for s in seeds]))
                        for i in range(NB)],
            block_sd=[float(np.std([M[c][s]['block_acc'][i] for s in seeds], ddof=1))
                      for i in range(NB)],
            class0_acc_final=msd([M[c][s]['class_acc_final'][0] for s in seeds]),
            class1_acc_final=msd([M[c][s]['class_acc_final'][1] for s in seeds]),
            w_exc_mean=msd(vec(c, 'w_exc_mean')), w_inh_mean=msd(vec(c, 'w_inh_mean')),
            silent_final_total=int(sum(M[c][s]['silent_final'] for s in seeds)),
            tied_final_total=int(sum(M[c][s]['tied_final'] for s in seeds)),
        )
    res['summary'] = summ

    # ── REGISTERED tests (endpoint) ─────────────────────────────────────────
    L, S, F = (vec(c, 'endpoint') for c in CONDS)
    tests = [contrast(L, S, 'LEARN - SHUFFLED'), contrast(L, F, 'LEARN - FROZEN')]
    adj = holm([t['p_two_sided'] for t in tests])
    for t, p in zip(tests, adj):
        t['p_holm'] = p
        t['positive'] = bool(t['mean_diff'] > 0)
        t['passes'] = bool(t['positive'] and p < ALPHA)
    res['registered'] = dict(
        endpoint_tests=tests,
        min_attainable_two_sided_p=2.0 / 2 ** len(seeds),
    )
    learned = all(t['passes'] for t in tests)

    # ── REGISTERED linear-bound comparison ──────────────────────────────────
    learn_mean = float(L.mean())
    solved = vec('LEARN', 'solved')
    n_more = int((solved > BOUND_BEST).sum())
    beyond_mean = bool(learn_mean > BOUND_ACC)
    beyond_solved = bool(n_more >= 7)
    beyond = beyond_mean and beyond_solved
    res['registered']['linear_bound'] = dict(
        bound_acc=BOUND_ACC, bound_exemplars=BOUND_BEST, total=BOUND_TOTAL,
        learn_mean_endpoint=learn_mean, learn_endpoint_sd=float(L.std(ddof=1)),
        mean_minus_bound=float(learn_mean - BOUND_ACC), mean_exceeds_bound=beyond_mean,
        learn_solved_each=[int(v) for v in solved],
        n_seeds_solving_more_than_bound=n_more, n_seeds_required=7, seeds_criterion_met=beyond_solved,
        beyond_linear_met=beyond,
    )
    res['registered']['bars'] = dict(
        learned=learned, beyond_linear=beyond,
        recognition_claim_supported=bool(learned and beyond),
        outcome=('recognition (feature-combination) claim supported' if learned and beyond else
                 'partial learning below the linear bound' if learned else
                 'not learned (registered bar)'),
    )

    # ── REGISTERED secondary measures (descriptive; the registered tests are on the endpoint) ──
    sec = {}
    for key, nm in (('last2', 'mean of last two blocks (480, 600)'), ('solved', 'exemplars solved of 8')):
        sec[key] = dict(
            label=nm,
            by_condition={c: msd(vec(c, key)) for c in CONDS},
            contrasts=[contrast(vec('LEARN', key), vec('SHUFFLED', key), 'LEARN - SHUFFLED'),
                       contrast(vec('LEARN', key), vec('FROZEN', key), 'LEARN - FROZEN')],
            contrast_status='secondary measure; contrasts are NOT part of the registered family (descriptive, unadjusted)',
        )
    sec['last2']['learn_mean_vs_bound'] = dict(mean=float(vec('LEARN', 'last2').mean()),
                                              exceeds_0_875=bool(vec('LEARN', 'last2').mean() > BOUND_ACC))
    res['registered']['secondary'] = sec

    # ── baselines stored by the harness (meta) ──────────────────────────────
    res['baselines'] = dict(linear_bound=meta.get('linear_bound'),
                            nonlinear_ceiling=meta.get('nonlinear_ceiling'),
                            recog_baselines=meta.get('recog_baselines'),
                            net_kw=meta.get('net_kw'))

    # ── POST HOC (not registered) ───────────────────────────────────────────
    ph = dict(label='POST HOC: none of this is registered in PLAN.md')
    # (1) every condition against chance
    ph['vs_chance_endpoint'] = {c: contrast(vec(c, 'endpoint'), np.full(len(seeds), CHANCE),
                                            f'{c} - chance') for c in CONDS}
    # (2) tie-credit sensitivity of the registered contrasts
    Lt, St, Ft = (vec(c, 'endpoint_tie_credit') for c in CONDS)
    tt = [contrast(Lt, St, 'LEARN - SHUFFLED (tie credit)'), contrast(Lt, Ft, 'LEARN - FROZEN (tie credit)')]
    for t, p in zip(tt, holm([t['p_two_sided'] for t in tt])):
        t['p_holm'] = p
    ph['tie_credit_contrasts'] = tt
    # (3) shuffled vs frozen (is the controls' difference itself nonzero?)
    ph['SHUFFLED_minus_FROZEN_endpoint'] = contrast(S, F, 'SHUFFLED - FROZEN')
    # (4) LEARN vs the offline cross-validated linear readout of the frozen reservoir counts (screener's replicates)
    rep_path = os.path.join(HERE, 'replicates_chosen.json')
    if os.path.exists(rep_path):
        rep = json.load(open(rep_path))
        if rep.get('seeds') == seeds:
            lin = np.array(rep['per_seed']['lin_reservoir'], float)
            ncm = np.array(rep['per_seed']['ncm_reservoir'], float)
            dec = np.array(rep['per_seed']['decode_acc_frozen'], float)
            ph['offline_reference'] = dict(
                source='docs/recog/replicates_chosen.json (screener, post hoc): frozen reservoir counts, 5-fold CV, window all',
                lin_reservoir=dict(per_seed=[float(v) for v in lin], **msd(lin)),
                ncm_reservoir=dict(per_seed=[float(v) for v in ncm], **msd(ncm)),
                frozen_decode_probe=dict(per_seed=[float(v) for v in dec], **msd(dec)),
                learn_minus_lin_reservoir=contrast(L, lin, 'LEARN endpoint - offline linear readout (per seed)'),
                learn_minus_ncm_reservoir=contrast(L, ncm, 'LEARN endpoint - offline NCM (per seed)'),
                learn_endpoint_vs_lin_corr=float(np.corrcoef(L, lin)[0, 1]),
                frozen_endpoint_vs_lin_corr=float(np.corrcoef(F, lin)[0, 1]),
                note='The offline readout trains on 320 reservoir-count vectors and sees only the reservoir; '
                     'the learner also has the direct pixel pathway. A loose reference, not a bar.')
    # (5) per-exemplar end-of-session accuracy (sweep) for each condition
    exs = sorted(M['LEARN'][seeds[0]]['exemplar_acc'].keys())
    ph['exemplar_acc_mean'] = {c: {e: float(np.mean([M[c][s]['exemplar_acc'][e] for s in seeds])) for e in exs}
                               for c in CONDS}
    # (6) one-sidedness of the answers: balanced accuracy hides it
    ph['class_split_final'] = {c: dict(class0=summ[c]['class0_acc_final'], class1=summ[c]['class1_acc_final'],
                                       mean_abs_gap=float(np.mean([abs(M[c][s]['class_acc_final'][0]
                                                                       - M[c][s]['class_acc_final'][1])
                                                                   for s in seeds])))
                               for c in CONDS}
    # (7) how many seeds sit above chance at the endpoint (80 presentations, not independent)
    ph['seeds_above_chance_endpoint'] = {c: int((vec(c, 'endpoint') > CHANCE).sum()) for c in CONDS}
    # (8) best-seed LEARN (a maximum; reported only so it is not mistaken for the headline)
    ph['learn_best_seed_endpoint'] = dict(seed=int(seeds[int(np.argmax(L))]), value=float(L.max()))
    # (9) block-wise LEARN-SHUFFLED and LEARN-FROZEN mean differences (no tests: six correlated looks)
    ph['block_mean_diff'] = dict(
        trials=BT,
        learn_minus_shuffled=[float(summ['LEARN']['block_mean'][i] - summ['SHUFFLED']['block_mean'][i])
                              for i in range(NB)],
        learn_minus_frozen=[float(summ['LEARN']['block_mean'][i] - summ['FROZEN']['block_mean'][i])
                            for i in range(NB)])
    # (10) power note: smallest endpoint difference that could reach p<0.05 given the observed SDs
    ph['n_seeds'] = len(seeds)
    res['posthoc'] = ph

    # ── provenance ──────────────────────────────────────────────────────────
    prov = meta.get('provenance', {}) if meta else {}
    res['provenance'] = dict(
        argv=prov.get('argv'), git_sha=prov.get('git_sha'), git_dirty=prov.get('git_dirty'),
        sessions_match_current_src=prov.get('sessions_match_current_src'),
        n_src_variants=len(prov.get('sessions_other_src', [])) + 1 if prov else None,
        wall_s_total=meta.get('wall_s_total'), utc_start=meta.get('utc_start'), utc_end=meta.get('utc_end'),
        session_restarts=meta.get('session_restarts'), failures=meta.get('failures'),
        resumed_skipped=meta.get('resumed_skipped'))
    json.dump(res, open(a.out, 'w'), indent=1)

    # ── console summary ─────────────────────────────────────────────────────
    print(f"seeds {seeds}; checks: " + ', '.join(f"{k}={v}" for k, v in checks.items()))
    print('\nconditions (mean +- SD over seeds)')
    for c in CONDS:
        s_ = summ[c]
        print(f"  {c:9s} endpoint {s_['endpoint']['mean']:.3f} +- {s_['endpoint']['sd']:.3f}"
              f" | last2 {s_['last2']['mean']:.3f} +- {s_['last2']['sd']:.3f}"
              f" | solved {s_['solved']['mean']:.2f} {s_['solved_each']}")
    print('\nregistered contrasts (endpoint, exact sign-flip, two-sided, Holm over 2)')
    for t in tests:
        print(f"  {t['contrast']:18s} diff {t['mean_diff']:+.3f} CI {t['ci95_boot'][0]:+.3f}..{t['ci95_boot'][1]:+.3f}"
              f" +{t['n_positive']}/-{t['n_negative']}  p {t['p_two_sided']:.4f}  p_holm {t['p_holm']:.4f}"
              f"  -> {'PASS' if t['passes'] else 'fail'}")
    b = res['registered']['bars']
    lbd = res['registered']['linear_bound']
    print(f"\nLearned bar: {'PASS' if learned else 'FAIL'}")
    print(f"Beyond-linear bar: mean endpoint {lbd['learn_mean_endpoint']:.3f} vs {BOUND_ACC} "
          f"({'above' if beyond_mean else 'not above'}); seeds solving >7 exemplars: {n_more}/8 (need 7) "
          f"-> {'PASS' if beyond else 'FAIL'}")
    print('Outcome:', b['outcome'])
    print('wrote', a.out)


if __name__ == '__main__':
    main()
