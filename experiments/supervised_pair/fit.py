"""
fit.py - collect runs/*.json -> results.csv, curves.csv, window.csv, stats.json, and apply
CRITERIA.md mechanically (written before any result existed).     python fit.py
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supervised_pair as sp  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
CC_RUNS = os.path.join(sp.CORRECTIVE, 'runs')
CG_RUNS = os.path.join(sp.ge.CREDIT_GATING, 'runs')
OS_RUNS = os.path.join(sp.cg.OUTPUT_STAGE, 'runs')
CHANCE = 1 / 3
SEEDS = list(range(8))
CONDS = sp.CONDITIONS                       # S1, S2, S3
REFS_CG = ('G1', 'O1r', 'O3r')
REFS_CC = ('C1',)
NG = 3
L0, L1 = 5000, 6000
MANIP_S1 = 19.6                             # CRITERIA: >= 19.6
MANIP_S2 = 1.0                              # CRITERIA: <= 1 motor spike per window
MIN_WINDOWS = 20                            # CRITERIA: fewer -> the last 20 error trials
SAT_MAX = 0.25                              # CRITERIA: bound fractions at w_max <= 0.25


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')


def load(p):
    with open(p) as f:
        return json.load(f)


def bar(x, y):
    """CRITERIA.md: mean(d) > 2 SD(d) and d_s > 0 in >= 7 of 8."""
    d = np.asarray(x) - np.asarray(y)
    return dict(mean=float(d.mean()), sd=sd(d), two_sd=2 * sd(d), pos=int((d > 0).sum()),
                neg=int((d < 0).sum()),
                passes=bool(d.mean() > 2 * sd(d) and (d > 0).sum() >= 7), per_seed=d.tolist())


def manip_sel(err):
    """CRITERIA: the error trials among 5000-5999; if fewer than 20, the last 20 error trials."""
    idx = np.arange(len(err))
    sel = err & (idx >= L0) & (idx < L1)
    rule = 'errors 5000-5999'
    if sel.sum() < MIN_WINDOWS:
        sel = np.zeros_like(err)
        sel[np.flatnonzero(err)[-MIN_WINDOWS:]] = True
        rule = 'last 20 error trials'
    return sel, rule


def window_stats(m):
    """Per-run bookkeeping from the train log (reported quantities)."""
    tl = m['train_log']
    err = np.asarray(tl['error'], bool)
    act, det = np.asarray(tl['act']), np.asarray(tl['det'])
    rt = np.asarray(tl['rtarget'])
    W = np.asarray(tl['wspk'], float); R = np.asarray(tl['rspk'], float)
    idx = np.arange(len(act))
    last = (idx >= L0) & (idx < L1)
    tgt = W[idx, rt]
    le = err & last
    msel, rule = manip_sel(err)

    def mean(x, sel):
        return float(np.asarray(x, float)[sel].mean()) if sel.any() else None

    def nmean(key, sel):
        v = np.array([np.nan if x is None else x for x in tl[key]], float)
        return float(np.nanmean(v[sel])) if sel.any() else None

    nxt = det[1:] == rt[:-1]
    co = dict(after_error=mean(nxt, err[:-1]), after_correct=mean(nxt, ~err[:-1]),
              after_error_last1000=mean(nxt, le[:-1]),
              after_correct_last1000=mean(nxt, (~err & last)[:-1]))
    D = {q: np.array([[np.nan] * NG if r[q] is None else r[q] for r in tl['drive']], float)
         for q in sp.PHASES}
    ph = {}
    for name, sel, grp in (('error_onto_action', le, act), ('error_onto_target', le, rt),
                           ('correct_onto_action', ~err & last, act)):
        ph[name] = {q: mean(D[q][idx, grp], sel) for q in sp.PHASES}
    return dict(
        error_n=int(err.sum()), error_n_last1000=int(le.sum()),
        error_by_1000=[int(err[k:k + 1000].sum()) for k in range(0, len(err), 1000)],
        manip_rule=rule, manip_n=int(msel.sum()),
        target_spikes_manip=mean(tgt, msel), motor_spikes_manip=mean(W.sum(1), msel),
        target_spikes_last1000=mean(tgt, le), target_spikes_all=mean(tgt, err),
        rival_spikes_last1000=mean(W.sum(1) - tgt, le), motor_spikes_last1000=mean(W.sum(1), le),
        reservoir_spikes_last1000=mean(R, le),
        elig_w_last1000=nmean('elig_w', le), elig_t0_last1000=nmean('elig_t0', le),
        elig_t1_last1000=nmean('elig_t1', le),
        carryover=co, phases_last1000=ph,
        bounds_start=m['bounds_start'], bounds_end=m['bounds_end'])


def main():
    runs = {(c, s): load(os.path.join(RUNS, f'T2_{c}_s{s}.json')) for c in CONDS for s in SEEDS
            if os.path.exists(os.path.join(RUNS, f'T2_{c}_s{s}.json'))}
    if not runs:
        print('no runs yet'); return
    refs = {(c, s): load(os.path.join(CG_RUNS, f'T2_{c}_s{s}.json')) for c in REFS_CG for s in SEEDS}
    refs.update({(c, s): load(os.path.join(CC_RUNS, f'T2_{c}_s{s}.json'))
                 for c in REFS_CC for s in SEEDS})
    ostart = {s: load(os.path.join(OS_RUNS, f'T2_O1_s{s}.json'))['start_score']['all']
              for s in SEEDS}
    order = CONDS + REFS_CG + REFS_CC

    rows, curves, acc = [], [], {}
    gk = ['det_counts', 'act_counts', 'det_counts_last1000', 'act_counts_last1000']
    for (c, s), m in sorted({**runs, **refs}.items(), key=lambda kv: (order.index(kv[0][0]),
                                                                      kv[0][1])):
        a = m['endpoint_score']['all']
        acc.setdefault(c, {})[s] = a
        g = m.get('gate') or {}
        be = m.get('bounds_end') or {}
        row = dict(condition=c, seed=s, reference=c not in CONDS, accuracy=a, o_start=ostart[s],
                   chance=CHANCE, endpoint_silent=m['endpoint_score']['silent'],
                   mode=m.get('mode'), m=m.get('m'), window_n=g.get('window_n'),
                   window_n_last1000=g.get('window_n_last1000'),
                   train_silent=g.get('silent'), train_ties=g.get('ties'),
                   train_s=m.get('times_s', {}).get('train'),
                   E_at_wmax=be.get('E', {}).get('at_wmax'), I_at_wmax=be.get('I', {}).get('at_wmax'),
                   E_at_wmin=be.get('E', {}).get('at_wmin'), I_at_wmin=be.get('I', {}).get('at_wmin'))
        for k in gk:
            v = g.get(k)
            if v is None and k == 'det_counts':
                v = g.get('winner_counts')                 # credit-gating G1's name
            for j in range(NG):
                row[f'{k}_g{j}'] = None if v is None else v[j]
        rows.append(row)
        for b in m['curve']:
            curves.append(dict(condition=c, seed=s, trial=b['trial'],
                               heldout_acc=b['heldout_acc'], train_sweep_acc=b['train_sweep_acc']))
    with open(os.path.join(HERE, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(HERE, 'curves.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0].keys()))
        w.writeheader(); w.writerows(curves)
    for s in SEEDS:
        acc.setdefault('O_start', {})[s] = ostart[s]

    A = {k: np.array([v[s] for s in SEEDS]) for k, v in acc.items() if all(s in v for s in SEEDS)}
    st = dict(chance=CHANCE, n_runs=len(runs),
              m=sorted({m['m'] for m in runs.values()}),
              drive=sorted({m['drive'] for m in runs.values()}),
              silence=sorted({m['silence'] for m in runs.values()}),
              steps=sorted({(m['w_steps'], m['t_steps'], m['t_hold_steps'], m['tail_steps'],
                             m['rest_steps']) for m in runs.values()}),
              table={k: dict(mean=float(v.mean()), sd=sd(v), min=float(v.min()),
                             max=float(v.max()), per_seed=v.tolist()) for k, v in A.items()})

    # ── integrity 1: masking ──
    out = [r['max_dW_outside_learn'] for r in runs.values()]
    on = [r['max_dW_on_learn'] for r in runs.values()]
    st['masking'] = dict(pass_=bool(max(out) == 0.0 and min(on) > 0.0), max_outside=max(out),
                         min_on=min(on), n=len(out),
                         per_run={f'{c}_s{s}': [m['max_dW_outside_learn'], m['max_dW_on_learn']]
                                  for (c, s), m in runs.items()})
    st['start_matches_O_start'] = all(abs(m['start_score']['all'] - ostart[s]) < 1e-12
                                      for (c, s), m in runs.items())
    st['silent'] = dict(train=sum(m['gate']['silent'] for m in runs.values()),
                        endpoint=sum(m['endpoint_score']['silent'] for m in runs.values()))

    # ── bookkeeping (reported) and integrity 2: manipulation ──
    WS = {(c, s): window_stats(m) for (c, s), m in runs.items()}
    st['window'] = {c: {s: WS[(c, s)] for s in SEEDS if (c, s) in WS} for c in CONDS}
    wcsv = [dict(condition=c, seed=s, **{k: v for k, v in WS[(c, s)].items()
                                          if not isinstance(v, (list, dict))})
            for c in CONDS for s in SEEDS if (c, s) in WS]
    with open(os.path.join(HERE, 'window.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(wcsv[0].keys()))
        w.writeheader(); w.writerows(wcsv)
    s1 = {s: WS[('S1', s)]['target_spikes_manip'] for s in SEEDS if ('S1', s) in WS}
    s2 = {s: WS[('S2', s)]['motor_spikes_manip'] for s in SEEDS if ('S2', s) in WS}
    s1_ok = {s: bool(v is not None and v >= MANIP_S1) for s, v in s1.items()}
    s2_ok = {s: bool(v is not None and v <= MANIP_S2) for s, v in s2.items()}
    st['manipulation'] = dict(
        S1_target_spikes=s1, S1_ok=s1_ok, S1_n_ok=int(sum(s1_ok.values())),
        S1_pass=bool(len(s1) == 8 and sum(s1_ok.values()) >= 7),
        S2_motor_spikes=s2, S2_ok=s2_ok, S2_pass=bool(len(s2) == 8 and all(s2_ok.values())),
        rules={f'{c}_s{s}': WS[(c, s)]['manip_rule'] for (c, s) in WS},
        threshold_S1=MANIP_S1, threshold_S2=MANIP_S2)
    st['manipulation']['pass_'] = st['manipulation']['S1_pass'] and st['manipulation']['S2_pass']

    # ── integrity 3: no saturation (S1); reported for S2, S3 ──
    sat = {}
    for c in CONDS:
        per = {s: dict(E=runs[(c, s)]['bounds_end']['E']['at_wmax'],
                       I=runs[(c, s)]['bounds_end']['I']['at_wmax'],
                       E_min=runs[(c, s)]['bounds_end']['E']['at_wmin'],
                       I_min=runs[(c, s)]['bounds_end']['I']['at_wmin'])
               for s in SEEDS if (c, s) in runs}
        ok = {s: bool(v['E'] <= SAT_MAX and v['I'] <= SAT_MAX) for s, v in per.items()}
        sat[c] = dict(per_seed=per, ok=ok, n_ok=int(sum(ok.values())),
                      max_E=max(v['E'] for v in per.values()), max_I=max(v['I'] for v in per.values()))
    st['saturation'] = dict(per_condition=sat, threshold=SAT_MAX,
                            S1_pass=bool(len(sat['S1']['ok']) == 8 and all(sat['S1']['ok'].values())))

    # ── no collapse (S1 verdict; reported for the others) ──
    st['collapse'] = {}
    for c in CONDS + REFS_CC:
        src = runs if c in CONDS else refs
        per = {s: src[(c, s)]['gate']['det_counts_last1000'] for s in SEEDS if (c, s) in src}
        ok = {s: bool(min(v) >= 100) for s, v in per.items()}
        st['collapse'][c] = dict(per_seed=per, ok=ok, n_ok=int(sum(ok.values())),
                                 no_collapse=bool(len(ok) == 8 and sum(ok.values()) >= 7))
    st['G1_winner_counts_all6000'] = {s: refs[('G1', s)]['gate']['winner_counts'] for s in SEEDS}

    print('== T2 endpoint (chance 0.333) ==')
    for k in order + ('O_start',):
        if k in A:
            print(f'  {k:8s} {A[k].mean():.3f} +- {sd(A[k]):.3f}   '
                  + ' '.join(f'{x:.3f}' for x in A[k]))
    print('  masking', {k: v for k, v in st['masking'].items() if k != 'per_run'},
          ' start==O_start', st['start_matches_O_start'], ' silent', st['silent'])
    print('  manipulation', {k: v for k, v in st['manipulation'].items() if k != 'rules'},
          'rules used:', sorted(set(st['manipulation']['rules'].values())))
    print('  saturation S1 pass', st['saturation']['S1_pass'],
          {c: dict(n_ok=v['n_ok'], max_E=round(v['max_E'], 3), max_I=round(v['max_I'], 3))
           for c, v in sat.items()})
    for c, v in st['collapse'].items():
        print(f'  collapse {c}: n_ok {v["n_ok"]}/8  no_collapse {v["no_collapse"]}  {v["per_seed"]}')

    if all(k in A for k in CONDS):
        s3 = A['S3']
        valid_mean = bool(abs(s3.mean() - CHANCE) <= 0.05)
        valid_max = bool(s3.max() <= CHANCE + 0.15)
        st['validity'] = dict(S3_mean=float(s3.mean()), S3_mean_minus_chance=float(s3.mean() - CHANCE),
                              S3_max=float(s3.max()), S3_argmax_seed=int(s3.argmax()),
                              mean_ok=valid_mean, max_ok=valid_max, valid=valid_mean and valid_max,
                              seeds_below_chance=[int(s) for s in SEEDS if s3[s] < CHANCE - 1e-12])
        r1, r2 = bar(A['S1'], A['G1']), bar(A['S1'], A['S3'])
        rescues = r1['passes'] and r2['passes']
        fire = bar(A['S1'], A['S2'])
        gap = float(abs(A['S1'].mean() - A['O3r'].mean()))
        manip, valid = st['manipulation']['pass_'], st['validity']['valid']
        satok = st['saturation']['S1_pass']
        st['verdicts'] = dict(
            manipulation_ok=manip, saturation_ok=satok, validity_ok=valid,
            interpreted_rescue_firing=bool(manip and satok and valid),
            S1_minus_G1=r1, S1_minus_S3=r2, rescues=bool(rescues),
            S1_minus_S2=fire, firing_helps=bool(fire['passes']),
            S1_O3r_gap=gap, closes_gap=bool(rescues and gap <= 0.05),
            no_collapse_S1=st['collapse']['S1']['no_collapse'])
        st['post_hoc'] = {f'{a}_minus_{b}': bar(A[a], A[b]) for a, b in (
            ('S1', 'O3r'), ('O3r', 'S1'), ('S2', 'G1'), ('S1', 'C1'), ('S1', 'O1r'),
            ('S1', 'O_start'), ('S2', 'O_start'), ('S3', 'O_start'), ('G1', 'O_start'),
            ('O3r', 'O_start'))}
        print('  validity', st['validity'])
        v = st['verdicts']
        for k in ('S1_minus_G1', 'S1_minus_S3', 'S1_minus_S2'):
            print(f'  {k}: {v[k]["mean"]:+.3f} +- {v[k]["sd"]:.3f}  2SD {v[k]["two_sd"]:.3f} '
                  f'pos {v[k]["pos"]}/8 passes {v[k]["passes"]}')
        print(f'  rescues {v["rescues"]}  firing_helps {v["firing_helps"]}  gap to O3r {gap:.3f}  '
              f'closes {v["closes_gap"]}  no_collapse {v["no_collapse_S1"]}  '
              f'manipulation {manip}  saturation {satok}  validity {valid}')
        for k, b in st['post_hoc'].items():
            print(f'  reported {k}: {b["mean"]:+.3f} +- {b["sd"]:.3f} pos {b["pos"]}/8 neg {b["neg"]}/8')

    # ── runtime ──
    rt = {}
    for c in CONDS:
        R = [runs[(c, s)] for s in SEEDS if (c, s) in runs]
        if R:
            ts = [m['times_s']['train'] for m in R]
            ms = [1e3 * float(np.mean(m['train_log']['trial_s'])) for m in R]
            rt[c] = dict(train_s=ts, train_mean=float(np.mean(ts)), ms_per_trial=ms,
                         ms_per_trial_mean=float(np.mean(ms)),
                         error_frac=[m['gate']['window_n'] / m['gate']['n'] for m in R])
    rt['G1_ref_train_mean'] = float(np.mean([refs[('G1', s)]['times_s']['train'] for s in SEEDS]))
    rt['C1_ref_train_mean'] = float(np.mean([refs[('C1', s)]['times_s']['train'] for s in SEEDS]))
    for c in ('S2', 'S3'):
        p = [s for s in SEEDS if ('S1', s) in runs and (c, s) in runs]
        if p:
            r = [runs[(c, s)]['times_s']['train'] / runs[('S1', s)]['times_s']['train'] for s in p]
            rt[f'{c}_over_S1_train'] = dict(per_seed=dict(zip(p, r)), mean=float(np.mean(r)),
                                            min=float(min(r)), max=float(max(r)))
    ws = min(m['times_s']['wall_start'] for m in runs.values())
    we = max(m['times_s']['wall_end'] for m in runs.values())
    rt['wall_total_s'] = we - ws
    st['runtime'] = rt
    print('\n== runtime ==')
    for c in CONDS:
        if c in rt:
            print(f'  {c}: train {rt[c]["train_mean"]:.0f} s [{min(rt[c]["train_s"]):.0f}, '
                  f'{max(rt[c]["train_s"]):.0f}]  ms/trial {rt[c]["ms_per_trial_mean"]:.1f}  '
                  f'error fraction {np.mean(rt[c]["error_frac"]):.3f}')
    print('  refs train mean: G1', round(rt['G1_ref_train_mean']), 'C1', round(rt['C1_ref_train_mean']),
          {k: v for k, v in rt.items() if k.endswith('_over_S1_train') or k == 'wall_total_s'})
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(st, f, indent=1)


if __name__ == '__main__':
    main()
