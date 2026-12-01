"""
fit.py - collect runs/*.json -> results.csv, curves.csv, window.csv, stats.json, and apply
CRITERIA.md mechanically (written before any result existed).     python fit.py
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corrective_credit as cc  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
CF_RUNS = os.path.join(cc.CHOSEN_FIRES, 'runs')
CG_RUNS = os.path.join(cc.ge.CREDIT_GATING, 'runs')
OS_RUNS = os.path.join(cc.cg.OUTPUT_STAGE, 'runs')
CHANCE = 1 / 3
SEEDS = list(range(8))
CONDS = cc.CONDITIONS                       # C1, C2, C3
REFS_CG = ('G1', 'O1r', 'O3r')
REFS_CF = ('G7', 'G8')
NG = 3
L0, L1 = 5000, 6000
MANIP_C1 = cc.MANIP_THRESHOLD               # CRITERIA: >= 19.6
MANIP_C2 = 1.0                              # CRITERIA: <= 1 motor spike per window
MIN_WINDOWS = 20                            # CRITERIA: fewer -> the last 20 error trials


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


def manip_sel(win):
    """CRITERIA: the error trials among 5000-5999; if fewer than 20, the last 20 error trials."""
    idx = np.arange(len(win))
    sel = win & (idx >= L0) & (idx < L1)
    rule = 'window 5000-5999'
    if sel.sum() < MIN_WINDOWS:
        sel = np.zeros_like(win)
        sel[np.flatnonzero(win)[-MIN_WINDOWS:]] = True
        rule = 'last 20 error trials'
    return sel, rule


def window_stats(m):
    """Per-run window bookkeeping from the train log (reported quantities)."""
    tl = m['train_log']
    win = np.asarray(tl['window'], bool)
    act, det = np.asarray(tl['act']), np.asarray(tl['det'])
    rt = np.asarray(tl['rtarget'])
    W = np.asarray(tl['wspk'], float); R = np.asarray(tl['rspk'], float)
    idx = np.arange(len(act))
    last = (idx >= L0) & (idx < L1)
    tgt = W[idx, rt]
    lw = win & last
    msel, rule = manip_sel(win)

    def mean(x, sel):
        return float(np.asarray(x, float)[sel].mean()) if sel.any() else None

    e0 = np.array([np.nan if v is None else v for v in tl['elig0']])
    e1 = np.array([np.nan if v is None else v for v in tl['elig1']])
    dw = np.array([np.nan if v is None else v for v in tl['da_win']])
    dd = np.asarray(tl['da_dec'], float)
    # carry-over: next decision = this trial's target, after a window vs after a correct trial
    nxt = det[1:] == rt[:-1]
    co = dict(after_window=mean(nxt, win[:-1]), after_correct=mean(nxt, ~win[:-1]),
              after_window_last1000=mean(nxt, (win & last)[:-1]),
              after_correct_last1000=mean(nxt, (~win & last)[:-1]))
    # drive change by phase (sum dW E - I), onto the action and onto the target
    D = {p: np.array([[np.nan] * NG if r[p] is None else r[p] for r in tl['drive']], float)
         for p in cc.PHASES}
    ph = {}
    for name, sel, grp in (('window_onto_action', lw, act), ('window_onto_target', lw, rt),
                           ('correct_onto_action', ~win & last, act)):
        ph[name] = {p: mean(D[p][idx, grp], sel) for p in cc.PHASES}
    return dict(
        window_n=int(win.sum()), window_n_last1000=int(lw.sum()),
        window_by_1000=[int(win[k:k + 1000].sum()) for k in range(0, len(win), 1000)],
        manip_rule=rule, manip_n=int(msel.sum()),
        target_spikes_manip=mean(tgt, msel), motor_spikes_manip=mean(W.sum(1), msel),
        target_spikes_last1000=mean(tgt, lw), target_spikes_all=mean(tgt, win),
        rival_spikes_last1000=mean(W.sum(1) - tgt, lw), motor_spikes_last1000=mean(W.sum(1), lw),
        reservoir_spikes_last1000=mean(R, lw), reservoir_spikes_all=mean(R, win),
        elig0_last1000=float(np.nanmean(e0[lw])) if lw.any() else None,
        elig1_last1000=float(np.nanmean(e1[lw])) if lw.any() else None,
        da_win_last1000=float(np.nanmean(dw[lw])) if lw.any() else None,
        da_dec_window_last1000=mean(dd, lw), da_dec_correct_last1000=mean(dd, ~win & last),
        carryover=co, phases_last1000=ph,
        window_n_by_target_last1000=[int((lw & (rt == k)).sum()) for k in range(NG)])


def main():
    runs = {(c, s): load(os.path.join(RUNS, f'T2_{c}_s{s}.json')) for c in CONDS for s in SEEDS
            if os.path.exists(os.path.join(RUNS, f'T2_{c}_s{s}.json'))}
    if not runs:
        print('no runs yet'); return
    refs = {(c, s): load(os.path.join(CG_RUNS, f'T2_{c}_s{s}.json')) for c in REFS_CG for s in SEEDS}
    refs.update({(c, s): load(os.path.join(CF_RUNS, f'T2_{c}_s{s}.json'))
                 for c in REFS_CF for s in SEEDS})
    ostart = {s: load(os.path.join(OS_RUNS, f'T2_O1_s{s}.json'))['start_score']['all']
              for s in SEEDS}
    order = CONDS + REFS_CG + REFS_CF

    rows, curves, acc = [], [], {}
    gk = ['det_counts', 'act_counts', 'det_counts_last1000', 'act_counts_last1000']
    for (c, s), m in sorted({**runs, **refs}.items(), key=lambda kv: (order.index(kv[0][0]),
                                                                      kv[0][1])):
        a = m['endpoint_score']['all']
        acc.setdefault(c, {})[s] = a
        g = m.get('gate') or {}
        row = dict(condition=c, seed=s, reference=c not in CONDS, accuracy=a, o_start=ostart[s],
                   chance=CHANCE, endpoint_silent=m['endpoint_score']['silent'],
                   mode=m.get('mode'), drive=m.get('drive'), silence=m.get('silence'),
                   recover_steps=m.get('recover_steps'), window_n=g.get('window_n'),
                   window_n_last1000=g.get('window_n_last1000'),
                   train_silent=g.get('silent'), train_ties=g.get('ties'),
                   train_s=m.get('times_s', {}).get('train'))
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
              drive=sorted({m['drive'] for m in runs.values()}),
              silence=sorted({m['silence'] for m in runs.values()}),
              recover_steps=sorted({m['recover_steps'] for m in runs.values()}),
              steps=sorted({(m['err_steps'], m['window_steps'], m['tail_steps'])
                            for m in runs.values()}),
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

    # ── window bookkeeping (reported) and integrity 2: manipulation ──
    WS = {(c, s): window_stats(m) for (c, s), m in runs.items()}
    st['window'] = {c: {s: WS[(c, s)] for s in SEEDS if (c, s) in WS} for c in CONDS}
    wcsv = [dict(condition=c, seed=s, **{k: v for k, v in WS[(c, s)].items()
                                          if not isinstance(v, (list, dict))})
            for c in CONDS for s in SEEDS if (c, s) in WS]
    with open(os.path.join(HERE, 'window.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(wcsv[0].keys()))
        w.writeheader(); w.writerows(wcsv)
    c1 = {s: WS[('C1', s)]['target_spikes_manip'] for s in SEEDS if ('C1', s) in WS}
    c2 = {s: WS[('C2', s)]['motor_spikes_manip'] for s in SEEDS if ('C2', s) in WS}
    c1_ok = {s: bool(v is not None and v >= MANIP_C1) for s, v in c1.items()}
    c2_ok = {s: bool(v is not None and v <= MANIP_C2) for s, v in c2.items()}
    st['manipulation'] = dict(
        C1_target_spikes=c1, C1_ok=c1_ok, C1_n_ok=int(sum(c1_ok.values())),
        C1_pass=bool(len(c1) == 8 and sum(c1_ok.values()) >= 7),
        C2_motor_spikes=c2, C2_ok=c2_ok, C2_pass=bool(len(c2) == 8 and all(c2_ok.values())),
        rules={f'{c}_s{s}': WS[(c, s)]['manip_rule'] for (c, s) in WS},
        threshold_C1=MANIP_C1, threshold_C2=MANIP_C2)
    st['manipulation']['pass_'] = st['manipulation']['C1_pass'] and st['manipulation']['C2_pass']

    # ── no collapse (C1 verdict; reported for the others) ──
    st['collapse'] = {}
    for c in CONDS + REFS_CF:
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
    for c, v in st['collapse'].items():
        print(f'  collapse {c}: n_ok {v["n_ok"]}/8  no_collapse {v["no_collapse"]}  {v["per_seed"]}')

    if all(k in A for k in CONDS):
        c3 = A['C3']
        valid_mean = bool(abs(c3.mean() - CHANCE) <= 0.05)
        valid_max = bool(c3.max() <= CHANCE + 0.15)
        st['validity'] = dict(C3_mean=float(c3.mean()), C3_mean_minus_chance=float(c3.mean() - CHANCE),
                              C3_max=float(c3.max()), C3_argmax_seed=int(c3.argmax()),
                              mean_ok=valid_mean, max_ok=valid_max, valid=valid_mean and valid_max,
                              seeds_below_chance=[int(s) for s in SEEDS if c3[s] < CHANCE - 1e-12])
        r1, r2 = bar(A['C1'], A['G1']), bar(A['C1'], A['C3'])
        rescues = r1['passes'] and r2['passes']
        fire = bar(A['C1'], A['C2'])
        gap = float(abs(A['C1'].mean() - A['O3r'].mean()))
        manip, valid = st['manipulation']['pass_'], st['validity']['valid']
        st['verdicts'] = dict(
            manipulation_ok=manip, validity_ok=valid,
            interpreted=bool(manip and valid),
            C1_minus_G1=r1, C1_minus_C3=r2, rescues=bool(rescues),
            C1_minus_C2=fire, firing_helps=bool(fire['passes']),
            C1_O3r_gap=gap, closes_gap=bool(rescues and gap <= 0.05),
            no_collapse_C1=st['collapse']['C1']['no_collapse'])
        st['post_hoc'] = {f'{a}_minus_{b}': bar(A[a], A[b]) for a, b in (
            ('C1', 'O3r'), ('O3r', 'C1'), ('C2', 'G1'), ('C1', 'G7'), ('C1', 'O1r'),
            ('C1', 'O_start'), ('C2', 'O_start'), ('C3', 'O_start'), ('G1', 'O_start'),
            ('O3r', 'O_start'))}
        print('  validity', st['validity'])
        v = st['verdicts']
        for k in ('C1_minus_G1', 'C1_minus_C3', 'C1_minus_C2'):
            print(f'  {k}: {v[k]["mean"]:+.3f} +- {v[k]["sd"]:.3f}  2SD {v[k]["two_sd"]:.3f} '
                  f'pos {v[k]["pos"]}/8 passes {v[k]["passes"]}')
        print(f'  rescues {v["rescues"]}  firing_helps {v["firing_helps"]}  gap to O3r {gap:.3f}  '
              f'closes {v["closes_gap"]}  no_collapse {v["no_collapse_C1"]}  '
              f'manipulation {manip}  validity {valid}')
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
                         window_frac=[m['gate']['window_n'] / m['gate']['n'] for m in R])
    rt['G1_ref_train_mean'] = float(np.mean([refs[('G1', s)]['times_s']['train'] for s in SEEDS]))
    rt['G7_ref_train_mean'] = float(np.mean([refs[('G7', s)]['times_s']['train'] for s in SEEDS]))
    for c in ('C2', 'C3'):
        p = [s for s in SEEDS if ('C1', s) in runs and (c, s) in runs]
        if p:
            r = [runs[(c, s)]['times_s']['train'] / runs[('C1', s)]['times_s']['train'] for s in p]
            rt[f'{c}_over_C1_train'] = dict(per_seed=dict(zip(p, r)), mean=float(np.mean(r)),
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
                  f'window fraction {np.mean(rt[c]["window_frac"]):.3f}')
    print('  refs train mean: G1', round(rt['G1_ref_train_mean']), 'G7', round(rt['G7_ref_train_mean']),
          {k: v for k, v in rt.items() if k.endswith('_over_C1_train') or k == 'wall_total_s'})
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(st, f, indent=1)


if __name__ == '__main__':
    main()
