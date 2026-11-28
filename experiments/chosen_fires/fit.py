"""
fit.py - collect runs/*.json -> results.csv, curves.csv, window.csv, stats.json, and apply
CRITERIA.md mechanically.     python fit.py
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chosen_fires as cf  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
EG_RUNS = os.path.join(cf.EPSILON_GREEDY, 'runs')
GE_RUNS = os.path.join(cf.eg.GATING_EXPLORATION, 'runs')
CG_RUNS = os.path.join(cf.ge.CREDIT_GATING, 'runs')
OS_RUNS = os.path.join(cf.cg.OUTPUT_STAGE, 'runs')
CHANCE = 1 / 3
SEEDS = list(range(8))
CONDS = cf.CONDITIONS                       # G7, G8, G9
REFS_EG = ('G5', 'G6')
REFS_CG = ('O1r', 'O3r', 'G1')
REFS_GE = ('G3', 'E0')
NG = 3
L0, L1 = 5000, 6000
MANIP_G7 = 19.6                             # CRITERIA: >= 19.6 (half the target rate)
MANIP_G8 = 1.0                              # CRITERIA: <= 1 motor spike per window trial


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


def window_stats(m):
    """Per-run window bookkeeping from the train log (all read-only quantities)."""
    tl = m['train_log']
    win = np.asarray(tl['window'], bool)
    act = np.asarray(tl['act']); det = np.asarray(tl['det'])
    W = np.asarray(tl['wspk'], float); R = np.asarray(tl['rspk'], float)
    ed, ew = np.asarray(tl['elig_dec']), np.asarray(tl['elig_w'])
    idx = np.arange(len(act))
    last = (idx >= L0) & (idx < L1)
    chosen = W[idx, act]
    dl = m['gate']['det_counts_last1000']
    dead = [k for k in range(NG) if dl[k] < 100]
    lw = win & last

    def mean(x, sel):
        return float(x[sel].mean()) if sel.any() else None

    dead_sel = lw & np.isin(act, dead)
    return dict(
        window_n=int(win.sum()), window_n_last1000=int(lw.sum()),
        chosen_spikes_last1000=mean(chosen, lw), chosen_spikes_all=mean(chosen, win),
        motor_spikes_last1000=mean(W.sum(1), lw), motor_spikes_all=mean(W.sum(1), win),
        rival_spikes_last1000=mean(W.sum(1) - chosen, lw),
        reservoir_spikes_last1000=mean(R, lw), reservoir_spikes_all=mean(R, win),
        dead=dead, dead_window_n_last1000=int(dead_sel.sum()),
        dead_chosen_spikes_last1000=mean(chosen, dead_sel),
        elig_dec_window_last1000=mean(ed, lw), elig_w_window_last1000=mean(ew, lw),
        elig_dec_nonwindow_last1000=mean(ed, ~win & last),
        elig_w_nonwindow_last1000=mean(ew, ~win & last),
        chosen_spikes_by_group_last1000=[mean(chosen, lw & (act == k)) for k in range(NG)],
        window_n_by_group_last1000=[int((lw & (act == k)).sum()) for k in range(NG)],
        rewarded_window_last1000=int((lw & (act == np.asarray(
            m['reward_targets'] if m['reward_targets'] is not None else tl['target']))).sum()),
        off_winner_rate=float(np.mean(act != det)))


def main():
    runs = {(c, s): load(os.path.join(RUNS, f'T2_{c}_s{s}.json')) for c in CONDS for s in SEEDS
            if os.path.exists(os.path.join(RUNS, f'T2_{c}_s{s}.json'))}
    if not runs:
        print('no runs yet'); return
    refs = {(c, s): load(os.path.join(EG_RUNS, f'T2_{c}_s{s}.json')) for c in REFS_EG for s in SEEDS}
    refs.update({(c, s): load(os.path.join(CG_RUNS, f'T2_{c}_s{s}.json'))
                 for c in REFS_CG for s in SEEDS})
    refs.update({(c, s): load(os.path.join(GE_RUNS, f'T2_{c}_s{s}.json'))
                 for c in REFS_GE for s in SEEDS})
    ostart = {s: load(os.path.join(OS_RUNS, f'T2_O1_s{s}.json'))['start_score']['all']
              for s in SEEDS}
    order = CONDS + REFS_EG + REFS_CG + REFS_GE

    rows, curves, acc = [], [], {}
    gk = ['det_counts', 'act_counts', 'det_counts_last1000', 'act_counts_last1000']
    for (c, s), m in sorted({**runs, **refs}.items(), key=lambda kv: (order.index(kv[0][0]),
                                                                      kv[0][1])):
        a = m['endpoint_score']['all']
        acc.setdefault(c, {})[s] = a
        g = m.get('gate') or {}
        row = dict(condition=c, seed=s, reference=c not in CONDS, accuracy=a, o_start=ostart[s],
                   chance=CHANCE, endpoint_silent=m['endpoint_score']['silent'],
                   mode=m.get('mode'), drive=m.get('drive'), epsilon=m.get('epsilon'),
                   explore_n=g.get('explore_n'), window_n=g.get('window_n'),
                   window_n_last1000=g.get('window_n_last1000'),
                   off_winner_rate=g.get('off_winner_rate', g.get('explore_rate')),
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
              window_steps=sorted({m['window_steps'] for m in runs.values()}),
              epsilon=sorted({m['epsilon'] for m in runs.values()}),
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
                                          if not isinstance(v, list)})
            for c in CONDS for s in SEEDS if (c, s) in WS]
    if wcsv:
        with open(os.path.join(HERE, 'window.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(wcsv[0].keys()))
            w.writeheader(); w.writerows(wcsv)
    g7 = {s: WS[('G7', s)]['chosen_spikes_last1000'] for s in SEEDS if ('G7', s) in WS}
    g8 = {s: WS[('G8', s)]['motor_spikes_last1000'] for s in SEEDS if ('G8', s) in WS}
    g7_ok = {s: bool(v is not None and v >= MANIP_G7) for s, v in g7.items()}
    g8_ok = {s: bool(v is None or v <= MANIP_G8) for s, v in g8.items()}
    st['manipulation'] = dict(
        G7_chosen_spikes_last1000=g7, G7_ok=g7_ok, G7_n_ok=int(sum(g7_ok.values())),
        G7_pass=bool(len(g7) == 8 and sum(g7_ok.values()) >= 7),
        G8_motor_spikes_last1000=g8, G8_ok=g8_ok,
        G8_pass=bool(len(g8) == 8 and all(g8_ok.values())),
        threshold_G7=MANIP_G7, threshold_G8=MANIP_G8, target_rate=cf.TARGET_RATE)
    st['manipulation']['pass_'] = st['manipulation']['G7_pass'] and st['manipulation']['G8_pass']

    # ── no collapse (G7 verdict; reported for the others) ──
    st['collapse'] = {}
    for c in CONDS + ('G5', 'G6', 'G3', 'E0'):
        src = runs if c in CONDS else refs
        per = {s: src[(c, s)]['gate']['det_counts_last1000'] for s in SEEDS if (c, s) in src}
        ok = {s: bool(min(v) >= 100) for s, v in per.items()}
        st['collapse'][c] = dict(per_seed=per, ok=ok, n_ok=int(sum(ok.values())),
                                 no_collapse=bool(len(ok) == 8 and sum(ok.values()) >= 7))
    st['explore'] = {c: dict(
        explore_n=[runs[(c, s)]['gate']['explore_n'] for s in SEEDS if (c, s) in runs],
        off_winner_rate=[runs[(c, s)]['gate']['off_winner_rate'] for s in SEEDS if (c, s) in runs],
        ties=[runs[(c, s)]['gate']['ties'] for s in SEEDS if (c, s) in runs],
        explore_act_counts=[runs[(c, s)]['gate']['explore_act_counts'] for s in SEEDS
                            if (c, s) in runs]) for c in CONDS}

    print('== T2 endpoint (chance 0.333) ==')
    for k in order + ('O_start',):
        if k in A:
            print(f'  {k:8s} {A[k].mean():.3f} +- {sd(A[k]):.3f}   '
                  + ' '.join(f'{x:.3f}' for x in A[k]))
    print('  masking', {k: v for k, v in st['masking'].items() if k != 'per_run'},
          ' start==O_start', st['start_matches_O_start'], ' silent', st['silent'])
    print('  manipulation', {k: v for k, v in st['manipulation'].items()})
    for c, v in st['collapse'].items():
        print(f'  collapse {c}: n_ok {v["n_ok"]}/8  no_collapse {v["no_collapse"]}  {v["per_seed"]}')

    if all(k in A for k in CONDS):
        g9 = A['G9']
        valid_mean = bool(abs(g9.mean() - CHANCE) <= 0.05)
        valid_max = bool(g9.max() <= CHANCE + 0.15)
        st['validity'] = dict(G9_mean=float(g9.mean()), G9_mean_minus_chance=float(g9.mean() - CHANCE),
                              G9_max=float(g9.max()), G9_argmax_seed=int(g9.argmax()),
                              mean_ok=valid_mean, max_ok=valid_max, valid=valid_mean and valid_max,
                              seeds_below_chance=[int(s) for s in SEEDS if g9[s] < CHANCE - 1e-12])
        r1, r2 = bar(A['G7'], A['O1r']), bar(A['G7'], A['G9'])
        rescues = r1['passes'] and r2['passes']
        fire = bar(A['G7'], A['G8'])
        gap = float(abs(A['G7'].mean() - A['O3r'].mean()))
        manip, valid = st['manipulation']['pass_'], st['validity']['valid']
        st['verdicts'] = dict(
            manipulation_ok=manip, validity_ok=valid,
            rescues_interpreted=bool(manip and valid),
            firing_helps_interpreted=bool(manip and valid),
            closes_gap_interpreted=bool(manip and valid),
            G7_minus_O1r=r1, G7_minus_G9=r2, rescues=bool(rescues),
            G7_minus_G8=fire, firing_helps=bool(fire['passes']),
            G7_O3r_gap=gap, closes_gap=bool(rescues and gap <= 0.05),
            no_collapse_G7=st['collapse']['G7']['no_collapse'])
        st['post_hoc'] = {f'{a}_minus_{b}': bar(A[a], A[b]) for a, b in (
            ('G7', 'G5'), ('G8', 'G5'), ('G7', 'G1'), ('G7', 'G3'), ('G9', 'G6'),
            ('O3r', 'G7'), ('G7', 'O_start'), ('G8', 'O_start'), ('G9', 'O_start'),
            ('G5', 'O_start'), ('G1', 'O_start'), ('O1r', 'O_start'))}
        print('  validity', st['validity'])
        v = st['verdicts']
        for k in ('G7_minus_O1r', 'G7_minus_G9', 'G7_minus_G8'):
            print(f'  {k}: {v[k]["mean"]:+.3f} +- {v[k]["sd"]:.3f}  2SD {v[k]["two_sd"]:.3f} '
                  f'pos {v[k]["pos"]}/8 passes {v[k]["passes"]}')
        print(f'  rescues {v["rescues"]}  firing_helps {v["firing_helps"]}  gap to O3r {gap:.3f}  '
              f'closes {v["closes_gap"]}  no_collapse {v["no_collapse_G7"]}  '
              f'manipulation {manip}  validity {valid}')
        for k, b in st['post_hoc'].items():
            print(f'  post hoc {k}: {b["mean"]:+.3f} +- {b["sd"]:.3f} pos {b["pos"]}/8 neg {b["neg"]}/8')

    # ── runtime ──
    rt = {}
    for c in CONDS:
        R = [runs[(c, s)] for s in SEEDS if (c, s) in runs]
        if R:
            ts = [m['times_s']['train'] for m in R]
            ms = [1e3 * float(np.mean(m['train_log']['trial_s'])) for m in R]
            rt[c] = dict(train_s=ts, train_mean=float(np.mean(ts)), ms_per_trial=ms,
                         ms_per_trial_mean=float(np.mean(ms)),
                         wall_start=[m['times_s']['wall_start'] for m in R],
                         wall_end=[m['times_s']['wall_end'] for m in R])
    G5 = [refs[('G5', s)]['times_s']['train'] for s in SEEDS]
    rt['G5_ref_train_mean'] = float(np.mean(G5))
    for c in ('G8', 'G9'):
        p = [s for s in SEEDS if ('G7', s) in runs and (c, s) in runs]
        if p:
            r = [runs[(c, s)]['times_s']['train'] / runs[('G7', s)]['times_s']['train'] for s in p]
            rt[f'{c}_over_G7_train'] = dict(per_seed=dict(zip(p, r)), mean=float(np.mean(r)),
                                            min=float(min(r)), max=float(max(r)))
    if runs:
        ws = min(m['times_s']['wall_start'] for m in runs.values())
        we = max(m['times_s']['wall_end'] for m in runs.values())
        rt['wall_total_s'] = we - ws
    st['runtime'] = rt
    print('\n== runtime ==')
    for c in CONDS:
        if c in rt:
            print(f'  {c}: train {rt[c]["train_mean"]:.0f} s [{min(rt[c]["train_s"]):.0f}, '
                  f'{max(rt[c]["train_s"]):.0f}]  ms/trial {rt[c]["ms_per_trial_mean"]:.1f}')
    print('  G5 (ref) train mean', round(rt['G5_ref_train_mean']),
          {k: v for k, v in rt.items() if k.endswith('_over_G7_train') or k == 'wall_total_s'})
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(st, f, indent=1)


if __name__ == '__main__':
    main()
