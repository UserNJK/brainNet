"""
fit.py - collect runs/*.json -> results.csv, curves.csv, runtime_diag.csv, stats.json, and
apply CRITERIA.md mechanically.     python fit.py
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import epsilon_greedy as eg  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
GE_RUNS = os.path.join(eg.GATING_EXPLORATION, 'runs')
CG_RUNS = os.path.join(eg.ge.CREDIT_GATING, 'runs')
OS_RUNS = os.path.join(eg.cg.OUTPUT_STAGE, 'runs')
CHANCE = 1 / 3
SEEDS = list(range(8))
CONDS = ('G5', 'E1', 'G6')
REFS_CG = ('O1r', 'O3r', 'G1')
REFS_GE = ('G3', 'E0', 'G4')          # G4 is used only post hoc (G6 - G4, runtime)
NG = 3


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


def main():
    runs = {(c, s): load(os.path.join(RUNS, f'T2_{c}_s{s}.json')) for c in CONDS for s in SEEDS
            if os.path.exists(os.path.join(RUNS, f'T2_{c}_s{s}.json'))}
    if not runs:
        print('no runs yet'); return
    refs = {(c, s): load(os.path.join(CG_RUNS, f'T2_{c}_s{s}.json')) for c in REFS_CG for s in SEEDS}
    refs.update({(c, s): load(os.path.join(GE_RUNS, f'T2_{c}_s{s}.json'))
                 for c in REFS_GE for s in SEEDS})
    ostart = {s: load(os.path.join(OS_RUNS, f'T2_O1_s{s}.json'))['start_score']['all']
              for s in SEEDS}
    order = CONDS + REFS_CG + REFS_GE

    rows, curves, acc = [], [], {}
    gk = ['det_counts', 'act_counts', 'det_counts_last1000', 'act_counts_last1000']
    for (c, s), m in sorted({**runs, **refs}.items(), key=lambda kv: (order.index(kv[0][0]),
                                                                      kv[0][1])):
        a = m['endpoint_score']['all']
        acc.setdefault(c, {})[s] = a
        g = m.get('gate') or {}
        row = dict(condition=c, seed=s, reference=c not in CONDS, accuracy=a, o_start=ostart[s],
                   chance=CHANCE, endpoint_silent=m['endpoint_score']['silent'],
                   epsilon=m.get('epsilon'), tau=m.get('tau'),
                   explore_n=g.get('explore_n'), explore_n_last1000=g.get('explore_n_last1000'),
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
    st = dict(chance=CHANCE, epsilon=sorted({m['epsilon'] for m in runs.values()}),
              n_runs=len(runs),
              table={k: dict(mean=float(v.mean()), sd=sd(v), min=float(v.min()),
                             max=float(v.max()), per_seed=v.tolist()) for k, v in A.items()})
    out = [r['max_dW_outside_learn'] for r in runs.values()]
    on = [r['max_dW_on_learn'] for r in runs.values()]
    st['masking'] = dict(pass_=bool(max(out) == 0.0 and min(on) > 0.0), max_outside=max(out),
                         min_on=min(on), n=len(out))
    st['start_matches_O_start'] = all(abs(m['start_score']['all'] - ostart[s]) < 1e-12
                                      for (c, s), m in runs.items())
    st['silent'] = dict(train=sum(m['gate']['silent'] for m in runs.values()),
                        endpoint=sum(m['endpoint_score']['silent'] for m in runs.values()))
    # no collapse: every group >= 10% (100 of 1000) of the last 1000 deterministic winners
    st['collapse'] = {}
    for c in CONDS + ('G3', 'E0', 'G4'):
        src = runs if c in CONDS else refs
        per = {s: src[(c, s)]['gate']['det_counts_last1000'] for s in SEEDS if (c, s) in src}
        ok = {s: bool(min(v) >= 100) for s, v in per.items()}
        st['collapse'][c] = dict(per_seed=per, ok=ok, n_ok=int(sum(ok.values())),
                                 no_collapse=bool(len(ok) == 8 and sum(ok.values()) >= 7))
    # exploration bookkeeping
    st['explore'] = {c: dict(
        explore_n=[runs[(c, s)]['gate']['explore_n'] for s in SEEDS if (c, s) in runs],
        off_winner_rate=[runs[(c, s)]['gate']['off_winner_rate'] for s in SEEDS if (c, s) in runs],
        ties=[runs[(c, s)]['gate']['ties'] for s in SEEDS if (c, s) in runs],
        explore_act_counts=[runs[(c, s)]['gate']['explore_act_counts'] for s in SEEDS
                            if (c, s) in runs]) for c in CONDS}

    print('== T2 endpoint (chance 0.333), eps', st['epsilon'], '==')
    for k in order + ('O_start',):
        if k in A:
            print(f'  {k:8s} {A[k].mean():.3f} +- {sd(A[k]):.3f}   '
                  + ' '.join(f'{x:.3f}' for x in A[k]))
    print('  masking', st['masking'], ' start==O_start', st['start_matches_O_start'],
          ' silent', st['silent'])
    for c, v in st['collapse'].items():
        print(f'  collapse {c}: n_ok {v["n_ok"]}/8  no_collapse {v["no_collapse"]}  {v["per_seed"]}')

    if all(k in A for k in CONDS):
        g6 = A['G6']
        valid_mean = bool(abs(g6.mean() - CHANCE) <= 0.05)
        valid_max = bool(g6.max() <= CHANCE + 0.15)
        st['validity'] = dict(G6_mean=float(g6.mean()), G6_mean_minus_chance=float(g6.mean() - CHANCE),
                              G6_max=float(g6.max()), G6_argmax_seed=int(g6.argmax()),
                              mean_ok=valid_mean, max_ok=valid_max, valid=valid_mean and valid_max,
                              seeds_below_chance=[int(s) for s in SEEDS if g6[s] < CHANCE - 1e-12])
        r1, r2 = bar(A['G5'], A['O1r']), bar(A['G5'], A['G6'])
        rescues = r1['passes'] and r2['passes']
        gap = float(abs(A['G5'].mean() - A['O3r'].mean()))
        beyond = bar(A['G5'], A['E1'])
        st['verdicts'] = dict(
            interpretable=st['validity']['valid'],
            G5_minus_O1r=r1, G5_minus_G6=r2, rescues=bool(rescues),
            G5_O3r_gap=gap, closes_gap=bool(rescues and gap <= 0.05),
            G5_minus_E1=beyond, gating_beyond_exploration=bool(beyond['passes']),
            no_collapse_G5=st['collapse']['G5']['no_collapse'])
        st['post_hoc'] = {f'{a}_minus_{b}': bar(A[a], A[b]) for a, b in (
            ('E1', 'O1r'), ('G5', 'G1'), ('G5', 'G3'), ('E1', 'E0'), ('O3r', 'G5'), ('G6', 'G4'),
            ('E1', 'G6'), ('G5', 'O_start'), ('E1', 'O_start'), ('G6', 'O_start'),
            ('G1', 'O_start'), ('G3', 'O_start'), ('O1r', 'O_start'))}
        print('  validity', st['validity'])
        v = st['verdicts']
        for k in ('G5_minus_O1r', 'G5_minus_G6', 'G5_minus_E1'):
            print(f'  {k}: {v[k]["mean"]:+.3f} +- {v[k]["sd"]:.3f}  2SD {v[k]["two_sd"]:.3f} '
                  f'pos {v[k]["pos"]}/8 passes {v[k]["passes"]}')
        print(f'  rescues {v["rescues"]}  gap to O3r {gap:.3f}  closes {v["closes_gap"]}  '
              f'beyond {v["gating_beyond_exploration"]}  no_collapse {v["no_collapse_G5"]}  '
              f'interpretable {v["interpretable"]}')
        for k, b in st['post_hoc'].items():
            print(f'  post hoc {k}: {b["mean"]:+.3f} +- {b["sd"]:.3f} pos {b["pos"]}/8 neg {b["neg"]}/8')

    # ── runtime and its diagnostics ──
    rt_rows, RT = [], {}
    for (c, s), m in sorted(runs.items(), key=lambda kv: (kv[1]['times_s']['wall_start'])):
        d, ts = m['diag'], m['times_s']
        trial_s = np.asarray(d['trial_s']); spk = np.asarray(d['trial_spikes'])
        sub_last = d['subnormal'][-1] if d['subnormal'] else {}
        row = dict(condition=c, seed=s, wall_start=ts['wall_start'], wall_end=ts['wall_end'],
                   train_s=ts['train'], trials_s=float(trial_s.sum()),
                   blocks_s=float(ts['train'] - trial_s.sum()),
                   ms_per_trial_first500=1e3 * float(trial_s[:500].mean()),
                   ms_per_trial_last500=1e3 * float(trial_s[-500:].mean()),
                   spikes_per_trial=float(spk.mean()),
                   spikes_per_trial_first500=float(spk[:500].mean()),
                   spikes_per_trial_last500=float(spk[-500:].mean()),
                   corr_time_spikes=float(np.corrcoef(trial_s, spk)[0, 1]),
                   subnormal_total_last=int(sum(v for k, v in sub_last.items() if k != 'trial')),
                   subnormal_max_any=int(max([sum(v for k, v in x.items() if k != 'trial')
                                              for x in d['subnormal']] or [0])))
        for k, v in d['method_s_train'].items():
            row['train_' + k] = v
        for k, v in d['method_s_other'].items():
            row['other_' + k] = v
        rt_rows.append(row)
        RT[(c, s)] = row
    if rt_rows:
        t0 = min(r['wall_start'] for r in rt_rows)
        for r in rt_rows:
            r['start_min'] = round((r['wall_start'] - t0) / 60, 1)
            r['end_min'] = round((r['wall_end'] - t0) / 60, 1)
        keys = sorted({k for r in rt_rows for k in r}, key=lambda k: (
            list(rt_rows[0].keys()).index(k) if k in rt_rows[0] else 999, k))
        with open(os.path.join(HERE, 'runtime_diag.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rt_rows)
        per = {}
        for c in CONDS:
            R = [RT[(c, s)] for s in SEEDS if (c, s) in RT]
            if R:
                per[c] = {k: float(np.mean([r[k] for r in R if k in r]))
                          for k in R[0] if isinstance(R[0][k], (int, float))
                          and k not in ('seed', 'wall_start', 'wall_end')}
                per[c]['train_s_min'] = float(min(r['train_s'] for r in R))
                per[c]['train_s_max'] = float(max(r['train_s'] for r in R))
        st['runtime'] = dict(per_condition=per)
        paired = [s for s in SEEDS if ('G5', s) in RT and ('G6', s) in RT]
        if paired:
            ratio = [RT[('G6', s)]['train_s'] / RT[('G5', s)]['train_s'] for s in paired]
            st['runtime']['G6_over_G5_train'] = dict(per_seed=dict(zip(paired, ratio)),
                                                     mean=float(np.mean(ratio)))
        print('\n== runtime (training, s) ==')
        for c, p in per.items():
            print(f'  {c}: train {p["train_s"]:.0f} [{p["train_s_min"]:.0f}, {p["train_s_max"]:.0f}]'
                  f'  trials {p["trials_s"]:.0f}  blocks {p["blocks_s"]:.0f}  '
                  f'ms/trial first500 {p["ms_per_trial_first500"]:.1f} last500 '
                  f'{p["ms_per_trial_last500"]:.1f}  spikes/trial {p["spikes_per_trial"]:.0f}  '
                  f'detect {p.get("train_ThoughtDetector.detect", float("nan")):.0f}  '
                  f'subnormal(last) {p["subnormal_total_last"]:.0f}')
        if 'G6_over_G5_train' in st['runtime']:
            print('  G6/G5 train-time ratio', st['runtime']['G6_over_G5_train'])
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(st, f, indent=1)


if __name__ == '__main__':
    main()
