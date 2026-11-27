"""
fit.py - collect runs/*.json -> results.csv, curves.csv, pilot.csv, stats.json, and
apply CRITERIA.md mechanically.     python fit.py
"""
from __future__ import annotations
import csv, glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gating_exploration as ge  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
CG_RUNS = os.path.join(ge.CREDIT_GATING, 'runs')
OS_RUNS = os.path.join(ge.cg.OUTPUT_STAGE, 'runs')
CHANCE = 1 / 3
SEEDS = list(range(8))
CONDS = ('G3', 'E0', 'G4')
REFS = ('O1r', 'O3r', 'G1')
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
                passes=bool(d.mean() > 2 * sd(d) and (d > 0).sum() >= 7), per_seed=d.tolist())


def pilot():
    rows = []
    for p in sorted(glob.glob(os.path.join(RUNS, 'T2_G3_pilot_tau*_s100.json'))):
        m = load(p); g = m['gate']
        rows.append(dict(tau=m['tau'], heldout_acc=m['endpoint_score']['all'],
                         start_acc=m['start_score']['all'], explore_rate=g['explore_rate'],
                         silent=g['silent'], ties=g['ties'],
                         det_share_last500=[c / 500 for c in g['det_counts_last500']],
                         train_s=m['times_s']['train']))
    rows.sort(key=lambda r: r['tau'])
    return rows


def main():
    P = pilot()
    with open(os.path.join(HERE, 'pilot.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['tau', 'heldout_acc', 'start_acc', 'explore_rate', 'silent', 'ties',
                    'det_share_last500_g0', 'g1', 'g2', 'train_s'])
        for r in P:
            w.writerow([r['tau'], r['heldout_acc'], r['start_acc'], r['explore_rate'], r['silent'],
                        r['ties'], *r['det_share_last500'], round(r['train_s'], 1)])
    for r in P:
        print(f"pilot tau {r['tau']:g}: acc {r['heldout_acc']:.3f} (start {r['start_acc']:.3f}) "
              f"explore {r['explore_rate']:.3f} silent {r['silent']} ties {r['ties']} "
              f"det share last500 {np.round(r['det_share_last500'], 3).tolist()}")

    runs = {(c, s): load(os.path.join(RUNS, f'T2_{c}_s{s}.json')) for c in CONDS for s in SEEDS
            if os.path.exists(os.path.join(RUNS, f'T2_{c}_s{s}.json'))}
    if not runs:
        return
    refs = {(c, s): load(os.path.join(CG_RUNS, f'T2_{c}_s{s}.json')) for c in REFS for s in SEEDS}
    ostart = {s: load(os.path.join(OS_RUNS, f'T2_O1_s{s}.json'))['start_score']['all']
              for s in SEEDS}
    taus = sorted({m['tau'] for m in runs.values()})

    rows, curves, acc = [], [], {}
    gk = ['det_counts', 'act_counts', 'det_counts_last1000', 'act_counts_last1000']
    for (c, s), m in sorted({**runs, **refs}.items(), key=lambda kv: (
            (CONDS + REFS).index(kv[0][0]), kv[0][1])):
        a = m['endpoint_score']['all']
        acc.setdefault(c, {})[s] = a
        g = m.get('gate') or {}
        row = dict(condition=c, seed=s, accuracy=a, o_start=ostart[s], chance=CHANCE,
                   endpoint_silent=m['endpoint_score']['silent'], tau=m.get('tau'),
                   explore_rate=g.get('explore_rate'), train_silent=g.get('silent'),
                   train_ties=g.get('ties'))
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
    for s in SEEDS:
        acc.setdefault('O_start', {})[s] = ostart[s]
    with open(os.path.join(HERE, 'curves.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0].keys()))
        w.writeheader(); w.writerows(curves)

    A = {k: np.array([v[s] for s in SEEDS]) for k, v in acc.items() if all(s in v for s in SEEDS)}
    st = dict(chance=CHANCE, taus_in_main=taus, pilot=P,
              table={k: dict(mean=float(v.mean()), sd=sd(v), min=float(v.min()),
                             max=float(v.max()), per_seed=v.tolist()) for k, v in A.items()})
    out = [r['max_dW_outside_learn'] for r in runs.values()]
    on = [r['max_dW_on_learn'] for r in runs.values()]
    st['masking'] = dict(pass_=bool(max(out) == 0.0 and min(on) > 0.0), max_outside=max(out),
                         min_on=min(on), n=len(out))
    # no collapse: every group >= 10% (100 of 1000) of the last 1000 deterministic winners
    st['collapse'] = {}
    for c in CONDS:
        per = {s: runs[(c, s)]['gate']['det_counts_last1000'] for s in SEEDS if (c, s) in runs}
        ok = {s: bool(min(v) >= 100) for s, v in per.items()}
        st['collapse'][c] = dict(per_seed=per, ok=ok, n_ok=int(sum(ok.values())),
                                 no_collapse=bool(len(ok) == 8 and sum(ok.values()) >= 7))
    print('\n== T2 endpoint (chance 0.333), tau', taus, '==')
    for k in CONDS + REFS + ('O_start',):
        if k in A:
            print(f'  {k:8s} {A[k].mean():.3f} +- {sd(A[k]):.3f}   '
                  + ' '.join(f'{x:.3f}' for x in A[k]))
    print('  masking', st['masking'])
    for c, v in st['collapse'].items():
        print(f'  collapse {c}: n_ok {v["n_ok"]}/8  no_collapse {v["no_collapse"]}  {v["per_seed"]}')
    if all(k in A for k in CONDS + REFS):
        d = A['G4'] - A['O_start']
        valid = bool(abs(d.mean()) <= 0.05 and d.max() <= 0.15)
        st['validity'] = dict(G4_minus_Ostart=dict(mean=float(d.mean()), sd=sd(d),
                                                   max=float(d.max()), per_seed=d.tolist()),
                              valid=valid)
        rescue_O1r, rescue_G4 = bar(A['G3'], A['O1r']), bar(A['G3'], A['G4'])
        rescues = rescue_O1r['passes'] and rescue_G4['passes']
        gap = float(abs(A['G3'].mean() - A['O3r'].mean()))
        beyond = bar(A['G3'], A['E0'])
        st['verdicts'] = dict(
            interpretable=valid,
            G3_minus_O1r=rescue_O1r, G3_minus_G4=rescue_G4, rescues=bool(rescues),
            G3_O3r_gap=gap, closes_gap=bool(rescues and gap <= 0.05),
            G3_minus_E0=beyond, gating_beyond_exploration=bool(beyond['passes']),
            no_collapse_G3=st['collapse']['G3']['no_collapse'])
        st['post_hoc'] = {f'{a}_minus_{b}': bar(A[a], A[b]) for a, b in (
            ('E0', 'O1r'), ('G3', 'G1'), ('O3r', 'G3'), ('G3', 'O_start'), ('E0', 'O_start'),
            ('G4', 'O_start'), ('O1r', 'O_start'), ('G1', 'O_start'), ('E0', 'G4'))}
        print('  validity', st['validity'])
        v = st['verdicts']
        for k in ('G3_minus_O1r', 'G3_minus_G4', 'G3_minus_E0'):
            print(f'  {k}: {v[k]["mean"]:+.3f} +- {v[k]["sd"]:.3f}  2SD {v[k]["two_sd"]:.3f} '
                  f'pos {v[k]["pos"]}/8 passes {v[k]["passes"]}')
        print(f'  rescues {v["rescues"]}  gap to O3r {gap:.3f}  closes {v["closes_gap"]}  '
              f'beyond {v["gating_beyond_exploration"]}  no_collapse {v["no_collapse_G3"]}  '
              f'interpretable {valid}')
        for k, b in st['post_hoc'].items():
            print(f'  post hoc {k}: {b["mean"]:+.3f} +- {b["sd"]:.3f} pos {b["pos"]}/8')
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(st, f, indent=1)


if __name__ == '__main__':
    main()
