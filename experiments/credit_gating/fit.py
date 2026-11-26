"""
fit.py - collect runs/*.json -> results.csv, curves.csv, stats.json, and apply
CRITERIA.md mechanically.

    python fit.py [T2 T1]
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import credit_gating as cg  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
OS_RUNS = os.path.join(cg.OUTPUT_STAGE, 'runs')
CHANCE = {'T2': 1 / 3, 'T1': 0.5}
SEEDS = list(range(8))
CONDS = ('P1', 'O1r', 'O3r', 'G1', 'G2')
REFS = ('Dprime', 'O_start', 'O1_old', 'O3_old')
ORDER = CONDS + REFS


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')


def load(path):
    with open(path) as f:
        return json.load(f)


def bar(x, y):
    """CRITERIA.md: mean(d) > 2 SD(d) and d_s > 0 in >= 7 of 8."""
    d = np.asarray(x) - np.asarray(y)
    return dict(mean=float(d.mean()), sd=sd(d), two_sd=2 * sd(d), pos=int((d > 0).sum()),
                passes=bool(d.mean() > 2 * sd(d) and (d > 0).sum() >= 7),
                per_seed=d.tolist())


def criteria(task, A, validity_ok):
    out = {}
    q1 = bar(A['P1'], A['O1r'])
    gap_D = float(abs(A['P1'].mean() - A['Dprime'].mean()))
    out['Q1'] = dict(P1_minus_O1r=q1, P1_Dprime_gap=gap_D,
                     P1_minus_Dprime=bar(A['P1'], A['Dprime']))
    if gap_D <= 0.05 and q1['passes']:
        out['Q1']['verdict'] = 'confirmed'
    elif q1['mean'] <= 2 * q1['sd']:
        out['Q1']['verdict'] = 'rejected'
    else:
        out['Q1']['verdict'] = 'no pre-registered verdict'
    q2 = bar(A['G1'], A['O1r'])
    gap_O3 = float(abs(A['G1'].mean() - A['O3r'].mean()))
    helps = q2['passes']
    out['Q2'] = dict(G1_minus_O1r=q2, G1_O3r_gap=gap_O3, G1_minus_G2=bar(A['G1'], A['G2']),
                     O3r_minus_G1=bar(A['O3r'], A['G1']), gating_helps=bool(helps),
                     gating_closes_gap=bool(helps and gap_O3 <= 0.05),
                     interpretable=bool(validity_ok))
    out['Q2']['verdict'] = ('not interpreted (G2 invalid)' if not validity_ok else
                            'gating closes the gap' if out['Q2']['gating_closes_gap'] else
                            'gating helps' if helps else 'gating does not help by the bar')
    return out


def main(tasks):
    rows, curves, stats = [], [], {}
    for task in tasks:
        runs = {(c, s): load(os.path.join(RUNS, f'{task}_{c}_s{s}.json'))
                for c in CONDS for s in SEEDS
                if os.path.exists(os.path.join(RUNS, f'{task}_{c}_s{s}.json'))}
        if not runs:
            continue
        old = {(c, s): load(os.path.join(OS_RUNS, f'{task}_{c}_s{s}.json'))
               for c in ('O1', 'O3') for s in SEEDS}
        regen = {s: load(os.path.join(OS_RUNS, f'{task}_regen_s{s}.json')) for s in SEEDS}
        subsets = ['all'] + (['driven'] if task == 'T1' else [])
        acc = {sub: {} for sub in subsets}
        integ, gate = {}, {}

        def add(c, s, sub, a, silent=None):
            acc[sub].setdefault(c, {})[s] = a
            rows.append(dict(task=task, condition=c, seed=s, accuracy=a, subset=sub,
                             chance=CHANCE[task], silent=silent))

        for (c, s), m in runs.items():
            for sub in subsets:
                add(c, s, sub, m['endpoint_score'][sub], m['endpoint_score']['silent'])
            for b in m['curve']:
                curves.append(dict(task=task, condition=c, seed=s, trial=b['trial'],
                                   heldout_acc=b['heldout_acc'],
                                   train_sweep_acc=b['train_sweep_acc']))
            integ[f'{c}_s{s}'] = dict(dW_outside=m['max_dW_outside_learn'],
                                      dW_learn=m['max_dW_on_learn'])
            if m.get('gate'):
                gate[f'{c}_s{s}'] = m['gate']
        for s in SEEDS:
            for sub in subsets:
                add('Dprime', s, sub, regen[s]['Dprime'][sub], regen[s]['Dprime']['silent'])
                add('O_start', s, sub, old[('O1', s)]['start_score'][sub],
                    old[('O1', s)]['start_score']['silent'])
                add('O1_old', s, sub, old[('O1', s)]['endpoint_score'][sub],
                    old[('O1', s)]['endpoint_score']['silent'])
                add('O3_old', s, sub, old[('O3', s)]['endpoint_score'][sub],
                    old[('O3', s)]['endpoint_score']['silent'])

        # rerun check (descriptive): per seed, accuracies and identical decisions
        rerun = {}
        for new, o in (('O1r', 'O1'), ('O3r', 'O3')):
            per = {}
            for s in SEEDS:
                if (new, s) not in runs:
                    continue
                dn = np.array(runs[(new, s)]['endpoint']['decision'])
                do = np.array(old[(o, s)]['endpoint']['decision'])
                cn = [b['heldout_acc'] for b in runs[(new, s)]['curve']]
                co = [b['heldout_acc'] for b in old[(o, s)]['curve']]
                per[s] = dict(new=runs[(new, s)]['endpoint_score']['all'],
                              old=old[(o, s)]['endpoint_score']['all'],
                              same_decisions=int((dn == do).sum()), n=int(len(dn)),
                              identical=bool(np.array_equal(dn, do) and cn == co))
            rerun[new] = per
        # O_start reused from the output-stage test: does our own start record agree?
        start_same = {f'{c}_s{s}': bool(m['start_score'] == old[('O1', s)]['start_score'])
                      for (c, s), m in runs.items()}

        n_out = [v['dW_outside'] for v in integ.values()]
        n_learn = [v['dW_learn'] for v in integ.values()]
        st = dict(chance=CHANCE[task], integrity=integ, gate=gate, rerun=rerun,
                  start_matches_output_stage=start_same,
                  masking_pass=bool(max(n_out) == 0.0 and min(n_learn) > 0.0),
                  max_dW_outside=max(n_out), min_dW_learn=min(n_learn))
        # CRITERIA.md integrity 2: G2 validity is judged on T2 'all', T1 'driven'
        vsub = 'driven' if task == 'T1' else 'all'
        g2 = acc[vsub].get('G2', {})
        g2 = np.array([g2[s] for s in SEEDS]) if all(s in g2 for s in SEEDS) else None
        st['G2_valid'] = (None if g2 is None else
                          bool(abs(g2.mean() - CHANCE[task]) <= 0.05
                               and g2.max() <= CHANCE[task] + 0.15))
        for sub in subsets:
            A = {k: np.array([v[s] for s in SEEDS]) for k, v in acc[sub].items()
                 if all(s in v for s in SEEDS)}
            st[sub] = dict(table={k: dict(mean=float(v.mean()), sd=sd(v), min=float(v.min()),
                                          max=float(v.max()), per_seed=v.tolist())
                                  for k, v in A.items()})
            if 'G2' in A:
                ch = CHANCE[task]
                st[sub]['G2_valid_this_subset'] = bool(abs(A['G2'].mean() - ch) <= 0.05
                                                       and A['G2'].max() <= ch + 0.15)
            if all(k in A for k in CONDS):
                st[sub]['criteria'] = criteria(task, A, bool(st['G2_valid']))
            print(f'\n== {task} [{sub}] chance {CHANCE[task]:.3f} ==')
            for k in ORDER:
                if k in A:
                    print(f'  {k:8s} {A[k].mean():.3f} +- {sd(A[k]):.3f}   '
                          + ' '.join(f'{x:.3f}' for x in A[k]))
            if 'G2_valid_this_subset' in st[sub]:
                print('  G2 valid on this subset:', st[sub]['G2_valid_this_subset'],
                      '| registered validity:', st['G2_valid'])
            if 'criteria' in st[sub]:
                c = st[sub]['criteria']
                print('  Q1:', c['Q1']['verdict'], json.dumps(c['Q1']['P1_minus_O1r']),
                      'gap to D\'', round(c['Q1']['P1_Dprime_gap'], 3))
                print('  Q2:', c['Q2']['verdict'], json.dumps(c['Q2']['G1_minus_O1r']),
                      'gap to O3r', round(c['Q2']['G1_O3r_gap'], 3))
        print('  masking pass:', st['masking_pass'], 'max outside', st['max_dW_outside'],
              'min on learn', st['min_dW_learn'])
        print('  rerun:', json.dumps(rerun))
        print('  start matches output-stage O_start:', all(start_same.values()))
        stats[task] = st

    keys = ['task', 'condition', 'seed', 'accuracy', 'subset', 'chance', 'silent']
    with open(os.path.join(HERE, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r['task'] != 'T2', r['subset'],
                                             ORDER.index(r['condition']), r['seed'])):
            w.writerow(r)
    with open(os.path.join(HERE, 'curves.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0].keys()))
        w.writeheader()
        for r in sorted(curves, key=lambda r: (r['task'], r['condition'], r['seed'], r['trial'])):
            w.writerow(r)
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] or ['T2', 'T1'])
