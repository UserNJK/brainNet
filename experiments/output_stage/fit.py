"""
fit.py - collect runs/*.json -> results.csv, curves.csv, stats.json, and
apply CRITERIA.md mechanically.

    python fit.py [T2 T1]
"""
from __future__ import annotations
import csv, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import output_stage as os_  # noqa: E402
ro = os_.ro

RUNS = os.path.join(HERE, 'runs')
READOUT = os_.READOUT
CHANCE = {'T2': 1 / 3, 'T1': 0.5}
SEEDS = list(range(8))


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')


def load(path):
    with open(path) as f:
        return json.load(f)


def readout_B(task):
    """Readout-test B, B_res and D per seed (results.csv of experiments/readout)."""
    out = {}
    with open(os.path.join(READOUT, 'results.csv')) as f:
        for r in csv.DictReader(f):
            if r['task'] == task and r['condition'] in ('B', 'B_res', 'D', 'C'):
                out.setdefault(r['condition'], {})[int(r['seed'])] = float(r['accuracy'])
    return out


def readout_B_driven(seed):
    """T1: readout-test B restricted to driven test trials (refit at its chosen C,
    as diag_per_pattern.py does)."""
    import importlib.util
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    spec = importlib.util.spec_from_file_location('readout_fit', os.path.join(READOUT, 'fit.py'))
    rfit = importlib.util.module_from_spec(spec); spec.loader.exec_module(rfit)

    def predict(R, cols, C):                       # as experiments/readout/diag_per_pattern.py
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=10000))
        m.fit(R['train_X'][:, cols], R['train_y'])
        return m.predict(R['test_X'][:, cols])
    chosen = {}
    with open(os.path.join(READOUT, 'results.csv')) as f:
        for r in csv.DictReader(f):
            if r['task'] == 'T1' and r['condition'] == 'B':
                chosen[int(r['seed'])] = float(r['C_chosen'])
    T, U, _ = rfit.load('T1', seed)
    cols = np.r_[T['idx_reservoir'], T['idx_motor']]
    p = predict(T, cols, chosen[seed])
    drv = T['test_pixels'].sum(1) > 0
    return float((p[drv] == T['test_y'][drv]).mean())


def bar(x, y):
    """CRITERIA.md: mean(d) > 2 SD(d) and d_s > 0 in >= 7 of 8."""
    d = np.asarray(x) - np.asarray(y)
    return dict(mean=float(d.mean()), sd=sd(d), pos=int((d > 0).sum()),
                passes=bool(d.mean() > 2 * sd(d) and (d > 0).sum() >= 7),
                near=bool(abs(d.mean()) <= 2 * sd(d)))


def criteria(task, acc):
    ch = CHANCE[task]
    o5 = acc['O5']
    out = dict(O5_valid=bool(abs(o5.mean() - ch) <= 0.05 and o5.max() <= ch + 0.15))
    out['O3_minus_O1'] = bar(acc['O3'], acc['O1'])
    out['O2_minus_O1'] = bar(acc['O2'], acc['O1'])
    out['O2_O3_gap'] = float(abs(acc['O2'].mean() - acc['O3'].mean()))
    out['output_stage_bottleneck'] = out['O3_minus_O1']['passes']
    out['baseline_fixes'] = bool(out['O2_minus_O1']['passes'] and out['O2_O3_gap'] <= 0.05)
    out['WTA_mechanism'] = out['O3_minus_O1']['near']
    v = []
    if out['output_stage_bottleneck']: v.append('output-stage credit is the bottleneck')
    if out['baseline_fixes']: v.append('the reward baseline fixes it')
    if out['WTA_mechanism']: v.append('spiking motor WTA mechanism, not the reward signal')
    out['verdict'] = '; '.join(v) if v else 'no pre-registered verdict'
    return out


def main(tasks):
    rows, curves, stats = [], [], {}
    for task in tasks:
        regen = {s: load(os.path.join(RUNS, f'{task}_regen_s{s}.json')) for s in SEEDS
                 if os.path.exists(os.path.join(RUNS, f'{task}_regen_s{s}.json'))}
        runs = {}
        for c in os_.CONDITIONS:
            for s in SEEDS:
                p = os.path.join(RUNS, f'{task}_{c}_s{s}.json')
                if os.path.exists(p):
                    runs[(c, s)] = load(p)
        if not runs:
            continue
        subsets = ['all'] + (['driven'] if task == 'T1' else [])
        rb = readout_B(task)
        acc = {sub: {} for sub in subsets}
        integ = {}
        for (c, s), m in runs.items():
            for sub in subsets:
                a = m['endpoint_score'][sub]
                acc[sub].setdefault(c, {})[s] = a
                rows.append(dict(task=task, condition=c, seed=s, accuracy=a, subset=sub,
                                 chance=CHANCE[task], silent=m['endpoint_score']['silent'],
                                 eta=m['eta']))
            for b in m['curve']:
                curves.append(dict(task=task, condition=c, seed=s, trial=b['trial'],
                                   heldout_acc=b['heldout_acc'],
                                   train_sweep_acc=b['train_sweep_acc']))
            integ[f'{c}_s{s}'] = dict(dW_outside=m['max_dW_outside_RM'], dW_RM=m['max_dW_on_RM'])
        for s in SEEDS:
            # references (not used for any verdict)
            for sub in subsets:
                if s in rb.get('B', {}):
                    a = rb['B'][s] if sub == 'all' else readout_B_driven(s)
                    acc[sub].setdefault('O4', {})[s] = a
                    rows.append(dict(task=task, condition='O4', seed=s, accuracy=a, subset=sub,
                                     chance=CHANCE[task]))
                if ('O1', s) in runs:
                    a = runs[('O1', s)]['start_score'][sub]
                    acc[sub].setdefault('O_start', {})[s] = a
                    rows.append(dict(task=task, condition='O_start', seed=s, accuracy=a,
                                     subset=sub, chance=CHANCE[task]))
                if s in regen:
                    a = regen[s]['Dprime'][sub]
                    acc[sub].setdefault('Dprime', {})[s] = a
                    rows.append(dict(task=task, condition='Dprime', seed=s, accuracy=a,
                                     subset=sub, chance=CHANCE[task],
                                     silent=regen[s]['Dprime']['silent']))
            if 'B_res' in rb and s in rb['B_res']:
                rows.append(dict(task=task, condition='O4_res', seed=s, accuracy=rb['B_res'][s],
                                 subset='all', chance=CHANCE[task]))
                acc['all'].setdefault('O4_res', {})[s] = rb['B_res'][s]
        st = dict(chance=CHANCE[task], integrity=integ,
                  regen_bit_exact={s: r['bit_exact'] for s, r in regen.items()})
        for sub in subsets:
            A = {k: np.array([v[s] for s in SEEDS]) for k, v in acc[sub].items()
                 if all(s in v for s in SEEDS)}
            st[sub] = dict(table={k: dict(mean=float(v.mean()), sd=sd(v), per_seed=v.tolist())
                                  for k, v in A.items()})
            if all(k in A for k in ('O1', 'O2', 'O3', 'O5')):
                st[sub]['criteria'] = criteria(task, A)
            print(f'\n== {task} [{sub}] chance {CHANCE[task]:.3f} ==')
            for k in ('O1', 'O2', 'O3', 'O4', 'O5', 'O4_res', 'O_start', 'Dprime'):
                if k in A:
                    print(f'  {k:8s} {A[k].mean():.3f} +- {sd(A[k]):.3f}   '
                          + ' '.join(f'{x:.3f}' for x in A[k]))
            if 'criteria' in st[sub]:
                print('  criteria:', json.dumps(st[sub]['criteria']))
        print('  regen bit-exact:', st['regen_bit_exact'])
        print('  max dW outside R->M over runs:',
              max(v['dW_outside'] for v in integ.values()),
              '| min dW on R->M (O1/O2/O5):',
              min(v['dW_RM'] for k, v in integ.items() if not k.startswith('O3')) if any(
                  not k.startswith('O3') for k in integ) else None)
        stats[task] = st

    keys = ['task', 'condition', 'seed', 'accuracy', 'subset', 'chance', 'silent', 'eta']
    order = ['O1', 'O2', 'O3', 'O4', 'O5', 'O4_res', 'O_start', 'Dprime']
    with open(os.path.join(HERE, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r['task'] != 'T2', r['subset'],
                                             order.index(r['condition']), r['seed'])):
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
