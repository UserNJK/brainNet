"""
fit.py - readouts from recorded features -> results.csv, stats.json.
Applies CRITERIA.md mechanically (the verdict text in summary.md is written
from stats.json, not by this script).

    python fit.py [T0 T1 T2]
"""
from __future__ import annotations
import csv, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as ro  # noqa: E402

CORE = ['task', 'condition', 'seed', 'accuracy']
ORDER = ['A', 'A_spk', 'B', 'C', 'D', 'E', 'E_single', 'B_res', 'C_res', 'D_untrained', 'D_paper']


def load(task, seed):
    z = np.load(os.path.join(HERE, 'features', f'{task}_s{seed}.npz'))
    T = {k[2:]: z[k] for k in z.files if k.startswith('T_')}
    U = {k[2:]: z[k] for k in z.files if k.startswith('U_')}
    with open(os.path.join(HERE, 'sessions', f'{task}_LEARN_s{seed}.json')) as f:
        meta = json.load(f)['meta']
    return T, U, meta


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else float('nan')


def criteria(task, acc):
    """CRITERIA.md, applied as written. acc: {condition: np.array over seeds}."""
    ch = ro.CHANCE[task]
    out = {}
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    near = lambda k: abs(m[k] - ch) <= 0.10
    if task == 'T0':
        out['T0_sanity'] = {k: bool(m[k] >= 0.95 and acc[k].min() >= 0.90) for k in ('A', 'B', 'C')}
        out['T0_sanity']['E'] = bool(abs(m['E'] - 0.5) <= 0.05)
        out['T0_pass'] = all(out['T0_sanity'].values())
    out['E_valid'] = bool(abs(m['E'] - ch) <= 0.05 and acc['E'].max() <= ch + 0.15)
    d = acc['B'] - acc['D']
    cb = acc['C'] - acc['B']
    out['d_mean'], out['d_sd'] = float(d.mean()), sd(d)
    out['d_pos_seeds'] = int((d > 0).sum())
    out['RULE'] = bool(d.mean() > 2 * sd(d) and (d > 0).sum() >= 7)
    out['B_approx_D'] = bool(abs(d.mean()) <= 2 * sd(d))
    out['near_chance'] = {k: bool(near(k)) for k in ('A', 'B', 'D')}
    out['REPRESENTATION'] = bool(task == 'T1' and out['B_approx_D']
                                 and near('B') and near('D') and near('A'))
    out['CB_mean'], out['CB_sd'] = float(cb.mean()), sd(cb)
    out['C_approx_B'] = bool(abs(cb.mean()) <= 2 * sd(cb))
    out['verdict'] = ('RULE' if out['RULE'] else
                      'REPRESENTATION' if out['REPRESENTATION'] else
                      'no pre-registered verdict')
    return out


def main(tasks):
    rows, stats = [], {}
    for task in tasks:
        files = sorted(glob.glob(os.path.join(HERE, 'features', f'{task}_s*.npz')))
        seeds = sorted(int(os.path.basename(f).split('_s')[1][:-4]) for f in files)
        if not seeds:
            continue
        integ = {}
        for s in seeds:
            T, U, meta = load(task, s)
            rows += ro.readouts(task, s, T, U)
            rows.append(dict(task=task, condition='D_paper', seed=s, accuracy=meta['D_paper'],
                             chance=ro.CHANCE[task]))
            integ[s] = dict(untrained_equals_trial0=meta['untrained_equals_trial0'],
                            untrained_static=meta['untrained_static'],
                            max_abs_dW_training=meta['max_abs_dW_training'])
        acc = {}
        for r in rows:
            if r['task'] == task:
                acc.setdefault(r['condition'], {})[r['seed']] = r['accuracy']
        acc = {k: np.array([v[s] for s in seeds]) for k, v in acc.items()}
        table = {k: dict(mean=float(v.mean()), sd=sd(v), per_seed=v.tolist())
                 for k, v in acc.items()}
        sil = {c: [r['silent'] for r in rows if r['task'] == task and r['condition'] == c]
               for c in ('D', 'D_untrained')}
        stats[task] = dict(seeds=seeds, chance=ro.CHANCE[task], table=table,
                           criteria=criteria(task, acc), integrity=integ,
                           silent_test_trials=sil,
                           n_test=int(rows[-2]['n_test']) if len(rows) > 1 else None)
        print(f'\n== {task} (chance {ro.CHANCE[task]:.3f}, seeds {seeds}) ==')
        for k in ORDER:
            if k in table:
                print(f'  {k:12s} {table[k]["mean"]:.3f} +- {table[k]["sd"]:.3f}   '
                      + ' '.join(f'{x:.2f}' for x in table[k]['per_seed']))
        print('  silent D test trials per seed:', sil['D'])
        print('  criteria:', json.dumps(stats[task]['criteria']))
        print('  integrity all ok:', all(v['untrained_equals_trial0'] and v['untrained_static']
                                         for v in integ.values()))

    keys = CORE + sorted({k for r in rows for k in r} - set(CORE))
    with open(os.path.join(HERE, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r['task'], ORDER.index(r['condition']), r['seed'])):
            w.writerow(r)
    with open(os.path.join(HERE, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] or list(ro.TASKS))
