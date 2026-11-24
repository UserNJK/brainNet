"""
POST HOC diagnostic (not in CRITERIA.md): per-pattern accuracy of B, C and D on
T0/T1, and the B - D contrast restricted to driven patterns (at least one white
pixel). A black-only pattern gives the network no input; its native decision
is mostly silent (= wrong) while a readout can learn "silence -> class", so
part of B - D may be the encoder rather than the rule.

    python diag_per_pattern.py T1
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as ro, fit  # noqa: E402

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def predict(R, cols, C):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=10000))
    m.fit(R['train_X'][:, cols], R['train_y'])
    return m.predict(R['test_X'][:, cols])


def main(task):
    import csv
    chosen = {}
    with open(os.path.join(HERE, 'results.csv')) as f:
        for r in csv.DictReader(f):
            if r['task'] == task and r['condition'] in ('B', 'C'):
                chosen[(r['condition'], int(r['seed']))] = float(r['C_chosen'])
    names = {0: '00', 1: '11', 1000: '01', 1001: '10'} if task == 'T1' else {0: 'black', 1000: 'white'}
    rows = []
    for s in range(8):
        T, U, _ = fit.load(task, s)
        cols = np.r_[T['idx_reservoir'], T['idx_motor']]
        pB = predict(T, cols, chosen[('B', s)])       # refit at the C the CV chose
        pC = predict(U, cols, chosen[('C', s)])
        ex, y = T['test_exemplar'], T['test_y']
        driven = T['test_pixels'].sum(1) > 0
        per = {}
        for code, nm in names.items():
            m = ex == code
            per[nm] = ((pB[m] == y[m]).mean(), (pC[m] == y[m]).mean(),
                       (T['test_decision'][m] == y[m]).mean(), (T['test_decision'][m] < 0).mean())
        bd = (pB[driven] == y[driven]).mean(); dd = (T['test_decision'][driven] == y[driven]).mean()
        rows.append((bd, dd, (pB == y).mean()))
        print(f's{s}: ' + '  '.join(f'{nm}: B {b:.2f} C {c:.2f} D {d:.2f} (silent {sl:.2f})'
                                     for nm, (b, c, d, sl) in per.items())
              + f'  | driven only: B {bd:.3f} D {dd:.3f}')
    r = np.array(rows)
    d = r[:, 0] - r[:, 1]
    print(f'\ndriven patterns only: B {r[:, 0].mean():.3f} +- {r[:, 0].std(ddof=1):.3f}, '
          f'D {r[:, 1].mean():.3f} +- {r[:, 1].std(ddof=1):.3f}, B-D {d.mean():+.3f} +- '
          f'{d.std(ddof=1):.3f}, B>D in {(d > 0).sum()}/8 seeds; '
          f'refit B overall {r[:, 2].mean():.3f} (check vs results.csv)')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'T1')
