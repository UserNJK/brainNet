"""
readout_curve.py -- post hoc: how the offline linear readout of the chosen configuration's
reservoir counts depends on training-set size and on the L2 penalty
==========================================================================================
Uses the screen's 400 presentations (raw/<chosen>.npz, window 'all') and feasibility's own
logistic fit. Learning curve: 5-fold CV stratified by exemplar (as the screen), but only a
fraction of each training fold's presentations per exemplar is used for the fit; mean and SD
over 5 fold seeds. Penalty sweep: the screen's folds (fold seed 0), full training folds.

    python readout_curve.py            -> readout_curve.json
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feasibility as F


def main():
    scr = json.load(open(os.path.join(HERE, 'screen.json')))
    cid = scr['selection']['chosen']
    d = np.load(os.path.join(HERE, 'raw', cid + '.npz'))
    X = d['stim'].astype(float) + d['resp'].astype(float)
    g = d['order']
    y = d['ex_cls'][g]
    rng = np.random.default_rng(0)
    curve = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        accs, n_fit = [], 0
        for rep in range(5):
            folds = F.stratified_folds(g, 5, seed=rep)
            ok = []
            for f in range(5):
                te = folds == f
                tr = np.flatnonzero(~te)
                keep = []
                for e in np.unique(g):
                    idx = tr[g[tr] == e]
                    keep += list(rng.choice(idx, int(round(len(idx) * frac)), replace=False))
                keep = np.array(keep)
                n_fit = len(keep)
                p = F.logreg_fit(X[keep], (y[keep] == 1).astype(float), 1.0)(X[te])
                ok += list(((p > 0.5).astype(int) == y[te]))
            accs.append(float(np.mean(ok)))
        curve.append(dict(fraction=frac, n_train=int(n_fit), mean=float(np.mean(accs)),
                          sd=float(np.std(accs, ddof=1))))
        print(curve[-1], flush=True)
    folds = F.stratified_folds(g, 5, 0)
    pen = {str(lam): float(F.logreg_cv(X, y, folds, lam).mean())
           for lam in (0.1, 1, 10, 100, 1000)}
    print('penalty sweep', pen)
    json.dump(dict(id=cid, window='all', curve=curve, penalty_sweep=pen),
              open(os.path.join(HERE, 'readout_curve.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
