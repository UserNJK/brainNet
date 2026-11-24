"""POST HOC diagnostic of the T0 stop (E control, per-class D). See T0_STOP.md."""
import sys, os, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import readout as ro, fit
K = 25
for s in range(8):
    T, U, meta = fit.load('T0', s)
    nonin = np.r_[T['idx_reservoir'], T['idx_motor']]
    ytr, yte = T['train_y'], T['test_y']
    # the registered single shuffle, and its label make-up per input pattern
    ysh = np.random.default_rng(1000 + s).permutation(ytr)
    maj = [np.bincount(ysh[ytr == p], minlength=2).tolist() for p in (0, 1)]
    e1, _ = ro.fit_logreg(T['train_X'][:, nonin], ysh, T['test_X'][:, nonin], yte)
    accs = []
    for k in range(K):
        yk = np.random.default_rng(10_000 + 100 * s + k).permutation(ytr)
        accs.append(ro.fit_logreg(T['train_X'][:, nonin], yk, T['test_X'][:, nonin], yte)[0])
    d = T['test_decision']
    perD = [float((d[yte == c] == c).mean()) for c in (0, 1)]
    silent = [int((d[yte == c] < 0).sum()) for c in (0, 1)]
    du = U['test_decision']
    perDU = [float((du[yte == c] == c).mean()) for c in (0, 1)]
    print(f"s{s}: E(registered)={e1:.3f}  shuffled labels [black,white] as [n0,n1]: {maj}  "
          f"E over {K} perms mean {np.mean(accs):.3f} sd {np.std(accs, ddof=1):.3f}  | "
          f"D per class black/white {perD} silent {silent} | D_untrained {perDU}", flush=True)
