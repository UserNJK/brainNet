"""posthoc_saturation.py - POST HOC, not registered. Did the R->M weights hit their bounds?

For each C run: the logged drive onto a group (sum dW from E presynaptic minus I
presynaptic) reaches this value when EVERY R->M weight onto it, from excitatory and from
inhibitory reservoir neurons alike, sits at w_max (the rule potentiates any tagged synapse
under positive dopamine; W stores magnitudes):
    ceiling_g = sum_E (w_max - w0) - sum_I (w_max - w0)        (w0 = trial-0 weights)
(First tried with inhibitory weights going to w_min instead; the final drives matched this
definition, not that one.)
The script compares the cumulative logged drive with that ceiling over training, and reports
the dopamine the rule saw (decision value on all trials; teacher value on error trials).
For contrast it reads the chosen-fires replay snapshots (G7, G8; trial 6000) and counts the
R->M entries at their bounds there.
    python posthoc_saturation.py   -> posthoc_saturation.json"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corrective_credit as cc  # noqa: E402
from test_corrective_credit import saved  # noqa: E402

SEEDS, CONDS, NG = range(8), cc.CONDITIONS, 3
MARKS = (250, 500, 1000, 2000, 3000, 6000)
CF_POSTHOC = os.path.join(cc.CHOSEN_FIRES, 'posthoc')


def ceilings(seed):
    loop0, W0 = saved(seed)
    lp = cc.setup(loop0, W0, 'C1', seed)
    p = lp.brain.params
    o0, o1, gs = lp._o0, lp._o1, lp._gs
    W = lp.brain.synapses.W.detach().cpu()[:, o0:o1]
    rm = lp._rm.cpu()[:, o0:o1]
    E, I = lp._rowsE_cpu, lp._rowsI_cpu
    ce = ((p.w_max - W) * rm)[E].sum(0).reshape(NG, gs).sum(1)
    ci = ((p.w_max - W) * rm)[I].sum(0).reshape(NG, gs).sum(1)
    return (ce - ci).double().numpy(), float(p.w_max), float(p.w_min)


def main():
    out = dict(C={}, chosen_fires={})
    for s in SEEDS:
        ceil, wmax, wmin = ceilings(s)
        for c in CONDS:
            m = json.load(open(os.path.join(HERE, 'runs', f'T2_{c}_s{s}.json')))
            tl = m['train_log']
            D = np.array([[sum(r[q][g] for q in cc.PHASES if r[q] is not None) for g in range(NG)]
                          for r in tl['drive']])
            cum = D.cumsum(0)
            frac = cum / ceil[None, :]
            first99 = [int(np.argmax(frac[:, g] >= 0.99)) + 1 if (frac[:, g] >= 0.99).any() else None
                       for g in range(NG)]
            win = np.array(tl['window'], bool)
            dd = np.array(tl['da_dec'], float)
            dw = np.array([np.nan if v is None else v for v in tl['da_win']], float)
            out['C'][f'{c}_s{s}'] = dict(
                ceiling=ceil.tolist(), final_frac=frac[-1].tolist(),
                frac_at={t: frac[t - 1].tolist() for t in MARKS}, first_99pct=first99,
                da_dec_minus1_mean=float((dd - 1).mean()),
                da_dec_minus1_error=float((dd[win] - 1).mean()),
                da_dec_minus1_correct=float((dd[~win] - 1).mean()) if (~win).any() else None,
                da_win_minus1_mean=float(np.nanmean(dw[win] - 1)),
                error_rate=float(win.mean()))
    for c in ('G7', 'G8'):
        for s in SEEDS:
            p = os.path.join(CF_POSTHOC, f'replay_{c}_s{s}.npz')
            if not os.path.exists(p):
                continue
            z = np.load(p)
            snap = z['snaps'][list(z['snap_trials']).index(6000)]
            rowsE = z['rowsE'][z['idx'][:, 0]]
            out['chosen_fires'][f'{c}_s{s}'] = dict(
                E_at_wmax=float(np.mean(snap[rowsE] >= wmax - 1e-6)),
                I_at_wmax=float(np.mean(snap[~rowsE] >= wmax - 1e-6)))
    json.dump(out, open(os.path.join(HERE, 'posthoc_saturation.json'), 'w'), indent=1)

    for c in CONDS:
        R = [out['C'][f'{c}_s{s}'] for s in SEEDS]
        fa = {t: float(np.mean([np.mean(r['frac_at'][t]) for r in R])) for t in MARKS}
        f99 = [x for r in R for x in r['first_99pct']]
        fmin = float(np.min([min(r['final_frac']) for r in R]))
        print(f'{c}: drive as a fraction of its ceiling (mean over groups and seeds) '
              + ', '.join(f'@{t} {v:.3f}' for t, v in fa.items())
              + f'; groups reaching 99%: {sum(x is not None for x in f99)}/24, first at trial '
              f'{min(x for x in f99 if x is not None) if any(x is not None for x in f99) else "n/a"}'
              f'–{max(x for x in f99 if x is not None) if any(x is not None for x in f99) else "n/a"}'
              f' (median {np.median([x for x in f99 if x is not None]):.0f}); lowest final fraction '
              f'{fmin:.3f}')
        print(f'    dopamine - 1: all decisions {np.mean([r["da_dec_minus1_mean"] for r in R]):+.3f}, '
              f'errors {np.mean([r["da_dec_minus1_error"] for r in R]):+.3f}, correct '
              f'{np.mean([r["da_dec_minus1_correct"] for r in R]):+.3f}, teacher (window start) '
              f'{np.mean([r["da_win_minus1_mean"] for r in R]):+.3f}; error rate '
              f'{np.mean([r["error_rate"] for r in R]):.3f}')
    for c in ('G7', 'G8'):
        R = [v for k, v in out['chosen_fires'].items() if k.startswith(c)]
        if R:
            print(f'{c} (chosen-fires replay, trial 6000): fraction of R->M entries at w_max: '
                  f'from E {np.mean([r["E_at_wmax"] for r in R]):.3f}, from I '
                  f'{np.mean([r["I_at_wmax"] for r in R]):.3f} ({len(R)} seeds)')


def early_curves():
    """Held-out accuracy (balanced blocks) over the first 2000 trials, mean over seeds, with
    the drive's fraction of its ceiling at the same trials (C runs)."""
    import csv
    rows = list(csv.DictReader(open(os.path.join(HERE, 'curves.csv'))))
    S = json.load(open(os.path.join(HERE, 'posthoc_saturation.json')))
    ts = (0, 200, 400, 600, 800, 1000, 1400, 2000, 6000)
    out = {}
    for c in CONDS + ('G1', 'G7', 'O1r', 'O3r'):
        v = {t: float(np.mean([float(r['heldout_acc']) for r in rows
                               if r['condition'] == c and int(r['trial']) == t])) for t in ts}
        out[c] = v
        print(f'{c:4s} held-out ' + '  '.join(f'@{t} {x:.3f}' for t, x in v.items()))
    for c in CONDS:
        R = [S['C'][f'{c}_s{s}'] for s in SEEDS]
        print(f'{c:4s} ceiling fraction @250/500/1000/2000: '
              + ' / '.join(f'{np.mean([np.mean(r["frac_at"][str(t)]) for r in R]):.3f}'
                           for t in (250, 500, 1000, 2000)))
    S['early_curves'] = out
    json.dump(S, open(os.path.join(HERE, 'posthoc_saturation.json'), 'w'), indent=1)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
    early_curves()
