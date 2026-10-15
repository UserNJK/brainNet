"""
replicates.py -- the frozen-reservoir probe of the CHOSEN configuration on the study's
eight network seeds (post hoc; not part of the registered selection)
==============================================================================
The screen ran every configuration once (network seed 0), so its NCM and SNR are
single draws (validation.json: replicate SD of the nearest-class-mean accuracy is
0.027-0.046 on the position-invariant task) and the winner of 24 noisy numbers is
biased upward. The study runs eight paired network seeds (0-7), so the quantity
that matters for it is the spread of the same probe over exactly those networks.

    python replicates.py run --workers 4      seeds 1-7 (seed 0 is the screen's run)
    python replicates.py report               replicates_chosen.json

Identical protocol to the screen (feasibility.probe: 50 clean presentations per
exemplar, one shuffled order, 5-fold CV stratified by exemplar, window 'all'), with
order_seed = seed + 11 as in the validation. Seed 0 is taken from screen_runs/.
"""
from __future__ import annotations
import os, sys, json, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'src'))
for p_ in (SRC, HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import numpy as np

RUNS = os.path.join(HERE, 'replicates_runs')
RAW = os.path.join(HERE, 'raw')


def chosen():
    scr = json.load(open(os.path.join(HERE, 'screen.json')))
    cid = scr['selection']['chosen']
    return next(c for c in scr['configs'] if c['id'] == cid)


def _job(spec):
    import feasibility as F
    cfg, seed = spec
    path = os.path.join(RUNS, f"{cfg['id']}_s{seed}.json")
    if os.path.exists(path):
        return seed, 'cached'
    r = F.probe(cfg['task'], cfg['arch'], cfg['p_pix_res'], cfg['w_ff'], seed=seed,
                order_seed=seed + 11,
                save_raw=os.path.join(RAW, f"replicate_{cfg['id']}_s{seed}.npz"))
    r.update(id=cfg['id'], net_seed=seed)
    tmp = path + '.tmp'
    json.dump(r, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
    a = r['all']
    print(f"  done seed {seed} in {r['wall_s']:.0f}s | ncm {a['ncm_reservoir']:.3f} "
          f"snr {a['exemplar_snr']:.2f} lin {a['lin_reservoir']:.3f} "
          f"solved {a['exemplars_solved']}/{a['n_exemplars']}", flush=True)
    return seed, 'ran'


def cmd_run(a):
    import multiprocessing as mp
    os.makedirs(RUNS, exist_ok=True)
    cfg = chosen()
    seeds = [int(s) for s in a.seeds.split(',')]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for _ in pool.imap_unordered(_job, [(cfg, s) for s in seeds], chunksize=1):
            pass
    print(f"TOTAL {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_report(_a):
    cfg = chosen()
    rows = []
    r0 = json.load(open(os.path.join(HERE, 'screen_runs', cfg['id'] + '.json')))
    rows.append((0, r0))
    for s in range(1, 8):
        p = os.path.join(RUNS, f"{cfg['id']}_s{s}.json")
        if os.path.exists(p):
            rows.append((s, json.load(open(p))))
    keys = ['ncm_reservoir', 'exemplar_snr', 'eta2', 'lin_reservoir', 'exemplars_solved',
            'ncm_exemplars_solved', 'mean_spikes', 'decode_acc_frozen', 'class_snr']
    out = dict(id=cfg['id'], seeds=[s for s, _ in rows], window='all', per_seed={}, summary={})
    for k in keys:
        v = np.array([r['all'][k] for _, r in rows], float)
        out['per_seed'][k] = v.tolist()
        out['summary'][k] = dict(mean=float(v.mean()),
                                 sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                                 min=float(v.min()), max=float(v.max()), n=int(len(v)))
    out['per_seed_stim'] = {k: [r['stim'][k] for _, r in rows]
                            for k in ('ncm_reservoir', 'exemplar_snr', 'lin_reservoir')}
    out['n_seeds_meeting_bar_all_window'] = int(sum(
        r['all']['ncm_reservoir'] >= 0.75 and r['all']['exemplar_snr'] >= 1.0 for _, r in rows))
    json.dump(out, open(os.path.join(HERE, 'replicates_chosen.json'), 'w'), indent=1)
    print(json.dumps(out['summary'], indent=1))
    print('per-seed NCM', [round(x, 3) for x in out['per_seed']['ncm_reservoir']])
    print('per-seed SNR', [round(x, 2) for x in out['per_seed']['exemplar_snr']])
    print('per-seed lin', [round(x, 3) for x in out['per_seed']['lin_reservoir']])
    print('seeds meeting the bar', out['n_seeds_meeting_bar_all_window'], 'of', len(rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--workers', type=int, default=4)
    r.add_argument('--seeds', default='1,2,3,4,5,6,7')
    sub.add_parser('report')
    a = ap.parse_args()
    {'run': cmd_run, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
