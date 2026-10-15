"""
validation_summary.py -- compare feasibility.py with docs/posinv_feasibility.json
==================================================================================
Reads validation_raw_runs.json (feasibility.py validate: for each of two stored C0
configurations, 4 network instances on the default noise stream + 2 extra noise
streams on network seed 0 = 6 runs) and writes validation.json.

A stored value is "reproduced within sampling noise" if it lies inside the 95%
prediction interval of ONE new run, mean +/- t(5, .975) * SD * sqrt(1 + 1/6)
= mean +/- 2.78 SD, where mean and SD are over our 6 replicates. The stored file
has one run per configuration, so it is a single draw from the distribution our
replicates sample. z = (stored - mean) / SD is also given. The binomial standard
error of an accuracy over 300 held-out presentations (about 0.029 near 0.55) is
listed for scale; the replicate SD is larger because presentations share network
state.

Also folded in (all post hoc, not used by the screen):
  * stored6: our single run of each of the six stored configurations (network seed
    0, order seed 0), rescored from raw/stored6_*.npz
  * protocol_variants: settle between presentations, blocked and cyclic order
    on the best stored configuration (docs/recog/variants_*.json copies)
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T975_5 = 2.5706

METRICS = [('mean_spikes', 'mean_spikes'), ('ncm_reservoir', 'ncm_reservoir'),
           ('ncm_pixels', 'ncm_pixels'), ('lin_reservoir', 'lin_reservoir'),
           ('exemplars_solved', 'exemplars_solved'), ('exemplar_snr', 'exemplar_snr'),
           ('eta2', 'exemplar_snr')]          # eta2 is compared with the stored SNR too


def main():
    runs = json.load(open(os.path.join(HERE, 'validation_raw_runs.json')))
    stored = {(s['p_pix_res'], s['w_ff']): s
              for s in json.load(open(os.path.join(HERE, '..', 'posinv_feasibility.json')))}
    out = dict(rule='stored value inside mean +/- 2.78*SD of 6 replicates (95% prediction '
                    'interval of one run)', configs=[])
    for cfg in sorted({(r['p_pix_res'], r['w_ff']) for r in runs}):
        rs = [r for r in runs if (r['p_pix_res'], r['w_ff']) == cfg]
        st = stored[cfg]
        entry = dict(p_pix_res=cfg[0], w_ff=cfg[1], n_runs=len(rs),
                     runs=[r['tag'] for r in rs], windows={})
        for w in ('all', 'stim'):
            rows = {}
            for mine, theirs in METRICS:
                v = np.array([r[w][mine] for r in rs], float)
                m, sd = float(v.mean()), float(v.std(ddof=1))
                s = float(st[theirs])
                half = T975_5 * sd * np.sqrt(1 + 1 / len(v))
                rows[mine] = dict(stored=s, mean=m, sd=sd, min=float(v.min()), max=float(v.max()),
                                  z=(s - m) / sd if sd > 0 else None,
                                  interval=[m - half, m + half],
                                  within=bool(abs(s - m) <= half))
            entry['windows'][w] = rows
        out['configs'].append(entry)
    # our single run of each stored configuration
    import feasibility as F
    s6 = []
    for (p, w), st in sorted(stored.items()):
        path = os.path.join(HERE, 'raw', f"stored6_p{p}_w{w}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        raw = {k: d[k] for k in d.files}
        raw.update(n_per=50, n_classes=2, n_exemplars=6)
        r = F.score(raw, 'all')
        s6.append(dict(p_pix_res=p, w_ff=w,
                       stored={k: st[k] for k in ('mean_spikes', 'ncm_reservoir', 'ncm_pixels',
                                                  'lin_reservoir', 'exemplars_solved',
                                                  'exemplar_snr')},
                       ours={k: r[k] for k in ('mean_spikes', 'ncm_reservoir', 'ncm_pixels',
                                               'lin_reservoir', 'exemplars_solved',
                                               'exemplar_snr', 'eta2')}))
    out['stored6_single_run_all_window'] = s6
    var = {}
    for name in ('settle120', 'blocked', 'cyclic', 'settle120_blocked'):
        path = os.path.join(HERE, f'variants_{name}.json')
        if os.path.exists(path):
            r = json.load(open(path))
            var[name] = {w: {k: r[w][k] for k in ('mean_spikes', 'ncm_reservoir', 'lin_reservoir',
                                                  'exemplar_snr', 'eta2', 'exemplars_solved')}
                         for w in ('all', 'stim')}
    out['protocol_variants_at_p0.5_w0.4_post_hoc'] = var
    json.dump(out, open(os.path.join(HERE, 'validation.json'), 'w'), indent=1)
    for e in out['configs']:
        print(f"config ({e['p_pix_res']}, {e['w_ff']}):")
        for w, rows in e['windows'].items():
            for k in ('mean_spikes', 'ncm_reservoir', 'ncm_pixels', 'lin_reservoir',
                      'exemplars_solved', 'exemplar_snr', 'eta2'):
                r = rows[k]
                print(f"  {w:4s} {k:17s} stored {r['stored']:.3f} | ours {r['mean']:.3f} +/- "
                      f"{r['sd']:.3f} [{r['interval'][0]:.3f}, {r['interval'][1]:.3f}] "
                      f"z {('n/a' if r['z'] is None else format(r['z'], '+.1f'))} "
                      f"{'within' if r['within'] else 'OUTSIDE'}")


if __name__ == '__main__':
    main()
