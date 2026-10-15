"""Phase A of PLAN.md: the cluster-memory probe screen, the mechanism bar and the selection rule.

Reads docs/passkey/clusters/screen_*/gate.json and prints (and writes phase_a.json):
per configuration, lobe and delay: ping decoding (test, validation), chance, the u-probe,
the excitatory rate in the baseline and in the last 500 ms of silence, and the ping response
of the stimulated vs the other clusters; then the registered mechanism bar at delay 1 s and
the registered selection.

    python docs/passkey/clusters/phase_a.py
"""
import os, re, json, glob

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    runs = {}
    for p in sorted(glob.glob(os.path.join(HERE, 'screen_*', 'gate.json'))):
        name = os.path.basename(os.path.dirname(p))
        m = re.fullmatch(r'screen_C(\d+)(?:_J(\d+))?', name)
        if m:
            runs[name] = (int(m.group(1)), int(m.group(2) or 0), json.load(open(p, encoding='utf-8')))
    return runs


def probe(g, lobe, delay):
    cp = g['lobes'][lobe]['cluster_probe']
    key = next(k for k in cp if abs(float(k) - delay) < 1e-9)
    return cp[key]


def main():
    runs = load()
    rows, configs = [], []
    for name, (C, J, g) in runs.items():
        delays = sorted(float(k) for k in g['lobes']['FROZEN']['cluster_probe'])
        rec = dict(name=name, C=C, J=J, by_delay={})
        for d in delays:
            ent = {}
            for lobe in ('FROZEN', 'STP_RES'):
                p = probe(g, lobe, d)
                r = p['rates_hz']
                resp = p.get('ping_response') or {}
                ent[lobe] = dict(
                    ping=p['ping']['acc'], ping_val=p['ping'].get('val_acc'),
                    chance=p['ping']['chance'], u=(p.get('u_probe') or {}).get('acc'),
                    u_const=(p.get('u_probe') or {}).get('constant'),
                    base=r['baseline'], silence=r['silence_last'], ratio=r.get('silence_over_baseline'),
                    stim=resp.get('stimulated_spikes_per_neuron'), other=resp.get('other_spikes_per_neuron'))
                rows.append((name, d, lobe, ent[lobe]))
            rec['by_delay'][d] = ent
        # registered mechanism bar at delay 1 s
        e = rec['by_delay'][1.0]
        ch = e['STP_RES']['chance']
        rec['bar'] = dict(
            stp_ping_ok=e['STP_RES']['ping'] >= ch + 0.30,
            frozen_ping_ok=e['FROZEN']['ping'] <= ch + 0.10,
            no_persistence=(e['STP_RES']['ratio'] is not None and e['STP_RES']['ratio'] <= 2.0))
        rec['meets_bar'] = all(rec['bar'].values())
        rec['stp_ping_1s'] = e['STP_RES']['ping']
        rec['diff_1s'] = e['STP_RES']['ping'] - e['FROZEN']['ping']
        configs.append(rec)

    print(f"{'config':16s} {'delay':>5s} {'lobe':8s} {'ping':>6s} {'(val)':>6s} {'chance':>6s} {'u':>6s} "
          f"{'base Hz':>8s} {'sil Hz':>7s} {'ratio':>6s} {'stim':>6s} {'other':>6s}")
    for name, d, lobe, x in rows:
        f = lambda v, w=6, p=3: (f'{v:{w}.{p}f}' if isinstance(v, (int, float)) and v is not None else f'{"-":>{w}s}')
        print(f"{name:16s} {d:5.1f} {lobe:8s} {f(x['ping'])} {f(x['ping_val'])} {f(x['chance'])} {f(x['u'])} "
              f"{f(x['base'], 8)} {f(x['silence'], 7)} {f(x['ratio'], 6, 2)} {f(x['stim'], 6, 2)} {f(x['other'], 6, 2)}")

    print('\nMechanism bar at 1 s (STP_RES ping >= chance+0.30; FROZEN ping <= chance+0.10; STP_RES silence/baseline <= 2):')
    for r in configs:
        print(f"  {r['name']:16s} {r['bar']}  -> {'MEETS' if r['meets_bar'] else 'fails'}")

    eligible = [r for r in configs if r['C'] > 0]          # the no-cluster control is never selected
    meets = [r for r in eligible if r['meets_bar']]
    if meets:
        chosen = sorted(meets, key=lambda r: (-r['stp_ping_1s'], r['C'], r['J']))[0]
        why = 'highest STP_RES ping decoding at 1 s among configurations meeting the mechanism bar'
    else:
        pool = [r for r in eligible if r['bar']['no_persistence']]
        chosen = sorted(pool, key=lambda r: (-r['diff_1s'], r['C'], r['J']))[0] if pool else None
        why = 'mechanism bar failed everywhere: highest STP_RES-minus-FROZEN ping at 1 s without persistence'
    print(f"\nSelected for Phase B: {chosen['name'] if chosen else None} ({why})")
    out = dict(configs=configs, selected=chosen['name'] if chosen else None, selection_reason=why,
               any_meets_bar=bool(meets))
    json.dump(out, open(os.path.join(HERE, 'phase_a.json'), 'w', encoding='utf-8'), indent=1, default=str)


if __name__ == '__main__':
    main()
