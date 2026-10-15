"""Phase B of PLAN.md: the passkey gate on the chosen clustered lobe, against the registered bars.

Reads docs/passkey/clusters/{silence,filler}_C*_J*/gate.json and, for comparison, the random-wiring
sparse runs docs/passkey/sparse/{silence,filler}_k8/gate.json (same code, k = 8). Prints the tables
and the bars, and writes phase_b.json.

    python docs/passkey/clusters/phase_b.py
"""
import os, re, json, glob

HERE = os.path.dirname(os.path.abspath(__file__))
SPARSE = os.path.join(HERE, '..', 'sparse')
OFFS = ['0', '1', '2', '3', '4', '6', '8', '12', '16']


def summary(g, lobe):
    L = g['lobes'][lobe]
    ping = L['ping']
    return dict(
        take_up=L['encode_at_key'], end=L['end_of_chunk'], question=L['read_d0'],
        u_end=L['u_end_of_chunk']['acc'], u_const=L['u_end_of_chunk'].get('constant'),
        u=[L['u_probe'][o]['acc'] for o in OFFS], u_n=[L['u_probe'][o]['n_test'] for o in OFFS],
        decay=[L['decay'][o]['acc'] for o in OFFS],
        ping={a: (v['acc'], v['val_acc'], v['mean_count_per_neuron']) for a, v in ping['amps'].items()},
        ping_primary=(ping['primary']['amp'], ping['primary']['acc']),
        hidden=L['hidden_state_end_of_chunk'],
        write_rate=L['write_rate_hz'], weight_scale=L['weight_scale'], rec_scale=L['rec_scale'],
        calib=L.get('calibration'))


def main():
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, '*_C*_J*', 'gate.json'))):
        name = os.path.basename(os.path.dirname(p))
        if not re.match(r'(silence|filler)_C\d+_J\d+$', name):
            continue
        g = json.load(open(p, encoding='utf-8'))
        out[name] = {v: summary(g, v) for v in ('FROZEN', 'STP_RES')}
    for name in ('silence_k8', 'filler_k8'):
        p = os.path.join(SPARSE, name, 'gate.json')
        if os.path.exists(p):
            g = json.load(open(p, encoding='utf-8'))
            out['sparse_random_' + name] = {v: summary(g, v) for v in ('FROZEN', 'STP_RES')}

    for name, d in out.items():
        print(f'== {name}')
        for v, s in d.items():
            pings = ' '.join(f"{a}:{x[0]:.3f}/{x[1]:.3f}" for a, x in s['ping'].items())
            print(f"  {v:8s} take-up {s['take_up']:.3f} | end {s['end']:.3f} | question {s['question']:.3f} | "
                  f"u_end {s['u_end']:.3f} | ping test/val {pings} | primary {s['ping_primary']} | "
                  f"rate {s['write_rate']:.2f} Hz ws {s['weight_scale']:.3f} rec {s['rec_scale']:.3f}")
            print(f"           u-probe {[round(x, 3) for x in s['u']]} (n {s['u_n']})")
            print(f"           decay   {[round(x, 3) for x in s['decay']]}")
            print(f"           hidden  {s['hidden']}")

    sil = next((v for k, v in out.items() if k.startswith('silence_C')), None)
    fil = next((v for k, v in out.items() if k.startswith('filler_C')), None)
    bars = {}
    if sil:
        bars['H3'] = dict(stp_ping=sil['STP_RES']['ping_primary'][1], frozen_ping=sil['FROZEN']['ping_primary'][1],
                          passed=sil['STP_RES']['ping_primary'][1] >= 0.30 and sil['FROZEN']['ping_primary'][1] < 0.20)
        bars['H1'] = dict(stp_u_end=sil['STP_RES']['u_end'], passed=sil['STP_RES']['u_end'] >= 0.30)
    if fil:
        bars['H4'] = dict(stp_ping=fil['STP_RES']['ping_primary'][1], passed=fil['STP_RES']['ping_primary'][1] >= 0.30)
    qs = [d[v]['question'] for k, d in out.items() if not k.startswith('sparse') for v in d]
    bars['gate'] = dict(best_question=max(qs) if qs else None, passed=bool(qs) and max(qs) >= 0.70)
    print('\nRegistered bars:')
    for k, v in bars.items():
        print(f'  {k}: {v}')
    json.dump(dict(runs=out, bars=bars), open(os.path.join(HERE, 'phase_b.json'), 'w', encoding='utf-8'),
              indent=1, default=str)


if __name__ == '__main__':
    main()
