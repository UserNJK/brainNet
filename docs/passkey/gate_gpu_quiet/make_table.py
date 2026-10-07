"""Table of the quieter-input gate runs (docs/passkey/gate_gpu_quiet/*/gate.json)."""
import os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['full', 'uniform_q050', 'novelty_f010', 'novelty_f000', 'oracle_q050', 'oracle_q025',
         'oracle_q000', 'oracle_digit_q050', 'oracle_digit_q025', 'oracle_digit_q000']
rows = ['| condition | drive | quiet from | lobe | at digit | end of chunk | at question | hidden STP u | hidden all | rate Hz | mean gain |',
        '|---|---|---|---|---|---|---|---|---|---|---|']
for c in ORDER:
    p = os.path.join(HERE, c, 'gate.json')
    if not os.path.exists(p):
        continue
    g = json.load(open(p, encoding='utf-8'))
    cfg = g['config']
    mode = cfg.get('drive_mode', 'full')
    drv = {'full': 'full', 'uniform': f"uniform x{cfg['quiet']:g}",
           'oracle': f"oracle x{cfg['quiet']:g}",
           'novelty': f"novelty (floor {cfg['novelty_floor']:g})"}[mode]
    frm = cfg.get('oracle_from', 'sentence_end') if mode == 'oracle' else '-'
    for v, r in g['lobes'].items():
        h = r.get('hidden_state_end_of_chunk') or {}
        rows.append(f"| {c} | {drv} | {frm} | {v} | {r['encode_at_key']:.3f} | {r['end_of_chunk']:.3f} | "
                    f"{r['read_d0']:.3f} | {h.get('stp_u', float('nan')):.3f} | {h.get('all', float('nan')):.3f} | "
                    f"{r['write_rate_hz']:.1f} | {cfg.get('mean_q', 1.0):.3f} |")
text = '\n'.join(rows) + '\n'
open(os.path.join(HERE, 'table.md'), 'w', encoding='utf-8', newline='\n').write(text)
print(text)
