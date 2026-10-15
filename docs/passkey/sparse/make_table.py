"""Tables of the sparse-input-code runs: every gate.json under docs/passkey/sparse/ -> table.md.

    python docs/passkey/sparse/make_table.py [root]

Directories: screen_k<k> (Phase A, FROZEN only), silence_k<k> and filler_k<k> (Phase B).
Anything else with a gate.json is listed in the 'other runs' section.
"""
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else HERE
CHANCE = 0.10


def load_all(root):
    runs = {}
    for p in sorted(glob.glob(os.path.join(root, '**', 'gate.json'), recursive=True)):
        name = os.path.relpath(os.path.dirname(p), root).replace('\\', '/')
        runs[name] = json.load(open(p, encoding='utf-8'))
    return runs


def parse_name(name):
    m = re.fullmatch(r'(screen|silence|filler)_k(\d+)(?:_(\w+))?', name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3)


def f3(x):
    return '-' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.3f}'


def fz(x, d=2):
    return '-' if x is None else f'{x:.{d}f}'


def phaseA_table(runs):
    rows = ['| k | input-code ceiling (kWTA) | input-code ceiling (dense, reference) | FROZEN weight_scale | '
            'calibration-window rate (Hz) | bracketed | whole-chunk write rate (Hz) | take-up (digit + 3 tokens) | '
            'end of chunk | question read | n_test |',
            '|---|---|---|---|---|---|---|---|---|---|---|']
    items = []
    for name, g in runs.items():
        pn = parse_name(name)
        if pn and pn[0] == 'screen':
            items.append((pn[1], pn[2], name, g))
    for k, tag, name, g in sorted(items, key=lambda t: (t[3]['config'].get('target_hz') or 0, t[0], t[1] or '')):
        r = g['lobes']['FROZEN']
        ic = g.get('input_ceiling') or {}
        cal = r.get('calibration') or {}
        rows.append('| {k} | {a} | {b} | {ws} | {hz} | {br} | {wr} | {tu} | {eoc} | {q} | {n} |'.format(
            k=str(k) + (f' ({tag})' if tag else '') + f" @ {g['config'].get('target_hz'):g} Hz",
            a=f3((ic.get('configured') or {}).get('acc')), b=f3((ic.get('dense_default') or {}).get('acc')),
            ws=fz(r.get('weight_scale'), 4), hz=fz(cal.get('rate_hz'), 3), br=cal.get('bracketed'),
            wr=fz(r.get('write_rate_hz'), 2), tu=f3(r['encode_at_key']), eoc=f3(r['end_of_chunk']),
            q=f3(r['read_d0']), n=g['n_test']))
    return rows, items


def scan_rows(runs):
    out = ['| run | lobe | field | chosen scale | rate at chosen (Hz) | ends bracket | crossings (scale, |ln(scale/5)|) | scan (scale: Hz) |',
           '|---|---|---|---|---|---|---|---|']
    n = 0
    for name, g in runs.items():
        for v, r in g['lobes'].items():
            c = r.get('calibration')
            if not c:
                continue
            s = c.get('scan') or {}
            cr = '; '.join(f"{x['scale']:.3f} ({x['log_dist']:.2f})" for x in s.get('crossings', []))
            sc = ', '.join(f'{a:.3g}: {b:.3f}' for a, b in zip(s.get('scales', []), s.get('rates', [])))
            out.append(f"| {name} | {v} | {c.get('field')} | {c.get('scale'):.4f} | {fz(c.get('rate_hz'), 3)} | "
                       f"{s.get('ends_bracket')} | {cr or '-'} | {sc or '-'} |")
            n += 1
    return out if n else []


def klabel(name, k):
    pn = parse_name(name)
    return f'{k} ({pn[2]})' if pn and pn[2] else str(k)


def phaseB_main(runs, supp=False):
    rows = ['| k | condition | lobe | weight_scale | rec_scale | calibration-window rate (Hz) | whole-chunk write rate (Hz) | '
            'take-up | end of chunk | u at end of chunk | ping read (primary amp) | question read | gate (>= 0.70) |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    keyed = []
    for name, g in runs.items():
        pn = parse_name(name)
        if pn and pn[0] in ('silence', 'filler') and bool(pn[2]) == supp:
            keyed.append((pn[1], 0 if pn[0] == 'silence' else 1, name, g))
    for k, ci, name, g in sorted(keyed):
        cond = 'SILENCE' if ci == 0 else 'FILLER'
        for v, r in g['lobes'].items():
            cal = r.get('calibration') or {}
            ue = r.get('u_end_of_chunk') or {}
            pg = r.get('ping') or {}
            prim = pg.get('primary') or {}
            ue_s = '-' if not ue else f"{ue['acc']:.3f}" + (' (constant)' if ue.get('constant') else '')
            pg_s = '-' if not prim else f"{prim['acc']:.3f} (amp {prim['amp']:g})"
            rows.append(f"| {klabel(name, k)} | {cond} | {v} | {fz(r.get('weight_scale'), 4)} | {fz(r.get('rec_scale'), 3)} | "
                        f"{fz(cal.get('rate_hz'), 3)} | {fz(r.get('write_rate_hz'), 2)} | {f3(r['encode_at_key'])} | "
                        f"{f3(r['end_of_chunk'])} | {ue_s} | {pg_s} | {f3(r['read_d0'])} | "
                        f"{'PASS' if r['read_d0'] >= 0.70 else 'fail'} |")
    return rows, keyed


def uprobe_table(keyed):
    rows = ['| k | condition | lobe | offset (tokens after the digit) | ms | u-probe accuracy | n_test | constant |',
            '|---|---|---|---|---|---|---|---|']
    for k, ci, name, g in sorted(keyed):
        cond = 'SILENCE' if ci == 0 else 'FILLER'
        for v, r in g['lobes'].items():
            up = r.get('u_probe') or {}
            for off in sorted(up, key=lambda s: int(s)):
                e = up[off]
                rows.append(f"| {klabel(name, k)} | {cond} | {v} | {off} | {e.get('ms_after_digit'):.0f} | {e['acc']:.3f} | "
                            f"{e['n_test']} | {e.get('constant')} |")
            ue = r.get('u_end_of_chunk')
            if ue:
                rows.append(f"| {klabel(name, k)} | {cond} | {v} | end of chunk | - | {ue['acc']:.3f} | {ue['n_test']} | {ue.get('constant')} |")
    return rows


def decay_table(keyed):
    rows = ['| k | condition | lobe | offset (tokens) | 2-token window read-out accuracy | n_test |',
            '|---|---|---|---|---|---|']
    for k, ci, name, g in sorted(keyed):
        cond = 'SILENCE' if ci == 0 else 'FILLER'
        for v, r in g['lobes'].items():
            dc = r.get('decay') or {}
            for off in sorted(dc, key=lambda s: int(s)):
                e = dc[off]
                rows.append(f"| {klabel(name, k)} | {cond} | {v} | {off} | {e['acc']:.3f} | {e['n_test']} |")
    return rows


def ping_table(keyed):
    rows = ['| k | condition | lobe | ping amplitude | test accuracy | validation accuracy | mean reservoir spikes per neuron | primary (validation) |',
            '|---|---|---|---|---|---|---|---|']
    for k, ci, name, g in sorted(keyed):
        cond = 'SILENCE' if ci == 0 else 'FILLER'
        for v, r in g['lobes'].items():
            pg = r.get('ping') or {}
            prim = (pg.get('primary') or {}).get('amp')
            for amp in sorted(pg.get('amps', {}), key=float):
                e = pg['amps'][amp]
                rows.append(f"| {klabel(name, k)} | {cond} | {v} | {amp} | {e['acc']:.3f} | {e['val_acc']:.3f} | "
                            f"{e['mean_count_per_neuron']:.3f} | {'yes' if prim is not None and float(amp) == prim else ''} |")
    return rows


def hidden_table(keyed):
    rows = ['| k | condition | lobe | STP u | STP x | adaptation | V | g_e | g_i | all |',
            '|---|---|---|---|---|---|---|---|---|---|']
    for k, ci, name, g in sorted(keyed):
        cond = 'SILENCE' if ci == 0 else 'FILLER'
        for v, r in g['lobes'].items():
            h = r.get('hidden_state_end_of_chunk')
            if not h:
                continue
            rows.append(f"| {klabel(name, k)} | {cond} | {v} | {f3(h.get('stp_u'))} | {f3(h.get('stp_x'))} | {f3(h.get('w_adapt'))} | "
                        f"{f3(h.get('V'))} | {f3(h.get('g_e'))} | {f3(h.get('g_i'))} | {f3(h.get('all'))} |")
    return rows


def hypotheses(keyed, runs):
    """Apply the registered bars to the runs present (H1, H1b, H2, gate)."""
    by = {}
    for k, ci, name, g in keyed:
        by[(klabel(name, k), 'silence' if ci == 0 else 'filler')] = g
    rows = ['| k | H1: STP_RES u at end of chunk, SILENCE (>= 0.30) | H1b: STP_RES ping read SILENCE (>= 0.30) and FROZEN ping read (< 0.20) | '
            'H2: STP_RES u-probe(4), FILLER (>= 0.30) | question read SILENCE (FROZEN / STP_RES) | question read FILLER (FROZEN / STP_RES) |',
            '|---|---|---|---|---|---|']
    for k in sorted({kk for kk, _ in by}, key=lambda t: (int(t.split()[0]), t)):
        s, f = by.get((k, 'silence')), by.get((k, 'filler'))

        def tag(ok):
            return 'PASS' if ok else 'fail'
        h1 = h1b = h2 = qs = qf = '-'
        if s:
            ue = s['lobes']['STP_RES'].get('u_end_of_chunk')
            if ue:
                h1 = f"{tag(ue['acc'] >= 0.30)} ({ue['acc']:.3f}, n={ue['n_test']})"
            ps = (s['lobes']['STP_RES'].get('ping') or {}).get('primary')
            pf = (s['lobes']['FROZEN'].get('ping') or {}).get('primary')
            if ps and pf:
                h1b = (f"{tag(ps['acc'] >= 0.30 and pf['acc'] < 0.20)} (STP_RES {ps['acc']:.3f}, amp {ps['amp']:g}; "
                       f"FROZEN {pf['acc']:.3f}, amp {pf['amp']:g})")
            qs = f"{s['lobes']['FROZEN']['read_d0']:.3f} / {s['lobes']['STP_RES']['read_d0']:.3f}"
        if f:
            u4 = (f['lobes']['STP_RES'].get('u_probe') or {}).get('4')
            if u4:
                h2 = f"{tag(u4['acc'] >= 0.30)} ({u4['acc']:.3f}, n={u4['n_test']})"
            qf = f"{f['lobes']['FROZEN']['read_d0']:.3f} / {f['lobes']['STP_RES']['read_d0']:.3f}"
        rows.append(f'| {k} | {h1} | {h1b} | {h2} | {qs} | {qf} |')
    return rows


def other(runs):
    rows = []
    for name, g in runs.items():
        if parse_name(name) is None:
            rows.append(f'- `{name}`')
    return rows


def main():
    runs = load_all(ROOT)
    out = ['# Sparse input code: tables', '',
           f'Generated by `make_table.py` from every `gate.json` under `docs/passkey/sparse/` '
           f'({len(runs)} runs). Chance 0.10; the standard error near chance is about 0.021 at 200 test '
           'episodes and larger where n_test is smaller. `whole-chunk write rate` is the mean over the 64-token '
           'chunk, not the 3 Hz (or 6 Hz) calibration target, which is measured on the first 600 ms.', '']
    A, _ = phaseA_table(runs)
    out += ['## Phase A: screen (FROZEN only)', ''] + A + ['']
    B, keyed = phaseB_main(runs)
    if keyed:
        out += ['## Phase B: summary per lobe, k and condition', ''] + B + ['']
        out += ['## Registered bars (H1, H1b, H2, gate)', ''] + hypotheses(keyed, runs) + ['']
        out += ['## u-probe(k): key from the reservoir axons\' facilitation u at the end of token kpos + k', ''] + uprobe_table(keyed) + ['']
        out += ['## Ping reads at the end of the chunk (50 ms uniform current on every sensory neuron)', ''] + ping_table(keyed) + ['']
        out += ['## Within-chunk forgetting curve (2-token window read-out of the reservoir counts)', ''] + decay_table(keyed) + ['']
        out += ['## Hidden-state probes at the end of the chunk', ''] + hidden_table(keyed) + ['']
    B2, keyed2 = phaseB_main(runs, supp=True)
    if keyed2:
        out += ['## Supplementary runs (POST HOC, not registered; see REPORT.md)', '']
        out += B2 + ['']
        out += ['### bars on the supplementary runs', ''] + hypotheses(keyed2, runs) + ['']
        out += ['### u-probe(k) on the supplementary runs', ''] + uprobe_table(keyed2) + ['']
        out += ['### ping reads on the supplementary runs', ''] + ping_table(keyed2) + ['']
    sc = scan_rows(runs)
    if sc:
        out += ['## Rate calibration and scans', ''] + sc + ['']
    oth = other(runs)
    if oth:
        out += ['## Other runs found', ''] + oth + ['']
    text = '\n'.join(out) + '\n'
    open(os.path.join(ROOT, 'table.md'), 'w', encoding='utf-8', newline='\n').write(text)
    print(text)


if __name__ == '__main__':
    main()
