"""
make_gate_table.py — collect every passkey gate run (docs/passkey/**/gate.json)
into one markdown table: per run, the lobe variant, token duration, engine,
whether the run had the step-0 growth-cone wiring bug, and the three gate
measures (key decodable at the digit, at the end of the chunk, at the question).

    python docs/passkey/make_gate_table.py            # prints, and writes gate_table.md
"""
import os, json, glob

HERE = os.path.dirname(os.path.abspath(__file__))


def rows():
    out = []
    for path in sorted(glob.glob(os.path.join(HERE, '**', 'gate.json'), recursive=True)):
        g = json.load(open(path, encoding='utf-8'))
        cfg = g.get('config', {})
        # runs made before commit 4e14bd6 do not record the flag: they had the bug
        bug = not (cfg.get('lobe_growth_at_step0') is False)
        for v, r in g.get('lobes', {}).items():
            out.append(dict(
                run=os.path.relpath(os.path.dirname(path), HERE).replace('\\', '/'),
                variant=v, token_ms=cfg.get('token_ms'), engine=cfg.get('engine', 'cpu'),
                step0_bug=bug, episodes=g.get('episodes'), n_test=g.get('n_test'),
                digit=r['encode_at_key'], end=r['end_of_chunk'], read=r['read_d0'],
                rate=r['write_rate_hz'], weight_scale=r['weight_scale'],
                rec_scale=r.get('rec_scale', 1.0),
                refs=g.get('references', {})))
    return out


def table(rs):
    lines = ['| run | lobe | ms/token | engine | step-0 bug | episodes (test) | at digit | end of chunk | at question | rate Hz | scale (rec) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rs, key=lambda r: (r['step0_bug'], r['variant'], r['token_ms'] or 0, r['run'])):
        lines.append(f"| {r['run']} | {r['variant']} | {r['token_ms']:.0f} | {r['engine']} | "
                     f"{'yes' if r['step0_bug'] else 'no'} | {r['episodes']} ({r['n_test']}) | "
                     f"{r['digit']:.3f} | {r['end']:.3f} | {r['read']:.3f} | {r['rate']:.1f} | "
                     f"{r['weight_scale']:.2f} ({r['rec_scale']:.2f}) |")
    return '\n'.join(lines)


def ref_table(rs):
    seen, lines = set(), ['| run | key-token vector | chunk mean | ESN leak 0.1 | ESN leak 0.03 |',
                          '|---|---|---|---|---|']
    for r in sorted(rs, key=lambda r: r['run']):
        if r['run'] in seen or not r['refs']:
            continue
        seen.add(r['run'])
        f = r['refs']
        lines.append(f"| {r['run']} | {f.get('key_token_vector', float('nan')):.3f} | "
                     f"{f.get('chunk_mean_vector', float('nan')):.3f} | "
                     f"{f.get('esn_tokens_leak0.1', float('nan')):.3f} | "
                     f"{f.get('esn_tokens_leak0.03', float('nan')):.3f} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    rs = rows()
    text = ("Ridge-probe accuracy of the passkey (10 keys, chance 0.10) from the lobe's reservoir "
            "spike counts.\n\n" + table(rs) + "\n\nAnalog references (same token stream, no spikes):\n\n"
            + ref_table(rs) + '\n')
    open(os.path.join(HERE, 'gate_table.md'), 'w', encoding='utf-8', newline='\n').write(text)
    print(text)
