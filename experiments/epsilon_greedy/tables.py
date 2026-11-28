"""tables.py - print the markdown tables used in summary.md, computed from stats.json and
runs/*.json (so no number in the summary is transcribed by hand).   python tables.py"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, 'stats.json')))
T = S['table']
SEEDS = range(8)
runs = {(c, s): json.load(open(os.path.join(HERE, 'runs', f'T2_{c}_s{s}.json')))
        for c in ('G5', 'E1', 'G6') for s in SEEDS}


def f3(x):
    return f'{x:.3f}'


def pm(b):
    return f'{b["mean"]:+.3f} ± {b["sd"]:.3f}'


print('### endpoint table')
print('| condition | mean ± SD | min | max |\n|---|---|---|---|')
for c in ('G5', 'E1', 'G6', 'O1r', 'G1', 'G3', 'E0', 'O3r', 'G4', 'O_start'):
    t = T[c]
    print(f'| {c} | {t["mean"]:.3f} ± {t["sd"]:.3f} | {f3(t["min"])} | {f3(t["max"])} |')

print('\n### per seed')
cols = ('O_start', 'G5', 'E1', 'G6', 'O1r', 'G1', 'G3', 'E0', 'O3r')
print('| seed | ' + ' | '.join(cols) + ' | G5 − O1r | G5 − G6 | G5 − E1 |')
print('|' + '---|' * (len(cols) + 4))
V = S['verdicts']
for s in SEEDS:
    print(f'| {s} | ' + ' | '.join(f3(T[c]['per_seed'][s]) for c in cols) + ' | '
          + ' | '.join(f'{V[k]["per_seed"][s]:+.3f}' for k in ('G5_minus_O1r', 'G5_minus_G6',
                                                                'G5_minus_E1')) + ' |')

print('\n### verdicts')
for k in ('G5_minus_O1r', 'G5_minus_G6', 'G5_minus_E1'):
    b = V[k]
    print(f'{k}: {pm(b)}  2SD {b["two_sd"]:.3f}  pos {b["pos"]}/8  passes {b["passes"]}')
print('gap', f3(V['G5_O3r_gap']), 'rescues', V['rescues'], 'closes', V['closes_gap'],
      'beyond', V['gating_beyond_exploration'], 'no_collapse', V['no_collapse_G5'])
print('validity', S['validity'])
print('masking', S['masking'], 'start==O_start', S['start_matches_O_start'], 'silent', S['silent'])

print('\n### post hoc')
for k, b in S['post_hoc'].items():
    print(f'| {k.replace("_minus_", " − ")} | {pm(b)} | {b["pos"]}/8 | {b["neg"]}/8 |')

print('\n### winners (g0 / g1 / g2)')
print('| seed | G5 det, last 1000 | G5 action, last 1000 | G5 det, all 6000 | E1 det, last 1000 '
      '| G6 det, last 1000 |\n|---|---|---|---|---|---|')
j = lambda v: ' / '.join(str(x) for x in v)
for s in SEEDS:
    g5, e1, g6 = (runs[(c, s)]['gate'] for c in ('G5', 'E1', 'G6'))
    print(f'| {s} | {j(g5["det_counts_last1000"])} | {j(g5["act_counts_last1000"])} | '
          f'{j(g5["det_counts"])} | {j(e1["det_counts_last1000"])} | {j(g6["det_counts_last1000"])} |')

print('\n### dead groups in G5 (det wins < 100 of the last 1000)')
print('| seed | dead group | det wins, last 1000 | chosen, last 1000 (all explored) | rewarded when '
      'chosen | last deterministic win (trial) |\n|---|---|---|---|---|---|')
for s in SEEDS:
    m = runs[('G5', s)]; tl = m['train_log']
    det, act, tg, xp = (np.array(tl[k]) for k in ('det', 'act', 'target', 'explore'))
    dl = m['gate']['det_counts_last1000']
    for k in range(3):
        if dl[k] < 100:
            L = slice(5000, 6000)
            ch = act[L] == k
            won = np.flatnonzero(det == k)
            print(f'| {s} | g{k} | {dl[k]} | {int(ch.sum())} ({int((ch & (xp[L] == 1)).sum())}) | '
                  f'{int((ch & (tg[L] == k)).sum())} | {int(won.max()) if len(won) else "never"} |')

print('\n### exploration bookkeeping')
for c in ('G5', 'E1', 'G6'):
    e = S['explore'][c]
    print(f'{c}: explore trials {min(e["explore_n"])}–{max(e["explore_n"])} of 6000; off-winner '
          f'rate {np.mean(e["off_winner_rate"]):.3f} [{min(e["off_winner_rate"]):.3f}, '
          f'{max(e["off_winner_rate"]):.3f}]; ties {np.mean(e["ties"]):.0f} '
          f'[{min(e["ties"])}, {max(e["ties"])}]')
    print(f'    no collapse: {S["collapse"][c]["n_ok"]}/8')
for c in ('G3', 'E0', 'G4'):
    print(f'{c} (ref) no collapse: {S["collapse"][c]["n_ok"]}/8')
