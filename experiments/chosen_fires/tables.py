"""tables.py - print the markdown tables used in summary.md, computed from stats.json and
runs/*.json (so no number in the summary is transcribed by hand).
    PYTHONIOENCODING=utf-8 python tables.py"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, 'stats.json')))
T = S['table']
SEEDS = range(8)
CONDS = ('G7', 'G8', 'G9')
runs = {(c, s): json.load(open(os.path.join(HERE, 'runs', f'T2_{c}_s{s}.json')))
        for c in CONDS for s in SEEDS}
EG = os.path.normpath(os.path.join(HERE, '..', 'epsilon_greedy', 'runs'))
g5 = {s: json.load(open(os.path.join(EG, f'T2_G5_s{s}.json'))) for s in SEEDS}


def f3(x):
    return 'n/a' if x is None else f'{x:.3f}'


def f1(x):
    return 'n/a' if x is None else f'{x:.1f}'


def pm(b):
    return f'{b["mean"]:+.3f} ± {b["sd"]:.3f}'


j = lambda v: ' / '.join(str(x) for x in v)

print('### endpoint table')
print('| condition | mean ± SD | min | max |\n|---|---|---|---|')
for c in ('G7', 'G8', 'G9', 'G5', 'G6', 'O1r', 'G1', 'G3', 'E0', 'O3r', 'O_start'):
    t = T[c]
    print(f'| {c} | {t["mean"]:.3f} ± {t["sd"]:.3f} | {f3(t["min"])} | {f3(t["max"])} |')

print('\n### per seed')
cols = ('O_start', 'G7', 'G8', 'G9', 'G5', 'O1r', 'G1', 'O3r')
print('| seed | ' + ' | '.join(cols) + ' | G7 − O1r | G7 − G9 | G7 − G8 |')
print('|' + '---|' * (len(cols) + 4))
V = S['verdicts']
for s in SEEDS:
    print(f'| {s} | ' + ' | '.join(f3(T[c]['per_seed'][s]) for c in cols) + ' | '
          + ' | '.join(f'{V[k]["per_seed"][s]:+.3f}' for k in ('G7_minus_O1r', 'G7_minus_G9',
                                                                'G7_minus_G8')) + ' |')

print('\n### verdict contrasts')
print('| contrast | mean ± SD | 2·SD | seeds > 0 | passes |\n|---|---|---|---|---|')
for k in ('G7_minus_O1r', 'G7_minus_G9', 'G7_minus_G8'):
    b = V[k]
    print(f'| {k.replace("_minus_", " − ")} | {pm(b)} | {b["two_sd"]:.3f} | {b["pos"]}/8 | '
          f'{b["passes"]} |')
print('gap', f3(V['G7_O3r_gap']), '| rescues', V['rescues'], '| firing_helps', V['firing_helps'],
      '| closes', V['closes_gap'], '| no_collapse', V['no_collapse_G7'],
      '| manipulation_ok', V['manipulation_ok'], '| validity_ok', V['validity_ok'])
print('validity', S['validity'])
print('masking', {k: v for k, v in S['masking'].items() if k != 'per_run'},
      'start==O_start', S['start_matches_O_start'], 'silent', S['silent'])

print('\n### manipulation (window trials among 5000–5999)')
M = S['manipulation']
print('| seed | G7 window trials | G7 chosen-group spikes / window | G7 rival spikes | '
      'G8 window trials | G8 motor spikes / window |\n|---|---|---|---|---|---|')
W = S['window']
for s in SEEDS:
    a, b = W['G7'][str(s)], W['G8'][str(s)]
    print(f'| {s} | {a["window_n_last1000"]} | {f1(a["chosen_spikes_last1000"])} | '
          f'{f1(a["rival_spikes_last1000"])} | {b["window_n_last1000"]} | '
          f'{f1(b["motor_spikes_last1000"])} |')
print(f'G7 pass {M["G7_pass"]} ({M["G7_n_ok"]}/8 >= {M["threshold_G7"]}); G8 pass {M["G8_pass"]}')

print('\n### window bookkeeping, all conditions (means over seeds)')
print('| condition | window trials, of 6000 [min, max] | chosen spikes / window, last 1000 | '
      'reservoir spikes / window, last 1000 | elig onto chosen at decision → window end '
      '(window trials, last 1000) | same, non-window trials |\n|---|---|---|---|---|---|')
for c in CONDS:
    R = [W[c][str(s)] for s in SEEDS]
    n = [r['window_n'] for r in R]
    m = lambda k: float(np.mean([r[k] for r in R if r[k] is not None]))
    print(f'| {c} | {np.mean(n):.0f} [{min(n)}, {max(n)}] | {m("chosen_spikes_last1000"):.1f} | '
          f'{m("reservoir_spikes_last1000"):.1f} | {m("elig_dec_window_last1000"):.2f} → '
          f'{m("elig_w_window_last1000"):.2f} | {m("elig_dec_nonwindow_last1000"):.2f} → '
          f'{m("elig_w_nonwindow_last1000"):.2f} |')

print('\n### post hoc')
print('| contrast | mean ± SD | d > 0 | d < 0 |\n|---|---|---|---|')
for k, b in S['post_hoc'].items():
    print(f'| {k.replace("_minus_", " − ")} | {pm(b)} | {b["pos"]}/8 | {b["neg"]}/8 |')

print('\n### winners (g0 / g1 / g2), last 1000')
print('| seed | G7 det | G7 action | G8 det | G9 det | G5 det (ref) |\n|---|---|---|---|---|---|')
for s in SEEDS:
    a, b, c = (runs[(k, s)]['gate'] for k in CONDS)
    print(f'| {s} | {j(a["det_counts_last1000"])} | {j(a["act_counts_last1000"])} | '
          f'{j(b["det_counts_last1000"])} | {j(c["det_counts_last1000"])} | '
          f'{j(g5[s]["gate"]["det_counts_last1000"])} |')
for c in ('G7', 'G8', 'G9', 'G5', 'G6', 'G3', 'E0'):
    print(f'{c} no collapse: {S["collapse"][c]["n_ok"]}/8')

print('\n### dead groups (det wins < 100 of the last 1000)')
print('| condition | seed | group | det wins, last 1000 | window trials on it, last 1000 | '
      'its spikes / window | rewarded of those | last det win (trial) |\n|---|---|---|---|---|---|---|---|')
for c in CONDS:
    for s in SEEDS:
        m = runs[(c, s)]; tl = m['train_log']
        det, act = np.array(tl['det']), np.array(tl['act'])
        rt = np.array(m['reward_targets'] if m['reward_targets'] is not None else tl['target'])
        win = np.array(tl['window'], bool); wsp = np.array(tl['wspk'])
        dl = m['gate']['det_counts_last1000']
        for k in range(3):
            if dl[k] < 100:
                L = np.zeros(len(act), bool); L[5000:6000] = True
                sel = L & win & (act == k)
                won = np.flatnonzero(det == k)
                sp = float(wsp[sel, k].mean()) if sel.any() else None
                print(f'| {c} | {s} | g{k} | {dl[k]} | {int(sel.sum())} | {f1(sp)} | '
                      f'{int((sel & (rt == k)).sum())} | {int(won.max()) if len(won) else "never"} |')

print('\n### exploration bookkeeping')
for c in CONDS:
    e = S['explore'][c]
    print(f'{c}: explore trials {min(e["explore_n"])}–{max(e["explore_n"])} of 6000; off-winner '
          f'rate {np.mean(e["off_winner_rate"]):.3f} [{min(e["off_winner_rate"]):.3f}, '
          f'{max(e["off_winner_rate"]):.3f}]; ties {np.mean(e["ties"]):.0f} '
          f'[{min(e["ties"])}, {max(e["ties"])}]')

print('\n### runtime')
R = S['runtime']
for c in CONDS:
    r = R[c]
    print(f'{c}: train {r["train_mean"]:.0f} s [{min(r["train_s"]):.0f}, {max(r["train_s"]):.0f}]; '
          f'{r["ms_per_trial_mean"]:.1f} ms per training trial')
print('G5 (ref, previous run) train mean', round(R['G5_ref_train_mean']))
for k in ('G8_over_G7_train', 'G9_over_G7_train'):
    print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in R[k].items()
              if kk != 'per_seed'})
print('wall total', round(R['wall_total_s']), 's')
