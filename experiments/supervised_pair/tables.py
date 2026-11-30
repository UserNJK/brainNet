"""tables.py - print the markdown tables used in summary.md, computed from stats.json and
runs/*.json, so no number in the summary is transcribed by hand (written before any result
existed).     PYTHONIOENCODING=utf-8 python tables.py"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, 'stats.json')))
T = S['table']
SEEDS = range(8)
CONDS = ('S1', 'S2', 'S3')
PH = ('w', 't', 'rest', 'next')


def f3(x):
    return 'n/a' if x is None else f'{x:.3f}'


def f1(x):
    return 'n/a' if x is None else f'{x:.1f}'


def pm(b):
    return f'{b["mean"]:+.3f} ± {b["sd"]:.3f}'


j = lambda v: ' / '.join(str(x) for x in v)

print('### endpoint table')
print('| condition | mean ± SD | min | max |\n|---|---|---|---|')
for c in ('S1', 'S2', 'S3', 'G1', 'O1r', 'O3r', 'C1', 'O_start'):
    t = T[c]
    print(f'| {c} | {t["mean"]:.3f} ± {t["sd"]:.3f} | {f3(t["min"])} | {f3(t["max"])} |')

print('\n### per seed')
cols = ('O_start', 'S1', 'S2', 'S3', 'G1', 'O1r', 'O3r', 'C1')
V = S['verdicts']
print('| seed | ' + ' | '.join(cols) + ' | S1 − G1 | S1 − S3 | S1 − S2 |')
print('|' + '---|' * (len(cols) + 4))
for s in SEEDS:
    print(f'| {s} | ' + ' | '.join(f3(T[c]['per_seed'][s]) for c in cols) + ' | '
          + ' | '.join(f'{V[k]["per_seed"][s]:+.3f}' for k in ('S1_minus_G1', 'S1_minus_S3',
                                                                'S1_minus_S2')) + ' |')

print('\n### verdict contrasts')
print('| contrast | mean ± SD | 2·SD | seeds > 0 | passes |\n|---|---|---|---|---|')
for k in ('S1_minus_G1', 'S1_minus_S3', 'S1_minus_S2'):
    b = V[k]
    print(f'| {k.replace("_minus_", " − ")} | {pm(b)} | {b["two_sd"]:.3f} | {b["pos"]}/8 | '
          f'{b["passes"]} |')
print('gap', f3(V['S1_O3r_gap']), '| rescues', V['rescues'], '| firing_helps', V['firing_helps'],
      '| closes', V['closes_gap'], '| no_collapse', V['no_collapse_S1'],
      '| manipulation_ok', V['manipulation_ok'], '| saturation_ok', V['saturation_ok'],
      '| validity_ok', V['validity_ok'])
print('validity', S['validity'])
print('masking', {k: v for k, v in S['masking'].items() if k != 'per_run'},
      'start==O_start', S['start_matches_O_start'], 'silent', S['silent'])

print('\n### manipulation (error trials among 5000–5999; fewer than 20 -> the last 20)')
M = S['manipulation']; W = S['window']
print('| seed | S1 error trials used | S1 target spikes / window | S1 rival spikes, last 1000 | '
      'S2 error trials used | S2 motor spikes / window |\n|---|---|---|---|---|---|')
for s in SEEDS:
    a, b = W['S1'][str(s)], W['S2'][str(s)]
    print(f'| {s} | {a["manip_n"]} ({a["manip_rule"]}) | {f1(a["target_spikes_manip"])} | '
          f'{f1(a["rival_spikes_last1000"])} | {b["manip_n"]} ({b["manip_rule"]}) | '
          f'{f1(b["motor_spikes_manip"])} |')
print(f'S1 pass {M["S1_pass"]} ({M["S1_n_ok"]}/8 >= {M["threshold_S1"]}); S2 pass {M["S2_pass"]}')

print('\n### saturation: R→M entries at the bounds at the end (fractions; E / I presynaptic)')
SAT = S['saturation']['per_condition']
print('| seed | S1 at w_max | S1 at w_min | S2 at w_max | S2 at w_min | S3 at w_max | S3 at w_min |'
      '\n|---|---|---|---|---|---|---|')
for s in SEEDS:
    cells = []
    for c in CONDS:
        v = SAT[c]['per_seed'][str(s)]
        cells += [f'{v["E"]:.3f} / {v["I"]:.3f}', f'{v["E_min"]:.3f} / {v["I_min"]:.3f}']
    print(f'| {s} | ' + ' | '.join(cells) + ' |')
print(f'S1 pass {S["saturation"]["S1_pass"]} (threshold {S["saturation"]["threshold"]}); '
      + '; '.join(f'{c} max E {SAT[c]["max_E"]:.3f} max I {SAT[c]["max_I"]:.3f}' for c in CONDS))
print('mean R→M weight start → end (E / I):')
for c in CONDS:
    R = [W[c][str(s)] for s in SEEDS]
    e0 = np.mean([r['bounds_start']['E']['mean'] for r in R]); e1 = np.mean([r['bounds_end']['E']['mean'] for r in R])
    i0 = np.mean([r['bounds_start']['I']['mean'] for r in R]); i1 = np.mean([r['bounds_end']['I']['mean'] for r in R])
    print(f'  {c}: E {e0:.3f} → {e1:.3f}; I {i0:.3f} → {i1:.3f}')

print('\n### error trials per 1000-trial block, mean over seeds [min, max]')
print('| condition | ' + ' | '.join(f'{k}–{k + 999}' for k in range(0, 6000, 1000)) + ' | total |')
print('|---|' + '---|' * 7)
for c in CONDS:
    B = np.array([W[c][str(s)]['error_by_1000'] for s in SEEDS])
    tot = B.sum(1)
    print(f'| {c} | ' + ' | '.join(f'{B[:, k].mean():.0f} [{B[:, k].min()}, {B[:, k].max()}]'
                                   for k in range(B.shape[1])) +
          f' | {tot.mean():.0f} [{tot.min()}, {tot.max()}] |')

print('\n### window and eligibility, last 1000 trials (means over seeds)')
print('| condition | target spikes / window | rival spikes | reservoir spikes | eligibility onto '
      'wrong group at W start | eligibility onto target, window start → end |'
      '\n|---|---|---|---|---|---|')
for c in CONDS:
    R = [W[c][str(s)] for s in SEEDS]
    m = lambda k: float(np.mean([r[k] for r in R if r[k] is not None]))
    print(f'| {c} | {m("target_spikes_last1000"):.1f} | {m("rival_spikes_last1000"):.1f} | '
          f'{m("reservoir_spikes_last1000"):.1f} | {m("elig_w_last1000"):.2f} | '
          f'{m("elig_t0_last1000"):.2f} → {m("elig_t1_last1000"):.2f} |')

print('\n### carry-over: next decision = this trial\'s reward target (means over seeds)')
print('| condition | after an error | after a correct trial | last 1000: after error | after '
      'correct |\n|---|---|---|---|---|')
for c in CONDS:
    R = [W[c][str(s)]['carryover'] for s in SEEDS]
    m = lambda k: float(np.mean([r[k] for r in R if r[k] is not None]))
    print(f'| {c} | {m("after_error"):.3f} | {m("after_correct"):.3f} | '
          f'{m("after_error_last1000"):.3f} | {m("after_correct_last1000"):.3f} |')

print('\n### drive change by phase, last 1000 trials (mean per trial over seeds; sum dW E − I)')
print('| condition | trials | onto | W phase | T phase | rest | next presentation | total |'
      '\n|---|---|---|---|---|---|---|---|')
for c in CONDS:
    for name, lab, onto in (('error_onto_action', 'error', 'chosen (wrong) group'),
                            ('error_onto_target', 'error', 'target group'),
                            ('correct_onto_action', 'correct', 'chosen (right) group')):
        R = [W[c][str(s)]['phases_last1000'][name] for s in SEEDS]
        vals = [float(np.mean([r[q] for r in R if r[q] is not None])) for q in PH]
        print(f'| {c} | {lab} | {onto} | ' + ' | '.join(f'{v:+.3f}' for v in vals) +
              f' | {sum(vals):+.3f} |')

print('\n### reported contrasts (not verdicts)')
print('| contrast | mean ± SD | d > 0 | d < 0 |\n|---|---|---|---|')
for k, b in S['post_hoc'].items():
    print(f'| {k.replace("_minus_", " − ")} | {pm(b)} | {b["pos"]}/8 | {b["neg"]}/8 |')

print('\n### winners (g0 / g1 / g2), last 1000')
print('| seed | S1 det | S2 det | S3 det | C1 det (ref) |\n|---|---|---|---|---|')
for s in SEEDS:
    C = S['collapse']
    print(f'| {s} | ' + ' | '.join(j(C[c]['per_seed'][str(s)]) for c in ('S1', 'S2', 'S3', 'C1'))
          + ' |')
for c in ('S1', 'S2', 'S3', 'C1'):
    print(f'{c} no collapse: {S["collapse"][c]["n_ok"]}/8')
print('G1 winner counts over all 6000 trials (only these were logged):',
      S['G1_winner_counts_all6000'])

print('\n### runtime')
R = S['runtime']
for c in CONDS:
    r = R[c]
    print(f'{c}: train {r["train_mean"]:.0f} s [{min(r["train_s"]):.0f}, {max(r["train_s"]):.0f}]; '
          f'{r["ms_per_trial_mean"]:.1f} ms per training trial; error fraction '
          f'{np.mean(r["error_frac"]):.3f}')
print('G1 (ref) train mean', round(R['G1_ref_train_mean']), '| C1 (ref) train mean',
      round(R['C1_ref_train_mean']))
for k in ('S2_over_S1_train', 'S3_over_S1_train'):
    print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in R[k].items()
              if kk != 'per_seed'})
print('wall total', round(R['wall_total_s']), 's')
