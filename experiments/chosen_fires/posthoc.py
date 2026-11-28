"""posthoc.py - post hoc dead-group bookkeeping (not registered). For each condition, seed and
group, deterministic wins per 1000-trial block; a group is 'dead' in a block if it wins < 10%
of that block. A 'revival' is a group dead in some block and alive (>= 10%) in a later block.
Also pools the window trials that landed on groups dead in the last block.
    PYTHONIOENCODING=utf-8 python posthoc.py   -> prints, writes posthoc.json"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EG = os.path.normpath(os.path.join(HERE, '..', 'epsilon_greedy', 'runs'))
SEEDS, BLOCK, DEAD = range(8), 1000, 100


def load(cond, s):
    d = EG if cond in ('G5', 'G6') else os.path.join(HERE, 'runs')
    return json.load(open(os.path.join(d, f'T2_{cond}_s{s}.json')))


out = {}
for cond in ('G7', 'G8', 'G9', 'G5'):
    rev, dead_last, seeds_dead, blocks = [], 0, 0, {}
    pooled = dict(window=0, rewarded=0)
    for s in SEEDS:
        m = load(cond, s); tl = m['train_log']
        det = np.asarray(tl['det'])
        B = np.array([[int((det[b:b + BLOCK] == k).sum()) for k in range(3)]
                      for b in range(0, len(det), BLOCK)])
        blocks[s] = B.tolist()
        any_dead = False
        for k in range(3):
            d = np.flatnonzero(B[:, k] < DEAD)
            if len(d) and np.any(B[d[0] + 1:, k] >= DEAD):
                rev.append((s, k, int(d[0]), int(d[0] + 1 + np.flatnonzero(B[d[0] + 1:, k] >= DEAD)[0])))
            if B[-1, k] < DEAD:
                dead_last += 1; any_dead = True
                if 'window' in tl:
                    act = np.asarray(tl['act']); win = np.asarray(tl['window'], bool)
                    rt = np.asarray(m['reward_targets'] if m['reward_targets'] is not None
                                    else tl['target'])
                    sel = win & (act == k); sel[:len(det) - BLOCK] = False
                    pooled['window'] += int(sel.sum()); pooled['rewarded'] += int((sel & (rt == k)).sum())
        seeds_dead += any_dead
    out[cond] = dict(revivals=rev, n_revivals=len(rev), dead_groups_last_block=dead_last,
                     seeds_with_dead_group_last_block=seeds_dead, blocks=blocks,
                     pooled_last_block_windows_on_dead=pooled)
    p = pooled
    print(f'{cond}: dead groups in last block {dead_last} (seeds {seeds_dead}/8); revivals '
          f'{len(rev)} {rev}; windows on dead groups, last block {p["window"]}, rewarded '
          f'{p["rewarded"]}' + (f' ({p["rewarded"] / p["window"]:.3f})' if p['window'] else ''))
json.dump(out, open(os.path.join(HERE, 'posthoc.json'), 'w'), indent=1)
print('\nblocks of 1000, det wins g0/g1/g2, seed 5 and 4:')
for cond in ('G7', 'G8', 'G5'):
    for s in (5, 4):
        print(cond, s, out[cond]['blocks'][s])
