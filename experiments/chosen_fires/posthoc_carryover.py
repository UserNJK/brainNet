"""posthoc_carryover.py - POST HOC (found 2026-11-29 by the corrective-credit test's check 6).
Does a window trial's driven group win the NEXT trial's deterministic decision more often
than it otherwise does? For each condition and seed, over all window trials t:
  next  = P(det[t+1] == act[t] | window[t])
  base  = mean over those t of P(det == act[t]) over all trials (how often that group wins)
G8 (sham) is the control: same windows, no firing.
    python posthoc_carryover.py  -> posthoc_carryover.json"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
for c in ('G7', 'G8', 'G9'):
    nxt, base = [], []
    for s in range(8):
        tl = json.load(open(os.path.join(HERE, 'runs', f'T2_{c}_s{s}.json')))['train_log']
        det, act, w = np.array(tl['det']), np.array(tl['act']), np.array(tl['window'], bool)
        sel = w[:-1]
        nxt.append(float((det[1:] == act[:-1])[sel].mean()))
        rate = {g: float((det == g).mean()) for g in range(3)}
        base.append(float(np.mean([rate[g] for g in act[:-1][sel]])))
    out[c] = dict(next_per_seed=nxt, next_mean=float(np.mean(nxt)), base_per_seed=base,
                  base_mean=float(np.mean(base)))
    print(f'{c}: next decision = the window action {np.mean(nxt):.3f} '
          f'[{min(nxt):.3f}, {max(nxt):.3f}]; base rate of that group winning {np.mean(base):.3f}')
json.dump(out, open(os.path.join(HERE, 'posthoc_carryover.json'), 'w'), indent=1)
