"""
posthoc_analysis.py - POST HOC, not registered. Reads posthoc/replay_G5_s*.json and asks why a
G5 group that has stopped winning stays dead although epsilon-greedy keeps choosing it.

Over trials 5000-5999, for each motor group, on the trials where it was the chosen action:
  spikes   its decode-window spike count (what the WTA reads)
  eligE    eligibility summed over R->M synapses onto it from EXCITATORY reservoir neurons,
           at the decision (before that trial's dopamine)
  rpe      reward - EMA (EMA rebuilt exactly from the logged rewards: start 0.5, rate 0.05)
  drive    change of its net synaptic drive while that trial's gate held:
           sum dW(E pre) - sum dW(I pre)  (W stores magnitudes)
"Dead" = fewer than 100 deterministic wins in the window (always an explored choice);
"live" = the others (mostly greedy choices).
Writes posthoc/analysis.json and prints markdown.      python posthoc_analysis.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'posthoc')
L0, L1 = 5000, 6000


def ema_rpe(rewarded):
    e, out = 0.5, []
    for r in rewarded:
        rpe = float(r) - e
        out.append(rpe)
        e += 0.05 * rpe
    return np.array(out)


def main():
    res, pool = {}, {'dead': [], 'live': []}
    print('| seed | group | role | chosen (explored) | rewarded | spikes when chosen | '
          'winner spikes then | eligE | mean rpe | drive, rewarded | drive, unrewarded | '
          'net drive change |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for s in range(8):
        p = os.path.join(P, f'replay_G5_s{s}.json')
        if not os.path.exists(p):
            continue
        R = json.load(open(p))
        det, act, tg = (np.array(R[k]) for k in ('det', 'act', 'target'))
        xp = np.array(R['explore']).astype(bool)
        C = np.array(R['counts']); EE = np.array(R['elig_E'])
        drive = np.array(R['dW_E']) - np.array(R['dW_I'])
        rewarded = act == tg
        rpe = ema_rpe(rewarded)
        idx = np.arange(L0, L1)
        dead = [k for k in range(3) if (det[idx] == k).sum() < 100]
        winner_spikes = C[idx].max(1)
        rows = {}
        for k in range(3):
            ch = idx[act[idx] == k]
            if len(ch) == 0:
                continue
            rw, un = ch[rewarded[ch]], ch[~rewarded[ch]]
            role = 'dead' if k in dead else 'live'
            r = dict(role=role, n=int(len(ch)), n_explored=int(xp[ch].sum()), n_rew=int(len(rw)),
                     spikes=float(C[ch, k].mean()),
                     winner_spikes=float(winner_spikes[ch - L0].mean()),
                     eligE=float(EE[ch, k].mean()), rpe=float(rpe[ch].mean()),
                     drive_rew=float(drive[rw, k].mean()) if len(rw) else None,
                     drive_unrew=float(drive[un, k].mean()) if len(un) else None,
                     drive_net=float(drive[ch, k].sum()))
            rows[k] = r
            if dead:
                pool[role].append(r)
            f = lambda x: 'n/a' if x is None else f'{x:+.3f}'
            print(f'| {s} | g{k} | {role} | {r["n"]} ({r["n_explored"]}) | {r["n_rew"]} | '
                  f'{r["spikes"]:.1f} | {r["winner_spikes"]:.1f} | {r["eligE"]:.2f} | '
                  f'{r["rpe"]:+.3f} | {f(r["drive_rew"])} | {f(r["drive_unrew"])} | '
                  f'{r["drive_net"]:+.2f} |')
        res[s] = dict(match=bool(R['replay_matches_main']), dead=dead, groups=rows,
                      sign=R['sign'], seconds=R['seconds'])
    print('\nPooled over the seeds that have a dead group (mean of per-group values):')
    out = {}
    for role, G in pool.items():
        if not G:
            continue
        m = lambda key: float(np.mean([g[key] for g in G if g[key] is not None]))
        out[role] = dict(groups=len(G), **{k: m(k) for k in (
            'spikes', 'winner_spikes', 'eligE', 'rpe', 'drive_rew', 'drive_unrew', 'drive_net')},
            rewarded_fraction=float(np.mean([g['n_rew'] / g['n'] for g in G])),
            chosen=float(np.mean([g['n'] for g in G])))
        o = out[role]
        print(f'  {role}: {o["groups"]} groups; chosen {o["chosen"]:.0f}/1000; rewarded fraction '
              f'{o["rewarded_fraction"]:.3f}; spikes {o["spikes"]:.1f} (winner {o["winner_spikes"]:.1f}); '
              f'eligE {o["eligE"]:.2f}; rpe {o["rpe"]:+.3f}; drive rewarded {o["drive_rew"]:+.3f}, '
              f'unrewarded {o["drive_unrew"]:+.3f}; net {o["drive_net"]:+.2f}')
    print('replay matches main run:', {s: r['match'] for s, r in res.items()})
    json.dump(dict(window=[L0, L1], seeds=res, pooled=out),
              open(os.path.join(P, 'analysis.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
