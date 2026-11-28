"""
carryover_variants.py - read-only measurement (no training run, no accuracy), done after
check 6 of test_corrective_credit.py found that the registered window (30 error steps, 60
window steps, 30 plain steps) carries over into the next decision.

On the trial-0 network of each seed (0-7), for consecutive stimulus pairs from a fixed
stream: copy the network, run trial i with a variant's corrective window (error trials only;
pairs whose trial i is not an error are skipped), then present stimulus i+1 and record the
decision and the motor spikes in its first 25 steps. The paired reference is G1's plain
settle (the same copy, the same torch noise seed). Each copy starts from the trial-0
network, so nothing accumulates across pairs.

Variants (err / window / tail, tail kind):
  V0  30 / 60 / 30 plain      (registered)
  V1  30 / 60 / 30 silenced   (all motor groups -24 in the tail)
  V2   0 / 60 / 60 plain
  V3   0 / 60 / 60 silenced
  V4  30 / 30 / 60 silenced
  W8, W2   30 / 60 / 30 plain, rivals at -8 / -2 instead of -24
  Wwta     30 / 60 / 30 plain, rivals not silenced; present()'s WTA inhibition in the window
  Wnone    30 / 60 / 30 plain, rivals neither silenced nor inhibited
  W8R120, W8R240, W2R120   W8 / W2 plus 120 or 240 extra plain steps after the tail; their
           reference is G1's plain settle plus the same number of extra steps
  S8R240   the sham of W8R240: all three groups at -8 in the window (nothing fires)
Every variant (except the R ones) is 120 settle steps, so the trial stays 240 steps.

    python carryover_variants.py   -> carryover_variants.json
"""
import copy, json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corrective_credit as cc  # noqa: E402
from test_corrective_credit import saved, stream  # noqa: E402

# (err, window, tail, tail kind, rival mode, silence current)
VARIANTS = {'V0': (30, 60, 30, 'plain', 'silence', 24.0), 'V1': (30, 60, 30, 'silence', 'silence', 24.0),
            'V2': (0, 60, 60, 'plain', 'silence', 24.0), 'V3': (0, 60, 60, 'silence', 'silence', 24.0),
            'V4': (30, 30, 60, 'silence', 'silence', 24.0),
            'W8': (30, 60, 30, 'plain', 'silence', 8.0), 'W2': (30, 60, 30, 'plain', 'silence', 2.0),
            'Wwta': (30, 60, 30, 'plain', 'wta', 24.0), 'Wnone': (30, 60, 30, 'plain', 'none', 24.0),
            'W8R120': (30, 60, 30, 'plain', 'silence', 8.0, 120),
            'W8R240': (30, 60, 30, 'plain', 'silence', 8.0, 240),
            'W2R120': (30, 60, 30, 'plain', 'silence', 2.0, 120),
            'S8R240': (30, 60, 30, 'plain', 'silence', 8.0, 240, 'sham')}
REC = lambda v: VARIANTS[v][6] if len(VARIANTS[v]) > 6 else 0
ONLY = [a for a in sys.argv[1:]] or list(VARIANTS)
N_PAIRS = 40


def run_pair(base, x, k, x2, seed_i, variant, rec=0):
    """variant None: G1's plain settle followed by `rec` extra plain steps (the reference
    for a variant with `rec` recovery steps, so both use the same number of steps)."""
    lp = copy.deepcopy(base)
    if variant is None:
        lp.mode = 'off'
    else:
        e, w, t, kind, rm, sil = VARIANTS[variant][:6]
        mode = VARIANTS[variant][7] if len(VARIANTS[variant]) > 7 else 'drive'
        lp.mode, lp.err_steps, lp.window_steps, lp.tail_steps, lp.tail_mode = mode, e, w, t, kind
        lp.rival_mode, lp.silence, lp.recover_steps = rm, sil, REC(variant)
    lp.log = cc.new_log()
    torch.manual_seed(seed_i)
    r = lp.trial(x, k, reward_target=k)
    if variant is None:
        for _ in range(rec):
            lp.brain.step(dt=lp.dt)
    r['wspk'] = lp.log['wspk'][0]
    early = np.zeros(3)
    orig, cnt = lp.brain.step, [0]

    def step(I=None, *a, **kw):
        o = orig(I, *a, **kw)
        if cnt[0] < 25:
            early[:] += o[0][lp._o0:lp._o1].detach().to('cpu').numpy().reshape(3, -1).sum(1)
        cnt[0] += 1
        return o
    lp.brain.step = step
    choice, counts = lp.present(x2)
    return r, dict(early=early.tolist(), choice=int(choice), counts=np.asarray(counts).tolist())


def main():
    torch.set_num_threads(1)
    rows = {v: [] for v in ONLY}
    for seed in range(8):
        loop0, W0 = saved(seed)
        base = cc.setup(loop0, W0, 'C1', seed)
        tr = stream(N_PAIRS + 1, 100 + seed)
        for i in range(N_PAIRS):
            (x, k), (x2, k2) = tr[i], tr[i + 1]
            si = 1000 * seed + i
            r0, plain0 = run_pair(base, x, k, x2, si, None)
            if r0['rewarded']:
                continue
            refs = {0: plain0}
            for v in ONLY:
                if REC(v) not in refs:
                    refs[REC(v)] = run_pair(base, x, k, x2, si, None, REC(v))[1]
                plain = refs[REC(v)]
                r, nxt = run_pair(base, x, k, x2, si, v)
                assert r['window']
                rows[v].append(dict(seed=seed, i=i, prev_target=int(k), next_class=int(k2),
                                    var=nxt, plain=plain, wspk=r['wspk']))
    out = {}
    for v, R in rows.items():
        t = [r['prev_target'] for r in R]
        out[v] = dict(
            steps=VARIANTS[v], n_pairs=len(R),
            next_is_prev_target=float(np.mean([r['var']['choice'] == r['prev_target'] for r in R])),
            next_is_prev_target_plain=float(np.mean([r['plain']['choice'] == r['prev_target'] for r in R])),
            next_choice_differs=float(np.mean([r['var']['choice'] != r['plain']['choice'] for r in R])),
            next_correct=float(np.mean([r['var']['choice'] == r['next_class'] for r in R])),
            next_correct_plain=float(np.mean([r['plain']['choice'] == r['next_class'] for r in R])),
            early_prev_target_spikes=float(np.mean([r['var']['early'][r['prev_target']] for r in R])),
            early_prev_target_spikes_plain=float(np.mean([r['plain']['early'][r['prev_target']] for r in R])),
            early_motor_spikes=float(np.mean([sum(r['var']['early']) for r in R])),
            early_motor_spikes_plain=float(np.mean([sum(r['plain']['early']) for r in R])),
            window_target_spikes=float(np.mean([r['wspk'][r['prev_target']] for r in R])),
            window_rival_spikes=float(np.mean([sum(r['wspk']) - r['wspk'][r['prev_target']] for r in R])))
        o = out[v]
        print(f'{v} {VARIANTS[v]}: n {o["n_pairs"]}; next = prev target {o["next_is_prev_target"]:.3f} '
              f'(plain {o["next_is_prev_target_plain"]:.3f}); next differs from plain '
              f'{o["next_choice_differs"]:.3f}; next correct {o["next_correct"]:.3f} (plain '
              f'{o["next_correct_plain"]:.3f}); early spikes prev target '
              f'{o["early_prev_target_spikes"]:.1f} (plain {o["early_prev_target_spikes_plain"]:.1f}), '
              f'all motor {o["early_motor_spikes"]:.1f} (plain {o["early_motor_spikes_plain"]:.1f}); '
              f'window target {o["window_target_spikes"]:.1f} rivals {o["window_rival_spikes"]:.1f}',
              flush=True)
    path = os.path.join(HERE, 'carryover_variants.json')
    old = json.load(open(path)) if os.path.exists(path) else dict(summary={}, rows={})
    old['summary'].update(out); old['rows'].update(rows)
    json.dump(old, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main()
