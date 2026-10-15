"""
min_weight_margin.py -- how far from the step-0 effects are the freshly built networks?

Added after the audit of the step-0 report. It does NOT simulate any trial: for every session of the eight
result files it calls pattern_battery.run_session, intercepts build_pattern_net, reads the built network and
stops. It records, per session (96 sessions: 8 files x conditions x seeds; the HEAD and v1 probe harnesses
build the same network):

  * min_w_existing / n_below_prune_threshold : the smallest weight among existing synapses and how many are
        below prune_threshold (0.005).  The step-0 sweep of a fixed-structure arm also calls synapses.prune()
        (prune_every = max(1, 10**9 // 10**9) = 1), which would remove any synapse with W < prune_threshold.
        With no spike at step 0 no weight has moved from its built value, so this is the margin for that route.
  * v_max_at_build / v_thresh / gap_to_threshold_mv : the highest initial membrane potential of any neuron and
        its distance to the spike threshold.  (The nominal distance V_rest -> V_thresh is 15 mV; the realised
        distance of the closest of ~150 neurons is smaller because the initial V is V_rest + N(0, 2 mV).)
  * norepinephrine / acetylcholine / enable_exp / noise_std / noise_sqrt_dt / dt : the conditions the margins
        hold under.  core.py:765 lowers the effective threshold by 3 mV per unit of (norepinephrine - 1) and the
        noise term is scaled by norepinephrine, so the margin statement holds at norepinephrine = 1.0 (the
        default; the pattern studies never change it).

Usage:
  PYTHONIOENCODING=utf-8 D:/Projects/itsAlive/env/python.exe -I min_weight_margin.py \
      --src <scratch>/step0/pristine/src --docs D:/Projects/itsAlive/ohToBeAlive/docs --out min_weight_margin.json
"""
from __future__ import annotations
import argparse, json, os, sys


class Done(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='pristine `git archive HEAD src` copy')
    ap.add_argument('--docs', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.abspath(args.src)
    sys.path.insert(0, src)
    import torch
    torch.set_num_threads(1)
    import core                        # noqa: F401,E402
    import pattern_battery as pb       # noqa: E402
    assert os.path.dirname(os.path.abspath(pb.__file__)) == src, pb.__file__
    sys.path.insert(0, here)
    from check_step0 import build_specs, spec_name   # noqa: E402

    rows = []
    orig = pb.build_pattern_net
    for sp in build_specs(args.docs):
        td = pb.task_def(sp['task'], sp['shape_variant'])
        res = {}

        def build(*a, **k):
            brain, L = orig(*a, **k)
            syn, p, mod = brain.synapses, brain.params, brain.modulator
            m = syn.mask.detach()
            w = syn.W.detach()[m]
            v = brain.population.V.detach()
            res.update(n_synapses=int(m.sum().item()), min_w_existing=float(w.min().item()),
                       prune_threshold=float(p.prune_threshold),
                       n_below_prune_threshold=int((w < p.prune_threshold).sum().item()),
                       v_max_at_build=float(v.max().item()), v_mean_at_build=float(v.mean().item()),
                       v_thresh=float(p.V_thresh), v_rest=float(p.V_rest),
                       gap_to_threshold_mv=float(p.V_thresh - v.max().item()),
                       norepinephrine=float(mod.norepinephrine), acetylcholine=float(mod.acetylcholine),
                       enable_exp=bool(p.enable_exp), noise_std=float(p.noise_std),
                       noise_sqrt_dt=bool(p.noise_sqrt_dt), seek_interval=int(p.seek_interval),
                       prune_interval=int(p.prune_interval), seek_corr_threshold=float(p.seek_corr_threshold))
            raise Done()
        pb.build_pattern_net = build
        try:
            pb.run_session(sp['condition'], seed=sp['seed'], device=torch.device('cpu'), verbose=False,
                           taskdef=td, progress=lambda k, s: None, **sp['kw'])
        except Done:
            pass
        finally:
            pb.build_pattern_net = orig
        res.update(session=spec_name(sp), key=sp['key'], condition=sp['condition'], seed=sp['seed'],
                   structure='grown' if sp['kw']['grow'] else 'fixed')
        rows.append(res)
        print(res['session'], res['n_synapses'], f"min_w={res['min_w_existing']:.4f}",
              f"gap={res['gap_to_threshold_mv']:.2f}mV", flush=True)

    fixed = [r for r in rows if r['structure'] == 'fixed']
    summ = dict(
        n_sessions=len(rows), n_fixed=len(fixed),
        fixed_min_w_existing=min(r['min_w_existing'] for r in fixed),
        fixed_total_below_prune_threshold=sum(r['n_below_prune_threshold'] for r in fixed),
        all_min_w_existing=min(r['min_w_existing'] for r in rows),
        all_total_below_prune_threshold=sum(r['n_below_prune_threshold'] for r in rows),
        min_gap_to_threshold_mv=min(r['gap_to_threshold_mv'] for r in rows),
        max_v_at_build_mv=max(r['v_max_at_build'] for r in rows),
        norepinephrine_values=sorted({r['norepinephrine'] for r in rows}),
        acetylcholine_values=sorted({r['acetylcholine'] for r in rows}),
        enable_exp_values=sorted({r['enable_exp'] for r in rows}),
        noise_std_values=sorted({r['noise_std'] for r in rows}),
        noise_sqrt_dt_values=sorted({r['noise_sqrt_dt'] for r in rows}),
        v_thresh_values=sorted({r['v_thresh'] for r in rows}))
    with open(args.out, 'w') as f:
        json.dump(dict(note=__doc__.strip().splitlines()[0], summary=summ, sessions=rows), f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
