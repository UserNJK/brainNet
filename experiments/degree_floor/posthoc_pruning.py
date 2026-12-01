"""
posthoc_pruning.py — post hoc (not in PLAN.md): does protected pruning bind?

V6 failed: no FLOOR-CAP-NOPROTECT network ever recorded fewer than 7450
synapses. Synapse counts are sampled after a growth sweep, and top-ups refill
any neuron that pruning took below 50 at the next sweep, so the samples cannot
show whether protection mattered. This measures it directly: it reruns seeds
0-7 of GROWN-FLOOR-CAP and FLOOR-CAP-NOPROTECT on the batched GPU engine with the
study's settings and counts, at every pruning pass, the synapses that are below
the prune threshold and the ones the floor protects from removal.

    python experiments/degree_floor/posthoc_pruning.py   # ~1 min on the GPU

Writes posthoc_pruning.json next to this file.
"""
from __future__ import annotations
import os, io, json, contextlib
import torch
from bioneuron import pattern_battery as pb, pattern_gpu as pg

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = list(range(8))
# the runner's settings for these arms (experiments/degree_floor/run_all.sh)
KW = dict(N=150, n_trials=600, taskdef=pb.task_def('rowcount'), neuromod_lr=0.005,
          n_test_blocks=10, probes_per_noise=20, group_size=20, exemplar_reps=10,
          grow=True, degree_mode='floor', max_out_degree=50)
ARMS = {'GROWN-FLOOR-CAP': {'floor_protects_pruning': True},
        'FLOOR-CAP-NOPROTECT': {'floor_protects_pruning': False}}


def main():
    orig = pg._floor_protected_dense
    out = {}
    for arm, extra in ARMS.items():
        acc = dict(below_threshold=0, protected=0)

        def counted(W, mask, dead, min_out):
            prot = orig(W, mask, dead, min_out)
            acc['below_threshold'] += int(dead.sum())
            acc['protected'] += int((prot & dead).sum())
            return prot

        pg._floor_protected_dense = counted
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                recs, eng = pg.run_sessions_batched([('LEARN', s) for s in SEEDS],
                                                    device='cuda', return_engine=True,
                                                    **KW, **extra)
        finally:
            pg._floor_protected_dense = orig
        # live synapses below the prune threshold at the end, per network
        weak, live = [], []
        for slot in range(len(SEEDS)):
            W, M = eng.dense_W(slot), eng.dense_mask(slot)
            live.append(int(M.sum()))
            weak.append(int(((W < eng.p.prune_threshold) & M).sum()))
        out[arm] = dict(
            seeds=SEEDS,
            acc=[r['final_test']['0.00'] for r in recs],
            topped_up_per_network=eng.cone.synapses_topped_up / len(SEEDS),
            protected_from_pruning_per_network=acc['protected'] / len(SEEDS),
            below_threshold_seen_by_protected_prune_per_network=acc['below_threshold'] / len(SEEDS),
            end_live=live, end_below_prune_threshold=weak)
        print(arm, json.dumps({k: v for k, v in out[arm].items() if k != 'seeds'}))
    json.dump(out, open(os.path.join(HERE, 'posthoc_pruning.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
