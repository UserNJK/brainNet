"""
Count desire-pathway neurons whose transmission sign disagrees with is_inhibitory
right after desire_battery.build(), for seeds 0-4 (N=160, all three conditions).
Also hashes the sign vector of plain BrainNets so HEAD-cache vs property values
can be compared byte-for-byte.

usage: python stale_count.py <src_dir> <out_json>
"""
import os, sys, json, hashlib, contextlib, io
src_dir, out_json = os.path.abspath(sys.argv[1]), sys.argv[2]
sys.path.insert(0, src_dir)
import torch
import core, desire_battery as db
assert os.path.abspath(core.__file__).startswith(src_dir)
CPU = torch.device('cpu')

res = {'stale': {}, 'sign_sha1': {}}
for seed in range(5):
    per_cond = {}
    for cond, da in (('INTACT', 1.0), ('DA-LESION', 0.0), ('DECOUPLED', 1.0)):
        with contextlib.redirect_stdout(io.StringIO()):
            brain, cue, action, ctrl, ctrl_out = db.build(160, CPU, seed, da_gain=da)
        pop = brain.population
        groups = dict(cue=cue, ctrl=ctrl, action=action, ctrl_out=ctrl_out)
        path = cue + ctrl + action + ctrl_out
        stale = {g: int((pop.sign[ix] < 0).sum()) for g, ix in groups.items()}
        stale['pathway_total'] = int((pop.sign[path] < 0).sum())
        stale['flag_inhibitory_in_pathway'] = int(pop.is_inhibitory[path].sum())
        stale['flag_inhibitory_total'] = int(pop.is_inhibitory.sum())
        stale['transmit_inhibitory_total'] = int((pop.sign < 0).sum())
        per_cond[cond] = stale
    res['stale'][seed] = per_cond
    print(f"seed {seed}: " + "  ".join(f"{c}: {v['pathway_total']} stale "
          f"(cue {v['cue']}, ctrl {v['ctrl']}, action {v['action']}, ctrl_out {v['ctrl_out']})"
          for c, v in per_cond.items() if c == 'INTACT')
          + f" | identical across conditions: "
          f"{len({json.dumps(v, sort_keys=True) for v in per_cond.values()}) == 1}"
          + f" | flagged-inh total {per_cond['INTACT']['flag_inhibitory_total']},"
          f" transmitting-inh total {per_cond['INTACT']['transmit_inhibitory_total']}")

# sign values of fresh networks (no identity edits): must be byte-identical HEAD vs fix
for seed in range(5):
    for sparse in (False, True):
        with contextlib.redirect_stdout(io.StringIO()):
            b = core.BrainNet(N=300, params=core.NeuronParams(degree_mode='legacy_cap', sparse_synapses=sparse),
                              device=CPU, seed=seed)
        s = b.population.sign
        res['sign_sha1'][f"s{seed}_{'sparse' if sparse else 'dense'}"] = \
            f"{s.dtype}|{s.device}|" + hashlib.sha1(s.numpy().tobytes()).hexdigest()
with open(out_json, 'w') as f:
    json.dump(res, f, indent=1)
