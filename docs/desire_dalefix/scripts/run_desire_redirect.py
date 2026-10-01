"""
Run src/run_desire_study.run() from a given source tree, with its output
redirected (DOCS / FIGS monkeypatched) so docs/desire_study.json is never touched.
Also dumps the per-seed values (run() only writes mean/sd) to per_seed.json.

usage: python run_desire_redirect.py <src_dir> <out_dir>
"""
import os, sys, json, time
src_dir, out_dir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, src_dir)
import run_desire_study as rds           # NOTE: import-time makedirs hits <src_dir>/../docs/desire_figs

assert os.path.abspath(rds.__file__).startswith(src_dir), rds.__file__
import core
print("core loaded from", core.__file__, "| sign is property:",
      isinstance(getattr(core.NeuronPopulation, 'sign', None), property), flush=True)

rds.DOCS = out_dir
rds.FIGS = os.path.join(out_dir, 'figs')
os.makedirs(rds.FIGS, exist_ok=True)

_orig_figs = rds.make_figures
def _figs_and_dump(per, agg):
    with open(os.path.join(out_dir, 'per_seed.json'), 'w') as f:
        json.dump({'seeds': rds.SEEDS, 'N': rds.N, 'per': per}, f, indent=1)
    print("wrote per_seed.json", flush=True)
    _orig_figs(per, agg)
rds.make_figures = _figs_and_dump

t0 = time.time()
rds.run()
print(f"WRAPPER DONE in {time.time()-t0:.1f}s", flush=True)
