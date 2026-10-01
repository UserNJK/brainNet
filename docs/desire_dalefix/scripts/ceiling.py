"""
Refractory-limited ceiling of the desire battery's "pursuit" count: after the
battery's 300-step warm-up, drive the 30 action neurons directly with a
saturating current for the same 100-step (60 stim + 40 post) probe window.

usage: python ceiling.py <src_dir>
"""
import sys, os, contextlib, io
sys.path.insert(0, os.path.abspath(sys.argv[1]))
import torch, desire_battery as db
for seed in range(3):
    with contextlib.redirect_stdout(io.StringIO()):
        brain, cue, action, ctrl, ctrl_out = db.build(160, torch.device('cpu'), seed)
        db._rest(brain, 300, 1e-4)
    I = torch.zeros(160); I[action] = 1.0e4
    n = sum(int(brain.step(I, dt=1e-4)[0][action].sum()) for _ in range(100))
    print(f"seed {seed}: action spikes in 100 steps under saturating drive = {n} ({n/30:.2f} per neuron)")
