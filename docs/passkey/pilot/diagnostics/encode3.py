"""Distance-0 check with 2000 episodes (1200 train / 400 val / 400 test): is the key in the
lobe's spikes during the key, and in a READ right after it? usage: encode3.py CONFIG"""
import os, sys, time, dataclasses, contextlib, io
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', 'experiments'))   # run_passkey.py, lobe.py
torch.set_num_threads(1)
with contextlib.redirect_stdout(io.StringIO()):
    import run_passkey as rp
    from lobe import Lobe, LobeConfig, VARIANTS, calibrate_scale, write_rate_hz
name = sys.argv[1]
CFG = {'A_FROZEN': (dict(bias=0, gain=12, write_steps=40, read_steps=40), 'FROZEN', False),
       'D_FROZEN': (dict(bias=18, gain=16, write_steps=100, read_steps=100), 'FROZEN', False),
       'D_FROZEN_cal': (dict(bias=18, gain=16, write_steps=100, read_steps=100), 'FROZEN', True),
       'D_STP_cal': (dict(bias=18, gain=16, write_steps=100, read_steps=100), 'STP', True)}[name]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'big0')
D = dict(np.load(os.path.join(OUT, 'episodes.npz')))
y = D['keys']; sp = {k: D[f'split_{k}'] for k in ('train', 'val', 'test')}
cfg = LobeConfig(n_channels=64, n_res=300, **CFG[0], **VARIANTS[CFG[1]])
t = time.time()
if CFG[2]:
    rng = np.random.default_rng(0)
    calib = [D['z_key'][i] for i in rng.choice(len(y), 10, replace=False)] + [D['z_pool'][i] for i in rng.choice(len(D['z_pool']), 20, replace=False)]
    with contextlib.redirect_stdout(io.StringIO()):
        s = calibrate_scale(cfg, calib, D['mu'], D['sd'], target_hz=20.0)
    cfg = dataclasses.replace(cfg, weight_scale=s)
with contextlib.redirect_stdout(io.StringIO()):
    tmpl = Lobe(cfg, D['mu'], D['sd'])
W, R = np.zeros((len(y), 300), np.float32), np.zeros((len(y), 300), np.float32)
for e in range(len(y)):
    lobe = tmpl._copy(); torch.manual_seed(int(e))
    W[e] = lobe._run(lobe.encode(D['z_key'][e]), cfg.write_steps, record=True).numpy()[cfg.n_sensory:]
    lobe._run(None, cfg.gap_steps)
    R[e] = lobe.read(D['z_query'])
pr = lambda M: rp.ridge_probe(M[sp['train']], y[sp['train']], M[sp['val']], y[sp['val']], M[sp['test']], y[sp['test']], 10)[0]
print(f"{name}: weight_scale {cfg.weight_scale:.2f} | during key: reservoir {pr(W):.3f} | READ at d=0: {pr(R):.3f} | "
      f"reservoir {W.mean()/(cfg.write_steps*cfg.dt):.0f} Hz write, {R.mean()/(cfg.read_steps*cfg.dt):.0f} Hz read | {time.time()-t:.0f}s", flush=True)
np.savez_compressed(os.path.join(OUT, f'enc3_{name}.npz'), W=W, R=R)
