"""Encoding check for one lobe input code: key decodability (a) from reservoir/sensory
spike counts during the key presentation, (b) from a READ right after it (distance 0).
usage: encode2.py bias gain write_steps read_steps tag"""
import os, sys, time, contextlib, io
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', 'experiments'))   # run_passkey.py, lobe.py
torch.set_num_threads(1)
with contextlib.redirect_stdout(io.StringIO()):
    import run_passkey as rp
    from lobe import Lobe, LobeConfig, VARIANTS
bias, gain, ws, rs, tag = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
D = dict(np.load(os.path.join(OUT, 'episodes.npz')))
y = D['keys']; sp = {k: D[f'split_{k}'] for k in ('train', 'val', 'test')}
tr, va, te = sp['train'][:120], sp['val'][:40], sp['test'][:80]
cfg = LobeConfig(n_channels=64, n_res=300, bias=bias, gain=gain, write_steps=ws, read_steps=rs, **VARIANTS['FROZEN'])
with contextlib.redirect_stdout(io.StringIO()):
    tmpl = Lobe(cfg, D['mu'], D['sd'])
t = time.time(); W, S, R = {}, {}, {}
for e in np.r_[tr, va, te]:
    lobe = tmpl._copy(); torch.manual_seed(int(e))
    c = lobe._run(lobe.encode(D['z_key'][e]), ws, record=True).numpy()
    W[e], S[e] = c[cfg.n_sensory:], c[:cfg.n_sensory]
    lobe._run(None, cfg.gap_steps)
    R[e] = lobe.read(D['z_query'])
def probe(M):
    X = lambda ids: np.array([M[i] for i in ids])
    return rp.ridge_probe(X(tr), y[tr], X(va), y[va], X(te), y[te], 10)[0]
hz = lambda M, steps: np.mean([M[e].mean() for e in M]) / (steps * cfg.dt)
print(f"{tag}: bias {bias:g} gain {gain:g} write {ws*cfg.dt*1000:.0f}ms read {rs*cfg.dt*1000:.0f}ms | "
      f"during key: reservoir {probe(W):.2f}, sensory {probe(S):.2f} | READ at d=0: {probe(R):.2f} | "
      f"rates: sensory {hz(S, ws):.0f} Hz, reservoir {hz(W, ws):.0f} Hz (write), {hz(R, rs):.0f} Hz (read) | {time.time()-t:.0f}s", flush=True)
