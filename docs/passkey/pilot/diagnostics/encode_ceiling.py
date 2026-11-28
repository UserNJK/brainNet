"""Can the key be decoded from the lobe's spikes WHILE the key chunk is presented?
Varies presentation length and membrane noise. FROZEN lobe, n_res 300."""
import os, sys, json, time, dataclasses, contextlib, io
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', 'experiments'))   # run_passkey.py, lobe.py
torch.set_num_threads(1)
with contextlib.redirect_stdout(io.StringIO()):
    import run_passkey as rp
    from lobe import Lobe, LobeConfig, VARIANTS
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
D = dict(np.load(os.path.join(OUT, 'episodes.npz')))
y = D['keys']; sp = {k: D[f'split_{k}'] for k in ('train', 'val', 'test')}
idx = np.r_[sp['train'][:120], sp['val'][:40], sp['test'][:80]]
for steps, noise in [(40, 1.5), (200, 1.5), (40, 0.3), (200, 0.3)]:
    cfg = LobeConfig(n_channels=64, n_res=300, noise_std=noise, write_steps=steps, **VARIANTS['FROZEN'])
    with contextlib.redirect_stdout(io.StringIO()):
        tmpl = Lobe(cfg, D['mu'], D['sd'])
    t = time.time(); R = {}; S = {}
    for e in idx:
        lobe = tmpl._copy(); torch.manual_seed(int(e))
        I = lobe.encode(D['z_key'][e])
        c = lobe._run(I, steps, record=True).numpy()
        R[e], S[e] = c[cfg.n_sensory:], c[:cfg.n_sensory]
    def probe(M):
        X = lambda ids: np.array([M[i] for i in ids])
        tr, va, te = sp['train'][:120], sp['val'][:40], sp['test'][:80]
        return rp.ridge_probe(X(tr), y[tr], X(va), y[va], X(te), y[te], 10)[0]
    mean_res = np.mean([R[e].mean() for e in idx]) / (steps * cfg.dt)
    print(f"write {steps*cfg.dt*1000:5.0f} ms, noise {noise}: key from RESERVOIR counts {probe(R):.2f} | "
          f"from SENSORY counts {probe(S):.2f} | reservoir {mean_res:.1f} Hz, "
          f"{np.mean([R[e].mean() for e in idx]):.2f} spikes/neuron | {time.time()-t:.0f}s", flush=True)
