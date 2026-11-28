"""Vocab-mixture readout on ORACLE, VALIDATION split only."""
import os, sys, json, time, types, contextlib, io
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', '..', 'experiments'))   # run_passkey.py, lobe.py
with contextlib.redirect_stdout(io.StringIO()):
    import run_passkey as rp
OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
D = dict(np.load(os.path.join(OUT, 'episodes.npz')))
probes = json.load(open(os.path.join(OUT, 'prepare.json')))['probes']
split = {k: D[f'split_{k}'] for k in ('train', 'val', 'test')}
y = D['keys']; dev = torch.device('cuda')
tok, model = rp.load_gpt2(dev)
q_emb = model.transformer.wte(torch.as_tensor(D['query_ids'], device=dev))[None]
for name in ['ORACLE', 'NOMEM']:
    F = np.load(os.path.join(OUT, f'features_{name}.npz'))['feats']
    Xs = {s: F[split[s]].reshape(-1, F.shape[-1]) for s in ('train', 'val')}
    ys = {s: np.repeat(y[split[s]], len(probes)) for s in ('train', 'val')}
    mu, sd = Xs['train'].mean(0), Xs['train'].std(0) + 1e-6
    Xt = {s: torch.as_tensor((Xs[s] - mu) / sd, dtype=torch.float32, device=dev) for s in Xs}
    val_b = [(Xt['val'][i:i + 256], ys['val'][i:i + 256]) for i in range(0, len(ys['val']), 256)]
    for lr, m in [(1e-3, 4), (3e-3, 4)]:
        torch.manual_seed(0)
        a = types.SimpleNamespace(lr=lr, wd=1e-2, batch=128, epochs=150, patience=15, seed=0)
        net = rp.VocabMemTokens(F.shape[-1], m, model.transformer.wte, 64).to(dev)
        t = time.time()
        fit = rp._fit_readout(model, q_emb, D['key_tok'], lambda idx, rng: (Xt['train'][torch.as_tensor(idx, device=dev)], ys['train'][idx]),
                              len(ys['train']), val_b, a, dev, net)
        top1, keyacc = rp._score(model, q_emb, D['key_tok'], net, Xt['val'], ys['val'], dev)
        print(f"vocab {name} lr {lr:g} m {m}: VAL key-acc {keyacc:.3f} top1 {top1:.3f} | val loss {fit['best_val_loss']:.3f} | epochs {fit['epochs']} | {time.time()-t:.0f}s", flush=True)
