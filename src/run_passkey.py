"""
run_passkey.py — Design B: a BrainNet lobe as the external memory of a frozen
GPT-2 small, tested on passkey retrieval beyond GPT-2's 1024-token window.

The text is split into chunks of `--chunk` tokens. GPT-2 reads each chunk on
its own (so it can never see the passkey directly once it is chunks away) and
WRITES one vector per chunk into a memory: its layer-`--layer` hidden states,
mean-pooled over the chunk, through a FIXED random projection to `--channels`
numbers. Nothing upstream of the memory is trained — a spiking lobe passes no
gradient, so its input map is fixed, as in reservoir computing.

At the question ("What is the pass key? The pass key is") the memory is READ:
its features become `--mem-tokens` soft "memory tokens" prepended to the
question, through the one trained module (a low-rank linear map). GPT-2 stays
frozen and must then name the key.

Memories compared (all receive the same written vectors):
  FROZEN, STP, STDP, STDP_STP  spiking BrainNet lobes (lobe.VARIANTS), matched
                               to one write-window firing rate
  ESN      a rate (tanh) reservoir of the same size: matched non-spiking control
  GRU      a gated recurrent memory trained end to end: the learned reference
  ORACLE   the key chunk's own written vector: what perfect memory would give
  NOMEM    the question's vector only: chance
plus GPT-2 itself with the whole text when it fits in 1024 tokens (CEILING) and
with only its last 1024 tokens when it does not (WINDOW), measured in `prepare`.

    python src/run_passkey.py prepare  --out docs/passkey/pilot
    python src/run_passkey.py simulate --out docs/passkey/pilot --workers 4
    python src/run_passkey.py train    --out docs/passkey/pilot
    python src/run_passkey.py report   --out docs/passkey/pilot

Two measurements per memory and distance (number of distractor chunks between
the key chunk and the question): a ridge PROBE of the key from the read
features (how much of the key the memory still holds), and GPT2 accuracy
through the trained memory tokens (whether GPT-2 can use it).
"""
from __future__ import annotations
import os, sys, io, json, time, argparse, contextlib, dataclasses
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from lobe import (Lobe, LobeConfig, VARIANTS, calibrate_scale, write_rate_hz, bisect_scale,  # noqa: E402
                  bisect_scale_scan, cluster_partition)
from run_pattern_study import provenance, _atomic_json                         # noqa: E402

MODEL_ID = 'openai-community/gpt2'
WINDOW = 1024                                  # GPT-2's position-embedding limit
SPIKING = list(VARIANTS)                       # FROZEN, STP, STDP, STDP_STP
ALL_MEMORIES = SPIKING + ['ESN', 'GRU', 'ORACLE', 'NOMEM']

# The standard passkey prompt and filler (Mohtashami & Jaggi 2023, "Landmark
# Attention"), with the filler varied so no two chunks are identical.
INTRO = ("There is an important piece of information hidden inside a lot of "
         "irrelevant text. Find it and remember it.")
KEY_TMPL = " The pass key is {k}. Remember it. {k} is the pass key."
QUERY = " What is the pass key? The pass key is"
FILL = ["The grass is green.", "The sky is blue.", "The sun is yellow.",
        "Here we go.", "There and back again.", "The river runs to the sea.",
        "Birds sing in the morning.", "The road is long and quiet.",
        "Clouds drift over the hills.", "A cat sleeps by the door.",
        "The wind moves the tall trees.", "Night falls over the town."]


def _quiet():
    """BrainNet prints on construction; keep worker logs readable."""
    return contextlib.redirect_stdout(io.StringIO())


def load_gpt2(device):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    model = GPT2LMHeadModel.from_pretrained(MODEL_ID).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


# ═════════════════════════════════════════════════════════════════
#  prepare: texts, GPT-2 written vectors, ceilings
# ═════════════════════════════════════════════════════════════════

def make_text(tok, n_ep, n_keys, L, dmax, n_pool, seed):
    rng = np.random.default_rng(seed)
    key_tok = []
    for k in range(n_keys):
        ids = tok.encode(' ' + str(k))
        assert len(ids) == 1, f"key {k} is not a single GPT-2 token"
        key_tok.append(ids[0])

    def filler(n):
        out = []
        while len(out) < n:
            out += tok.encode(' ' + FILL[rng.integers(len(FILL))])
        return out[:n]

    head = tok.encode(INTRO)

    def key_chunk(k):
        ks = tok.encode(KEY_TMPL.format(k=k))
        pre = int(rng.integers(0, L - len(head) - len(ks)))   # key position varies
        t = head + filler(pre) + ks
        # also the index just after the key sentence's last token (< L by construction)
        return (t + filler(L - len(t)))[:L], len(t)

    keys = np.arange(n_ep) % n_keys
    rng.shuffle(keys)
    chunks = [key_chunk(k) for k in keys]
    return dict(keys=keys.astype(np.int64),
                key_ids=np.array([c for c, _ in chunks], np.int64),
                key_end=np.array([e for _, e in chunks], np.int64),
                pool_ids=np.array([filler(L) for _ in range(n_pool)], np.int64),
                fill_idx=rng.integers(0, n_pool, size=(n_ep, dmax)).astype(np.int64),
                query_ids=np.array(tok.encode(QUERY), np.int64),
                key_tok=np.array(key_tok, np.int64))


@torch.no_grad()
def pooled_states(model, ids, layer, device, batch=64):
    out = []
    for i in range(0, len(ids), batch):
        x = torch.as_tensor(ids[i:i + batch], device=device)
        hs = model(x, output_hidden_states=True).hidden_states[layer]
        out.append(hs.mean(1).float().cpu().numpy())
    return np.concatenate(out)


def ridge_fit(X, y, n_cls, lam):
    Y = np.eye(n_cls)[y]
    return np.linalg.solve(X.T @ X + lam * len(X) * np.eye(X.shape[1]), X.T @ Y)


def ridge_probe_ex(Xtr, ytr, Xva, yva, Xte, yte, n_cls, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """Standardise on train, choose lambda on val, refit on train+val, score test.
    Returns (test accuracy, chosen lambda, validation accuracy at that lambda).
    EVERY probe of the gate (references, take-up, u-probes, ping reads, input
    ceiling) goes through this one function, so 'fitted on train' in PLAN.md means
    this: lambda is selected on validation, the final fit also sees the validation
    episodes, and the 200 test episodes are never used for fitting or selection."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: (X - mu) / sd
    val = {l: float(np.mean(np.argmax(f(Xva) @ ridge_fit(f(Xtr), ytr, n_cls, l), 1) == yva))
           for l in lams}
    best = max(lams, key=val.get)                  # first maximum, as before
    W = ridge_fit(f(np.r_[Xtr, Xva]), np.r_[ytr, yva], n_cls, best)
    return float(np.mean(np.argmax(f(Xte) @ W, 1) == yte)), float(best), val[best]


def ridge_probe(Xtr, ytr, Xva, yva, Xte, yte, n_cls, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """Standardise on train, choose lambda on val, refit on train+val, score test."""
    return ridge_probe_ex(Xtr, ytr, Xva, yva, Xte, yte, n_cls, lams)[:2]


@torch.no_grad()
def gpt2_context_baselines(model, T, probes, test_idx, device, n_max=100):
    """CEILING: whole text when it fits in 1024 tokens; WINDOW: only the last
    1024 tokens otherwise (the key has fallen out of view)."""
    res = {}
    for d in probes:
        ok, kind = 0, None
        idx = test_idx[:n_max]
        for e in idx:
            ids = np.concatenate([T['key_ids'][e]] + [T['pool_ids'][j] for j in T['fill_idx'][e, :d]]
                                 + [T['query_ids']])
            kind = 'CEILING' if len(ids) <= WINDOW else 'WINDOW'
            x = torch.as_tensor(ids[-WINDOW:][None], device=device)
            lg = model(x).logits[0, -1]
            ok += int(int(torch.argmax(lg[torch.as_tensor(T['key_tok'], device=device)]))
                      == T['keys'][e])
        res[str(d)] = dict(kind=kind, acc=ok / len(idx), n=len(idx),
                           tokens=int(len(T['key_ids'][0]) * (d + 1) + len(T['query_ids'])))
    return res


def prepare(a):
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    tok, model = load_gpt2(dev)
    probes = sorted(int(x) for x in a.probes.split(','))
    T = make_text(tok, a.episodes, a.keys, a.chunk, max(probes), a.pool, a.seed)

    h_key = pooled_states(model, T['key_ids'], a.layer, dev)
    h_pool = pooled_states(model, T['pool_ids'], a.layer, dev)
    h_query = pooled_states(model, T['query_ids'][None], a.layer, dev)[0]
    P = (np.random.default_rng(a.seed + 1).standard_normal((a.channels, h_key.shape[1]))
         / np.sqrt(h_key.shape[1])).astype(np.float32)
    z_key, z_pool, z_query = h_key @ P.T, h_pool @ P.T, h_query @ P.T
    allz = np.r_[z_key, z_pool, z_query[None]]                 # unlabeled statistics
    mu, sd = allz.mean(0).astype(np.float32), (allz.std(0) + 1e-6).astype(np.float32)

    perm = np.random.default_rng(a.seed + 2).permutation(a.episodes)
    n_tr, n_va = int(0.6 * a.episodes), int(0.2 * a.episodes)
    split = dict(train=np.sort(perm[:n_tr]), val=np.sort(perm[n_tr:n_tr + n_va]),
                 test=np.sort(perm[n_tr + n_va:]))
    y = T['keys']
    write_acc, _ = ridge_probe(z_key[split['train']], y[split['train']],
                               z_key[split['val']], y[split['val']],
                               z_key[split['test']], y[split['test']], a.keys)
    base = gpt2_context_baselines(model, T, probes, split['test'], dev)

    np.savez_compressed(os.path.join(a.out, 'episodes.npz'),
                        z_key=z_key, z_pool=z_pool, z_query=z_query, mu=mu, sd=sd, P=P,
                        **{k: v for k, v in T.items()}, **{f'split_{k}': v for k, v in split.items()})
    meta = dict(stage='prepare', model=MODEL_ID, episodes=a.episodes, keys=a.keys,
                chunk=a.chunk, layer=a.layer, channels=a.channels, pool=a.pool,
                probes=probes, seed=a.seed, window=WINDOW,
                write_probe_acc=write_acc, gpt2_context=base,
                split_sizes={k: len(v) for k, v in split.items()},
                wall_s=time.time() - t0, provenance=provenance(sys.argv, 1))
    _atomic_json(os.path.join(a.out, 'prepare.json'), meta)
    print(f"prepared {a.episodes} episodes, keys 0-{a.keys - 1}, chunk {a.chunk} tokens, "
          f"probes {probes} in {meta['wall_s']:.0f}s")
    print(f"write path (key chunk vector, ridge probe, test): {write_acc:.3f}")
    for d, r in base.items():
        print(f"  GPT-2 {r['kind']:7s} d={d:>3s} ({r['tokens']:4d} tokens): {r['acc']:.2f}")


# ═════════════════════════════════════════════════════════════════
#  simulate: one feature tensor per memory
# ═════════════════════════════════════════════════════════════════

_G = {}


def _init_worker(cfg_dict, arrays):
    torch.set_num_threads(1)
    _G.update(arrays)
    with _quiet():
        _G['template'] = Lobe(LobeConfig(**cfg_dict), arrays['mu'], arrays['sd'])


def _episode(e):
    """Fresh lobe (same wiring), episode-specific noise: write the key chunk,
    then distractors, reading (without disturbing) at every probe distance."""
    lobe = _G['template']._copy()
    torch.manual_seed(100_003 + int(e))
    probes = list(_G['probes'])
    feats = np.zeros((len(probes), lobe.cfg.n_res), np.float32)
    W0 = lobe.weights()
    key_counts = lobe.write(_G['z_key'][e])
    fill_rates = []
    for d in range(max(probes) + 1):
        if d > 0:
            fill_rates.append(float(lobe.write(_G['z_pool'][_G['fill_idx'][e, d - 1]]).mean()))
        if d in probes:
            feats[probes.index(d)] = lobe.read(_G['z_query'])
    win_s = lobe.cfg.write_steps * lobe.cfg.dt
    diag = dict(key_rate_hz=float(key_counts.mean()) / win_s,
                fill_rate_hz=(float(np.mean(fill_rates)) / win_s) if fill_rates else None,
                read_rate_hz=float(feats.mean()) / (lobe.cfg.read_steps * lobe.cfg.dt),
                dW_abs=float((lobe.weights() - W0).abs().sum()),
                stp_u_mean=float(lobe.brain.synapses.stp_u.mean()))
    return int(e), feats, diag


def _esn_features(z_key, z_pool, fill_idx, z_query, mu, sd, probes, n_res, seed,
                  leak=0.3, rho=0.95, k_in=12, k_res=10, in_scale=0.5):
    """A rate reservoir matched in size and input code: x <- (1-a)x + a tanh(Wx + U u)."""
    rng = np.random.default_rng(seed)
    K = len(mu)
    U = (rng.random((n_res, 2 * K)) < k_in / (2 * K)) * rng.standard_normal((n_res, 2 * K)) * in_scale
    W = (rng.random((n_res, n_res)) < k_res / n_res) * rng.standard_normal((n_res, n_res))
    W *= rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-9)

    def code(z):
        x = (z - mu) / sd
        return np.r_[np.maximum(x, 0), np.maximum(-x, 0)]

    E = len(z_key)
    feats = np.zeros((E, len(probes), n_res), np.float32)
    q = code(z_query)
    for e in range(E):
        x = np.zeros(n_res)
        x = (1 - leak) * x + leak * np.tanh(W @ x + U @ code(z_key[e]))
        for d in range(max(probes) + 1):
            if d > 0:
                x = (1 - leak) * x + leak * np.tanh(W @ x + U @ code(z_pool[fill_idx[e, d - 1]]))
            if d in probes:
                feats[e, probes.index(d)] = (1 - leak) * x + leak * np.tanh(W @ x + U @ q)
    return feats


def simulate(a):
    torch.set_num_threads(1)                       # calibration runs here; see gate()
    D = dict(np.load(os.path.join(a.out, 'episodes.npz')))
    meta_p = json.load(open(os.path.join(a.out, 'prepare.json')))
    probes = meta_p['probes']
    E = len(D['keys'])
    variants = [v.strip() for v in a.variants.split(',') if v.strip()]
    for v in variants:
        path = os.path.join(a.out, f'features_{v}.npz')
        if os.path.exists(path) and not a.force:
            print(f"{v}: {path} exists, skipping (use --force to redo)")
            continue
        t0 = time.time()
        info = dict(variant=v)
        if v in SPIKING:
            cfg = LobeConfig(n_channels=meta_p['channels'], n_res=a.n_res, seed=a.lobe_seed,
                             ping=a.ping, **VARIANTS[v])
            rng = np.random.default_rng(0)
            calib = ([D['z_key'][i] for i in rng.choice(E, 10, replace=False)]
                     + [D['z_pool'][i] for i in rng.choice(len(D['z_pool']), 20, replace=False)])
            torch.manual_seed(0)
            with _quiet():
                scale = calibrate_scale(cfg, calib, D['mu'], D['sd'], target_hz=a.target_hz)
                cfg = dataclasses.replace(cfg, weight_scale=scale)
                info['calibrated_rate_hz'] = write_rate_hz(cfg, calib, D['mu'], D['sd'])
            info['weight_scale'] = scale
            info['lobe'] = dataclasses.asdict(cfg)
            print(f"{v}: weight_scale {scale:.3f} -> write rate {info['calibrated_rate_hz']:.1f} Hz "
                  f"(target {a.target_hz}); simulating {E} episodes on {a.workers} workers")
            arrays = dict(z_key=D['z_key'], z_pool=D['z_pool'], fill_idx=D['fill_idx'],
                          z_query=D['z_query'], mu=D['mu'], sd=D['sd'], probes=probes)
            feats = np.zeros((E, len(probes), a.n_res), np.float32)
            diags = [None] * E
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(a.workers, initializer=_init_worker,
                                              initargs=(dataclasses.asdict(cfg), arrays)) as pool:
                for i, (e, f, dg) in enumerate(pool.imap_unordered(_episode, range(E), chunksize=4)):
                    feats[e], diags[e] = f, dg
                    if (i + 1) % max(1, E // 10) == 0:
                        el = time.time() - t0
                        print(f"  {v}: {i + 1}/{E} episodes, {el / 60:.1f} min, "
                              f"ETA {el / (i + 1) * (E - i - 1) / 60:.1f} min", flush=True)
            info['diag_mean'] = {k: float(np.mean([d[k] for d in diags if d[k] is not None]))
                                 for k in diags[0] if any(d[k] is not None for d in diags)}
        elif v == 'ESN' or v.startswith('ESN_'):
            # ESN_<leak>: the leak per chunk sets the rate reservoir's memory
            # timescale, a free choice, so it is swept rather than fixed (0.3 default)
            leak = float(v.split('_', 1)[1]) if '_' in v else 0.3
            info['leak'] = leak
            feats = _esn_features(D['z_key'], D['z_pool'], D['fill_idx'], D['z_query'],
                                  D['mu'], D['sd'], probes, a.n_res, a.lobe_seed,
                                  leak=leak).astype(np.float32)
        elif v == 'ORACLE':
            z = (D['z_key'] - D['mu']) / D['sd']
            feats = np.repeat(z[:, None, :], len(probes), 1).astype(np.float32)
        elif v == 'NOMEM':
            z = (D['z_query'] - D['mu']) / D['sd']
            feats = np.broadcast_to(z, (E, len(probes), len(z))).astype(np.float32).copy()
        elif v == 'GRU':
            print("GRU has no fixed features: it is trained end to end in `train`")
            continue
        else:
            raise SystemExit(f"unknown variant {v!r}; choose from {ALL_MEMORIES}")
        info['wall_s'] = time.time() - t0
        info['n_features'] = int(feats.shape[-1])
        info['provenance'] = provenance(sys.argv, a.workers)
        np.savez_compressed(path, feats=feats)
        _atomic_json(os.path.join(a.out, f'features_{v}.json'), info)
        print(f"{v}: wrote {path} in {info['wall_s'] / 60:.1f} min")


# ═════════════════════════════════════════════════════════════════
#  train: probes and the GPT-2 memory-token readout
# ═════════════════════════════════════════════════════════════════

class MemTokens(torch.nn.Module):
    """features -> `m` soft tokens, through a low-rank linear map."""

    def __init__(self, n_in, m, d_model, rank):
        super().__init__()
        self.m, self.d = m, d_model
        self.down = torch.nn.Linear(n_in, rank)
        self.up = torch.nn.Linear(rank, m * d_model)
        torch.nn.init.normal_(self.up.weight, std=0.02)
        torch.nn.init.zeros_(self.up.bias)

    def forward(self, f):
        return self.up(self.down(f)).view(len(f), self.m, self.d)


class GRUMem(torch.nn.Module):
    def __init__(self, n_in, hidden, m, d_model, rank):
        super().__init__()
        self.gru = torch.nn.GRU(n_in, hidden, batch_first=True)
        self.head = MemTokens(hidden, m, d_model, rank)

    def forward(self, seq):
        _, h = self.gru(seq)
        return self.head(h[-1])


def _logits(model, mem, q_emb):
    """Next-token logits after the question, with the memory tokens in front.
    Only the last position goes through the 50257-way LM head. GPT-2 runs in
    bfloat16 autocast on CUDA (tensor cores; several times faster on this
    laptop GPU); the logits come back in float32 for the loss."""
    x = torch.cat([mem, q_emb.expand(len(mem), -1, -1)], 1)
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                        enabled=x.device.type == 'cuda'):
        h = model.transformer(inputs_embeds=x).last_hidden_state[:, -1]
        lg = model.lm_head(h)
    return lg.float()


def _fit_readout(model, q_emb, key_tok, train_batch, n_train, val_batches, a, dev, net):
    """Early-stopped training of `net` (memory -> soft tokens) through frozen GPT-2.
    train_batch(idx, rng) -> (net input, key labels) for training items `idx`;
    val_batches is a fixed list of (net input, key labels)."""
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    # optional cosine decay of the learning rate over the epoch budget
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
             if getattr(a, 'sched', 'const') == 'cosine' else None)
    kt = torch.as_tensor(key_tok, device=dev)
    n_val = sum(len(y) for _, y in val_batches)
    best, best_state, bad = float('inf'), None, 0
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        net.train()
        perm = rng.permutation(n_train)
        for i in range(0, n_train, a.batch):
            x, y = train_batch(perm[i:i + a.batch], rng)
            loss = torch.nn.functional.cross_entropy(_logits(model, net(x), q_emb), kt[y])
            opt.zero_grad(); loss.backward(); opt.step()
        if sched is not None:
            sched.step()
        net.eval()
        with torch.no_grad():
            vl = sum(float(torch.nn.functional.cross_entropy(
                _logits(model, net(x), q_emb), kt[y], reduction='sum')) for x, y in val_batches) / n_val
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    return dict(best_val_loss=best, epochs=ep + 1)


@torch.no_grad()
def _score(model, q_emb, key_tok, net, x, y, dev):
    lg = _logits(model, net(x), q_emb)
    top1 = (lg.argmax(1).cpu().numpy() == key_tok[y]).mean()
    keyacc = (lg[:, torch.as_tensor(key_tok, device=dev)].argmax(1).cpu().numpy() == y).mean()
    return float(top1), float(keyacc)


def train(a):
    D = dict(np.load(os.path.join(a.out, 'episodes.npz')))
    meta_p = json.load(open(os.path.join(a.out, 'prepare.json')))
    probes, n_keys = meta_p['probes'], meta_p['keys']
    y_all = D['keys']
    split = {k: D[f'split_{k}'] for k in ('train', 'val', 'test')}
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok, model = load_gpt2(dev)
    q_emb = model.transformer.wte(torch.as_tensor(D['query_ids'], device=dev))[None]
    d_model = q_emb.shape[-1]
    variants = [v.strip() for v in a.variants.split(',') if v.strip()]
    results_path = os.path.join(a.out, 'results.json')
    results = json.load(open(results_path)) if os.path.exists(results_path) else {}

    for v in variants:
        t0 = time.time()
        torch.manual_seed(a.seed)
        R = dict(probe={}, gpt2_top1={}, gpt2_keyacc={})
        if v == 'GRU':
            mu, sd = D['mu'], D['sd']
            zk, zp, zq = (D['z_key'] - mu) / sd, (D['z_pool'] - mu) / sd, (D['z_query'] - mu) / sd

            def seq(es, d):
                x = np.stack([np.r_[zk[e][None], zp[D['fill_idx'][e, :d]], zq[None]] for e in es])
                return torch.as_tensor(x, dtype=torch.float32, device=dev), y_all[es]

            tr = split['train']

            def train_batch(idx, rng):
                # one random distance per batch keeps the sequences equal-length
                return seq(tr[idx], int(rng.choice(probes)))

            # n_train counts (episode, distance) pairs so an epoch sees as many
            # sequences as the fixed-feature readouts do
            net = GRUMem(zk.shape[1], a.gru_hidden, a.mem_tokens, d_model, a.rank).to(dev)
            fit = _fit_readout(model, q_emb, D['key_tok'],
                               lambda idx, rng: train_batch(idx % len(tr), rng),
                               len(tr) * len(probes),
                               [seq(split['val'], d) for d in probes], a, dev, net)
            for d in probes:
                x, y = seq(split['test'], d)
                R['gpt2_top1'][str(d)], R['gpt2_keyacc'][str(d)] = _score(
                    model, q_emb, D['key_tok'], net, x, y, dev)
            R['fit'] = fit
        else:
            path = os.path.join(a.out, f'features_{v}.npz')
            if not os.path.exists(path):
                print(f"{v}: no features ({path}); run simulate first"); continue
            F = np.load(path)['feats']                                   # [E, P, n]
            for j, d in enumerate(probes):
                R['probe'][str(d)] = ridge_probe(
                    F[split['train'], j], y_all[split['train']], F[split['val'], j],
                    y_all[split['val']], F[split['test'], j], y_all[split['test']], n_keys)[0]
            # one readout for all distances
            Xs = {s: F[split[s]].reshape(-1, F.shape[-1]) for s in split}
            ys = {s: np.repeat(y_all[split[s]], len(probes)) for s in split}
            fmu, fsd = Xs['train'].mean(0), Xs['train'].std(0) + 1e-6
            Xt = {s: torch.as_tensor((Xs[s] - fmu) / fsd, dtype=torch.float32, device=dev) for s in split}
            net = MemTokens(F.shape[-1], a.mem_tokens, d_model, a.rank).to(dev)
            val_b = [(Xt['val'][i:i + 256], ys['val'][i:i + 256]) for i in range(0, len(ys['val']), 256)]
            fit = _fit_readout(model, q_emb, D['key_tok'],
                               lambda idx, rng: (Xt['train'][torch.as_tensor(idx, device=dev)], ys['train'][idx]),
                               len(ys['train']), val_b, a, dev, net)
            Fte = F[split['test']]
            for j, d in enumerate(probes):
                x = torch.as_tensor((Fte[:, j] - fmu) / fsd, dtype=torch.float32, device=dev)
                R['gpt2_top1'][str(d)], R['gpt2_keyacc'][str(d)] = _score(
                    model, q_emb, D['key_tok'], net, x, y_all[split['test']], dev)
            R['fit'] = fit
        R['wall_s'] = time.time() - t0
        R['n_test'] = int(len(split['test']))
        results[v] = R
        _atomic_json(results_path, results)
        row = '  '.join(f"d{d}:{R['gpt2_keyacc'][str(d)]:.2f}" for d in probes)
        prow = '  '.join(f"d{d}:{R['probe'][str(d)]:.2f}" for d in probes) if R['probe'] else '-'
        print(f"{v:9s} GPT2 key-acc  {row}\n{'':9s} ridge probe   {prow}   ({R['wall_s']:.0f}s)")
    meta = dict(stage='train', args=vars(a), provenance=provenance(sys.argv, 1))
    _atomic_json(os.path.join(a.out, 'train_meta.json'), meta)


# ═════════════════════════════════════════════════════════════════
#  gate: can a lobe take in the key at all? (token-by-token writes)
# ═════════════════════════════════════════════════════════════════

@torch.no_grad()
def token_states(model, ids, layer, device, batch=64):
    """Per-token hidden states at `layer`: [n, L, d]."""
    out = []
    for i in range(0, len(ids), batch):
        x = torch.as_tensor(ids[i:i + batch], device=device)
        out.append(model(x, output_hidden_states=True).hidden_states[layer].float().cpu().numpy())
    return np.concatenate(out)


# ── quieter input: a per-token gain on the sensory sheet (writes only) ──────
# Top-down / attentional gain control of the input: token t's input current is
# scaled by q_t, so ordinary tokens can overwrite the lobe less. Reads (the
# question cue) always run at q = 1, acting as a ping.
DRIVE_MODES = ('full', 'oracle', 'uniform', 'novelty')


def novelty_gate(Xstd, alpha=0.3, floor=0.1, lo=None, hi=None):
    """Novelty-driven input gain from the standardised token vectors Xstd
    ([E, L, K], or [L, K] for one sequence). A running mean m_t of the stream
    (m_0 = 0, m_t = (1-alpha) m_{t-1} + alpha x_t) is the 'expected' token;
    d_t = ||x_t - m_{t-1}|| / sqrt(K) is how far token t is from it, and
    q_t = clip((d_t - lo) / (hi - lo), floor, 1). lo, hi default to the 50th and
    95th percentiles of d over ALL tokens of ALL sequences (unlabelled
    statistics: no key information). Returns (q, d, lo, hi), q and d shaped
    like Xstd without its last axis."""
    X = np.asarray(Xstd, np.float64)
    single = X.ndim == 2
    if single:
        X = X[None]
    E, L, K = X.shape
    d = np.zeros((E, L))
    m = np.zeros((E, K))
    for t in range(L):
        d[:, t] = np.linalg.norm(X[:, t] - m, axis=1) / np.sqrt(K)
        m = (1 - alpha) * m + alpha * X[:, t]
    p_lo, p_hi = (float(v) for v in np.percentile(d, [50, 95]))
    lo, hi = (p_lo if lo is None else float(lo)), (p_hi if hi is None else float(hi))
    q = np.clip((d - lo) / max(hi - lo, 1e-12), floor, 1.0)
    return (q[0], d[0], lo, hi) if single else (q, d, lo, hi)


def build_drive(mode, shape, key_end=None, quiet=1.0, Xstd=None, alpha=0.3, floor=0.1):
    """Per-episode, per-token input gain for the gate. shape = (E, L).
    full    -> None: the unmodified write path (every token at gain 1)
    oracle  -> q = 1 for t < key_end, `quiet` for t >= key_end. ORACLE
               DIAGNOSTIC: it uses the key position, so it bounds what a perfect
               salience signal could do; it is not a mechanism
    uniform -> q = `quiet` for every token
    novelty -> novelty_gate(Xstd, alpha, floor)
    Returns (drive [E, L] float32 or None, novelty details dict: d, lo, hi)."""
    E, L = shape
    nov = {}
    if mode == 'full':
        return None, nov
    if mode == 'uniform':
        q = np.full((E, L), quiet)
    elif mode == 'oracle':
        q = np.where(np.arange(L)[None, :] < np.asarray(key_end)[:, None], 1.0, quiet)
    elif mode == 'novelty':
        q, d, lo, hi = novelty_gate(Xstd, alpha, floor)
        nov = dict(d=d, lo=lo, hi=hi)
    else:
        raise ValueError(f"drive mode must be one of {DRIVE_MODES}, not {mode!r}")
    return q.astype(np.float32), nov


def parse_fixed_scale(spec, variants):
    """'STP_RES=15.17,STP=80' -> {variant: value}; each name must be a lobe
    variant listed in `variants`."""
    out = {}
    for item in (s.strip() for s in spec.split(',')):
        if not item:
            continue
        name, eq, val = item.partition('=')
        name = name.strip()
        if not eq or name not in VARIANTS or name not in variants:
            raise SystemExit(f"--fixed-scale: {item!r} must be VARIANT=VALUE with VARIANT one of "
                             f"the variants being run ({', '.join(variants)})")
        try:
            out[name] = float(val)
        except ValueError:
            raise SystemExit(f"--fixed-scale: {item!r} has no numeric value")
        if not out[name] > 0:
            raise SystemExit(f"--fixed-scale: {name} must be positive")
    return out


# The gate's dense near-threshold input code (the argparse defaults of --bias / --gain);
# --input-ceiling always scores this code as the reference.
DEFAULT_BIAS, DEFAULT_GAIN = 18.0, 16.0
# the range of scales the GPU rate matching tries (the CPU engine's calibrate_scale: hi 256)
CALIB_LO, CALIB_HI = 0.25, 256.0
# --calib-scan picks, among several rec_scale crossings, the one closest to this on a log scale:
# 1/U = 5 for BrainNet's default U_stp = 0.2 (PLAN_ADDENDUM item 3; where a resting recurrent
# synapse has FROZEN's efficacy)
STP_PREFER_SCALE = 5.0


def parse_num_list(spec, kind, flag):
    """'0,1,2' -> [0, 1, 2] (kind int or float), sorted and de-duplicated; empty -> []."""
    out = set()
    for item in (x.strip() for x in str(spec).split(',')):
        if not item:
            continue
        try:
            out.add(kind(item))
        except ValueError:
            raise SystemExit(f"{flag}: {item!r} is not a valid {kind.__name__}")
    out = sorted(out)
    if any(v < 0 for v in out):
        raise SystemExit(f"{flag}: values must be non-negative")
    return out


def primary_amp(amps, val_acc):
    """The ping amplitude with the best validation accuracy (val_acc: {amp: acc});
    on a tie the smaller amplitude, so the choice never depends on test data."""
    return max(sorted(amps), key=lambda q: val_acc[q])


def rows_constant(F):
    """True if the feature matrix F [E, d] (rows with a NaN ignored) is the same in
    every episode, i.e. a probe has nothing to read (a lobe without STP never moves u)."""
    F = F[~np.isnan(F).any(1)]
    return bool(len(F) == 0 or np.all(F.max(0) == F.min(0)))


def input_vectors(cfg, Zdig, mu, sd):
    """[n, 2K] sensory-sheet input current of each row of Zdig (n host vectors)
    under cfg's input code (no ping): exactly what Lobe.encode presents."""
    with _quiet():
        lobe = Lobe(cfg, mu, sd)
    return np.stack([lobe.encode(z).numpy()[:cfg.n_sensory] for z in Zdig])


def input_ceiling(Zdig, y, sp, n_cls, mu, sd, cfgs):
    """How much of the key the INPUT CODE alone carries: the gate's ridge probe (see
    ridge_probe_ex: standardised on train, lambda chosen on validation, refit on
    train+val, scored on test; no simulation) of the key from the sensory-sheet
    current vector of the digit token, once per named lobe config in `cfgs`
    ({name: LobeConfig}). Zdig [n, K] are the digit tokens' host vectors, y [n] the
    keys, sp the train/val/test index arrays. Test data never enter a fit or the
    choice of lambda."""
    out = {}
    for name, cfg in cfgs.items():
        X = input_vectors(cfg, Zdig, mu, sd)
        acc, lam, val = ridge_probe_ex(X[sp['train']], y[sp['train']], X[sp['val']], y[sp['val']],
                                       X[sp['test']], y[sp['test']], n_cls)
        out[name] = dict(code=cfg.code, bias=cfg.bias, gain=cfg.gain,
                         k_active=cfg.k_active if cfg.code == 'kwta' else None,
                         sel_bias=cfg.sel_bias if cfg.code == 'kwta' else None,
                         acc=acc, val_acc=val, lam=lam, n_features=int(X.shape[1]),
                         n_test=int(len(sp['test'])),
                         mean_current_per_neuron=float(X.mean()),
                         mean_neurons_above_bias=float((X > cfg.bias + 1e-6).sum(1).mean()))
    return out


def _gate_init(cfg_dict, arrays):
    torch.set_num_threads(1)
    _G.update(arrays)
    with _quiet():
        _G['template'] = Lobe(LobeConfig(**cfg_dict), arrays['mu'], arrays['sd'])


def _gate_episode(e):
    """Stream one key chunk into a fresh lobe token by token; return reservoir
    counts around the key digit (ENCODE), over the chunk's last 4 tokens (END),
    and for the question read after the chunk (READ, distance 0)."""
    lobe = _G['template']._copy()
    torch.manual_seed(100_003 + int(e))
    dr = _G.get('drive')                                             # [E, L] or None (gain 1)
    C = lobe.write_seq(_G['Z'][e], drive=None if dr is None else dr[e])    # [L, n_res]
    p = int(_G['kpos'][e])
    enc = C[p:p + 4].sum(0)
    end = C[-4:].sum(0)
    read = lobe.read_seq(_G['Zq'])
    rate = float(C.sum(0).mean()) / (len(C) * lobe.cfg.token_steps * lobe.cfg.dt)
    return int(e), enc, end, read, rate


def _esn_tokens(Z, Zq, mu, sd, n_res, seed, leak, k_in=12, k_res=10, rho=0.95, in_scale=0.5):
    """Rate-reservoir reference fed the same token stream (one update per token)."""
    rng = np.random.default_rng(seed)
    K = len(mu)
    U = (rng.random((n_res, 2 * K)) < k_in / (2 * K)) * rng.standard_normal((n_res, 2 * K)) * in_scale
    W = (rng.random((n_res, n_res)) < k_res / n_res) * rng.standard_normal((n_res, n_res))
    W *= rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-9)

    def code(z):
        x = (z - mu) / sd
        return np.r_[np.maximum(x, 0), np.maximum(-x, 0)]

    F = np.zeros((len(Z), n_res), np.float32)
    for e in range(len(Z)):
        x = np.zeros(n_res)
        for z in list(Z[e]) + list(Zq):
            x = (1 - leak) * x + leak * np.tanh(W @ x + U @ code(z))
        F[e] = x
    return F


HIDDEN = ('stp_u', 'stp_x', 'w_adapt', 'V', 'g_e', 'g_i')


def _gpu_gate_variant(cfg, Z, Zq, kpos, mu, sd, batch, seed, offsets=(), hidden=False,
                      drive=None, u_offsets=(), ping_amps=(), ping_steps=100, device='cuda'):
    """Run every episode of one lobe variant on the batched GPU engine.
    Returns ENC, END, READ [E, n_res], per-episode write rates, DEC
    [E, len(offsets), n_res]: counts over the 2 tokens starting k tokens after
    the digit (NaN where that window runs past the chunk), HID (the end-of-chunk
    hidden state, or None) and `extra`, a dict with
      'uoff'  [E, len(u_offsets), n_res]: the reservoir axons' STP facilitation u at
              the END of token kpos + k (NaN where kpos + k runs past the chunk), or None
      'uend'  [E, n_res]: the same u at the end of the chunk, AFTER the silent gap that
              closes write_seq (the --hidden-probe definition of the end-of-chunk state,
              so the two agree; this is PLAN's H1 probe), or None. Recorded whenever
              u_offsets is given
      'ping'  {amp: [E, n_res]}: reservoir counts of a non-interfering ping read at the
              end of the chunk (uniform current amp on every sensory neuron for
              ping_steps, no token content)
    drive [E, L] is the per-token input gain of the writes (None: gain 1); reads
    are always at 1. Ping reads restore state and RNG, so they change nothing else.
    device is 'cuda' (the gate); 'cpu' runs the same engine code for the tests."""
    from lobe_gpu import BatchedLobe
    E = len(Z)
    ENC, END, READ = (np.zeros((E, cfg.n_res), np.float32) for _ in range(3))
    DEC = np.full((E, len(offsets), cfg.n_res), np.nan, np.float32)
    HID = {k: np.zeros((E, cfg.n_res), np.float32) for k in HIDDEN} if hidden else None
    UOFF = (np.full((E, len(u_offsets), cfg.n_res), np.nan, np.float32) if len(u_offsets) else None)
    UEND = np.zeros((E, cfg.n_res), np.float32) if len(u_offsets) else None
    PING = {a: np.zeros((E, cfg.n_res), np.float32) for a in ping_amps}
    rates = np.zeros(E)
    with _quiet():
        tmpl = Lobe(cfg, mu, sd)
    for i0 in range(0, E, batch):
        idx = np.arange(i0, min(E, i0 + batch))
        bl = BatchedLobe(tmpl, batch=len(idx), device=device, seed=seed * 100_003 + i0)
        dr = None if drive is None else drive[idx]
        if len(u_offsets):
            C, S = bl.write_seq(Z[idx], drive=dr, record_state=('stp_u',))     # S: [b, L, N]
            U = S['stp_u'][:, :, cfg.n_sensory:].numpy()                       # reservoir axons
        else:
            C = bl.write_seq(Z[idx], drive=dr)                                  # [b, L, n_res]
        if hidden:            # end-of-chunk hidden state of the reservoir (after the gap)
            for k in HIDDEN:
                HID[k][idx] = getattr(bl, k)[:, bl.res].float().cpu().numpy()
        if len(u_offsets):    # the same state for u alone, so H1 needs no --hidden-probe
            UEND[idx] = bl.stp_u[:, bl.res].float().cpu().numpy()
        for amp in ping_amps:           # non-interfering: state and engine RNG are restored
            PING[amp][idx] = bl.read_ping(amp, ping_steps).cpu().numpy()
        R = bl.read_seq(Zq)
        C = C.cpu().numpy()
        for j, e in enumerate(idx):
            p = int(kpos[e])
            ENC[e] = C[j, p:p + 4].sum(0)
            for i, k in enumerate(offsets):
                if p + k + 2 <= C.shape[1]:
                    DEC[e, i] = C[j, p + k:p + k + 2].sum(0)
            for i, k in enumerate(u_offsets):
                if p + k < C.shape[1]:
                    UOFF[e, i] = U[j, p + k]
        END[idx] = C[:, -4:].sum(1)
        READ[idx] = R.cpu().numpy()
        rates[idx] = C.sum(1).mean(1) / (C.shape[1] * cfg.token_steps * cfg.dt)
    return ENC, END, READ, rates, DEC, HID, dict(uoff=UOFF, uend=UEND, ping=PING)


def _cluster_probe_steps(cfg, ms):
    """Simulation steps of `ms` milliseconds (at least one)."""
    return max(1, int(round(ms / (cfg.dt * 1000.0))))


def _gpu_cluster_probe(cfg, mu, sd, labels, sp, delays, n_groups, stim_current, stim_ms, ping_amp,
                       ping_ms, baseline_ms, batch, seed, template=None, device='cuda'):
    """The cluster-memory probe (docs/passkey/clusters/PLAN.md, Phase A) on the batched engine,
    for ONE calibrated lobe config. Episode e (label c = labels[e] in 0..n_groups-1):
      1. baseline_ms with every sensory neuron at the background current cfg.bias,
      2. stim_ms with sensory group c at stim_current (all others at cfg.bias),
      3. a silence of `delay` seconds (zero input current, the gate's SILENCE),
      4. a non-interfering ping read (read_ping) of ping_ms at ping_amp.
    The sensory groups are cluster_partition(cfg, n_groups)[1]; for a lobe built with
    clusters == n_groups they are the groups wired to the clusters, for any other lobe (the
    no-cluster control) just a fixed partition. Each delay runs on its own fresh BatchedLobe(s),
    the same episodes and labels for every delay. sp = {train, val, test} index arrays.
    Returns {str(delay): dict} with
      ping          ridge probe (ridge_probe_ex) of c from the reservoir counts during the ping
                    (test acc, validation acc, lambda, chance, n_test)
      u_probe       the same probe on the STP u of the reservoir axons at ping onset (constant:
                    u is the same in every episode, i.e. a lobe without STP: degenerate)
      rates_hz      mean EXCITATORY reservoir rate over the episodes in the baseline window, the
                    stimulus window and the last min(500 ms, delay) of the silence, their
                    silence/baseline ratio, and a trace of the whole silence in <= 100 ms bins
      ping_response mean ping spikes per neuron of the stimulated cluster (the E neurons whose
                    cluster index is c) vs the other clusters' E neurons, and the same for u;
                    defined_by says whether those clusters are wired (cfg.clusters == n_groups)
                    or only a seeded partition of a random reservoir (a null)
    The engine seed of delay i is seed + i (+ 1000 x the first episode, for a later batch), the
    same for every variant, so FROZEN and STP_RES see paired noise streams."""
    from lobe_gpu import BatchedLobe
    E, G = len(labels), n_groups
    exc_cl, grp = cluster_partition(cfg, G)
    is_exc = exc_cl >= 0
    n_exc = int(is_exc.sum())
    wired = cfg.clusters == G
    if template is None:
        with _quiet():
            template = Lobe(cfg, mu, sd)
    if wired:                       # the probe's groups must be the lobe's own
        ci = template.brain.cluster_info
        assert np.array_equal(ci['exc_cluster'], exc_cl) and np.array_equal(ci['sens_group'], grp)
    st = lambda ms: _cluster_probe_steps(cfg, ms)
    n_base, n_stim, n_ping, n_bin = st(baseline_ms), st(stim_ms), st(ping_ms), st(100.0)
    out = {}
    for di, delay in enumerate(delays):
        n_sil = st(delay * 1000.0)
        n_last = min(st(500.0), n_sil)
        bins = lambda n: [min(n_bin, n - k) for k in range(0, n, n_bin)]      # [] for n = 0
        sil_bins = bins(n_sil - n_last) + bins(n_last)
        n_first = len(bins(n_sil - n_last))
        base, stim = np.zeros(E), np.zeros(E)
        trace = np.zeros((len(sil_bins), E))
        PING = np.zeros((E, cfg.n_res), np.float32)
        U = np.zeros((E, cfg.n_res), np.float32)
        for i0 in range(0, E, batch):
            idx = np.arange(i0, min(E, i0 + batch))
            bl = BatchedLobe(template, batch=len(idx), device=device, seed=seed + di + 1_000 * i0)
            ie = torch.as_tensor(is_exc, device=bl.dev)
            sel = torch.as_tensor(grp[None, :] == np.asarray(labels)[idx][:, None], device=bl.dev)
            I_bg = torch.full((cfg.n_sensory,), float(cfg.bias), device=bl.dev)
            I_stim = torch.where(sel, float(stim_current), I_bg[None, :])          # [b, n_sensory]
            esum = lambda c: c[:, ie].sum(1).cpu().numpy()                      # E spikes per episode
            base[idx] = esum(bl.write_currents(I_bg, n_base, record=True))
            stim[idx] = esum(bl.write_currents(I_stim, n_stim, record=True))
            for k, m in enumerate(sil_bins):
                trace[k, idx] = esum(bl.run_silent(m, record=True))
            U[idx] = bl.stp_u[:, bl.res].float().cpu().numpy()                  # u at ping onset
            PING[idx] = bl.read_ping(ping_amp, n_ping).cpu().numpy()
        y = np.asarray(labels)
        rate = lambda counts, n: float((counts / (n_exc * n * cfg.dt)).mean())   # Hz, mean over episodes
        last = trace[n_first:].sum(0)
        r_base, r_last = rate(base, n_base), rate(last, n_last)
        probe = lambda F: ridge_probe_ex(F[sp['train']], y[sp['train']], F[sp['val']], y[sp['val']],
                                         F[sp['test']], y[sp['test']], G)
        acc, lam, va = probe(PING)
        u_acc, u_lam, u_va = probe(U)
        own = exc_cl[None, :] == y[:, None]                                    # [E, n_res]
        oth = is_exc[None, :] & ~own
        split = lambda F: ((F * own).sum(1) / own.sum(1), (F * oth).sum(1) / oth.sum(1))
        (p_own, p_oth), (u_own, u_oth) = split(PING), split(U)
        d = p_own - p_oth
        out[str(delay)] = dict(
            delay_s=float(delay), delay_steps=int(n_sil),
            ping=dict(acc=acc, val_acc=va, lam=lam, chance=1.0 / G, n_test=int(len(sp['test'])),
                      mean_count_per_neuron=float(PING.mean())),
            u_probe=dict(acc=u_acc, val_acc=u_va, lam=u_lam, constant=rows_constant(U),
                         mean_u=float(U.mean())),
            rates_hz=dict(baseline=r_base, baseline_ms=float(n_base * cfg.dt * 1000),
                          stimulus=rate(stim, n_stim),
                          silence_last=r_last, silence_last_ms=float(n_last * cfg.dt * 1000),
                          silence_over_baseline=(r_last / r_base) if r_base > 0 else None,
                          silence_trace=dict(
                              t_end_ms=[float(t) for t in np.cumsum(sil_bins) * cfg.dt * 1000],
                              rate_hz=[rate(trace[k], m) for k, m in enumerate(sil_bins)])),
            ping_response=dict(
                defined_by=('wired clusters (cfg.clusters == groups)' if wired else
                            'seeded partition of a lobe without that many clusters: a null'),
                stimulated_spikes_per_neuron=float(p_own.mean()),
                other_spikes_per_neuron=float(p_oth.mean()),
                stimulated_minus_other=float(d.mean()), stimulated_minus_other_sem=float(d.std() / np.sqrt(E)),
                stimulated_u=float(u_own.mean()), other_u=float(u_oth.mean())))
    return out


def _gpu_rate(cfg, Zc, mu, sd):
    """Mean reservoir write rate (Hz) over sequences Zc [n, L, K] on the GPU."""
    from lobe_gpu import BatchedLobe
    with _quiet():
        tmpl = Lobe(cfg, mu, sd)
    C = BatchedLobe(tmpl, batch=len(Zc), device='cuda', seed=0).write_seq(Zc)
    return float(C.sum(1).mean()) / (Zc.shape[1] * cfg.token_steps * cfg.dt)


def _calib_field(cfg):
    """Reservoir-only STP is matched by its recurrent weights (the input pathway
    stays identical to FROZEN's); everything else by the global weight scale."""
    return 'rec_scale' if (cfg.stp and cfg.stp_scope == 'reservoir') else 'weight_scale'


def stp_res_weight_scale(cfg, frozen_ws, inherit):
    """The config a reservoir-only-STP variant (STP_RES) is calibrated or fixed from.
    inherit False (--no-inherit-weight-scale; the dense gate's default): only STP_RES's
    recurrent scale (rec_scale) is matched to FROZEN's rate; its global weight_scale
    stays what its variant says (1.0), so the config is returned unchanged. inherit True
    (--inherit-weight-scale, the default for --code kwta; PLAN_ADDENDUM.md item 2, the
    registered operating point): STP_RES takes FROZEN's weight_scale when FROZEN was
    calibrated or fixed, so the input pathway of the two lobes is identical. frozen_ws
    None (FROZEN not run first) or any other variant: unchanged."""
    if inherit and frozen_ws is not None and _calib_field(cfg) == 'rec_scale':
        return dataclasses.replace(cfg, weight_scale=frozen_ws)
    return cfg


def _gpu_calibrate(cfg, Zc, mu, sd, target, lo=CALIB_LO, hi=CALIB_HI, iters=10, scan=False,
                   nocross='end'):
    """Bisect the variant's scale field (log scale, direction measured) on the
    GPU until the write rate matches target. Returns (scale, bracketed, scan_record).
    With scan=True (PLAN_ADDENDUM item 3) the rate is scanned between interior scales and
    every crossing of the target is located; if there are several, the one closest to
    STP_PREFER_SCALE on a log scale is taken (lobe.bisect_scale_scan), and the scan
    (scales, rates, crossings, chosen, bracketed) is returned as scan_record for
    gate.json. For the recurrent scale (rec_scale, STP_RES) this is done whether or not the
    ends of [lo, hi] bracket the target; FROZEN's global weight_scale has no preferred
    value, so when its ends bracket the target the plain bisection runs and nothing is
    scanned (scan_record says so); if they do not, the scan is the fallback. Default (scan
    False): plain bisection, or the closest end with bracketed False, scan_record None.
    nocross (scan only; --calib-nocross): what the scan returns when NO pair brackets the
    target: 'end' (default) the closest end of [lo, hi]; 'closest' the scanned scale whose rate
    is closest to the target (bracketed False either way; lobe.bisect_scale_scan)."""
    field = _calib_field(cfg)
    rate_at = lambda v: _gpu_rate(dataclasses.replace(cfg, **{field: v}), Zc, mu, sd)
    if scan:
        return bisect_scale_scan(rate_at, target, lo, hi, iters, prefer=STP_PREFER_SCALE,
                                 scan_bracketed=(field == 'rec_scale'), nocross=nocross)
    scale, ok = bisect_scale(rate_at, target, lo, hi, iters)
    return scale, ok, None


def _scan_line(v, scan):
    """One printed line for a calibration scan record."""
    if not scan['scanned']:
        return (f"  {v}: not scanned (the ends of [{scan['lo']:g}, {scan['hi']:g}] bracket the target; "
                "plain bisection)")
    cr = ', '.join(f"{c['scale']:.3f} (|ln(s/{scan['prefer']:g})| {c['log_dist']:.2f})"
                   for c in scan['crossings']) or 'none'
    tie = ('' if scan.get('choice_margin') is None else
           f", margin to the runner-up {scan['choice_margin']:.2f}")
    return (f"  {v}: calibration scan (scale:Hz) " +
            ' '.join(f"{s:.3g}:{r:.2f}" for s, r in zip(scan['scales'], scan['rates'])) +
            f" | crossings of {scan['target_hz']:.2f} Hz at {cr} | " +
            (f"chose {scan['chosen']:.3f} (closest to {scan['prefer']:g} on a log scale{tie})"
             if scan['chosen'] is not None else
             (f"no crossing: closest scanned point {scan['nocross_point']['scale']:.3f} "
              f"({scan['nocross_point']['rate_hz']:.2f} Hz)" if 'nocross_point' in scan
              else "no crossing: closest end")))


def gate(a):
    """Distance-0 go/no-go: write the key chunk token by token with a
    near-threshold input code, then ask whether the key is decodable (ridge
    probe) at the digit itself and from a read after the whole chunk.
    --drive-mode scales each token's input current (a per-token gain q_t on the
    sensory sheet, writes only; see novelty_gate / build_drive): the default
    `full` is the unmodified write path.

    Sparse-code study (docs/passkey/sparse/PLAN.md), all opt-in: --code kwta
    (+ --k-active, --sel-bias; --bias is then the background of the unselected
    neurons) swaps the dense input code for a k-winners one; --target-hz
    calibrates the first variant (FROZEN) to a firing rate instead of weight
    scale 1; --u-offsets probes the key from STP facilitation u at the end of
    token kpos+k (and, as u_end_of_chunk, at the end of the chunk: PLAN's H1
    probe); --ping-amps / --ping-ms read the end of the chunk with a uniform
    sensory current (no token content); --input-ceiling probes the key from the
    digit token's input current vector alone (no simulation). --code kwta needs
    an explicit --bias and --gain. --inherit-weight-scale (PLAN_ADDENDUM item 2) lets
    STP_RES share FROZEN's global weight scale, so only its rec_scale is matched;
    --calib-scan (PLAN_ADDENDUM item 3) scans the rate over interior scales and takes
    the crossing of the target closest to 1/U = 5 on a log scale (STP_RES's rec_scale,
    whether or not the ends of the range bracket the target; FROZEN's weight scale
    only when its ends do not). Both flags are ON by default for --code kwta (the
    registered operating point; --no-... turns them off) and OFF for the dense code
    (the unchanged gate); the resolved values are printed and recorded in
    config. The scan is recorded in lobes[v].calibration.scan. --calib-nocross closest (default
    end) makes a scan that finds no crossing return the scanned scale whose rate is closest
    to the target (bracketed False) instead of the closest end of the range. Rate matching is
    measured on the first calib_window tokens of a chunk (config.calib_window);
    write_rate_hz is the mean over the whole chunk, which is lower, and is not the
    target. Unlabeled inputs of ALL episodes, test episodes included, set the input
    standardisation (mu, sd) and supply the rate-matching batch (config.
    unlabeled_inputs); no label and no probe outcome enters either.

    Structured-recurrence study (docs/passkey/clusters/PLAN.md), all opt-in: --clusters C
    (+ --clu-J, --clu-p, --in-sel) wires the lobe's E neurons into C clusters with a paired
    sensory group each (lobe.py, build_lobe); --cluster-probe runs the cluster-memory probe
    on every calibrated variant (_gpu_cluster_probe: stimulate sensory group c, a silence of
    each --cluster-delays, then a uniform ping; decodes c from the ping response) and records
    lobes[v].cluster_probe[str(delay)]. With clusters 0 and no new flag the gate is unchanged."""
    vlist = [x.strip() for x in a.variants.split(',') if x.strip()]
    fixed = parse_fixed_scale(a.fixed_scale, vlist)
    if a.drive_mode not in DRIVE_MODES:
        raise SystemExit(f"--drive-mode must be one of {DRIVE_MODES}")
    if a.quiet < 0 or not 0 < a.novelty_alpha <= 1 or not 0 <= a.novelty_floor <= 1:
        raise SystemExit("need --quiet >= 0, 0 < --novelty-alpha <= 1, 0 <= --novelty-floor <= 1")
    if a.quiet != 1.0 and a.drive_mode not in ('oracle', 'uniform'):
        raise SystemExit("--quiet applies to --drive-mode oracle or uniform only")
    # opt-in sparse-code measurements (all default to off: the unmodified gate)
    u_offsets = parse_num_list(a.u_offsets, int, '--u-offsets')
    ping_amps = parse_num_list(a.ping_amps, float, '--ping-amps')
    if (u_offsets or ping_amps or a.target_hz is not None) and a.engine != 'gpu':
        raise SystemExit("--u-offsets, --ping-amps and --target-hz need --engine gpu")
    if a.target_hz is not None:
        if not a.target_hz > 0:
            raise SystemExit("--target-hz must be positive")
        if vlist and vlist[0] in fixed:
            raise SystemExit(f"--target-hz calibrates the first variant ({vlist[0]}); "
                             "it cannot also be in --fixed-scale")
    if not a.ping_ms > 0:
        raise SystemExit("--ping-ms must be positive")
    # structured recurrence + the cluster-memory probe (all default to off: the unmodified gate)
    cluster_delays = parse_num_list(a.cluster_delays, float, '--cluster-delays')
    cluster_groups = a.cluster_groups if a.cluster_groups else (a.clusters if a.clusters else 16)
    try:
        chk = LobeConfig(n_channels=a.channels, n_res=a.n_res, clusters=a.clusters, clu_p=a.clu_p,
                         clu_J=a.clu_J, in_sel=a.in_sel)
        if a.cluster_probe:
            chk.check_clusters(cluster_groups)
    except ValueError as e:
        raise SystemExit(f"--clusters / --clu-J / --clu-p / --in-sel / --cluster-groups: {e}")
    if a.cluster_probe:
        if a.engine != 'gpu':
            raise SystemExit("--cluster-probe needs --engine gpu")
        if not cluster_delays or not all(d > 0 for d in cluster_delays):
            raise SystemExit("--cluster-delays must list positive delays (seconds)")
        if not (a.cluster_stim_ms > 0 and a.cluster_ping_ms > 0 and a.cluster_baseline_ms > 0):
            raise SystemExit("--cluster-stim-ms, --cluster-ping-ms and --cluster-baseline-ms must be positive")
        if a.cluster_stim_current < 0 or a.cluster_ping_amp < 0:
            raise SystemExit("--cluster-stim-current and --cluster-ping-amp must be non-negative")
    if a.code == 'kwta':
        if not 1 <= a.k_active <= 2 * a.channels:
            raise SystemExit(f"--k-active must be in [1, {2 * a.channels}] for --code kwta")
        if a.bias is None or a.gain is None:
            # the dense defaults (bias 18, gain 16) are no operating point for this code: 18 would
            # drive every unselected sensory neuron at ~250 Hz. Make the choice explicit.
            raise SystemExit("--code kwta needs an explicit --bias (background current of the "
                             "unselected sensory neurons) and --gain; the dense-code defaults "
                             f"({DEFAULT_BIAS}, {DEFAULT_GAIN}) are not a kwta operating point "
                             "(see docs/passkey/sparse/fI_curve.json)")
    a.bias = DEFAULT_BIAS if a.bias is None else a.bias           # dense code: the unchanged defaults
    a.gain = DEFAULT_GAIN if a.gain is None else a.gain
    # PLAN_ADDENDUM items 2 and 3 register both as the kwta operating point, so forgetting them must
    # not silently run the superseded reading: ON by default for --code kwta (the scan only on the
    # GPU engine, the only one that has it), OFF for the dense code (the gate as it was). Explicit
    # --calib-scan / --no-calib-scan and --inherit-weight-scale / --no-inherit-weight-scale win.
    if a.calib_scan is None:
        a.calib_scan = a.code == 'kwta' and a.engine == 'gpu'
    if a.inherit_weight_scale is None:
        a.inherit_weight_scale = a.code == 'kwta'
    if a.code == 'kwta':
        print(f"operating-point flags (PLAN_ADDENDUM items 2-3): calib_scan {a.calib_scan}, "
              f"inherit_weight_scale {a.inherit_weight_scale}", flush=True)
    if not 0 < a.calib_lo < a.calib_hi:
        raise SystemExit("need 0 < --calib-lo < --calib-hi")
    if a.calib_nocross != 'end' and not a.calib_scan:
        raise SystemExit("--calib-nocross closest acts on the --calib-scan only (plain bisection "
                         "always returns the closest end)")
    if a.engine != 'gpu' and (a.calib_scan or (a.calib_lo, a.calib_hi) != (CALIB_LO, CALIB_HI)):
        raise SystemExit("--calib-lo, --calib-hi and --calib-scan act on the GPU rate matching only; "
                         "the CPU engine's calibration always searches up to 256")
    os.makedirs(a.out, exist_ok=True)
    # The main process runs lobe calibration: tiny tensor ops, where torch's
    # intra-op threads cost far more than they save (and fight the workers).
    torch.set_num_threads(1)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    tok, model = load_gpt2(dev)
    T = make_text(tok, a.episodes, a.keys, a.chunk, 1, a.pool, a.seed)
    H = token_states(model, T['key_ids'], a.layer, dev)                  # [E, L, 768]
    Hq = token_states(model, T['query_ids'][None], a.layer, dev)[0]
    Hp = token_states(model, T['pool_ids'], a.layer, dev)
    del model
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    P = (np.random.default_rng(a.seed + 1).standard_normal((a.channels, H.shape[-1]))
         / np.sqrt(H.shape[-1])).astype(np.float32)
    Z, Zq, Zp = H @ P.T, Hq @ P.T, Hp @ P.T
    # Input standardisation from the unlabeled token vectors of ALL episodes (test ones included),
    # the query and the filler pool: inputs only, no key label and no probe outcome. Changing it
    # would change the published dense reproduction, so it stays (named in config.unlabeled_inputs).
    allz = np.r_[Z.reshape(-1, a.channels), Zq, Zp.reshape(-1, a.channels)]   # unlabeled
    mu, sd = allz.mean(0).astype(np.float32), (allz.std(0) + 1e-6).astype(np.float32)
    y = T['keys']
    kpos = np.array([int(np.where(T['key_ids'][e] == T['key_tok'][y[e]])[0][0])
                     for e in range(len(y))])
    perm = np.random.default_rng(a.seed + 2).permutation(a.episodes)
    n_tr, n_va = int(0.6 * a.episodes), int(0.2 * a.episodes)
    sp = dict(train=perm[:n_tr], val=perm[n_tr:n_tr + n_va], test=perm[n_tr + n_va:])

    def probe(F):
        return ridge_probe(F[sp['train']], y[sp['train']], F[sp['val']], y[sp['val']],
                           F[sp['test']], y[sp['test']], a.keys)[0]

    stdz = (Z - mu) / sd
    # Where the oracle's quiet phase starts: after the whole key sentence
    # ('sentence_end', the original), or right after the digit's LAST appearance
    # ('last_digit') -- the key template repeats the digit, and the forgetting
    # curve shows the trace is overwritten within 2-3 tokens, so only the latter
    # tests silence immediately after the key.
    klast = np.array([int(np.where(T['key_ids'][e] == T['key_tok'][y[e]])[0][-1])
                      for e in range(len(y))])
    oracle_end = T['key_end'] if a.oracle_from == 'sentence_end' else klast + 1
    # per-token input gain [E, L] (None = every token at gain 1, the original path)
    drive, nov = build_drive(a.drive_mode, Z.shape[:2], oracle_end, a.quiet, stdz,
                             a.novelty_alpha, a.novelty_floor)
    ar = np.arange(len(y))
    novelty = None
    if a.drive_mode == 'novelty':
        # does the novelty signal single out the digit? (pooled over all tokens)
        d, srt = nov['d'], np.sort(nov['d'].ravel())
        pct = 100.0 * np.searchsorted(srt, d[ar, kpos], side='left') / srt.size
        after = np.arange(Z.shape[1])[None, :] > kpos[:, None]
        novelty = dict(lo=nov['lo'], hi=nov['hi'], mean_q_all=float(drive.mean()),
                       mean_q_digit=float(drive[ar, kpos].mean()),
                       mean_q_after_digit=float(drive[after].mean()),
                       mean_d_all=float(d.mean()), mean_d_digit=float(d[ar, kpos].mean()),
                       digit_d_percentile_mean=float(pct.mean()),
                       digit_d_percentile_median=float(np.median(pct)))
        print("novelty gate: " + ', '.join(f"{k} {x:.3f}" for k, x in novelty.items()), flush=True)
    if drive is not None:
        print(f"drive mode {a.drive_mode}"
              f"{' (ORACLE DIAGNOSTIC: uses the key position)' if a.drive_mode == 'oracle' else ''}"
              f": mean q {drive.mean():.3f}", flush=True)
        np.savez_compressed(os.path.join(a.out, 'gate_drive.npz'), drive=drive, kpos=kpos,
                            key_end=T['key_end'], **({'d': nov['d']} if nov else {}))
    res = dict(references={
        'key_token_vector': probe(stdz[np.arange(len(y)), kpos]),
        'chunk_mean_vector': probe(stdz.mean(1)),
        'esn_tokens_leak0.1': probe(_esn_tokens(Z, Zq, mu, sd, a.n_res, a.seed, 0.1)),
        'esn_tokens_leak0.03': probe(_esn_tokens(Z, Zq, mu, sd, a.n_res, a.seed, 0.03)),
    }, lobes={})
    print("references (ridge probe, test):",
          {k: round(v, 3) for k, v in res['references'].items()}, flush=True)

    base = LobeConfig(n_channels=a.channels, n_res=a.n_res, seed=a.lobe_seed, bias=a.bias,
                      gain=a.gain, token_steps=a.token_steps, code=a.code,
                      k_active=a.k_active, sel_bias=a.sel_bias, clusters=a.clusters,
                      clu_p=a.clu_p, clu_J=a.clu_J, in_sel=a.in_sel)
    ping_steps = max(1, int(round(a.ping_ms / (base.dt * 1000.0))))
    if a.code == 'kwta':
        print(f"input code: kwta, k {a.k_active} of {base.n_sensory} sensory neurons, background "
              f"{a.bias}, selected max({a.sel_bias} + {a.gain} v, 0)", flush=True)
    if a.clusters:
        print(f"structured recurrence: {a.clusters} clusters of {base.n_exc // a.clusters} E neurons, "
              f"{base.n_sensory // a.clusters} sensory neurons per group, within-cluster E->E p "
              f"{a.clu_p} x {a.clu_J} w_res_e, in_sel {a.in_sel}", flush=True)
    if a.cluster_probe:
        # labels c balanced over the groups, shuffled with the gate seed; the gate's split
        probe_labels = np.arange(len(y)) % cluster_groups
        np.random.default_rng(a.seed + 3).shuffle(probe_labels)
    if a.input_ceiling:
        # how much of the key the input code alone carries (no simulation), for the configured
        # code and for the gate's default dense code
        Zdig = Z[np.arange(len(y)), kpos]
        res['input_ceiling'] = input_ceiling(
            Zdig, y, sp, a.keys, mu, sd,
            {'configured': base,
             'dense_default': dataclasses.replace(base, code='dense', bias=DEFAULT_BIAS,
                                                  gain=DEFAULT_GAIN)})
        print("input-code ceiling (ridge probe of the key from the digit token's input current, "
              "test): " + ', '.join(f"{n} {c['acc']:.3f} ({c['code']}"
                                    f"{', k=%d' % c['k_active'] if c['k_active'] else ''})"
                                    for n, c in res['input_ceiling'].items()), flush=True)
    offsets = [int(x) for x in a.decay_offsets.split(',') if x.strip()] if a.engine == 'gpu' else []

    def probe_valid(F):
        """Ridge probe on the episodes whose window exists (no NaN rows)."""
        ok = ~np.isnan(F).any(1)
        tr, va, te = (ix[ok[ix]] for ix in (sp['train'], sp['val'], sp['test']))
        return ridge_probe(F[tr], y[tr], F[va], y[va], F[te], y[te], a.keys)[0], int(len(te))
    calib = [Z[i] for i in np.random.default_rng(0).choice(len(y), a.calib_n, replace=False)]
    nocross_txt = 'closest end' if a.calib_nocross == 'end' else 'closest scanned point'
    target = None
    frozen_ws = None                  # FROZEN's global weight scale, once it has been set
    calib_info = {}
    import multiprocessing as mp
    # (the CPU engine's calibration batch `calib` above is drawn the same way: from all episodes)
    # the frozen (first) variant's rate is only needed to calibrate a later variant
    need_target = any(v not in fixed for v in vlist[1:])
    # GPU rate matching runs on a prefix long enough for short-term depression to settle
    # (>= 600 ms, ~3x tau_rec): a shorter window over-estimates an STP lobe's rate. Long
    # token durations need only a few tokens. (The CPU engine matches on whole chunks.)
    n_cal = None
    if a.engine == 'gpu':
        n_cal = a.calib_tokens or int(np.clip(np.ceil(600.0 / (a.token_steps * base.dt * 1000)),
                                              4, Z.shape[1]))
    for vi, v in enumerate(vlist):
        t1 = time.time()
        cfg = dataclasses.replace(base, **VARIANTS[v])
        # reservoir-only STP: with --inherit-weight-scale (PLAN_ADDENDUM item 2, on by default for
        # --code kwta) it takes FROZEN's global weight_scale; otherwise it keeps its own (1.0)
        cfg = stp_res_weight_scale(cfg, frozen_ws, a.inherit_weight_scale)
        if a.engine == 'gpu':
            # Rate matching is always at gain 1: a lobe's operating point is defined
            # without the drive manipulation, so it is the same lobe in every drive mode
            # (a quiet drive would otherwise make the bisection chase the quiet rate).
            # (calibration sequences: the first n_cal tokens of episodes drawn from ALL episodes,
            # test ones included -- inputs only, no label; see config.unlabeled_inputs)
            Zc = np.stack([Z[i, :n_cal] for i in np.random.default_rng(0).choice(
                len(y), a.calib_batch, replace=False)])
            if v in fixed:                           # operating point given: no calibration
                f = _calib_field(cfg)
                cfg = dataclasses.replace(cfg, **{f: fixed[v]})
                calib_info[v] = dict(field=f, scale=fixed[v], fixed=True)
                print(f"  {v}: {f} fixed at {fixed[v]:.3f} (no calibration)", flush=True)
                if vi == 0 and need_target:
                    target = _gpu_rate(cfg, Zc, mu, sd)
            elif vi == 0:
                if a.target_hz is not None:
                    # the first variant sets the operating point: its scale is calibrated so
                    # its own write rate is --target-hz, and the later variants match that
                    f = _calib_field(cfg)
                    scale, bracketed, scan = _gpu_calibrate(cfg, Zc, mu, sd, a.target_hz,
                                                            a.calib_lo, a.calib_hi, scan=a.calib_scan,
                                                            nocross=a.calib_nocross)
                    cfg = dataclasses.replace(cfg, **{f: scale})
                    target = _gpu_rate(cfg, Zc, mu, sd)
                    calib_info[v] = dict(field=f, scale=scale, bracketed=bracketed,
                                         requested_target_hz=a.target_hz, rate_hz=target)
                    if scan is not None:
                        calib_info[v]['scan'] = scan
                        print(_scan_line(v, scan), flush=True)
                    print(f"  {v}: {f} {scale:.3f} -> {target:.2f} Hz (target {a.target_hz}, "
                          f"{'bracketed' if bracketed else 'NOT bracketed: ' + nocross_txt})", flush=True)
                elif need_target:
                    target = _gpu_rate(cfg, Zc, mu, sd)
            else:
                scale, bracketed, scan = _gpu_calibrate(cfg, Zc, mu, sd, target, a.calib_lo, a.calib_hi,
                                                        scan=a.calib_scan, nocross=a.calib_nocross)
                cfg = dataclasses.replace(cfg, **{_calib_field(cfg): scale})
                calib_info[v] = dict(field=_calib_field(cfg), scale=scale, bracketed=bracketed,
                                     target_hz=target, rate_hz=_gpu_rate(cfg, Zc, mu, sd))
                if scan is not None:
                    calib_info[v]['scan'] = scan
                    print(_scan_line(v, scan), flush=True)
                print(f"  {v}: {calib_info[v]['field']} {scale:.3f} -> "
                      f"{calib_info[v]['rate_hz']:.1f} Hz (target {target:.1f}, "
                      f"{'bracketed' if bracketed else 'NOT bracketed: ' + nocross_txt})", flush=True)
            ENC, END, READ, rates, DEC, HID, extra = _gpu_gate_variant(
                cfg, Z, Zq, kpos, mu, sd, a.batch, a.seed + 7 * len(res['lobes']) + 1,
                offsets, hidden=a.hidden_probe, drive=drive, u_offsets=u_offsets,
                ping_amps=ping_amps, ping_steps=ping_steps)
        else:
            with _quiet():
                torch.manual_seed(0)
                f = _calib_field(cfg)
                if v in fixed:                         # operating point given: no calibration
                    cfg = dataclasses.replace(cfg, **{f: fixed[v]})
                    calib_info[v] = dict(field=f, scale=fixed[v], fixed=True)
                    if vi == 0 and need_target:
                        target = write_rate_hz(cfg, calib, mu, sd)
                elif vi == 0:                          # the first variant sets the operating point
                    if need_target:                    # (only needed to match later variants)
                        target = write_rate_hz(cfg, calib, mu, sd)
                else:
                    cfg = dataclasses.replace(cfg, **{f: calibrate_scale(
                        cfg, calib, mu, sd, target_hz=target, hi=256.0, iters=10, field=f)})
            arrays = dict(Z=Z, Zq=Zq, kpos=kpos, mu=mu, sd=sd, drive=drive)
            E = len(y)
            ENC, END, READ = (np.zeros((E, a.n_res), np.float32) for _ in range(3))
            rates = np.zeros(E)
            with mp.get_context('spawn').Pool(a.workers, initializer=_gate_init,
                                              initargs=(dataclasses.asdict(cfg), arrays)) as pool:
                for i, (e, enc, end, read, r) in enumerate(
                        pool.imap_unordered(_gate_episode, range(E), chunksize=4)):
                    ENC[e], END[e], READ[e], rates[e] = enc, end, read, r
                    if (i + 1) % max(1, E // 5) == 0:
                        el = time.time() - t1
                        print(f"  {v}: {i + 1}/{E}, {el / 60:.1f} min, "
                              f"ETA {el / (i + 1) * (E - i - 1) / 60:.1f} min", flush=True)
        if v == 'FROZEN':                  # its global weight scale, for --inherit-weight-scale
            frozen_ws = cfg.weight_scale
        decay = None
        if a.engine == 'gpu' and offsets:
            decay = {}
            for i, k in enumerate(offsets):
                acc, n_te = probe_valid(DEC[:, i])
                decay[str(k)] = dict(acc=acc, n_test=n_te,
                                     ms_after_digit=k * a.token_steps * base.dt * 1000)
            print(f"  {v} forgetting curve (tokens after digit: acc): " +
                  ' '.join(f"{k}:{d['acc']:.2f}" for k, d in decay.items()), flush=True)
        hidden_acc = None
        if a.engine == 'gpu' and a.hidden_probe:
            hidden_acc = {k: probe(H) for k, H in HID.items()}
            hidden_acc['all'] = probe(np.concatenate([HID[k] for k in HIDDEN], 1))
            print(f"  {v} key from HIDDEN state at end of chunk: " +
                  ' '.join(f"{k}:{x:.2f}" for k, x in hidden_acc.items()), flush=True)
        u_probe = u_end = None
        if u_offsets:
            # key from the reservoir axons' facilitation u at the end of token kpos + k
            # (the first appearance of the digit is token kpos). A lobe without STP
            # (FROZEN) never moves u: it is the same constant in every episode, so the
            # probe has nothing to read and sits at its tie-break level. n_test is below the
            # full test set where kpos + k runs past the chunk (those episodes are dropped).
            u_probe = {}
            for i, k in enumerate(u_offsets):
                acc, n_te = probe_valid(extra['uoff'][:, i])
                u_probe[str(k)] = dict(acc=acc, n_test=n_te, constant=rows_constant(extra['uoff'][:, i]),
                                       ms_after_digit=k * a.token_steps * base.dt * 1000)
            print(f"  {v} key from STP u at the end of token kpos+k (k: acc[, n_test if < {len(sp['test'])}]): " +
                  ' '.join(f"{k}:{d['acc']:.2f}{'*' if d['constant'] else ''}"
                           f"{'' if d['n_test'] == len(sp['test']) else '(n=%d)' % d['n_test']}"
                           for k, d in u_probe.items()) +
                  ("   (* u constant across episodes: degenerate probe)"
                   if any(d['constant'] for d in u_probe.values()) else ""), flush=True)
            # PLAN's H1 probe: u at the end of the chunk (after the closing silent gap),
            # the same state --hidden-probe records as hidden_state_end_of_chunk['stp_u']
            u_end = dict(acc=probe(extra['uend']), n_test=int(len(sp['test'])),
                         constant=rows_constant(extra['uend']))
            print(f"  {v} key from STP u at the end of the chunk (H1 probe): {u_end['acc']:.3f}"
                  f"{' (u constant: degenerate probe)' if u_end['constant'] else ''}", flush=True)
        ping = None
        if ping_amps:
            # non-interfering ping read at the end of the chunk: uniform current on every
            # sensory neuron, no token content; the primary amplitude is chosen on
            # validation (first maximum, so the smaller amplitude on a tie) and reported on test
            ping = dict(ms=a.ping_ms, steps=ping_steps, amps={})
            for amp in ping_amps:
                acc, lam, va = ridge_probe_ex(
                    extra['ping'][amp][sp['train']], y[sp['train']], extra['ping'][amp][sp['val']],
                    y[sp['val']], extra['ping'][amp][sp['test']], y[sp['test']], a.keys)
                ping['amps'][str(amp)] = dict(acc=acc, val_acc=va, lam=lam,
                                              mean_count_per_neuron=float(extra['ping'][amp].mean()))
            best = primary_amp(ping_amps, {q: ping['amps'][str(q)]['val_acc'] for q in ping_amps})
            ping['primary'] = dict(amp=best, acc=ping['amps'][str(best)]['acc'],
                                   val_acc=ping['amps'][str(best)]['val_acc'],
                                   selected_on='validation')
            print(f"  {v} ping read at end of chunk, {a.ping_ms} ms (amp: test acc / val acc): " +
                  ' '.join(f"{q}:{ping['amps'][str(q)]['acc']:.2f}/{ping['amps'][str(q)]['val_acc']:.2f}"
                           for q in ping_amps) +
                  f" | primary amp {best}: {ping['primary']['acc']:.3f}", flush=True)
        wiring = cprobe = None
        if a.clusters or a.cluster_probe:
            with _quiet():
                tw = Lobe(cfg, mu, sd)                     # the calibrated lobe's wiring, for the record
            if a.clusters:
                wiring = tw.describe()['cluster']
                print(f"  {v} wiring: sensory fan-in of E neurons {wiring['sensory_fanin_exc_mean']:.2f} "
                      f"(own group {wiring['sensory_fanin_exc_own_mean']:.2f}; p_own {wiring['p_own']:.3f}"
                      f"{' CAPPED at 1' if wiring['p_own_capped'] else ''}, p_other {wiring['p_other']:.4f}), "
                      f"within-cluster E->E drawn density {wiring['within_cluster_density_drawn']:.3f} "
                      f"({wiring['within_cluster_merged_with_random']} pairs also random: larger weight kept)",
                      flush=True)
        if a.cluster_probe:
            tp = time.time()
            cprobe = _gpu_cluster_probe(cfg, mu, sd, probe_labels, sp, cluster_delays, cluster_groups,
                                        a.cluster_stim_current, a.cluster_stim_ms, a.cluster_ping_amp,
                                        a.cluster_ping_ms, a.cluster_baseline_ms, a.batch,
                                        a.seed * 100_003 + 90_001, template=tw)
            for dl, cp in cprobe.items():
                rt, pr, ur = cp['rates_hz'], cp['ping_response'], cp['u_probe']
                ratio = rt['silence_over_baseline']
                print(f"  {v} cluster probe, delay {dl} s: ping decode {cp['ping']['acc']:.3f} "
                      f"(val {cp['ping']['val_acc']:.3f}, chance {cp['ping']['chance']:.3f}) | u at ping "
                      f"{ur['acc']:.3f}{'*' if ur['constant'] else ''} | E rate Hz baseline "
                      f"{rt['baseline']:.2f}, stimulus {rt['stimulus']:.2f}, last {rt['silence_last_ms']:.0f} ms "
                      f"of silence {rt['silence_last']:.2f} (x{'nan' if ratio is None else '%.2f' % ratio}) | "
                      f"ping spikes/neuron stimulated {pr['stimulated_spikes_per_neuron']:.3f} vs other "
                      f"{pr['other_spikes_per_neuron']:.3f}", flush=True)
            print(f"  {v} cluster probe: {time.time() - tp:.0f} s  (* u constant across episodes: "
                  "degenerate probe)", flush=True)
        r = dict(encode_at_key=probe(ENC), end_of_chunk=probe(END), read_d0=probe(READ),
                 decay=decay, hidden_state_end_of_chunk=hidden_acc,
                 u_probe=u_probe, u_end_of_chunk=u_end, ping=ping,
                 write_rate_hz=float(rates.mean()), weight_scale=cfg.weight_scale,
                 rec_scale=cfg.rec_scale, stp_scope=cfg.stp_scope,
                 calibration=calib_info.get(v),
                 target_rate_hz=target, wall_min=(time.time() - t1) / 60)
        if wiring is not None:
            r['wiring'] = wiring
        if cprobe is not None:
            r['cluster_probe'] = cprobe
        res['lobes'][v] = r
        np.savez_compressed(os.path.join(a.out, f'gate_{v}.npz'), enc=ENC, end=END, read=READ)
        print(f"{v}: key at the digit {r['encode_at_key']:.3f} | end of chunk "
              f"{r['end_of_chunk']:.3f} | READ d=0 {r['read_d0']:.3f} | "
              f"{r['write_rate_hz']:.1f} Hz, scale {cfg.weight_scale:.2f}, rec {cfg.rec_scale:.2f} | "
              f"{r['wall_min']:.1f} min", flush=True)
    best = max((r['read_d0'] for r in res['lobes'].values()), default=0.0)
    res.update(passed=bool(best >= a.threshold), threshold=a.threshold, best_read_d0=best,
               chance=1 / a.keys, n_test=int(len(sp['test'])), episodes=a.episodes,
               config=dict(chunk=a.chunk, layer=a.layer, channels=a.channels, bias=a.bias,
                           gain=a.gain, token_steps=a.token_steps, n_res=a.n_res,
                           token_ms=a.token_steps * base.dt * 1000, engine=a.engine,
                           lobe_growth_at_step0=False,
                           code=a.code, k_active=a.k_active, sel_bias=a.sel_bias,
                           target_hz=a.target_hz, calib_lo=a.calib_lo, calib_hi=a.calib_hi,
                           calib_scan=a.calib_scan, stp_prefer_scale=STP_PREFER_SCALE,
                           inherit_weight_scale=a.inherit_weight_scale,
                           calib_nocross=a.calib_nocross,
                           clusters=a.clusters, clu_J=a.clu_J, clu_p=a.clu_p, in_sel=a.in_sel,
                           cluster_probe=(dict(
                               groups=cluster_groups, delays_s=cluster_delays,
                               stim_current=a.cluster_stim_current, stim_ms=a.cluster_stim_ms,
                               ping_amp=a.cluster_ping_amp, ping_ms=a.cluster_ping_ms,
                               baseline_ms=a.cluster_baseline_ms, background=a.bias, silence_current=0.0,
                               engine_seed=a.seed * 100_003 + 90_001, label_seed=a.seed + 3,
                               n_labels_per_group=int(np.bincount(probe_labels).min()),
                               split=dict(train=int(len(sp['train'])), val=int(len(sp['val'])),
                                          test=int(len(sp['test']))))
                               if a.cluster_probe else None),
                           # what sets the input standardisation and the rate-matching batch:
                           # token vectors only, drawn from all episodes (test included); no label
                           # and no probe outcome. Probes never see the test episodes in a fit.
                           unlabeled_inputs=dict(
                               standardisation='token vectors of all episodes, the query and the '
                                               'filler pool (test episodes included)',
                               rate_matching_batch='episodes drawn from all episodes '
                                                   '(test episodes included)',
                               labels_used=False),
                           # the window every rate match (target_hz, calibration.rate_hz) is
                           # measured on; write_rate_hz below is the mean over the WHOLE chunk,
                           # which is lower because the first tokens run hotter. It is not the target.
                           calib_window=dict(
                               what='first tokens of each calibration chunk' if a.engine == 'gpu'
                               else 'whole calibration chunks',
                               tokens=int(n_cal if a.engine == 'gpu' else Z.shape[1]),
                               ms=float((n_cal if a.engine == 'gpu' else Z.shape[1])
                                        * a.token_steps * base.dt * 1000)),
                           u_offsets=u_offsets, ping_amps=ping_amps, ping_ms=a.ping_ms,
                           ping_steps=ping_steps, input_ceiling=a.input_ceiling,
                           drive_mode=a.drive_mode, quiet=a.quiet, oracle_from=a.oracle_from,
                           # oracle uses the key position: a diagnostic, not a mechanism
                           oracle_diagnostic=a.drive_mode == 'oracle',
                           novelty_alpha=a.novelty_alpha, novelty_floor=a.novelty_floor,
                           fixed_scale=fixed,
                           mean_q=1.0 if drive is None else float(drive.mean())),
               key_position=dict(min=int(kpos.min()), max=int(kpos.max())),
               wall_min=(time.time() - t0) / 60, provenance=provenance(sys.argv, a.workers))
    if novelty is not None:
        res['novelty'] = novelty
    if a.drive_mode == 'oracle':
        res['config']['drive_note'] = ("ORACLE DIAGNOSTIC: the gain uses the key position "
                                       f"(quiet from {a.oracle_from}); it bounds a perfect "
                                       "salience signal and is not a mechanism")
        res['config']['quiet_tokens_per_episode'] = float((np.arange(Z.shape[1])[None, :]
                                                           >= np.asarray(oracle_end)[:, None]).sum(1).mean())
    _atomic_json(os.path.join(a.out, 'gate.json'), res)
    print(f"GATE {'PASSED' if res['passed'] else 'FAILED'}: best READ d=0 {best:.3f} "
          f"(threshold {a.threshold}, chance {1 / a.keys:.2f}, n_test {res['n_test']})",
          flush=True)


# ═════════════════════════════════════════════════════════════════
#  report
# ═════════════════════════════════════════════════════════════════

COLORS = {'FROZEN': '#009E73', 'STP': '#CC79A7', 'STDP': '#0072B2', 'STDP_STP': '#56B4E9',
          'ESN': '#E69F00', 'GRU': '#D55E00', 'ORACLE': '#000000', 'NOMEM': '#999999'}


def _ordered(res):
    """Known memories in display order, then any extras (e.g. ESN_<leak>)."""
    known = [m for m in ALL_MEMORIES if m in res]
    return known + sorted(m for m in res if m not in known)


def report(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta_p = json.load(open(os.path.join(a.out, 'prepare.json')))
    res = json.load(open(os.path.join(a.out, 'results.json')))
    probes, L, nk = meta_p['probes'], meta_p['chunk'], meta_p['keys']
    toks = [meta_p['gpt2_context'][str(d)]['tokens'] for d in probes]
    lines = [f"| memory | " + ' | '.join(f"d={d} ({t} tok)" for d, t in zip(probes, toks)) + ' |',
             '|---|' + '---|' * len(probes)]
    ctx = meta_p['gpt2_context']
    lines.append('| GPT-2 alone (whole text / last 1024) | ' + ' | '.join(
        f"{ctx[str(d)]['acc']:.2f} {'(ceiling)' if ctx[str(d)]['kind'] == 'CEILING' else '(window)'}"
        for d in probes) + ' |')
    for v in _ordered(res):
        r = res[v]
        cells = []
        for d in probes:
            g = r['gpt2_keyacc'][str(d)]
            p = r['probe'].get(str(d)) if r['probe'] else None
            cells.append(f"{g:.2f}" + (f" / {p:.2f}" if p is not None else ''))
        lines.append(f"| {v} | " + ' | '.join(cells) + ' |')
    table = '\n'.join(lines)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for k, key in enumerate(['gpt2_keyacc', 'probe']):
        for v in _ordered(res):
            if not res[v][key]:
                continue
            # ESN leaks share a colour and differ by line style (slow -> fast)
            ls = {'ESN_0.1': '-', 'ESN': '--', 'ESN_1.0': ':'}.get(v, '-')
            ax[k].plot(toks, [res[v][key][str(d)] for d in probes], marker='o', ls=ls,
                       color=COLORS.get(v, COLORS['ESN'] if v.startswith('ESN') else None),
                       label={'ESN': 'ESN (leak 0.3)', 'ESN_0.1': 'ESN (leak 0.1)',
                              'ESN_1.0': 'ESN (leak 1.0)'}.get(v, v), lw=1.6, ms=4)
        if key == 'gpt2_keyacc':
            ax[k].plot(toks, [ctx[str(d)]['acc'] for d in probes], 's--', color='#444',
                       label='GPT-2 alone', lw=1, ms=4)
        ax[k].axvline(WINDOW, color='#888', ls=':', lw=1)
        ax[k].axhline(1 / nk, color='#bbb', lw=0.8)
        ax[k].set_xscale('log'); ax[k].set_xlabel('tokens from key to question')
        ax[k].set_title({'gpt2_keyacc': 'GPT-2 names the key (via memory tokens)',
                         'probe': 'key decodable from memory (ridge probe)'}[key], fontsize=10)
        ax[k].spines[['top', 'right']].set_visible(False)
    ax[0].set_ylabel('accuracy (chance %.2f)' % (1 / nk)); ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'passkey.png'), dpi=150)
    with open(os.path.join(a.out, 'results_table.md'), 'w', encoding='utf-8') as f:
        f.write("Cells: GPT-2 key accuracy through memory tokens / ridge-probe accuracy "
                "(test episodes).\n\n" + table + '\n')
    print(table)
    print(f"wrote {os.path.join(a.out, 'passkey.png')} and results_table.md")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', type=int, default=400)
    p.add_argument('--keys', type=int, default=10, help='passkeys are 0..keys-1')
    p.add_argument('--chunk', type=int, default=64, help='tokens per chunk')
    p.add_argument('--layer', type=int, default=4, help='GPT-2 hidden layer written')
    p.add_argument('--channels', type=int, default=64, help='written vector size')
    p.add_argument('--pool', type=int, default=1500, help='distinct filler chunks')
    p.add_argument('--probes', default='0,1,2,4,8,16,32', help='distances (chunks) to read at')
    p.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('simulate')
    s.add_argument('--out', required=True)
    s.add_argument('--variants', default='FROZEN,STP,STDP,STDP_STP,ESN,ORACLE,NOMEM')
    s.add_argument('--n-res', type=int, default=300)
    s.add_argument('--target-hz', type=float, default=20.0)
    s.add_argument('--ping', type=float, default=0.0)
    s.add_argument('--lobe-seed', type=int, default=0)
    s.add_argument('--workers', type=int, default=4)
    s.add_argument('--force', action='store_true')
    t = sub.add_parser('train')
    t.add_argument('--out', required=True)
    t.add_argument('--variants', default='ORACLE,NOMEM,FROZEN,STP,STDP,STDP_STP,ESN,GRU')
    t.add_argument('--mem-tokens', type=int, default=4)
    t.add_argument('--rank', type=int, default=64)
    t.add_argument('--gru-hidden', type=int, default=128)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--wd', type=float, default=1e-2)
    t.add_argument('--batch', type=int, default=128)
    t.add_argument('--epochs', type=int, default=150)
    t.add_argument('--patience', type=int, default=15)
    t.add_argument('--sched', choices=['const', 'cosine'], default='const')
    t.add_argument('--seed', type=int, default=0)
    g = sub.add_parser('gate')
    g.add_argument('--out', required=True)
    g.add_argument('--episodes', type=int, default=1000)
    g.add_argument('--keys', type=int, default=10)
    g.add_argument('--chunk', type=int, default=64)
    g.add_argument('--layer', type=int, default=4)
    g.add_argument('--channels', type=int, default=64)
    g.add_argument('--pool', type=int, default=200)
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--variants', default='FROZEN,STP')
    g.add_argument('--n-res', type=int, default=300)
    g.add_argument('--bias', type=float, default=None,
                   help=f'dense code: resting current of every sensory neuron (default {DEFAULT_BIAS}); '
                        'kwta code: the background current of the neurons that are NOT selected '
                        '(REQUIRED: the dense default is no kwta operating point)')
    g.add_argument('--gain', type=float, default=None,
                   help=f'input current per unit of standardised channel value (default {DEFAULT_GAIN}; '
                        'REQUIRED with --code kwta)')
    g.add_argument('--code', choices=['dense', 'kwta'], default='dense',
                   help="input code: dense = every channel drives an ON and an OFF neuron "
                        "(default, unchanged); kwta = of v = [x, -x] the --k-active largest "
                        "(ties to the lower index) get max(--sel-bias + --gain*v, 0), all "
                        "other sensory neurons the background --bias")
    g.add_argument('--k-active', type=int, default=8, help='kwta: selected sensory neurons per token')
    g.add_argument('--sel-bias', type=float, default=0.0,
                   help='kwta: baseline current of a selected neuron')
    g.add_argument('--token-steps', type=int, default=20)
    g.add_argument('--lobe-seed', type=int, default=0)
    g.add_argument('--calib-n', type=int, default=6)
    g.add_argument('--threshold', type=float, default=0.7)
    g.add_argument('--workers', type=int, default=4)
    g.add_argument('--engine', choices=['cpu', 'gpu'], default='cpu',
                   help='gpu: batched lobe engine (lobe_gpu.py); FROZEN/STP only')
    g.add_argument('--batch', type=int, default=1000, help='episodes per GPU batch')
    g.add_argument('--calib-tokens', type=int, default=0,
                   help='GPU rate matching: tokens per sequence (0 = enough for >= 600 ms)')
    g.add_argument('--calib-batch', type=int, default=64, help='GPU rate matching: sequences')
    g.add_argument('--hidden-probe', action='store_true',
                   help='GPU only: also probe the key from the reservoir hidden state '
                        '(STP u/x, adaptation, V, synaptic currents) at the end of the chunk')
    g.add_argument('--decay-offsets', default='',
                   help="GPU only: e.g. '0,1,2,4,8,16' = also probe 2-token windows that "
                        "many tokens after the digit (within-chunk forgetting curve)")
    g.add_argument('--drive-mode', choices=DRIVE_MODES, default='full',
                   help='per-token input gain q_t on the sensory sheet (writes only; reads at 1): '
                        'full = gain 1 (unmodified); oracle = 1 before the key sentence ends, '
                        '--quiet after (ORACLE DIAGNOSTIC: uses the key position); '
                        'uniform = --quiet everywhere; novelty = from the token stream (no labels)')
    g.add_argument('--oracle-from', choices=['sentence_end', 'last_digit'], default='sentence_end',
                   help="oracle quiet phase starts after the key sentence (default) or right after "
                        "the digit's last appearance")
    g.add_argument('--quiet', type=float, default=1.0,
                   help='gain Q of the quiet tokens (--drive-mode oracle / uniform)')
    g.add_argument('--novelty-alpha', type=float, default=0.3,
                   help='novelty gate: running-mean rate of the expected token')
    g.add_argument('--novelty-floor', type=float, default=0.1,
                   help='novelty gate: lowest gain of an unsurprising token')
    g.add_argument('--fixed-scale', default='',
                   help="'VARIANT=VALUE,...': set that variant's calibration field (rec_scale "
                        "for STP_RES, weight_scale otherwise) and skip its calibration")
    g.add_argument('--target-hz', type=float, default=None,
                   help='GPU only: calibrate the FIRST variant (FROZEN: its weight_scale) so its '
                        'mean reservoir write rate is this many Hz (bisection, windows >= 600 ms); '
                        'later variants are then matched to the rate it reaches. Default: no '
                        'calibration of the first variant (weight scale 1)')
    g.add_argument('--calib-lo', type=float, default=CALIB_LO,
                   help='GPU only: lowest scale the rate matching tries')
    g.add_argument('--calib-hi', type=float, default=CALIB_HI,
                   help='GPU only: highest scale the rate matching tries')
    g.add_argument('--calib-scan', action=argparse.BooleanOptionalAction, default=None,
                   help='GPU rate matching (PLAN_ADDENDUM item 3): scan the rate over 7 interior scales '
                        '(+ the 2 ends), bisect every adjacent pair that brackets the target and, if '
                        'there are several crossings, take the one closest to 5 (=1/U) on a log scale. '
                        'Done for STP_RES whether or not the ends of [--calib-lo, --calib-hi] bracket '
                        'the target (its rate is flat or non-monotone in rec_scale at a few Hz); for '
                        "FROZEN's weight scale only if they do not. The scan (scales, rates, "
                        'crossings, chosen) is recorded in gate.json. Default: ON for --code kwta on '
                        '--engine gpu, OFF for the dense code (then: plain bisection, or the closest end '
                        'with bracketed=false). --no-calib-scan forces it off')
    g.add_argument('--inherit-weight-scale', action=argparse.BooleanOptionalAction, default=None,
                   help="PLAN_ADDENDUM item 2: STP_RES takes the global weight_scale of FROZEN (when "
                        'FROZEN was calibrated, by --target-hz, or fixed) before its own rec_scale is '
                        'matched, so the two lobes share one input pathway. Default: ON for --code '
                        'kwta (the registered operating point), OFF for the dense code, where '
                        'STP_RES keeps weight_scale 1.0 and only rec_scale is matched (the unchanged '
                        'gate). --no-inherit-weight-scale forces it off')
    g.add_argument('--calib-nocross', choices=['end', 'closest'], default='end',
                   help="--calib-scan, when NO pair of scanned scales brackets the target rate: "
                        "'end' (default, as before) takes the closest end of [--calib-lo, --calib-hi]; "
                        "'closest' takes the scanned scale (interior points included) whose rate is "
                        "closest to the target. bracketed is False either way and the choice is "
                        "recorded in calibration.scan")
    g.add_argument('--clusters', type=int, default=0,
                   help='structured recurrence (docs/passkey/clusters/PLAN.md): split the E reservoir '
                        'neurons into this many clusters, each with a paired sensory group, strong '
                        'within-cluster E->E synapses and group-selective sensory input; must divide '
                        'the excitatory reservoir neurons and the sensory neurons. 0 (default) = the '
                        'random reservoir, unchanged')
    g.add_argument('--clu-J', type=float, default=1.0,
                   help='--clusters: weight of a within-cluster E->E synapse in units of w_res_e '
                        '(under the same weight_scale / rec_scale / heterogeneity)')
    g.add_argument('--clu-p', type=float, default=0.4,
                   help='--clusters: probability of a within-cluster E->E synapse (added to the '
                        'random recurrent wiring)')
    g.add_argument('--in-sel', type=float, default=0.9,
                   help='--clusters: share of the expected sensory fan-in (k_in) of an E neuron drawn '
                        'from the sensory group paired with its cluster (capped at all of the group)')
    g.add_argument('--cluster-probe', action='store_true',
                   help='GPU only: after calibration, the cluster-memory probe on every variant: '
                        'baseline, a stimulus on sensory group c, a silence of each --cluster-delays, '
                        'a uniform ping read; c is decoded from the ping response (ridge, 600/200/200). '
                        'Records ping decoding, the u-probe at ping onset, the excitatory rate in the '
                        'baseline and in the silence, and the ping response by cluster')
    g.add_argument('--cluster-delays', default='0.5,1,2',
                   help='--cluster-probe: silences (seconds), each its own set of fresh lobes')
    g.add_argument('--cluster-groups', type=int, default=None,
                   help='--cluster-probe: number of stimulus groups / labels (default --clusters, '
                        'or 16 when --clusters is 0)')
    g.add_argument('--cluster-stim-current', type=float, default=5.5,
                   help='--cluster-probe: current on the stimulated sensory group (the others stay '
                        'at --bias)')
    g.add_argument('--cluster-stim-ms', type=float, default=100.0, help='--cluster-probe: stimulus duration')
    g.add_argument('--cluster-ping-amp', type=float, default=1.65,
                   help='--cluster-probe: uniform ping current on every sensory neuron')
    g.add_argument('--cluster-ping-ms', type=float, default=50.0, help='--cluster-probe: ping duration')
    g.add_argument('--cluster-baseline-ms', type=float, default=100.0,
                   help='--cluster-probe: baseline window before the stimulus (every sensory neuron '
                        'at --bias)')
    g.add_argument('--u-offsets', default='',
                   help="GPU only: e.g. '0,1,2,4' = ridge probe of the key from the reservoir "
                        "axons' STP facilitation u at the end of token kpos+k (kpos = the digit's "
                        "first appearance); for a lobe without STP u is constant and the probe "
                        "degenerate")
    g.add_argument('--ping-amps', default='',
                   help="GPU only: e.g. '0.8,1.65,3.3' = non-interfering ping reads at the end of "
                        "the chunk: this uniform current on every sensory neuron (no token "
                        "content) for --ping-ms; accuracy per amplitude and the "
                        "validation-selected primary")
    g.add_argument('--ping-ms', type=float, default=50.0, help='duration of a ping read')
    g.add_argument('--input-ceiling', action='store_true',
                   help="also probe the key from the digit token's input current vector alone "
                        "(no simulation), under the configured code and under the dense code "
                        "with the gate's default bias/gain")
    r = sub.add_parser('report')
    r.add_argument('--out', required=True)
    return ap


def main():
    a = build_parser().parse_args()
    {'prepare': prepare, 'simulate': simulate, 'train': train, 'report': report,
     'gate': gate}[a.stage](a)


if __name__ == '__main__':
    main()
