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
from lobe import Lobe, LobeConfig, VARIANTS, calibrate_scale, write_rate_hz   # noqa: E402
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
        return (t + filler(L - len(t)))[:L]

    keys = np.arange(n_ep) % n_keys
    rng.shuffle(keys)
    return dict(keys=keys.astype(np.int64),
                key_ids=np.array([key_chunk(k) for k in keys], np.int64),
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


def ridge_probe(Xtr, ytr, Xva, yva, Xte, yte, n_cls, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
    """Standardise on train, choose lambda on val, refit on train+val, score test."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: (X - mu) / sd
    best = max(lams, key=lambda l: np.mean(
        np.argmax(f(Xva) @ ridge_fit(f(Xtr), ytr, n_cls, l), 1) == yva))
    W = ridge_fit(f(np.r_[Xtr, Xva]), np.r_[ytr, yva], n_cls, best)
    return float(np.mean(np.argmax(f(Xte) @ W, 1) == yte)), float(best)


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


def main():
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
    r = sub.add_parser('report')
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    {'prepare': prepare, 'simulate': simulate, 'train': train, 'report': report}[a.stage](a)


if __name__ == '__main__':
    main()
