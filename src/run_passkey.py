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
from lobe import Lobe, LobeConfig, VARIANTS, calibrate_scale, write_rate_hz, bisect_scale  # noqa: E402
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
                      drive=None):
    """Run every episode of one lobe variant on the batched GPU engine.
    Returns ENC, END, READ [E, n_res], per-episode write rates, and DEC
    [E, len(offsets), n_res]: counts over the 2 tokens starting k tokens after
    the digit (NaN where that window runs past the chunk). drive [E, L] is the
    per-token input gain of the writes (None: gain 1); reads are always at 1."""
    from lobe_gpu import BatchedLobe
    E = len(Z)
    ENC, END, READ = (np.zeros((E, cfg.n_res), np.float32) for _ in range(3))
    DEC = np.full((E, len(offsets), cfg.n_res), np.nan, np.float32)
    HID = {k: np.zeros((E, cfg.n_res), np.float32) for k in HIDDEN} if hidden else None
    rates = np.zeros(E)
    with _quiet():
        tmpl = Lobe(cfg, mu, sd)
    for i0 in range(0, E, batch):
        idx = np.arange(i0, min(E, i0 + batch))
        bl = BatchedLobe(tmpl, batch=len(idx), device='cuda', seed=seed * 100_003 + i0)
        C = bl.write_seq(Z[idx], drive=None if drive is None else drive[idx])   # [b, L, n_res]
        if hidden:            # end-of-chunk hidden state of the reservoir (after the gap)
            for k in HIDDEN:
                HID[k][idx] = getattr(bl, k)[:, bl.res].float().cpu().numpy()
        R = bl.read_seq(Zq)
        C = C.cpu().numpy()
        for j, e in enumerate(idx):
            p = int(kpos[e])
            ENC[e] = C[j, p:p + 4].sum(0)
            for i, k in enumerate(offsets):
                if p + k + 2 <= C.shape[1]:
                    DEC[e, i] = C[j, p + k:p + k + 2].sum(0)
        END[idx] = C[:, -4:].sum(1)
        READ[idx] = R.cpu().numpy()
        rates[idx] = C.sum(1).mean(1) / (C.shape[1] * cfg.token_steps * cfg.dt)
    return ENC, END, READ, rates, DEC, HID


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


def _gpu_calibrate(cfg, Zc, mu, sd, target, lo=0.25, hi=256.0, iters=10):
    """Bisect the variant's scale field (log scale, direction measured) on the
    GPU until the write rate matches target. Returns (scale, bracketed)."""
    field = _calib_field(cfg)
    return bisect_scale(lambda v: _gpu_rate(dataclasses.replace(cfg, **{field: v}), Zc, mu, sd),
                        target, lo, hi, iters)


def gate(a):
    """Distance-0 go/no-go: write the key chunk token by token with a
    near-threshold input code, then ask whether the key is decodable (ridge
    probe) at the digit itself and from a read after the whole chunk.
    --drive-mode scales each token's input current (a per-token gain q_t on the
    sensory sheet, writes only; see novelty_gate / build_drive): the default
    `full` is the unmodified write path."""
    vlist = [x.strip() for x in a.variants.split(',') if x.strip()]
    fixed = parse_fixed_scale(a.fixed_scale, vlist)
    if a.drive_mode not in DRIVE_MODES:
        raise SystemExit(f"--drive-mode must be one of {DRIVE_MODES}")
    if a.quiet < 0 or not 0 < a.novelty_alpha <= 1 or not 0 <= a.novelty_floor <= 1:
        raise SystemExit("need --quiet >= 0, 0 < --novelty-alpha <= 1, 0 <= --novelty-floor <= 1")
    if a.quiet != 1.0 and a.drive_mode not in ('oracle', 'uniform'):
        raise SystemExit("--quiet applies to --drive-mode oracle or uniform only")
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
                      gain=a.gain, token_steps=a.token_steps)
    offsets = [int(x) for x in a.decay_offsets.split(',') if x.strip()] if a.engine == 'gpu' else []

    def probe_valid(F):
        """Ridge probe on the episodes whose window exists (no NaN rows)."""
        ok = ~np.isnan(F).any(1)
        tr, va, te = (ix[ok[ix]] for ix in (sp['train'], sp['val'], sp['test']))
        return ridge_probe(F[tr], y[tr], F[va], y[va], F[te], y[te], a.keys)[0], int(len(te))
    calib = [Z[i] for i in np.random.default_rng(0).choice(len(y), a.calib_n, replace=False)]
    target = None
    calib_info = {}
    import multiprocessing as mp
    # the frozen (first) variant's rate is only needed to calibrate a later variant
    need_target = any(v not in fixed for v in vlist[1:])
    for vi, v in enumerate(vlist):
        t1 = time.time()
        cfg = dataclasses.replace(base, **VARIANTS[v])
        if a.engine == 'gpu':
            # Rate matching on a prefix long enough for short-term depression to
            # settle (>= 600 ms, ~3x tau_rec): a shorter window over-estimates an
            # STP lobe's rate. Long token durations need only a few tokens.
            n_cal = a.calib_tokens or int(np.clip(np.ceil(600.0 / (a.token_steps * base.dt * 1000)),
                                                  4, Z.shape[1]))
            # Rate matching is always at gain 1: a lobe's operating point is defined
            # without the drive manipulation, so it is the same lobe in every drive mode
            # (a quiet drive would otherwise make the bisection chase the quiet rate).
            Zc = np.stack([Z[i, :n_cal] for i in np.random.default_rng(0).choice(
                len(y), a.calib_batch, replace=False)])
            if v in fixed:                             # operating point given: no calibration
                f = _calib_field(cfg)
                cfg = dataclasses.replace(cfg, **{f: fixed[v]})
                calib_info[v] = dict(field=f, scale=fixed[v], fixed=True)
                print(f"  {v}: {f} fixed at {fixed[v]:.3f} (no calibration)", flush=True)
                if vi == 0 and need_target:
                    target = _gpu_rate(cfg, Zc, mu, sd)
            elif vi == 0:
                if need_target:
                    target = _gpu_rate(cfg, Zc, mu, sd)
            else:
                scale, bracketed = _gpu_calibrate(cfg, Zc, mu, sd, target)
                cfg = dataclasses.replace(cfg, **{_calib_field(cfg): scale})
                calib_info[v] = dict(field=_calib_field(cfg), scale=scale, bracketed=bracketed,
                                     target_hz=target, rate_hz=_gpu_rate(cfg, Zc, mu, sd))
                print(f"  {v}: {calib_info[v]['field']} {scale:.3f} -> "
                      f"{calib_info[v]['rate_hz']:.1f} Hz (target {target:.1f}, "
                      f"{'bracketed' if bracketed else 'NOT bracketed: closest end'})", flush=True)
            ENC, END, READ, rates, DEC, HID = _gpu_gate_variant(
                cfg, Z, Zq, kpos, mu, sd, a.batch, a.seed + 7 * len(res['lobes']) + 1,
                offsets, hidden=a.hidden_probe, drive=drive)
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
        r = dict(encode_at_key=probe(ENC), end_of_chunk=probe(END), read_d0=probe(READ),
                 decay=decay, hidden_state_end_of_chunk=hidden_acc,
                 write_rate_hz=float(rates.mean()), weight_scale=cfg.weight_scale,
                 rec_scale=cfg.rec_scale, stp_scope=cfg.stp_scope,
                 calibration=calib_info.get(v),
                 target_rate_hz=target, wall_min=(time.time() - t1) / 60)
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
    g.add_argument('--bias', type=float, default=18.0)
    g.add_argument('--gain', type=float, default=16.0)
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
    r = sub.add_parser('report')
    r.add_argument('--out', required=True)
    a = ap.parse_args()
    {'prepare': prepare, 'simulate': simulate, 'train': train, 'report': report,
     'gate': gate}[a.stage](a)


if __name__ == '__main__':
    main()
