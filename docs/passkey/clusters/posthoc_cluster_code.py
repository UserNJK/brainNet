"""POST HOC (not in PLAN.md): does the GPT-2 k-winners code fit the clusters?

Rebuilds the gate's token vectors exactly as `run_passkey.py gate` does (same text, layer,
projection, standardisation and split), applies the k-winners input code (k = 8), and maps every
selected sensory neuron to its cluster group (`lobe.cluster_partition`, the lobe seed's
partition). It reports:
  * how many distinct groups a token drives (digit tokens and all tokens);
  * how much of the key the input carries at the level of groups: a ridge probe of the key from
    the digit token's summed input current per group (C features), against the same probe on the
    full sensory current (128 features, the registered input-code ceiling).

    python docs/passkey/clusters/posthoc_cluster_code.py      -> posthoc_cluster_code.json
"""
import os, sys, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'experiments'))   # run_passkey.py, lobe.py
from run_passkey import load_gpt2, make_text, token_states, ridge_probe, input_vectors   # noqa: E402
from lobe import LobeConfig, cluster_partition                                         # noqa: E402

EPISODES, KEYS, CHUNK, POOL, SEED, LAYER, CH = 1000, 10, 64, 200, 0, 4, 64


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok, model = load_gpt2(dev)
    T = make_text(tok, EPISODES, KEYS, CHUNK, 1, POOL, SEED)
    H = token_states(model, T['key_ids'], LAYER, dev)
    Hq = token_states(model, T['query_ids'][None], LAYER, dev)[0]
    Hp = token_states(model, T['pool_ids'], LAYER, dev)
    P = (np.random.default_rng(SEED + 1).standard_normal((CH, H.shape[-1])) / np.sqrt(H.shape[-1])).astype(np.float32)
    Z, Zq, Zp = H @ P.T, Hq @ P.T, Hp @ P.T
    allz = np.r_[Z.reshape(-1, CH), Zq, Zp.reshape(-1, CH)]
    mu, sd = allz.mean(0).astype(np.float32), (allz.std(0) + 1e-6).astype(np.float32)
    y = T['keys']
    kpos = np.array([int(np.where(T['key_ids'][e] == T['key_tok'][y[e]])[0][0]) for e in range(len(y))])
    perm = np.random.default_rng(SEED + 2).permutation(EPISODES)
    n_tr, n_va = int(0.6 * EPISODES), int(0.2 * EPISODES)
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]

    def probe(F):
        return ridge_probe(F[tr], y[tr], F[va], y[va], F[te], y[te], KEYS)[0]

    out = {}
    Zdig = Z[np.arange(EPISODES), kpos]
    for C in (8, 16):
        cfg = LobeConfig(n_channels=CH, n_res=300, seed=0, bias=0.15, gain=3.0, token_steps=200,
                         code='kwta', k_active=8, sel_bias=3.0, clusters=C)
        _, group = cluster_partition(cfg, C)
        sel_thr = cfg.bias + 1e-6
        Xdig = input_vectors(cfg, Zdig, mu, sd)                       # [E, 128]
        Gdig = np.stack([Xdig[:, group == g].sum(1) for g in range(C)], 1)
        # distinct groups driven per token, digit tokens and a sample of all tokens
        def groups_driven(X):
            return np.array([len(np.unique(group[x > sel_thr])) for x in X])
        rng = np.random.default_rng(5)
        sample = Z[rng.integers(0, EPISODES, 2000), rng.integers(0, CHUNK, 2000)]
        Xall = input_vectors(cfg, sample, mu, sd)
        # group-pattern overlap between digits: mean Jaccard of the driven-group sets
        dsets = {}
        for e in range(EPISODES):
            dsets.setdefault(int(y[e]), []).append(frozenset(group[Xdig[e] > sel_thr]))
        typical = {d: max(set(v), key=v.count) for d, v in dsets.items()}
        jac = [len(typical[a] & typical[b]) / len(typical[a] | typical[b])
               for a in typical for b in typical if a < b]
        out[f'C{C}'] = dict(
            groups=C,
            groups_driven_digit_mean=float(groups_driven(Xdig).mean()),
            groups_driven_all_tokens_mean=float(groups_driven(Xall).mean()),
            key_from_sensory_current=float(probe(Xdig)),
            key_from_group_current=float(probe(Gdig)),
            most_common_digit_group_sets={str(d): sorted(int(g) for g in s) for d, s in typical.items()},
            mean_jaccard_between_digits=float(np.mean(jac)))
        print(f'C={C}:', json.dumps(out[f'C{C}'], indent=1))
    json.dump(dict(label='POST HOC, not in PLAN.md', **out),
              open(os.path.join(HERE, 'posthoc_cluster_code.json'), 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
