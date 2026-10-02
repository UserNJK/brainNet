"""Feasibility: (1) full-context GPT-2 passkey ceiling, (2) key decodability from pooled hidden states."""
import numpy as np, torch, time
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.manual_seed(0); rng = np.random.default_rng(0)
dev = torch.device('cuda')
tok = GPT2TokenizerFast.from_pretrained('openai-community/gpt2')
m = GPT2LMHeadModel.from_pretrained('openai-community/gpt2', output_hidden_states=True).to(dev).eval()
L = 64
FILL = ["The grass is green.", "The sky is blue.", "The sun is yellow.", "Here we go.",
        "There and back again.", "The river runs to the sea.", "Birds sing in the morning.",
        "The road is long and quiet.", "Clouds drift over the hills.", "A cat sleeps by the door.",
        "The wind moves the tall trees.", "Night falls over the town."]
INTRO = "There is an important piece of information hidden inside a lot of irrelevant text. Find it and remember it."
KEYS = [str(i) for i in range(10)]
key_ids = [tok.encode(' ' + k)[0] for k in KEYS]
def filler_tokens(n):
    out = []
    while len(out) < n:
        out += tok.encode(' ' + FILL[rng.integers(len(FILL))])
    return out[:n]
def key_chunk(k):
    head = tok.encode(INTRO)
    ks = tok.encode(f" The pass key is {k}. Remember it. {k} is the pass key.")
    pre = int(rng.integers(0, L - len(head) - len(ks)))
    t = head + filler_tokens(pre) + ks
    return (t + filler_tokens(L - len(t)))[:L]
QUERY = tok.encode(" What is the pass key? The pass key is")

# (1) full-context ceiling, D filler chunks between key chunk and query
@torch.no_grad()
def ceiling(D, n=100):
    ok = 0
    for i in range(n):
        k = int(rng.integers(10))
        ids = key_chunk(KEYS[k]) + sum((filler_tokens(L) for _ in range(D)), []) + QUERY
        x = torch.tensor([ids], device=dev)
        lg = m(x).logits[0, -1]
        ok += int(int(torch.argmax(lg[key_ids])) == k)
    return ok / n
for D in [0, 1, 4, 8, 14]:
    print(f"full-context ceiling D={D:2d} ({(D+1)*L+len(QUERY)} tokens): acc over 10 keys = {ceiling(D):.2f}")

# (2) write decodability: pooled hidden state of the key chunk -> fixed random projection K -> ridge/NCM CV
@torch.no_grad()
def feats(n=600):
    H = {}; y = []
    for i in range(n):
        k = int(rng.integers(10)); y.append(k)
        hs = m(torch.tensor([key_chunk(KEYS[k])], device=dev)).hidden_states
        for layer in [4, 8, 12]:
            h = hs[layer][0]
            H.setdefault((layer, 'mean'), []).append(h.mean(0).cpu().numpy())
            H.setdefault((layer, 'last'), []).append(h[-1].cpu().numpy())
    return {k: np.array(v) for k, v in H.items()}, np.array(y)
t = time.time(); H, y = feats(); print(f"hidden states for 600 key chunks in {time.time()-t:.0f}s")
def cv_ridge(X, y, folds=5, lam=1.0):
    idx = np.arange(len(y)); acc = []
    for f in range(folds):
        te = idx % folds == f; tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = (X[tr] - mu) / sd; B = (X[te] - mu) / sd
        Y = np.eye(10)[y[tr]]
        W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ Y)
        acc.append(np.mean(np.argmax(B @ W, 1) == y[te]))
    return float(np.mean(acc))
P = np.random.default_rng(1).standard_normal((32, 768)) / np.sqrt(768)
for key, X in H.items():
    print(f"layer {key[0]:2d} {key[1]:4s}: full-768 ridge CV {cv_ridge(X, y, lam=1e-2):.2f} | random-proj K=32 {cv_ridge(X @ P.T, y, lam=1e-3):.2f}")

# (3) bottleneck options on the mean-pooled states: random vs PCA, K in {32,64,128}
@torch.no_grad()
def unlabeled(n=600, layer=4):
    X = []
    for i in range(n):
        r = rng.random()
        ids = key_chunk(KEYS[int(rng.integers(10))]) if r < 0.3 else (filler_tokens(L) if r < 0.9 else QUERY)
        X.append(m(torch.tensor([ids], device=dev)).hidden_states[layer][0].mean(0).cpu().numpy())
    return np.array(X)
for layer in [4, 12]:
    U = unlabeled(layer=layer); mu = U.mean(0)
    _, _, Vt = np.linalg.svd(U - mu, full_matrices=False)
    X = H[(layer, 'mean')]
    for K in [32, 64, 128]:
        Pr = np.random.default_rng(1).standard_normal((K, 768)) / np.sqrt(768)
        print(f"layer {layer:2d} K={K:3d}: random {cv_ridge(X @ Pr.T, y, lam=1e-3):.2f} | PCA {cv_ridge((X - mu) @ Vt[:K].T, y, lam=1e-3):.2f}")
