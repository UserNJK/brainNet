"""
flybrain_replicate.py — whole-brain fly connectome test for bioneuron
=====================================================================
Loads the FlyWire v630 adult Drosophila connectome (127,400 neurons, 14.7 M
connections) into
bioneuron's `SparseSynapses` edge store and re-implements the leaky
integrate-and-fire model of Shiu et al. (Nature 2024) on top of it:

    dv/dt = (v_0 - v + g) / t_mbr      (frozen while refractory)
    dg/dt = -g / tau                   (frozen while refractory)
    spike: v > v_th  ->  v = v_rst, g = 0, refractory 2.2 ms
           (synaptic input arriving during refractoriness is discarded, as in Brian2)
    synapse: g_post += w_syn * (signed synapse count), delay 1.8 ms
    stimulus: Poisson input straight onto v (one kick = 68.75 mV = instant spike)

Test: activate the 21 right-hemisphere sugar gustatory receptor neurons and
compare per-neuron firing rates against the authors' own Brian2 output
(results/example/sugarR.parquet in their repo, 30 trials x 1 s, 200 Hz).
v630 is used because that reference was generated on v630 -- 12% of the
neurons active in it do not exist in v783, so v783 cannot be compared 1:1.

Pass criteria (printed at the end):
  * Pearson r of log-rates over the union of active neurons
  * overlap of the top-20 most active neurons
  * the downstream feeding motor neurons (MN9) are driven

Two propagation paths are run:
  1. `SparseSynapses.propagate` (your class, unbatched) for a short window,
     to prove the batched path is numerically identical to it.
  2. A batched CSR matmul over the same (pre, post, w) tensors for all 30
     trials at once — this is the path that makes the full brain tractable.

Usage (from ohToBeAlive/):
    python experiments/flybrain/flybrain_replicate.py            # sugar, 30 trials
    python experiments/flybrain/flybrain_replicate.py --trials 5 # quick check
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parent.parent                    # ohToBeAlive/
sys.path.insert(0, str(ROOT))

# bioneuron's package dir is src/ (installed as `bioneuron`); fall back to src/
try:
    from bioneuron.sparse_synapses import SparseSynapses
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(ROOT / "src"))
    from sparse_synapses import SparseSynapses  # type: ignore

# ── Shiu et al. default parameters (model.py, default_params) ─────────────
P = dict(
    v_0=-52.0, v_rst=-52.0, v_th=-45.0,  # mV
    t_mbr=20.0, tau=5.0,                 # ms
    t_rfc=2.2, t_dly=1.8,                # ms
    w_syn=0.275,                         # mV per synapse
    r_poi=200.0,                         # Hz (the reference sugarR run)
    f_poi=250.0,
    dt=0.1,                              # ms (Brian2 default clock)
    t_run=1000.0,                        # ms
)

SUGAR_R = [
    720575940624963786, 720575940630233916, 720575940637568838,
    720575940638202345, 720575940617000768, 720575940630797113,
    720575940632889389, 720575940621754367, 720575940621502051,
    720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543,
    720575940632425919, 720575940633143833, 720575940612670570,
    720575940628853239, 720575940629176663, 720575940611875570,
]


# ── data ──────────────────────────────────────────────────────────────────
def load_connectome():
    """Edges + id map from the npz chunks shipped alongside this script."""
    parts = sorted(DATA.glob("edges_*.npz"))
    if not parts:
        raise FileNotFoundError(f"no edges_*.npz in {DATA}")
    pre, post, cnt = [], [], []
    for p in parts:
        z = np.load(p)
        pre.append(z["pre"]); post.append(z["post"]); cnt.append(z["w"])
    ids = np.load(DATA / "flyids.npz")["flyid"]
    return (np.concatenate(pre).astype(np.int64),
            np.concatenate(post).astype(np.int64),
            np.concatenate(cnt).astype(np.float32),
            ids)


def load_reference():
    z = np.load(DATA / "ref_sugarR.npz")
    return dict(zip(z["flyid"].tolist(), z["rate"].tolist()))


# ── model ─────────────────────────────────────────────────────────────────
class FlyLIF:
    """Batched LIF on a fixed connectome. State tensors are [N, B]."""

    def __init__(self, syn: SparseSynapses, batch: int, device, seed=0):
        self.syn, self.B, self.dev = syn, batch, device
        N = syn.N
        self.N = N
        # W^T as CSR so that  g_in = W^T @ spikes   (rows = post)
        idx = torch.stack([syn.post, syn.pre])
        self.WT = torch.sparse_coo_tensor(idx, syn.w, (N, N)).coalesce().to_sparse_csr()

        dt = P["dt"]
        a = math.exp(-dt / P["t_mbr"]); b = math.exp(-dt / P["tau"])
        self.a, self.b = a, b
        self.c = P["tau"] / (P["tau"] - P["t_mbr"]) * (b - a)   # exact g->v coupling
        self.n_ref = round(P["t_rfc"] / dt)
        self.n_dly = round(P["t_dly"] / dt)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.reset_state()

    def reset_state(self):
        N, B, d = self.N, self.B, self.dev
        self.v = torch.full((N, B), P["v_0"], device=d)
        self.g = torch.zeros((N, B), device=d)
        self.ref = torch.zeros((N, B), dtype=torch.int32, device=d)
        self.ring = [torch.zeros((N, B), device=d) for _ in range(self.n_dly)]
        self.ptr = 0

    def set_stimulus(self, idx: torch.Tensor, rate_hz: float):
        self.stim_idx = idx.to(self.dev)
        self.p_kick = rate_hz * P["dt"] * 1e-3
        self.kick = P["w_syn"] * P["f_poi"]
        self.ref_len = torch.full((self.N, 1), self.n_ref, dtype=torch.int32, device=self.dev)
        self.ref_len[self.stim_idx] = 0          # Poisson targets: no refractory

    def propagate(self, s: torch.Tensor, use_class: bool) -> torch.Tensor:
        if use_class:   # your SparseSynapses scatter-add, one trial at a time
            return torch.stack([self.syn.propagate(s[:, k]) for k in range(self.B)], 1)
        return self.WT @ s

    @torch.no_grad()
    def step(self, use_class=False) -> torch.Tensor:
        # 1. state update (Brian2 'groups' slot), exact for the linear system
        free = self.ref <= 0
        u = self.v - P["v_0"]
        v_new = P["v_0"] + u * self.a + self.g * self.c
        g_new = self.g * self.b
        self.v = torch.where(free, v_new, self.v)
        self.g = torch.where(free, g_new, self.g)
        self.ref = self.ref - 1
        # 2. threshold
        spk = (self.v > P["v_th"]) & free
        s = spk.float()
        # 3. synapses: deliver spikes from n_dly steps ago; queue current spikes
        delayed = self.ring[self.ptr]
        if delayed.any():
            # Brian2 clamps (unless refractory) variables, so input arriving at a
            # refractory neuron is discarded, not banked for later. Verified
            # spike-for-spike against Brian2 2.11 on a deterministic input train.
            self.g = self.g + self.propagate(delayed, use_class) * free
        self.ring[self.ptr] = s
        self.ptr = (self.ptr + 1) % self.n_dly
        #    Poisson kicks onto v of stimulated neurons
        k = torch.rand((self.stim_idx.numel(), self.B), generator=self.gen,
                       device=self.dev) < self.p_kick
        self.v[self.stim_idx] += k.float() * self.kick
        # 4. reset
        self.v = torch.where(spk, torch.full_like(self.v, P["v_rst"]), self.v)
        self.g = torch.where(spk, torch.zeros_like(self.g), self.g)
        self.ref = torch.where(spk, self.ref_len.expand_as(self.ref), self.ref)
        return spk


# ── experiment ────────────────────────────────────────────────────────────
def build(device):
    pre, post, cnt, ids = load_connectome()
    N = len(ids)
    syn = SparseSynapses.__new__(SparseSynapses)    # skip NeuronParams; fixed graph
    syn.N, syn.device, syn.params = N, device, None
    syn.pre = torch.from_numpy(pre).to(device)
    syn.post = torch.from_numpy(post).to(device)
    syn.w = torch.from_numpy(cnt * P["w_syn"]).to(device)
    return syn, ids


def check_equivalence(syn, stim, device, steps=300):
    """Run both propagation paths from identical RNG; spikes must match exactly."""
    out = []
    for use_class in (True, False):
        m = FlyLIF(syn, 2, device, seed=123)
        m.set_stimulus(stim, P["r_poi"])
        sig = torch.zeros(syn.N, 2, device=device)
        for _ in range(steps):
            sp = m.step(use_class)
            sig += sp.float()
        out.append(sig)
    diff = (out[0] - out[1]).abs().max().item()
    return diff, int(out[0].sum().item())


def run(trials, device, rate, seed):
    syn, ids = build(device)
    id2i = {int(f): i for i, f in enumerate(ids)}
    stim = torch.tensor([id2i[f] for f in SUGAR_R])
    print(f"connectome: {syn.N:,} neurons, {syn.pre.numel():,} edges "
          f"({int(syn.w.abs().sum().item() / P['w_syn']):,} synapses)  device={device}")

    t0 = time.time()
    diff, nspk = check_equivalence(syn, stim, device)
    print(f"[equivalence] SparseSynapses.propagate vs batched CSR, 300 steps: "
          f"max spike-count diff = {diff:.0f}  ({nspk} spikes)  {time.time()-t0:.1f}s")

    m = FlyLIF(syn, trials, device, seed=seed)
    m.set_stimulus(stim, rate)
    n_steps = round(P["t_run"] / P["dt"])
    counts = torch.zeros(syn.N, trials, device=device)
    t0 = time.time()
    for t in range(n_steps):
        counts += m.step().float()
        if (t + 1) % 2000 == 0:
            el = time.time() - t0
            print(f"  step {t+1:>6}/{n_steps}  {el:6.1f}s  "
                  f"({(t+1)/el:,.0f} steps/s, {trials} trials in parallel)", flush=True)
    sim_s = time.time() - t0
    rate_hz = (counts.sum(1) / (trials * P["t_run"] * 1e-3)).cpu().numpy()
    return ids, rate_hz, sim_s


def compare(ids, rate, ref, top=20):
    mine = {int(f): float(r) for f, r in zip(ids, rate) if r > 0}
    union = sorted(set(mine) | set(ref))
    a = np.array([mine.get(f, 0.0) for f in union])
    b = np.array([ref.get(f, 0.0) for f in union])
    r_lin = float(np.corrcoef(a, b)[0, 1])
    r_log = float(np.corrcoef(np.log1p(a), np.log1p(b))[0, 1])
    top_m = set(sorted(mine, key=mine.get, reverse=True)[:top])
    top_r = set(sorted(ref, key=ref.get, reverse=True)[:top])
    # neurons that fire in one model but not the other (>= 1 Hz)
    only_m = sum(1 for f in union if mine.get(f, 0) >= 1 and ref.get(f, 0) == 0)
    only_r = sum(1 for f in union if ref.get(f, 0) >= 1 and mine.get(f, 0) == 0)
    return dict(n_active_mine=len(mine), n_active_ref=len(ref), n_union=len(union),
                pearson_rate=r_lin, pearson_log1p=r_log,
                top20_overlap=len(top_m & top_r),
                active_only_mine=only_m, active_only_ref=only_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--rate", type=float, default=P["r_poi"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--t_run", type=float, default=P["t_run"], help="ms per trial")
    args = ap.parse_args()

    P["t_run"] = args.t_run
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    ids, rate, sim_s = run(args.trials, device, args.rate, args.seed)
    ref = load_reference()
    res = compare(ids, rate, ref)
    res.update(trials=args.trials, rate_hz=args.rate, sim_seconds=round(sim_s, 1),
               device=str(device))

    MN9 = [int(x) for x in np.load(DATA / "flyids.npz").get("mn9", np.array([]))]
    if MN9:
        m = {int(f): float(r) for f, r in zip(ids, rate)}
        res["mn9_rate_mine"] = [round(m.get(f, 0.0), 1) for f in MN9]
        res["mn9_rate_ref"] = [round(ref.get(f, 0.0), 1) for f in MN9]

    print("\n=== replication vs Shiu et al. Brian2 output (sugarR) ===")
    for k, v in res.items():
        print(f"  {k:>18}: {v:.3f}" if isinstance(v, float) else f"  {k:>18}: {v}")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "sugarR_compare.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "sugarR_rates_bioneuron.npz", flyid=ids, rate=rate)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
