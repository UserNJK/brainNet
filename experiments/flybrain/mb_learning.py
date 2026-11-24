"""
mb_learning.py — odor-reward learning on the real fly mushroom body
===================================================================
Circuit: the FlyWire v783 mushroom-body subcircuit, wired exactly as in the
connectome -- all antennal-lobe projection neurons (PNs, 685), Kenyon cells
(KCs, 5,177), mushroom-body output neurons (MBONs, 96) and the APL inhibitory
neuron (2), with every connection among them (~393k edges).

Dynamics: the Shiu et al. LIF validated in flybrain_replicate.py.

Plasticity: bioneuron's three-factor rule (SparseSynapses.apply_stdp +
apply_neuromodulation, enable_reward_learning=True, NeuronParams defaults),
applied ONLY to KC->MBON synapses -- the site of associative memory in flies.
Each KC->MBON edge carries a plastic gain G in [w_min, w_max] = [0, 1],
initialised at 0.5; its effective weight is 2*G*(signed synapse count)*w_syn,
so G = 0.5 reproduces the connectome weight exactly.

Additions to the replication model (needed, documented, flagged on the CLI):
  * MBON background drive (--mbon_bg_hz): real MBONs fire spontaneously; without
    it MBONs are silent and the post-synaptic factor of the rule never occurs.
  * Pre/post tests reuse identical Poisson draws, so post-pre differences
    reflect weight changes only.

Protocol (per seed; seeds run in parallel as a batch):
  odors      A, B, C = random, disjoint sets of K glomeruli; each activates all
             uniglomerular PNs of those glomeruli at r_odor Hz (Poisson)
  pre-test   present A, B, C (n_test reps each, plasticity frozen)
  training   n_train trials of A + dopamine (reward); B/C never rewarded.
             (Under this rule an unrewarded trial has M = 0 -> no weight
             change, so unrewarded presentations are not simulated.)
  post-test  as pre-test
  readout    MBON population response per odor; learning = post - pre

Control: same protocol with PN->KC wiring shuffled (presynaptic PN identity
permuted across PN->KC edges, preserving every PN's out-degree and every KC's
in-degree) -- tests whether the real PN->KC wiring matters.

Usage (from ohToBeAlive/):
    python experiments/flybrain/mb_learning.py               # 8 seeds, real + shuffled
    python experiments/flybrain/mb_learning.py --seeds 2 --n_train 3 --cpu   # smoke test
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
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
try:
    from bioneuron.sparse_synapses import SparseSynapses
    from bioneuron.core import NeuronParams, NeuromodulatorState
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(ROOT / "src"))
    from sparse_synapses import SparseSynapses  # type: ignore
    from core import NeuronParams, NeuromodulatorState  # type: ignore

LIF = dict(v_0=-52.0, v_rst=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0,
           t_rfc=2.2, t_dly=1.8, w_syn=0.275, f_poi=250.0, dt=0.1)


# ── circuit ───────────────────────────────────────────────────────────────
def load_circuit(shuffle_pnkc: bool, rng: np.random.Generator):
    z = np.load(HERE / "data_mb" / "mb_circuit.npz")
    pre, post, w = z["pre"].astype(np.int64), z["post"].astype(np.int64), z["w"].astype(np.float32)
    role, glom = z["role"], z["glom"]
    if shuffle_pnkc:
        m = (role[pre] == "PN") & (role[post] == "KC")
        idx = np.where(m)[0]
        perm = rng.permutation(idx)
        pre = pre.copy(); w = w.copy()
        pre[idx] = pre[perm]; w[idx] = w[perm]          # move (PN, count) pairs together
    return dict(pre=pre, post=post, w=w, role=role, glom=glom, flyid=z["flyid"])


class MB:
    """Batched LIF on the MB circuit; KC->MBON edges carry plastic gains [E, B]."""

    def __init__(self, c, B, device, params: NeuronParams, seed=0,
                 mbon_bg_hz: float = 0.0, mbon_bg_syn: float = 5.0):
        self.dev, self.B, self.p = device, B, params
        role = c["role"]; N = len(role); self.N = N
        pre, post, w = (torch.from_numpy(c[k]).to(device) for k in ("pre", "post", "w"))
        rp, rq = role[c["pre"]], role[c["post"]]
        plast = torch.from_numpy((rp == "KC") & (rq == "MBON")).to(device)
        st = ~plast
        idx = torch.stack([post[st], pre[st]])
        self.WT = torch.sparse_coo_tensor(idx, w[st] * LIF["w_syn"], (N, N)).coalesce().to_sparse_csr()
        self.ppre, self.ppost = pre[plast], post[plast]
        self.pbase = w[plast] * LIF["w_syn"] * 2.0           # effective weight = pbase * G
        E = self.ppre.numel(); self.E = E
        self.G = torch.full((E, B), 0.5, device=device)
        self.role = role
        self.is_kc = torch.from_numpy(role == "KC").to(device)
        self.is_mbon = torch.from_numpy(role == "MBON").to(device)
        dt = LIF["dt"]
        self.a = math.exp(-dt / LIF["t_mbr"]); self.b = math.exp(-dt / LIF["tau"])
        self.c = LIF["tau"] / (LIF["tau"] - LIF["t_mbr"]) * (self.b - self.a)
        self.n_ref = round(LIF["t_rfc"] / dt); self.n_dly = round(LIF["t_dly"] / dt)
        # bioneuron rule constants (dt in ms)
        self.dpre = math.exp(-dt / params.tau_plus)
        self.dpost = math.exp(-dt / params.tau_minus)
        self.delig = math.exp(-dt / params.tau_elig)
        # spontaneous MBON activity: independent excitatory synaptic events into g
        # (real MBONs fire spontaneously; the Shiu LIF has no background activity)
        self.p_bg = mbon_bg_hz * dt * 1e-3
        self.w_bg = mbon_bg_syn * LIF["w_syn"]
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.reset_trial()

    def reset_trial(self):
        """Fresh trial: neurons at rest, traces cleared (= long inter-trial interval)."""
        N, B, d = self.N, self.B, self.dev
        self.v = torch.full((N, B), LIF["v_0"], device=d)
        self.g = torch.zeros((N, B), device=d)
        self.ref = torch.zeros((N, B), dtype=torch.int32, device=d)
        self.ring = [torch.zeros((N, B), device=d) for _ in range(self.n_dly)]
        self.ptr = 0
        self.tpre = torch.zeros((N, B), device=d)
        self.tpost = torch.zeros((N, B), device=d)
        self.elig = torch.zeros((self.E, B), device=d)

    def set_odor(self, stim: torch.Tensor, rate_hz: float):
        """stim: [N, B] bool -- which PNs receive Poisson drive in each batch column."""
        self.stim = stim.to(self.dev)
        self.p_kick = rate_hz * LIF["dt"] * 1e-3
        self.ref_len = torch.where(self.stim, 0, self.n_ref).to(torch.int32)

    @torch.no_grad()
    def step(self, learn: bool, dopamine: float) -> torch.Tensor:
        free = self.ref <= 0
        u = self.v - LIF["v_0"]
        self.v = torch.where(free, LIF["v_0"] + u * self.a + self.g * self.c, self.v)
        self.g = torch.where(free, self.g * self.b, self.g)
        self.ref = self.ref - 1
        spk = (self.v > LIF["v_th"]) & free
        s = spk.float()
        delayed = self.ring[self.ptr]
        if delayed.any():
            inp = self.WT @ delayed
            contrib = delayed[self.ppre] * self.pbase[:, None] * self.G
            inp = inp.index_add(0, self.ppost, contrib)
            self.g = self.g + inp * free
        if self.p_bg > 0:
            bg = (torch.rand((int(self.is_mbon.sum()), self.B), generator=self.gen,
                             device=self.dev) < self.p_bg).float() * self.w_bg
            self.g[self.is_mbon] += bg * free[self.is_mbon]
        self.ring[self.ptr] = s
        self.ptr = (self.ptr + 1) % self.n_dly
        kick = (torch.rand(self.stim.shape, generator=self.gen, device=self.dev) < self.p_kick) & self.stim
        self.v = self.v + kick.float() * (LIF["w_syn"] * LIF["f_poi"])
        self.v = torch.where(spk, torch.full_like(self.v, LIF["v_rst"]), self.v)
        self.g = torch.where(spk, torch.zeros_like(self.g), self.g)
        self.ref = torch.where(spk, self.ref_len, self.ref)
        if learn:
            self._plasticity(s, dopamine)
        return spk

    def _plasticity(self, s, dopamine):
        """bioneuron SparseSynapses.apply_stdp (reward mode) + apply_neuromodulation,
        batched over B. Verified against the class in self_test()."""
        p = self.p
        self.tpre = self.tpre * self.dpre
        self.tpost = self.tpost * self.dpost
        ltp = self.tpre[self.ppre] * s[self.ppost] * p.A_plus
        self.elig = self.elig * self.delig + ltp
        self.tpre = self.tpre + s
        self.tpost = self.tpost + s
        M = p.da_gain * (dopamine - 1.0)
        if M != 0.0:
            self.G = (self.G + p.neuromod_lr * M * self.elig * LIF["dt"]).clamp(p.w_min, p.w_max)


def self_test(c, device, params):
    """Feed one recorded spike train through bioneuron's SparseSynapses and through
    MB._plasticity; the KC->MBON gains must agree."""
    mb = MB(c, 1, device, params, seed=7, mbon_bg_hz=1000.0)
    glom = c["glom"]; g0 = sorted(set(glom) - {""})[:15]
    mb.set_odor(torch.from_numpy(np.isin(glom, g0))[:, None], 100.0)
    ref = SparseSynapses(mb.N, params, device)
    ref.pre, ref.post = mb.ppre.clone(), mb.ppost.clone()
    ref.w = mb.G[:, 0].clone(); ref.elig = torch.zeros(mb.E, device=device)
    ref.trace_pre.zero_(); ref.trace_post.zero_()
    mod = NeuromodulatorState(dopamine=2.0)
    for _ in range(1500):
        spk = mb.step(learn=True, dopamine=2.0)
        s1 = spk[:, 0].float()
        ref.apply_stdp(s1, LIF["dt"] * 1e-3, mod)
        ref.apply_neuromodulation(mod, LIF["dt"] * 1e-3)
    return float((ref.w - mb.G[:, 0]).abs().max()), float((mb.G[:, 0] - 0.5).abs().max())


# ── experiment ────────────────────────────────────────────────────────────
def make_odors(glom, B, K, rng):
    gl = np.array(sorted(set(glom) - {""}))
    odors = []
    for _ in range(B):
        pick = rng.choice(len(gl), 3 * K, replace=False)
        odors.append([set(gl[pick[i * K:(i + 1) * K]]) for i in range(3)])
    masks = []
    for o in range(3):
        m = np.stack([np.isin(glom, list(odors[b][o])) for b in range(B)], 1)
        masks.append(torch.from_numpy(m))
    return odors, masks


def present(mb, mask, steps, rate, learn=False, dopamine=1.0, da_from=0, da_to=0, noise_seed=None):
    mb.reset_trial()
    if noise_seed is not None:      # identical Poisson draws in pre- and post-tests
        mb.gen.manual_seed(noise_seed)
    mb.set_odor(mask, rate)
    cnt = torch.zeros(mb.N, mb.B, device=mb.dev)
    for t in range(steps):
        da = dopamine if (learn and da_from <= t < da_to) else 1.0
        cnt += mb.step(learn, da).float()
    return cnt


def run_condition(c, args, device, params, label):
    rng = np.random.default_rng(args.seed)
    B = args.seeds
    mb = MB(c, B, device, params, seed=args.seed, mbon_bg_hz=args.mbon_bg_hz,
            mbon_bg_syn=args.mbon_bg_syn)
    odors, masks = make_odors(c["glom"], B, args.K, rng)
    S = round(args.t_odor / LIF["dt"])
    T_train = round((args.t_odor + args.t_after) / LIF["dt"])
    da_from = round(args.da_start / LIF["dt"]); da_to = T_train

    def test(tag):
        kc, mbon = [], []
        for o in range(3):
            k_acc = torch.zeros(mb.N, B, device=device)
            for rep in range(args.n_test):
                k_acc += present(mb, masks[o], S, args.rate,
                                 noise_seed=10_000 * (args.seed + 1) + 100 * o + rep)
            kc.append((k_acc[mb.is_kc] > 0).cpu().numpy())          # KCs active in any rep
            mbon.append((k_acc[mb.is_mbon] / args.n_test).cpu().numpy())  # spikes / trial
        print(f"  [{label}] {tag}-test done", flush=True)
        return kc, mbon

    t0 = time.time()
    kc_pre, mb_pre = test("pre")
    mb.gen.manual_seed(args.seed + 777)
    G0 = mb.G.clone()
    for i in range(args.n_train):
        present(mb, masks[0], T_train, args.rate, learn=True,
                dopamine=args.dopamine, da_from=da_from, da_to=da_to)
    dG = (mb.G - G0)
    print(f"  [{label}] training done: mean |dG| {dG.abs().mean():.4f}, "
          f"edges changed >0.01: {(dG.abs() > 0.01).float().mean():.3f}", flush=True)
    kc_post, mb_post = test("post")

    res = []
    for b in range(B):
        kcA, kcB, kcC = (kc_pre[o][:, b] for o in range(3))
        jac = lambda x, y: float((x & y).sum() / max((x | y).sum(), 1))
        pre_tot = [float(mb_pre[o][:, b].sum()) for o in range(3)]
        post_tot = [float(mb_post[o][:, b].sum()) for o in range(3)]
        d = [(post_tot[o] - pre_tot[o]) / max(pre_tot[o], 1e-9) for o in range(3)]
        res.append(dict(
            odor_glomeruli=[sorted(odors[b][o]) for o in range(3)],
            kc_frac_active=[float(kc_pre[o][:, b].mean()) for o in range(3)],
            kc_overlap_AB=jac(kcA, kcB), kc_overlap_AC=jac(kcA, kcC),
            mbon_pre=pre_tot, mbon_post=post_tot,
            rel_change_A=d[0], rel_change_B=d[1], rel_change_C=d[2],
            specificity=d[0] - 0.5 * (d[1] + d[2]),
        ))
    return res, time.time() - t0


def summarize(res):
    f = lambda k: np.array([r[k] for r in res])
    kcf = np.array([r["kc_frac_active"] for r in res]).mean()
    out = dict(n_seeds=len(res), kc_frac_active_mean=float(kcf),
               kc_overlap_AB_mean=float(f("kc_overlap_AB").mean()),
               rel_change_A_mean=float(f("rel_change_A").mean()),
               rel_change_B_mean=float(f("rel_change_B").mean()),
               rel_change_C_mean=float(f("rel_change_C").mean()),
               specificity_mean=float(f("specificity").mean()),
               specificity_sem=float(f("specificity").std(ddof=1) / math.sqrt(len(res))) if len(res) > 1 else 0.0,
               seeds_A_gt_B_and_C=int(((f("rel_change_A") > f("rel_change_B")) & (f("rel_change_A") > f("rel_change_C"))).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8, help="independent flies/odor sets (batched)")
    ap.add_argument("--K", type=int, default=15, help="glomeruli per odor")
    ap.add_argument("--rate", type=float, default=100.0, help="PN drive (Hz)")
    ap.add_argument("--t_odor", type=float, default=500.0, help="ms")
    ap.add_argument("--t_after", type=float, default=200.0, help="ms simulated after odor in training")
    ap.add_argument("--da_start", type=float, default=200.0, help="ms into the trial dopamine starts")
    ap.add_argument("--dopamine", type=float, default=2.0, help="dopamine level during reward (baseline 1)")
    ap.add_argument("--mbon_bg_hz", type=float, default=1000.0, help="background synaptic events/s per MBON")
    ap.add_argument("--mbon_bg_syn", type=float, default=5.0, help="size of one background event (synapses)")
    ap.add_argument("--neuromod_lr", type=float, default=None,
                    help="override bioneuron's default consolidation rate (0.002)")
    ap.add_argument("--n_train", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_control", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    params = NeuronParams()
    params.enable_reward_learning = True
    if args.neuromod_lr is not None:
        params.neuromod_lr = args.neuromod_lr
    print(f"bioneuron rule: A_plus={params.A_plus} tau_plus={params.tau_plus}ms "
          f"tau_elig={params.tau_elig}ms neuromod_lr={params.neuromod_lr} da_gain={params.da_gain} "
          f"w=[{params.w_min},{params.w_max}]")

    rng = np.random.default_rng(args.seed)
    real = load_circuit(False, rng)
    r = real["role"]
    print("circuit:", {k: int((r == k).sum()) for k in ("PN", "KC", "MBON", "APL")},
          f"edges={len(real['pre']):,}  device={device}")
    t0 = time.time()
    dmax, moved = self_test(real, device, params)
    print(f"[self-test] batched rule vs SparseSynapses: max |dG| diff = {dmax:.2e} "
          f"(gains moved up to {moved:.3f})  {time.time()-t0:.1f}s")

    out = dict(args=vars(args), device=str(device))
    conds = [("real", False)] + ([] if args.no_control else [("shuffled_PN-KC", True)])
    for label, shuf in conds:
        c = real if not shuf else load_circuit(True, np.random.default_rng(args.seed + 1))
        res, sec = run_condition(c, args, device, params, label)
        out[label] = dict(summary=summarize(res), per_seed=res, seconds=round(sec, 1))
        s = out[label]["summary"]
        print(f"\n== {label} ({sec:.0f}s) ==")
        for k, v in s.items():
            print(f"  {k:>22}: {v:.4f}" if isinstance(v, float) else f"  {k:>22}: {v}")

    o = HERE / "results"; o.mkdir(exist_ok=True)
    fn = o / f"mb_learning{('_' + args.tag) if args.tag else ''}.json"
    fn.write_text(json.dumps(out, indent=2))
    print(f"\nsaved -> {fn}")


if __name__ == "__main__":
    main()
