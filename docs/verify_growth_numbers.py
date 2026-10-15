"""
verify_growth_numbers.py — recompute the numbers the structural-plasticity
section of the paper cites (and those of the Design disclosures: realised random
additions, the out-degree capacity, pathway mix, the per-exemplar sweep, power by
simulation, compute totals), from the result files, and check the paper prints them.
These are substring checks inside the right part of the .tex: they do not check the
wording around a number, only that the number is there and no stale string is.

Reads the CORRECTED reruns (rowcount_grown_v2.json, rowcount_grown_nohomeo_v2.json).
The first runs (rowcount_grown.json, rowcount_grown_nohomeo.json) left the growth
cone and pruning running during tests and are superseded; see
docs/growth_v2_correction.md.

Each check formats the recomputed value the way the paper prints it and looks for
that exact string in the RIGHT PART of the .tex (abstract, growth section, ...),
with whitespace normalised, so a wrong number, a stale one, or a right number in
the wrong place all fail. A second list of STALE first-run strings must NOT appear
in the parts that were rewritten. Numeric assertions on the data (which seeds drop,
which favour which arm) back the wording of the text.

No scipy: the power figures use a noncentral-t integral written out below.

The final correction round adds: the bootstrap intervals recomputed exactly over all 8^8
resamples (the quoted intervals equal them to three decimals), the share of probe steps
derived from the stored sessions and the trial protocol, the percentage lost by seed 1, and
the wording checks for the claims that were softened (no demonstrated benefit, nearly the
same count, design-note contrasts that are not shown to predate any result).

    python verify_growth_numbers.py
"""
from __future__ import annotations
import os, re, json, glob, hashlib, itertools
from math import lgamma, log, sqrt, erf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = open(os.path.join(HERE, 'bioneuron_pattern_arxiv.tex'), encoding='utf-8').read()


def squash(s):
    return re.sub(r'\s+', ' ', s)


TEXS = squash(TEX)


def part(start, end):
    i = TEX.index(start); j = TEX.index(end, i)
    return squash(TEX[i:j])


ABSTRACT = part(r'\begin{abstract}', r'\end{abstract}')
INTRO = part(r'\section{Introduction}', r'\section{The BrainNet Architecture}')
GROWTH = part(r'\section{Turning the Growth Cone On}', r'\section{One Substrate')
INV_INTRO = part(r'\section{Every Experiment, and What It Established}',
                 r'\begin{table*}[!t]' + '\n' + r'\caption{Complete experiment inventory')
INVENTORY = part(r'\begin{table*}[!t]' + '\n' + r'\caption{Complete experiment inventory', r'\end{table*}')
LIMITS = part(r'\section{Limitations}', r'\section{What This Changes}')
CLOSING = part(r'\section{Closing}', r'\section*{Code and Data Availability}')
DECL = part(r'\section*{Declarations}', r'\begin{thebibliography}')
RESOURCES = part(r'\section{Resources}', r'\section{Closing}')


def arm(fn):
    D = json.load(open(os.path.join(HERE, fn)))
    return {s['seed']: s for s in D['sessions'] if s['condition'] == 'LEARN'}


F = arm('rowcount_study.json'); G = arm('rowcount_grown_v2.json')
R = arm('rowcount_random.json'); M = arm('rowcount_random_mean.json')
H = arm('rowcount_grown_nohomeo_v2.json')
G1 = arm('rowcount_grown.json'); H1 = arm('rowcount_grown_nohomeo.json')   # superseded, for the correction text
SEEDS = list(range(8))


def acc(A, ks=SEEDS):
    return np.array([A[s]['final_test']['0.00'] for s in ks])


def blk(A, bi, ks=SEEDS):
    return np.array([A[s]['test_blocks'][bi]['acc_by_noise']['0.00'] for s in ks])


def sf(d):
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def boot(d):
    rng = np.random.default_rng(0)
    m = rng.choice(d, size=(20000, len(d)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def collapsed(t):
    return t[-1] < 0.6 * max(t)


def drops(A):
    return [int((np.diff(np.array(A[s]['syn_trace'], float)) < -1000).sum()) for s in SEEDS]


# ── noncentral-t power, no scipy ──
def _Phi(x):
    return 0.5 * (1 + np.vectorize(erf)(np.asarray(x) / sqrt(2)))


def _sf_nct(t, df, ncp, K=4000):
    hi = df + 40 * sqrt(2 * df) + 60
    u = np.linspace(1e-9, hi, K)
    w = np.exp((df / 2 - 1) * np.log(u) - u / 2 - (df / 2) * log(2) - lgamma(df / 2)) * (u[1] - u[0])
    w /= w.sum()
    return float(np.sum(w * (1 - _Phi(t * np.sqrt(u / df) - ncp))))


def _tcrit(df, alpha=0.05):
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 2 * _sf_nct(mid, df, 0.0) > alpha else (lo, mid)
    return (lo + hi) / 2


def power(dz, n, alpha=0.05):
    df = n - 1; tc = _tcrit(df, alpha); ncp = abs(dz) * sqrt(n)
    return _sf_nct(tc, df, ncp) + (1 - _sf_nct(-tc, df, ncp))


def seeds_for(dz, target=0.8):
    return next(n for n in range(3, 400) if power(dz, n) >= target)


checks, stale = [], []


def expect(where, label, text):
    checks.append((label, text, squash(text) in where))


def not_expect(where, label, text):
    stale.append((label, text, squash(text) in where))


pm = lambda x: r'$%.3f\pm%.3f$' % (x.mean(), x.std(ddof=1))
pm1 = lambda x: r'$%.1f\pm%.1f$' % (x.mean(), x.std(ddof=1))
SD = lambda x: x.std(ddof=1)

# ═════════════ recomputed quantities ═════════════
aF, aG, aR, aM, aH = (acc(x) for x in (F, G, R, M, H))
syn0 = np.array([F[s]['n_synapses'] for s in SEEDS])
synG = np.array([G[s]['n_synapses'] for s in SEEDS], float)
dGF, dGR, dRF = aG - aF, aG - aR, aR - aF
pF = [sf(x) for x in (dGF, dGR, dRF)]
pH = holm(pF)
loGF, hiGF = boot(dGF); loGR, hiGR = boot(dGR)
dz = lambda d: d.mean() / SD(d)
dMF, dGM, dHG = aM - aF, aG - aM, aH - aG
tG = {s: G[s]['syn_trace'] for s in SEEDS}
tH = {s: H[s]['syn_trace'] for s in SEEDS}
dropsG, dropsH = drops(G), drops(H)
loner = [s for s in SEEDS if dropsG[s] > 0]
rest = [s for s in SEEDS if s not in loner]

# ═════════════ numeric assertions that back the wording ═════════════
assert abs(syn0.mean() - 2660) < 10, syn0.mean()
assert (dGF < 0).sum() == 7 and (dGF > 0).sum() == 1 and dGF[2] > 0, 'seven of eight seeds favour frozen; seed 2 the other way'
assert round(aG[2], 3) == 0.833 and round(aF[2], 3) == 0.722
assert ((dGR < 0).sum(), (dGR > 0).sum(), (dGR == 0).sum()) == (4, 2, 2)
assert ((dRF < 0).sum(), (dRF == 0).sum(), (dRF > 0).sum()) == (6, 1, 1)
assert ((dGM < 0).sum(), (dGM > 0).sum(), (dGM == 0).sum()) == (5, 2, 1)
assert ((dHG < 0).sum(), (dHG > 0).sum()) == (6, 2)
assert all(p < 1 for p in pH) and min(pH) > 0.2, pH            # no contrast survives Holm
assert [collapsed(tG[s]) for s in SEEDS] == [False] * 8        # 0/8 collapse in GROWN
assert loner == [1] and dropsG == [0, 1, 0, 0, 0, 0, 0, 0]
assert (tG[1][-2], tG[1][-1]) == (7695, 4961) and tG[1][-2] - tG[1][-1] == 2734
assert abs(tG[1][-1] / max(tG[1]) - 0.644) < 0.001
assert [collapsed(tH[s]) for s in SEEDS].count(True) == 3
assert [s for s in SEEDS if collapsed(tH[s])] == [0, 2, 4]
assert sum(dropsH) == 14 and sum(d > 0 for d in dropsH) == 7 and sum(dropsG) == 1
fr = sorted(round(tH[s][-1] / max(tH[s]), 2) for s in SEEDS if not collapsed(tH[s]))
assert fr[:2] == [0.62, 0.62], fr                               # "two more at 62%"
t350 = [tG[s][6] for s in SEEDS]
assert 7570 <= min(t350) and max(t350) <= 7730, t350            # plateau band by trial 350
assert [G[s]['syn_trace'][-1] for s in rest] == [G[s]['n_synapses'] for s in rest]
assert min(synG[rest]) == 7666 and max(synG[rest]) == 7742
wr = [G[s]['weight_mean'] for s in rest]
assert round(G[1]['weight_mean'], 3) == 0.167 and round(min(wr), 3) == 0.163 and round(max(wr), 3) == 0.205
assert round(blk(G, 4)[1], 3) == 0.667 and round(aG[1], 3) == 0.444
assert round(blk(G, 4)[4], 3) == 0.667 and round(aG[4], 3) == 0.444 and tG[4][-1] == tG[4][-2] == G[4]['n_synapses']
assert round(blk(G, 4)[7], 3) == 0.722 and round(aG[7], 3) == 0.5 and abs(tG[7][-1] - tG[7][-2]) < 5
assert round(max(G[1]['rate_trace']), 1) == 9.6 and G[1]['rate_trace'].index(max(G[1]['rate_trace'])) == 6
assert round(G[1]['rate_trace'][-1], 1) == 3.0
rG = np.array([G[s]['rate_trace'] for s in SEEDS]); rR = np.array([R[s]['rate_trace'] for s in SEEDS])
assert rG.size == 96 and round(rG.mean(), 1) == 3.2 and int((rG > 5).sum()) == 5 and int((rR > 5).sum()) == 7
peaks = sorted(max(H[s]['rate_trace']) for s in SEEDS)[-2:]
assert round(min(aH), 2) == 0.0 and round(max(aH), 2) == 0.78
# time course
for bi in (1, 2, 3, 4):
    dd = blk(G, bi) - blk(F, bi)
    assert abs(dd.mean()) < 0.05, (bi, dd.mean())
fav = [int(((blk(G, bi) - blk(F, bi)) > 0).sum()) for bi in (1, 2, 3, 4)]
assert min(fav) == 2 and max(fav) == 5, fav
assert round((blk(G, 4) - blk(F, 4)).mean(), 2) == -0.03 and round(dGF.mean(), 2) == -0.14
assert round(blk(R, 4).mean(), 3) == 0.694 and round(aR.mean(), 3) == 0.639
# the frozen arm is the tight one
assert round(SD(aF), 3) == 0.055 and round(SD(aG), 3) == 0.133 and round(SD(aR), 3) == 0.084 and round(SD(aM), 3) == 0.096
# leave-seed-1-out
gk, rk = acc(G, rest), acc(R, rest)
assert round(gk.mean(), 3) == 0.611 and round(rk.mean(), 3) == 0.643
dk = gk - acc(F, rest)
assert ((dk < 0).sum(), (dk > 0).sum()) == (6, 1)
# first runs, for the correction paragraph
d1 = acc(G1) - acc(F)
assert (d1 < 0).all() and round(d1.mean(), 3) == -0.167 and abs(sf(d1) - 0.0078125) < 1e-9
assert round(holm([sf(d1), sf(acc(G1) - aR), sf(dRF)])[0], 3) == 0.023
assert max(G1[s]['n_synapses'] - G1[s]['syn_trace'][-1] for s in SEEDS) == 757, 'the +757 of the correction box'
v1_coll = [s for s in SEEDS if collapsed(G1[s]['syn_trace'])]
assert v1_coll == [1, 7] and sum(collapsed(H1[s]['syn_trace']) for s in SEEDS) == 4

# ═════════════ repair round: facts behind the Design disclosures ═════════════
# (1) realised random additions, and the out-degree capacity of the initial wiring.
# The wiring is rebuilt with the same constructor the study used; the rebuilt counts
# must equal the stored ones, which guards against the constructor having drifted.
import sys
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import torch                                   # noqa: E402
torch.set_num_threads(1)
import pattern_battery as pb                   # noqa: E402

_KW = dict(N=150, n_pixels=9, n_classes=3, group_size=20, plastic=True, neuromod_lr=0.005,
           tau_elig=300.0, w_pix_out=0.8, p_pix_out=1.0)
ext_rp, ext_rm, cap, to_pix, mm, cross_mm = [], [], [], [], [], []
for s in SEEDS:
    b0, L0 = pb.build_pattern_net(seed=s, extra_random=0, **_KW)
    m0 = b0.synapses.mask.numpy().astype(bool)
    assert int(m0.sum()) == F[s]['n_synapses'], ('frozen wiring drifted', s)
    cap.append(int(np.maximum(50, m0.sum(1)).sum()))                 # per-neuron room under max_out = 50
    b1, _ = pb.build_pattern_net(seed=s, extra_random=5023, **_KW)
    m1 = b1.synapses.mask.numpy().astype(bool)
    assert int(m1.sum()) == R[s]['n_synapses_initial'] == R[s]['n_synapses'], ('random-plateau wiring drifted', s)
    b2, _ = pb.build_pattern_net(seed=s, extra_random=3868, **_KW)
    assert int(b2.synapses.mask.numpy().sum()) == M[s]['n_synapses_initial'], ('random-mean wiring drifted', s)
    ext_rm.append(M[s]['n_synapses_initial'] - F[s]['n_synapses'])
    add = m1 & ~m0
    ext_rp.append(int(add.sum()))
    px, out = np.array(L0.pixels), np.array(L0.outputs)
    to_pix.append(int(add[:, px].sum())); mm.append(int(add[np.ix_(out, out)].sum()))
    assert int(m0[:, px].sum()) == 0 and int(m0[np.ix_(out, out)].sum()) == 0     # frozen wiring has neither
    assert int(add[px, :].sum()) == 0                                                # no pixel is ever a presynaptic partner
    assert (m0.sum(1)[px] > 50).all(), m0.sum(1)[px]                                 # because every pixel starts above the cap of 50
ext_rp, cap = np.array(ext_rp), np.array(cap)
assert (ext_rp.min(), ext_rp.max(), round(ext_rp.mean())) == (4961, 5023, 4997), ext_rp
assert sorted(ext_rm) == [3868] * 8
n_full = [s for s in SEEDS if ext_rp[s] == 5023]
at_cap = [s for s in SEEDS if R[s]['n_synapses'] == cap[s]]
assert n_full == [4, 7] and at_cap == [0, 1, 2, 3, 5, 6], (n_full, at_cap)       # two get all 5023; six fill the cap
assert (cap.min(), cap.max(), round(cap.mean())) == (7645, 7680, 7666), cap
peak = np.array([max(tG[s]) for s in SEEDS], float)
over = peak / cap - 1
assert 0.003 < over.min() and over.max() < 0.012, over                           # every grown peak is 0.4-1.1% above the cap
assert 0.060 < np.mean(np.array(to_pix) / ext_rp) < 0.072 and 0.19 < np.mean(np.array(mm) / ext_rp) < 0.21
share_new_pathways = np.mean((np.array(to_pix) + np.array(mm)) / ext_rp)
assert round(100 * share_new_pathways) == 27, share_new_pathways
first_batch = np.mean([G[s]['syn_after_first_batch'] for s in SEEDS])
assert 5150 < first_batch < 5250, first_batch                                    # "about 5200 after the first 50 trials"
assert all(7570 <= tG[s][6] <= 7730 for s in SEEDS)                             # "near-full budget by trial 350"
assert (G1[1]['syn_trace'][-2], G1[1]['syn_trace'][-1], G1[7]['syn_trace'][-2], G1[7]['syn_trace'][-1]) == (7693, 2714, 7647, 2351)
assert (G1[1]['syn_trace'][-2] - G1[1]['syn_trace'][-1], G1[7]['syn_trace'][-2] - G1[7]['syn_trace'][-1]) == (4979, 5296)
assert tG[7][-1] >= tG[7][-2] - 5                                                # seed 7 loses nothing in the rerun

# (2) the finer per-exemplar sweep (secondary, post hoc): mean of exemplar_acc over the 18 held-out exemplars
sweep = lambda A: np.array([np.mean(list(A[s]['exemplar_acc'].values())) for s in SEEDS])
swF, swM, swR = sweep(F), sweep(M), sweep(R)
assert [round(x.mean(), 3) for x in (swF, swM, swR)] == [0.713, 0.673, 0.633]
for a_, b_, p_ in ((swM, swF, 0.125), (swR, swM, 0.039), (swR, swF, 0.016)):
    d_ = a_ - b_
    assert (d_ < 0).sum() == 7 and round(sf(d_), 3) == p_, (d_, sf(d_))

# (3) binomial SD of an 18-probe score, and the frozen arm's SD against it
binom = lambda p: sqrt(p * (1 - p) / 18)
assert round(binom(0.729), 3) == 0.105 and round(binom(0.590), 3) == 0.116
assert SD(aF) < binom(aF.mean())                                                 # "the frozen arm's SD is smaller than the binomial figure"
assert round(binom(0.7), 2) == 0.11 and round(binom(0.6), 2) == 0.12            # "0.11--0.12 at accuracies of 0.6--0.7"

# (4) power of the exact sign-flip test itself, by simulation (normal paired differences, n = 8)
_signs = np.array(list(itertools.product([-1, 1], repeat=8)), float)
_rng = np.random.default_rng(20261014)


def exact_power(dz_, reps=20000, block=2000):
    r1 = r3 = 0
    for _ in range(reps // block):
        x = _rng.standard_normal((block, 8)) + dz_
        p_ = ((np.abs(x @ _signs.T) / 8) >= np.abs(x.mean(1))[:, None] - 1e-12).mean(1)
        r1 += int((p_ <= 0.05).sum()); r3 += int((p_ <= 0.05 / 3).sum())
    return r1 / reps, r3 / reps


pe_p, pe_p3 = exact_power(abs(dz(dGR))); pe_h, _ = exact_power(abs(dz(dGF)))
print(f'(info) exact sign-flip power at n=8: d_z {abs(dz(dGR)):.3f}: {pe_p:.3f} (alpha/3: {pe_p3:.3f}); d_z {abs(dz(dGF)):.3f}: {pe_h:.3f}')
assert abs(pe_p - 0.265) < 0.012 and abs(pe_p3 - 0.12) < 0.012 and abs(pe_h - 0.54) < 0.015, (pe_p, pe_p3, pe_h)
# (a 1,000,000-replication run of the same simulation gave 0.2648 (se 0.0004), 0.1203 and 0.5379, so the exact-test power
# at d_z 0.564 is 0.26 to two decimals, not 0.27; the 20000-replication values here have se about 0.003)

# (5) compute totals: the rule stated in the Declarations
def _hours(path):
    D = json.load(open(path)); acc_ = []
    stack = [D]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            for k, v in o.items():
                if k == 'wall_s' and isinstance(v, (int, float)):
                    acc_.append(v)
                else:
                    stack.append(v)
        elif isinstance(o, list):
            stack.extend(o)
    return sum(acc_) / 3600
_seen, tot_main = set(), 0.0
for fn in sorted(glob.glob(os.path.join(HERE, '*.json'))):
    if os.path.basename(fn).startswith('_stray'):
        continue
    h_ = hashlib.md5(open(fn, 'rb').read()).hexdigest()
    if h_ in _seen:
        continue
    try:
        hr = _hours(fn)
    except Exception:
        continue
    if hr:
        _seen.add(h_); tot_main += hr
stray = _hours(os.path.join(HERE, '_stray_agent_run_grown_nohomeo_20260924_1545.json'))
long_arms = _hours(os.path.join(HERE, 'rowcount_long', 'aggregate.json'))
long_frozen = _hours(os.path.join(HERE, 'rowcount_long_frozen', 'aggregate.json'))
print(f'(info) wall time: top-level distinct {tot_main:.3f} h; stray {stray:.3f} h; 6000-trial arms {long_arms:.3f} h, frozen {long_frozen:.3f} h; '
      f'with stray {tot_main + stray + long_arms + long_frozen:.2f} h, without {tot_main + long_arms + long_frozen:.2f} h')
assert [round(x, 1) for x in (tot_main, tot_main + stray, long_arms, long_frozen, long_arms + long_frozen,
                              tot_main + stray + long_arms + long_frozen, tot_main + long_arms + long_frozen)] \
    == [19.0, 23.4, 14.9, 0.5, 15.4, 38.8, 34.4]

# ═════════════ final round: exact bootstrap, probe-step share, seed 1 ═════════════
# (1) The percentile bootstrap of eight paired differences, enumerated exactly: all 8^8 ordered resamples, through the
# 6435 count vectors and their multinomial weights. np.percentile's linear rule on the sorted 8^8 resamples puts the 2.5%
# point at sorted index 0.025 * (8^8 - 1); boot() above is the 20000-resample Monte Carlo version analyze_structure.py uses.
from math import factorial


def _compositions(n, k):
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest_ in _compositions(n - i, k - 1):
            yield (i,) + rest_


_C = np.array(list(_compositions(8, 8)))
_cnt = np.array([factorial(8) // int(np.prod([factorial(int(c)) for c in row])) for row in _C], dtype=np.int64)
assert len(_C) == 6435 and _cnt.sum() == 8 ** 8


def boot_exact(d, q=(2.5, 97.5)):
    m = (_C * np.asarray(d, float)).sum(1) / 8
    o = np.argsort(m, kind='stable'); m, c = m[o], _cnt[o]
    cum = np.cumsum(c); n = 8 ** 8
    at = lambda i: float(m[np.searchsorted(cum, i, side='right')])      # value of the i-th sorted resample (0-based)
    out = []
    for qq in q:
        pos = qq / 100 * (n - 1); i0 = int(np.floor(pos))
        out.append(at(i0) + (pos - i0) * (at(min(i0 + 1, n - 1)) - at(i0)))
    return tuple(out), m, cum


exGF, exGR, exRF = (boot_exact(d)[0] for d in (dGF, dGR, dRF))
assert [round(x, 3) for x in exGF] == [-0.243, -0.035] and [round(x, 3) for x in exGR] == [-0.104, 0.007] \
    and [round(x, 3) for x in exRF] == [-0.160, -0.014], (exGF, exGR, exRF)
assert (round(loGF, 3), round(hiGF, 3), round(loGR, 3), round(hiGR, 3)) == (-0.243, -0.035, -0.104, 0.007)   # MC = exact, to 3 decimals
exHG, mHG, cumHG = boot_exact(dHG)                                           # NO-HOMEO minus GROWN, not quoted in the paper
assert [round(x, 3) for x in exHG] == [-0.451, -0.042], exHG
assert round(boot(dHG)[0], 3) == -0.444                                      # the 20000-resample, seed-0 value stored in structure_stats.json
# The lower end is close to the edge of an atom of the discrete distribution: the exact probability of a resampled mean
# <= -65/144 = -0.4514 is 0.0258, only 0.0008 above 0.025 (0.7 standard errors of a 20000-resample estimate, SE 0.0011),
# and 0.0216 below that atom, so a Monte Carlo run of 20000 resamples lands on -0.4514 or on the next atom, -0.4444
# (200 seeds: -0.451 in 148, -0.444 in 52).
_k = np.searchsorted(mHG, -65 / 144 + 1e-9, side='right') - 1
_k0 = np.searchsorted(mHG, -65 / 144 - 1e-9, side='right') - 1
assert abs(mHG[_k] + 65 / 144) < 1e-9 and 0.0255 < cumHG[_k] / 8 ** 8 < 0.0262 and 0.0212 < cumHG[_k0] / 8 ** 8 < 0.0220
print(f'(info) exact bootstrap CIs: GROWN-FROZEN [{exGF[0]:.4f},{exGF[1]:.4f}], GROWN-RANDOM-PLATEAU [{exGR[0]:.4f},{exGR[1]:.4f}], '
      f'RANDOM-PLATEAU-FROZEN [{exRF[0]:.4f},{exRF[1]:.4f}], NO-HOMEO-GROWN [{exHG[0]:.4f},{exHG[1]:.4f}] '
      f'(P(mean <= -65/144) = {cumHG[_k] / 8 ** 8:.4f}, below it {cumHG[_k0] / 8 ** 8:.4f}; Monte Carlo seed 0: {boot(dHG)[0]:.4f})')

# (2) the share of probe steps in a growth session, from the stored sessions and the trial protocol
K = pb.SESSION_LOOP_KW
steps_trial = K['stim_steps'] + K['response_steps'] + K['settle_steps']          # stimulus + response + consolidation
steps_probe = K['stim_steps'] + K['response_steps']                              # PatternLoop.present(): no consolidation phase
warm = K['warmup_steps']
assert (steps_trial, steps_probe, warm) == (240, 120, 300)
_odd_in_18ths = 0
for A_ in (G, H):
    for s_ in SEEDS:
        ss_ = A_[s_]
        assert ss_['n_trials'] == 600 and [b['trial'] for b in ss_['test_blocks']] == [0, 120, 240, 360, 480, 600]
        assert all(b['novel_entropy'] is not None for b in ss_['test_blocks'])   # legacy blocks also probe the novel patterns
        for b in ss_['test_blocks']:
            v_ = b['acc_by_noise']['0.00'] * 18
            assert abs(v_ - round(v_)) < 1e-9, v_                                # scores are k/18
            _odd_in_18ths += int(round(v_)) % 2
        assert len(ss_['exemplar_acc']) == 18 and all(abs(a_ * 10 - round(a_ * 10)) < 1e-9 for a_ in ss_['exemplar_acc'].values())
assert _odd_in_18ths > 0                                                         # an odd k/18 occurs, so 18 (not 9 or 6) probes per block
import inspect                                                                   # noqa: E402
_src = inspect.getsource(pb.run_session)
assert 'yv = trng.integers(0, n_classes, size=probes_per_noise)' in _src \
    and 'preds = lp.probe([E[e]] * exemplar_reps)' in _src                       # novel probes as many as held-out; sweep = 10 presentations
n_blocks, n_probe_block, n_sweep = 6, 18 + 18, 18 * 10
n_probes = n_blocks * n_probe_block + n_sweep
n_trials_ = 600
share = n_probes * steps_probe / (n_trials_ * steps_trial + warm + n_probes * steps_probe)
assert n_probes == 396 and round(100 * share, 1) == 24.8, share
print(f'(info) probe steps: {n_probes} probes x {steps_probe} steps = {n_probes * steps_probe} of '
      f'{n_trials_ * steps_trial + warm + n_probes * steps_probe} simulated steps ({100 * share:.2f}%)')

# (3) how much of its peak connectivity seed 1 loses
loss1 = (tG[1][-2] - tG[1][-1]) / tG[1][-2]                                      # lost in the final batch, relative to the count before it
assert 1 / 3 < loss1 < 0.36 and 1 / 3 < 1 - tG[1][-1] / max(tG[1]) < 0.36, loss1  # "more than a third" (35.5% of the count; 35.6% below its peak)

# file times of the result files (information only: a clone or a copy resets them)
for fn_ in ('rowcount_grown.json', 'rowcount_random.json', 'rowcount_random_mean.json', 'rowcount_grown_nohomeo.json',
            'rowcount_grown_v2.json', 'rowcount_grown_nohomeo_v2.json'):
    import datetime                                                              # noqa: E402
    print('(info) file time', fn_, datetime.datetime.fromtimestamp(os.path.getmtime(os.path.join(HERE, fn_))).strftime('%Y-%m-%d %H:%M'))

# ═════════════ the right strings in the right places ═════════════
# design disclosures
expect(GROWTH, 'random arms neither grow nor prune', 'The random arms neither grow nor prune')
expect(GROWTH, 'requested vs realised', r'$5023$ extra synapses \emph{requested}')
expect(GROWTH, 'realised range', f'The count realised is ${ext_rp.min()}$--${ext_rp.max()}$ (mean ${ext_rp.mean():.0f}$): two seeds receive all $5023$')
expect(GROWTH, 'cap capacity', f'a capacity of ${cap.min()}$--${cap.max()}$ synapses by seed (mean ${cap.mean():.0f}$)')
expect(GROWTH, 'cap overshoot', f'every seed\'s peak lies ${100 * over.min():.1f}$--${100 * over.max():.1f}\\%$ above it')
expect(GROWTH, 'pathway shares', f'About ${100 * np.mean(np.array(to_pix) / ext_rp):.0f}\\%$ of the \\textsc{{random-plateau}} additions end on the sensory pixels')
expect(GROWTH, 'pathway share motor', f'about ${100 * np.mean(np.array(mm) / ext_rp):.0f}\\%$ connect motor neurons to motor neurons')
expect(GROWTH, 'pathway share new', f'about ${100 * share_new_pathways:.0f}\\%$ of the \\textsc{{random-plateau}} additions join pathways')
expect(GROWTH, 'budget early', f'about ${round(first_batch, -2):.0f}$ synapses after the first 50 trials')
expect(GROWTH, 'pre-specified defined', "``Pre-specified'' in this section means only that they stand in the note, which we take from its file time to have been fixed before the reruns, not before any data had been seen")
expect(GROWTH, 'design note not a registration', 'The note is not a registration. Version control first records it on 2026-10-01, together with the data, and no earlier copy exists')
expect(GROWTH, 'design note text postdates first grown run', "the text shows that parts of it were written after the first \\textsc{grown} run: it sizes \\textsc{random-mean} by that run's final synapse count and already records the harness fault and the reruns. We therefore cannot show that the endpoint and the contrasts predate any result")
expect(GROWTH, 'noise stream', 'Every probe step draws from the same global noise stream as training')
expect(GROWTH, 'step counter', 'The step counter that schedules homeostatic scaling and growth sweeps advances during probes')
expect(GROWTH, 'live-network probes', 'so every test is a live-network probe of this kind')
expect(GROWTH, 'measurement noise', r'$1/18=0.056$ and, if the probes were independent draws, would have a binomial SD of $0.11$--$0.12$ at accuracies of $0.6$--$0.7$')
expect(GROWTH, 'fault may have inflated', 'the fault may have inflated the first result, and that is as far as we can go')
expect(GROWTH, 'first-run drops', 'seed~1 loses $2734$ synapses in the rerun against $4979$ in the first run, and seed~7, which lost $5296$, loses none')
expect(GROWTH, 'not a test of placement alone', 'is not a test of placement alone')
expect(GROWTH, 'sweep dose response', f'${swF.mean():.3f}$ for \\textsc{{frozen-structure}}, ${swM.mean():.3f}$ for \\textsc{{random-mean}} and ${swR.mean():.3f}$ for \\textsc{{random-plateau}}')
expect(GROWTH, 'sweep p-values', f'($p={sf(swM - swF):.3f}$, ${sf(swR - swM):.3f}$, ${sf(swR - swF):.3f}$ for')
expect(GROWTH, 'no-homeo probe caveat', 'which has no counterpart matched for synapse count or turnover')
expect(LIMITS, 'step-0 measured; grown-arm population statistics unmeasured', r"We did not measure the effect on the grown arms' population statistics (their mean, SD, collapse count or the \textsc{grown}--\textsc{frozen} contrast)")
# the simulated powers sit within Monte Carlo error (se about 0.003 at 20000 reps) of 0.2648 / 0.1203 / 0.5379, so the paper
# prints the rounded values and the assertions above bound them (a 10^6-rep run gave 0.2648, 0.1203, 0.5379)
expect(LIMITS, 'exact power', 'a simulation of the exact sign-flip test itself gives $0.26$, and about $0.12$ at the threshold $\\alpha/3$ of the first Holm step')
expect(LIMITS, 'exact power headline', '($0.54$ for the exact test)')
expect(LIMITS, 'leakage routes', 'the step counter that schedules homeostasis and growth sweeps advances during probes, so the probe schedule moves those passes; and probe steps draw from the noise stream that training uses')
expect(LIMITS, 'legacy probes', 'The test blocks are the original live-network ones, not the deep-copy blocks of the 6000-trial run')
expect(LIMITS, 'design note timing in limitations', "three contrasts from a design note that cannot be shown to predate the first runs' results")
expect(INV_INTRO, 'inventory covers kept runs only', 'every simulation run for this paper whose output we kept')
expect(INV_INTRO, 'summary does not cover growth', 'covers none of them')
expect(RESOURCES, 'resources summary scope', 'predates the structural-plasticity study, the 6000-trial run, the association baselines, the passkey study, the sparse-code and hv4 studies and the step-0 check, and does not cover them')
expect(RESOURCES, 'resources verify scope', 'as substring checks within the section, so it does not check the wording around a number')
expect(DECL, 'declarations rule', r'over the top-level \texttt{docs/*.json} result files that record it')
expect(DECL, 'declarations sum', f'gives ${tot_main:.1f}$ hours of per-session wall time')
expect(DECL, 'declarations stray', f'took ${stray:.1f}$ more, ${tot_main + stray:.1f}$ in all')
expect(DECL, 'declarations total', f'so these studies come to ${tot_main + stray + long_arms + long_frozen:.1f}$ hours with the discarded run and ${tot_main + long_arms + long_frozen:.1f}$ without it')
not_expect(TEX, 'step-0 prediction left in text', 'should be small')
not_expect(TEX, 'unrecorded pilot left in text', 'single-seed probe')

# abstract
expect(ABSTRACT, 'abstract frozen', r'$0.73\pm0.06$')
expect(ABSTRACT, 'abstract grown', r'$0.59\pm0.13$')
expect(ABSTRACT, 'abstract holm', r'$p_{\text{Holm}}=%.2f$' % pH[0])
expect(ABSTRACT, 'abstract initial', r'${\sim}2660$')
expect(ABSTRACT, 'abstract end', r'${\sim}7400$'); assert abs(synG.mean() - 7400) < 50, synG.mean()
expect(ABSTRACT, 'abstract seven of eight', 'seven of eight seeds lower')
expect(ABSTRACT, 'abstract five corrections', 'we correct six claims of our own')
expect(ABSTRACT, 'abstract fifth', r'$p_{\text{Holm}}=0.023$; a fault in our probe harness, which left the growth cone running during tests, may have inflated it, and in the corrected reruns it is seven of eight seeds, $p_{\text{Holm}}=0.21$')
expect(ABSTRACT, 'abstract no detectable difference', 'we find no detectable difference (a weak null at eight seeds)')
expect(INTRO, 'intro fifth', 'a result that a fault in our own probe harness may have inflated and that the corrected reruns weaken to seven of eight seeds, $p_{\\text{Holm}}=0.21$')
expect(INTRO, 'intro plastic connectivity is what the package contains', 'The package contains both: connectivity that is itself plastic')
expect(INTRO, 'intro five times', 'six times, a claim we had already written down')
expect(CLOSING, 'closing fifth is the growth claim', r'A fifth claim, that growth lowers held-out accuracy in every seed ($p_{\text{Holm}}=0.023$), was undone by a fault rather than by a baseline: our own probe harness had left the growth cone running during tests')
expect(CLOSING, 'closing fifth v2 status', r'and may have inflated it. In the corrected reruns it is seven of eight seeds, $p_{\text{Holm}}=0.21$')

# design
expect(GROWTH, 'initial range', f'{syn0.min()}--{syn0.max()} synapses depending on seed (mean {syn0.mean():.0f})')
expect(GROWTH, 'correction heading', r'\textbf{Correction to the first runs.}')
expect(GROWTH, 'correction +757', r'$+757$')
expect(GROWTH, 'correction v1 diff', r'from $-0.167$ in all eight seeds ($p_{\text{Holm}}=0.023$) to $-0.139$ in seven of eight ($p_{\text{Holm}}=0.21$)')

# growth vs frozen
expect(GROWTH, 'grown acc', pm(aG)); expect(GROWTH, 'frozen acc', pm(aF))
expect(GROWTH, 'diff grown-frozen', f'${dGF.mean():.3f}$')
expect(GROWTH, 'CI grown-frozen', f'$[{loGF:.3f},{hiGF:.3f}]$')
expect(GROWTH, 'dz grown-frozen', f'$d_z={dz(dGF):.2f}$')
expect(GROWTH, 'p grown-frozen', f'$p={pF[0]:.3f}$ uncorrected')
expect(GROWTH, 'holm grown-frozen', f'$p_{{\\text{{Holm}}}}={pH[0]:.2f}$')
expect(GROWTH, 'seed 2', f'(${aG[2]:.3f}$ against ${aF[2]:.3f}$)')
expect(GROWTH, 'exemplars', f'{pm1(np.array([G[s]["exemplars_solved"] for s in SEEDS], float))} of 18 held-out exemplars solved against {pm1(np.array([F[s]["exemplars_solved"] for s in SEEDS], float))}')
expect(GROWTH, 'SDs', f'${SD(aG):.3f}$, against ${SD(aF):.3f}$ for frozen structure and ${SD(aR):.3f}$--${SD(aM):.3f}$ for the random arms')
expect(GROWTH, 'time course within', r'within $0.05$ of each other')
expect(GROWTH, 'time course seeds', 'two to five of eight seeds favour growth at each block')
expect(GROWTH, 'time course 480/600', f'${(blk(G, 4) - blk(F, 4)).mean():.2f}$ at trial 480 and ${dGF.mean():.2f}$ at trial 600')
expect(GROWTH, 'random fall', f'(${blk(R, 4).mean():.3f}\\to{aR.mean():.3f}$)')
expect(GROWTH, 'trial 120 means', f'at trial 120 the means are ${blk(G, 1).mean():.2f}$ for \\textsc{{grown}} and ${blk(F, 1).mean():.2f}$ for \\textsc{{frozen-structure}}')
expect(GROWTH, 'time course post hoc', 'this reading of single 18-probe blocks is post hoc and untested')

# bootstrap coverage claim: percentile bootstrap of the mean of eight normal draws
rng = np.random.default_rng(777); hit = 0; NSIM = 20000
for _ in range(NSIM // 500):
    x = rng.standard_normal((500, 8))
    m = np.take_along_axis(np.repeat(x[:, None, :], 2000, 1), rng.integers(0, 8, size=(500, 2000, 8)), 2).mean(2)
    lo_, hi_ = np.percentile(m, [2.5, 97.5], axis=1); hit += int(((lo_ <= 0) & (0 <= hi_)).sum())
cover = hit / NSIM
print(f'(info) percentile-bootstrap coverage at n=8, normal data, {NSIM} simulations x 2000 resamples: {cover:.4f}')
assert 0.875 < cover < 0.895, cover
expect(GROWTH, 'bootstrap coverage', r'about $%d\%%$ coverage in a simulation of ours on normal data' % int(100 * cover))
expect(GROWTH, 'bootstrap caveat applies to every interval', 'this interval, and every other bootstrap interval in this section, should not be read as a test')

# placement
expect(GROWTH, 'random-plateau vs grown', f'${aR.mean():.3f}\\pm{SD(aR):.3f}$ against {pm(aG)}')
expect(GROWTH, 'diff grown-random', f'${dGR.mean():.3f}$')
expect(GROWTH, 'CI grown-random', f'$[{loGR:.3f},+{hiGR:.3f}]$')
expect(GROWTH, 'holm grown-random', f'$p_{{\\text{{Holm}}}}={pH[1]:.2f}$')
expect(GROWTH, 'split grown-random', 'Four seeds favour the random wiring, two favour the grown, two tie')
expect(GROWTH, 'random-plateau below frozen', f'${abs(dRF.mean()):.3f}$ below')
expect(GROWTH, 'holm random-frozen', f'$p_{{\\text{{Holm}}}}={pH[2]:.2f}$')
expect(GROWTH, 'random-mean vs frozen', f'(${dMF.mean():.3f}$, $p={sf(dMF):.2f}$)')
expect(GROWTH, 'grown mean synapses', f'${synG.mean():.0f}$ synapses on average')
expect(GROWTH, 'grown vs random-mean', f'${abs(dGM.mean()):.3f}$ below \\textsc{{random-mean}} (outside the family, so descriptive: $p={sf(dGM):.2f}$, five seeds lower, two higher, one tied)')
expect(GROWTH, 'leave-out grown/random', f'${gk.mean():.3f}$ against ${rk.mean():.3f}$')
expect(GROWTH, 'leave-out synapses', f'(${np.mean([G[s]["n_synapses"] for s in rest]):.0f}$ against ${np.mean([R[s]["n_synapses"] for s in rest]):.0f}$')
expect(GROWTH, 'leave-out diff', f'${(gk - rk).mean():.3f}$ (exact sign-flip test on the seven pairs, $p={sf(gk - rk):.2f}$)')
expect(GROWTH, 'seed 1 effect on both gaps', f'(${dGR.mean():.3f}$ with all eight seeds, ${(gk - rk).mean():.3f}$ without it) but not for the deficit against frozen structure (${dGF.mean():.3f}$ with all eight, ${dk.mean():.3f}$ without)')
expect(GROWTH, 'density cost two thirds', 'about two thirds of the \\textsc{grown} deficit')
assert 0.6 < abs(dRF.mean() / dGF.mean()) < 0.7                 # two thirds
expect(GROWTH, 'leave-out vs frozen', f'sit ${abs(dk.mean()):.3f}$ below frozen')

# table
for lab, A in (('frozen', F), ('random-mean', M), ('random-plateau', R), ('grown', G), ('no-homeo', H)):
    a_ = acc(A); ex_ = np.array([A[s]['exemplars_solved'] for s in SEEDS], float)
    nsyn = np.mean([A[s]['n_synapses'] for s in SEEDS])
    nc = sum(collapsed(A[s]['syn_trace']) for s in SEEDS if A[s].get('syn_trace'))
    row = f'{pm(a_)} & {pm1(ex_)} & {nsyn:.0f}'
    expect(GROWTH, f'table row {lab}', row)
    expect(GROWTH, f'table collapse {lab}', f'{nc}/8')
expect(GROWTH, 'table contrast 1', f'${dGF.mean():.3f}$ & \\multicolumn{{2}}{{c}}{{$p_{{\\text{{Holm}}}}={pH[0]:.2f}$}}')
expect(GROWTH, 'table contrast 2', f'${dGR.mean():.3f}$ & \\multicolumn{{2}}{{c}}{{$p_{{\\text{{Holm}}}}={pH[1]:.2f}$}}')
expect(GROWTH, 'table contrast 3', f'${dRF.mean():.3f}$ & \\multicolumn{{2}}{{c}}{{$p_{{\\text{{Holm}}}}={pH[2]:.2f}$}}')
expect(GROWTH, 'table footnote', f'seven seeds end at {int(min(synG[rest]))}--{int(max(synG[rest]))}, seed~1 at {tG[1][-1]} ({100 * tG[1][-1] / max(tG[1]):.0f}\\% of its own peak')

# figure caption
expect(GROWTH, 'caption seed 1', f'loses {tG[1][-2] - tG[1][-1]} synapses in the final 50 trials and ends at {100 * tG[1][-1] / max(tG[1]):.0f}\\% of its peak')
expect(GROWTH, 'caption drops', f'with {sum(dropsH)} drops of more than 1000 synapses between samples against {sum(dropsG)}')
expect(GROWTH, 'caption collapsed', 'and three seeds (vermilion) ending below 60\\% of their own peak')

# subsection: late loss in one seed
expect(GROWTH, 'plateau band', f'between ${min(t350)}$ and $7730$ synapses'.replace(f'${min(t350)}$', '$7570$'))
expect(GROWTH, 'seed 1 loss', f'Seed~1 falls ${tG[1][-2]}\\to{tG[1][-1]}$ in the final batch, a loss of ${tG[1][-2] - tG[1][-1]}$ synapses, and ends at ${100 * tG[1][-1] / max(tG[1]):.0f}\\%$ of its peak')
expect(GROWTH, 'seed 1 acc', f'finished at ${aG[1]:.3f}$, down from ${blk(G, 4)[1]:.3f}$ at trial 480')
expect(GROWTH, 'seeds 4 and 7', f'(${blk(G, 4)[4]:.3f}\\to{aG[4]:.3f}$ and ${blk(G, 4)[7]:.3f}\\to{aG[7]:.3f}$)')
expect(GROWTH, 'seed 1 weight', f'its mean synaptic weight is ${G[1]["weight_mean"]:.3f}$, inside the ${min(wr):.3f}$--${max(wr):.3f}$ range of the other seven')
expect(GROWTH, 'seed 1 rate', f'${G[1]["rate_trace"][-1]:.1f}$\\,Hz (its largest, ${max(G[1]["rate_trace"]):.1f}$\\,Hz, came at trial 350)')
expect(GROWTH, 'grown rate premise', f'average ${rG.mean():.1f}$\\,Hz over their 96 population-rate snapshots, with ${int((rG > 5).sum())}$ above the $5$\\,Hz target against ${int((rR > 5).sum())}$ for')
expect(GROWTH, 'no-homeo drops', f'rise from {sum(dropsG)} across all eight homeostatic runs to {sum(dropsH)}, with seven of eight seeds showing at least one')
expect(GROWTH, 'no-homeo collapse', 'three of eight seeds end below 60\\% of their own peak (two more at $62\\%$)')
expect(GROWTH, 'no-homeo peaks', f'${peaks[1]:.1f}$ and ${peaks[0]:.1f}$\\,Hz')
expect(GROWTH, 'no-homeo acc', f'{pm(aH)} with {pm1(np.array([H[s]["exemplars_solved"] for s in SEEDS], float))} of 18 exemplars solved')
expect(GROWTH, 'no-homeo spread', f'from ${aH.min():.2f}$ to ${aH.max():.2f}$')
expect(GROWTH, 'no-homeo gap', f'${abs(dHG.mean()):.3f}$ below \\textsc{{grown}}, six of eight seeds lower ($p={sf(dHG):.3f}$)')
expect(GROWTH, 'costs summary', f'below frozen structure in seven of eight seeds (mean ${dGF.mean():.3f}$')

# limitations
expect(LIMITS, 'none survive', r'none of the three contrasts survives correction (smallest $p_{\text{Holm}}=%.2f$)' % min(pH))
dz_p = abs(dz(dGR))
expect(LIMITS, 'placement dz', f'($d_z=-{dz_p:.2f}$)')
expect(LIMITS, 'placement power', f'power of about ${power(dz_p, 8):.2f}$')
expect(LIMITS, 'placement seeds', f'roughly {seeds_for(dz_p)} seeds would be needed for $0.8$')
expect(LIMITS, 'headline power', f'$d_z=-{abs(dz(dGF)):.2f}$ the power at eight seeds is about ${power(abs(dz(dGF)), 8):.2f}$')
expect(LIMITS, 'correction note', r'\textbf{The growth study was corrected after the fact.}')
expect(LIMITS, 'correction p', r'from $p_{\text{Holm}}=0.023$ to $0.21$')

# inventory
expect(INVENTORY, 'inventory growth', f'growth ${dGF.mean():.2f}$ vs frozen, 7/8; placement: weak null')
expect(INVENTORY, 'inventory p', f'$p_{{\\text{{Holm}}}}\\geq{min(pH):.2f}$')
expect(INVENTORY, 'inventory collapses', r'collapses $0\to3$ of 8')

# resources + declarations
expect(RESOURCES, 'resources v2 files', r'\texttt{docs/rowcount\_grown\_v2.json}')
expect(RESOURCES, 'resources correction doc', r'\texttt{docs/growth\_v2\_correction.md}')

# ═════════════ stale first-run strings that must be gone ═════════════
for s in (r'0.562', r'6547', r'3471', r'2602', r'5124', r'10.1\pm3.1', r'5.9\pm3.8', r'0.375', r'0.180',
          r'61.7', r'65.1', r'0.188', r'16 drops', r'7717', r'0.620', r'0.648', 'unanimous', r'all \emph{eight}',
          'It is not close', 'two of eight seeds', 'two seeds that lost their', 'p=0.0078', r'd_z=-1.10', r'0.076', r'p_{\text{Holm}}=0.19'):
    not_expect(GROWTH, f'stale in growth: {s}', s)
for s in (r'0.56\pm0.12', r'{\sim}7700', 'two of', 'four claims', 'no better than', 'harness, which left the growth cone running during tests, inflated it'):
    not_expect(ABSTRACT, f'stale in abstract: {s}', s)
# repair round: wording the audit found unsupported
for s in ('decisive', 'favours the controls', 'conservative control', 'differing only in how connectivity',
          'no better than', 'Density alone has a cost, but a small one', 'A single-seed probe', 'about $89',
          'do not reproduce under the corrected', 'not removed but multiplied', 'unstable in its own right',
          'Pre-specified contrasts', 'density threshold', 'If there is a threshold', 'does not carry the deficit',
          'appears to be limiting it', 'fixed in advance'):
    not_expect(GROWTH, f'stale in growth (repair round): {s}', s)
for s in ('no better than', 'decisive'):
    not_expect(INTRO + ' ' + CLOSING, f'stale in intro/closing (repair round): {s}', s)
for s in ('$19.1$', '$23.5$', 'about $39$ hours', 'a typed node/edge summary of every',
          'maps each first-run number', 'checking every figure of that section'):
    not_expect(DECL + ' ' + RESOURCES + ' ' + INV_INTRO, f'stale in declarations/resources: {s}', s)
for s in ('pre-specified contrasts', 'only a control that holds the synapse count fixed', 'holds the synapse count fixed'):
    not_expect(INTRO + ' ' + GROWTH + ' ' + LIMITS, f'stale (repair round): {s}', s)
for s in ('p=0.023', r'-0.17$', 'every seed; placement null', r'collapses $2\to4$', 'refutes our mechanism'):
    not_expect(INVENTORY.split('Structural plasticity')[1], f'stale in inventory growth rows: {s}', s)
for s in (r'd_z=-0.58', '26 seeds', 'only one of the three'):
    not_expect(LIMITS, f'stale in limitations: {s}', s)
not_expect(INTRO, 'stale in intro: four times', 'four times')
not_expect(TEX, 'PENDING marker left in text', r'\PENDING{')

# final round: the softened claims, and the numbers added with them
expect(ABSTRACT, 'abstract no demonstrated benefit', 'find no demonstrated benefit from it')
expect(ABSTRACT, 'abstract nearly the same count',
       f'synapses at nearly the same count (${np.mean([R[s]["n_synapses"] for s in SEEDS]):.0f}$ against ${synG.mean():.0f}$)')
expect(ABSTRACT, 'abstract more than a third', 'one seed of eight loses more than a third of its connectivity late in training')
expect(GROWTH, 'heading: benefit', r'\subsection{No demonstrated benefit from growth, and a possible deficit}')
expect(GROWTH, 'heading: placement', r'\subsection{Placement: no detectable difference from random wiring}')
expect(GROWTH, 'probe-step share',
       f'(${100 * share:.1f}\\%$: per seed, ${n_probes}$ probes of ${steps_probe}$ steps against ${n_trials_}$ training trials of '
       f'${steps_trial}$ steps and a ${warm}$-step warm-up)')
expect(GROWTH, 'random-plateau minus frozen CI carries the caveat', 'same caveat; six seeds lower, one tied, one higher')
expect(GROWTH, 'costs: no evidence', 'we have no evidence that feature helps')
expect(GROWTH, 'costs: nearly the same count', 'is not detectably different from random synapses at nearly the same count')
expect(GROWTH, 'costs: seed 1 more than a third', 'one run of eight loses more than a third of its connectivity in the last 50 trials')
expect(INVENTORY, 'inventory caption: design note', "for growth, the contrasts come from a design note that cannot be shown to predate the first runs' results")
expect(LIMITS, 'placement null: nearly the same density', 'between grown and random wiring at nearly the same density')
for s in ('does not earn its place', 'may hurt', 'neither rescues it nor explains it', 'that feature does not help',
          'no placement effect seen', 'no detectable difference from random placement', 'no detectable placement effect', 'the same number of random', 'loses a third of its', 'density-matched',
          'written in a design note after the first runs and before the reruns', 'A fifth overturning',
          'exact sign-flip test itself gives $0.27$', 'in this section means fixed before the reruns'):
    not_expect(TEXS, f'stale (final round): {s}', s)

# ═════════════ structure_stats.json agrees with this recomputation ═════════════
SS = json.load(open(os.path.join(HERE, 'structure_stats.json')))
assert abs(SS['family'][0]['diff_mean'] - dGF.mean()) < 1e-12 and abs(SS['family'][1]['p_holm'] - pH[1]) < 1e-12
assert abs(SS['arms']['GROWN']['acc'][1] - aG[1]) < 1e-12

# ═════════════ report ═════════════
ok = sum(c[2] for c in checks); bad_stale = [c for c in stale if c[2]]
for label, text, hit in checks:
    if not hit:
        print(f'  FAIL  {label:34s} expected: {text!r}')
for label, text, hit in stale:
    if hit:
        print(f'  STALE {label:34s} still present: {text!r}')
print(f'\n{ok}/{len(checks)} string checks pass; {len(stale) - len(bad_stale)}/{len(stale)} stale-string checks pass; '
      'all numeric assertions pass')
raise SystemExit(0 if ok == len(checks) and not bad_stale else 1)
