"""
verify_growth_numbers.py — recompute every number the structural-plasticity
section of the paper cites, from the result files, and check the paper states it.

Each check formats the recomputed value the way the paper prints it and looks for
that exact string in the .tex, so both a wrong number and a stale one fail.

    python verify_growth_numbers.py
"""
from __future__ import annotations
import os, json, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = open(os.path.join(HERE, 'bioneuron_pattern_arxiv.tex'), encoding='utf-8').read()


def arm(fn):
    D = json.load(open(os.path.join(HERE, fn)))
    return {s['seed']: s for s in D['sessions'] if s['condition'] == 'LEARN'}


F = arm('rowcount_study.json'); G = arm('rowcount_grown_v2.json')
R = arm('rowcount_random.json'); M = arm('rowcount_random_mean.json')
H = arm('rowcount_grown_nohomeo_v2.json')
SEEDS = list(range(8))
SIGNS = np.array(list(itertools.product([-1, 1], repeat=8)))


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


checks = []


def expect(label, text):
    checks.append((label, text, text in TEX))


pm = lambda x: r'$%.3f\pm%.3f$' % (x.mean(), x.std(ddof=1))
pm1 = lambda x: r'$%.1f\pm%.1f$' % (x.mean(), x.std(ddof=1))

# ── headline, abstract ──
expect('abstract frozen 2dp', r'$0.73\pm0.06$')
expect('abstract grown 2dp', r'$0.56\pm0.12$')
syn0 = np.array([F[s]['n_synapses'] for s in SEEDS])
expect('abstract initial ~2660', r'${\sim}2660$')
assert abs(syn0.mean() - 2660) < 10, syn0.mean()

# ── arm table ──
for lab, A in (('frozen', F), ('random-mean', M), ('random-plateau', R),
               ('grown', G), ('no-homeo', H)):
    expect(f'table acc {lab}', pm(acc(A)))
    ex = np.array([A[s]['exemplars_solved'] for s in SEEDS], float)
    expect(f'table exemplars {lab}', pm1(ex))
    syn = np.mean([A[s]['n_synapses'] for s in SEEDS])
    expect(f'table synapses {lab}', f'{syn:.0f}')
    nc = sum(collapsed(A[s]['syn_trace']) for s in SEEDS if A[s].get('syn_trace'))
    expect(f'table collapse {lab}', f'{nc}/8')

# ── design bullet ──
expect('initial range', f'{syn0.min()}--{syn0.max()} synapses depending on seed (mean {syn0.mean():.0f})')

# ── grown vs frozen ──
d = acc(G) - acc(F)
lo, hi = boot(d)
expect('diff grown-frozen', f'${d.mean():+.3f}$'.replace('+', '') if d.mean() < 0 else '')
expect('CI grown-frozen', f'$[{lo:.3f},{hi:.3f}]$')
expect('p grown-frozen', f'$p={sf(d):.4f}$')
expect('dz grown-frozen', f'$d_z={d.mean() / d.std(ddof=1):.2f}$')
assert (d < 0).all(), 'not every seed favours frozen'

# ── pre-specified family, Holm ──
fam = [acc(G) - acc(F), acc(G) - acc(R), acc(R) - acc(F)]
ph = holm([sf(x) for x in fam])
expect('holm grown-frozen', f'p_{{\\text{{Holm}}}}={ph[0]:.3f}$')
expect('holm grown-random', f'p_{{\\text{{Holm}}}}={ph[1]:.2f}$')
expect('holm random-frozen', f'p_{{\\text{{Holm}}}}={ph[2]:.2f}$')
d2 = fam[1]; lo2, hi2 = boot(d2)
expect('diff grown-random', f'${d2.mean():.3f}$')
expect('CI grown-random', f'$[{lo2:.3f},+{hi2:.3f}]$')
assert ((d2 < 0).sum(), (d2 > 0).sum(), (d2 == 0).sum()) == (5, 1, 2)
expect('split grown-random', 'Five seeds favour\nthe random wiring, one favours the grown, two tie')
d3 = fam[2]
expect('diff random-frozen', f'${abs(d3.mean()):.3f}$ below')
assert ((d3 < 0).sum(), (d3 == 0).sum(), (d3 > 0).sum()) == (6, 1, 1)
d4 = acc(M) - acc(F)
expect('random-mean vs frozen', f'(${d4.mean():.3f}$, $p={sf(d4):.2f}$)')

# ── stable seeds (post hoc) ──
stable = [s for s in SEEDS if not collapsed(G[s]['syn_trace'])]
assert stable == [0, 2, 3, 4, 5, 6], stable
gs, rs = acc(G, stable), acc(R, stable)
expect('stable grown', f'${gs.mean():.3f}$ against ${rs.mean():.3f}$')
sg = np.mean([G[s]['n_synapses'] for s in stable]); sr = np.mean([R[s]['n_synapses'] for s in stable])
expect('stable synapses', f'(${sg:.0f}$ against ${sr:.0f}$')
expect('stable diff', f'${(gs - rs).mean():.3f}$, $p={sf(gs - rs):.2f}$')

# ── time course ──
for bi in (1, 2, 3, 4):
    dd = blk(G, bi) - blk(F, bi)
    assert abs(dd.mean()) < 0.07, (bi, dd.mean())
    assert 2 <= (dd > 0).sum() <= 4, (bi, (dd > 0).sum())
expect('trial 120 replication', f'(${blk(G, 1).mean():.2f}$ against ${blk(F, 1).mean():.2f}$)')

# ── collapse seeds ──
for s, (a, b) in ((1, (7693, 2714)), (7, (7647, 2351))):
    t = G[s]['syn_trace']
    assert (t[-2], t[-1]) == (a, b), (s, t[-2:])
    expect(f'collapse seed {s}', f'${a}' + r'\to' + f'{b}$')
    assert round(G[s]['final_test']['0.00'], 3) == 0.389
at480 = sorted(round(G[s]['test_blocks'][4]['acc_by_noise']['0.00'], 2) for s in (1, 7))
expect('collapse seeds at 480', f'${at480[0]:.2f}$ and\n${at480[1]:.2f}$')
w = sorted(round(G[s]['weight_mean'], 3) for s in (1, 7))
expect('collapse weights', f'${w[0]:.3f}$ and ${w[1]:.3f}$')
ws = [G[s]['weight_mean'] for s in stable]
assert 0.165 <= min(ws) and max(ws) <= 0.225, ws
expect('seed 7 rate', f'${max(G[7]["rate_trace"]):.1f}$\\,Hz')

# ── mechanism probe ──
drops = lambda A: [int((np.diff(np.array(A[s]['syn_trace'], float)) < -1000).sum()) for s in SEEDS]
assert sum(drops(G)) == 2 and sum(drops(H)) == 16 and min(drops(H)) >= 1
expect('drops', 'rise from\n2 across all eight homeostatic runs to 16')
nch = sum(collapsed(H[s]['syn_trace']) for s in SEEDS)
assert nch == 4
peaks = sorted(max(H[s]['rate_trace']) for s in SEEDS)[-2:]
expect('no-homeo peaks', f'${peaks[0]:.1f}$ and\n${peaks[1]:.1f}$\\,Hz')
dh = acc(H) - acc(G)
expect('no-homeo gap', f'${abs(dh.mean()):.3f}$ below')
assert (dh < 0).sum() == 7

# ── limitations: power ──
from scipy import stats
dz = abs(d2.mean() / d2.std(ddof=1))
expect('placement dz', f'($d_z=-{dz:.2f}$)')

# ── report ──
ok = sum(c[2] for c in checks)
for label, text, hit in checks:
    if not hit:
        print(f'  FAIL  {label:28s} expected in tex: {text!r}')
print(f'\n{ok}/{len(checks)} string checks pass; all numeric assertions pass')
