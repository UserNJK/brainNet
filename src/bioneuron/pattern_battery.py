"""
pattern_battery.py — can BrainNet actually *recognise patterns*?
================================================================
`closed_loop.demo_discrimination` shows the network learning a 2-way mapping,
but its two stimuli live on **disjoint neuron groups**: the task is solvable by
routing "whichever wire fired" to an output. Nothing forces the network to
discriminate *features*, so it is association learning, not recognition.

This battery removes that shortcut. All classes share one **sensory sheet**
(a 6x6 retina); a class is a *spatial template* over that sheet, and templates
deliberately overlap (~1/3 of their active pixels). Every trial presents a
freshly **corrupted exemplar**, never the clean template, so the network cannot
memorise a fixed input vector. Corruption is *constant-k* — m active pixels are
swapped for m inactive ones — so total sensory drive is identical at every noise
level and accuracy can never be read off overall spike count.

Recognition is then scored the way it should be: on **held-out exemplars at
noise levels never trained on** (extrapolation), with plasticity frozen so the
test cannot itself teach.

Three conditions dissociate learning from artifact:

    LEARN      reward-prediction-error dopamine from the network's own choice
    SHUFFLED   identical dopamine statistics, but scored against a RANDOM target
               -> controls for "R-STDP + winner-take-all manufactures apparent
                  selectivity even when feedback carries no information"
    FROZEN     no plasticity at all -> the architectural floor

and one opt-in control (not in the default plan, so old command lines run
exactly the three above):

    HOMEO      as LEARN — plastic, homeostasis and iSTDP on, reward-prediction-
               error dopamine delivered — but the consolidation rate is forced
               to 0, so weights move ONLY through homeostatic scaling and iSTDP
               -> separates "reward taught it" from "the stabilisers drifted it"

Mechanistic readout: the **selectivity matrix** S[c, g] = mean weight from the
pixels unique to class c onto output group g. Genuine recognition shows up as a
growing diagonal, not merely as an accuracy number.

A logistic-regression readout on the same exemplar stream is reported as a
reference ceiling, so the spiking result is quoted against what the *stimulus
distribution* affords rather than against 100%.

    from bioneuron import pattern_battery as pb
    rows = pb.run_battery(N=300, seed=0)          # all three conditions
    print(rows['LEARN']['test_blocks'][-1]['acc_by_noise'])

Long-run stability is the second question this battery answers. RESULTS.md (6)
records that unregulated R-STDP climbs to ~0.85 then destabilises, and flags
homeostasis as the untested fix; here `enable_homeostasis` and `enable_istdp`
are ON and the run is long enough (1500+ trials) for that to be visible.

Test blocks come in two modes. 'legacy' (default, every published number) draws
`probes_per_noise` random exemplars with replacement and probes them on the
live network. 'balanced' (opt-in) presents EVERY held-out exemplar
`block_reps` times and every training exemplar once, on a deep copy of the
network with the global RNG state saved and restored, so a block cannot change
the training trajectory at all — see `balanced_block`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import copy
import random
import numpy as np
import torch

from .core import BrainNet, NeuronParams
from .closed_loop import ClosedLoop


CONDITIONS = ['LEARN', 'SHUFFLED', 'FROZEN']          # the default plan
# Every condition run_session accepts, in display order. HOMEO is opt-in: it is
# not in CONDITIONS, so run_battery() and an empty --plan run what they always ran.
ALL_CONDITIONS = ['LEARN', 'SHUFFLED', 'HOMEO', 'FROZEN']
BLOCK_MODES = ['legacy', 'balanced']

# Noise levels probed at test. 0.25 is the training level; 0.40 and 0.55 are
# never trained on, so they measure extrapolation rather than interpolation.
TEST_NOISE = [0.0, 0.15, 0.25, 0.40, 0.55]
TRAIN_NOISE = 0.25


# ═════════════════════════════════════════════════════════════════
#  Stimuli: overlapping spatial templates on a shared sensory sheet
# ═════════════════════════════════════════════════════════════════

def make_templates(n_classes: int = 4, n_pixels: int = 36, k_on: int = 12,
                   seed: int = 0, min_ov: int = 3, max_ov: int = 6,
                   tries: int = 20000) -> np.ndarray:
    """
    Draw `n_classes` binary templates of exactly `k_on` active pixels whose
    pairwise overlap is bounded into [min_ov, max_ov].

    The bound is the whole point: templates too far apart make the task trivial
    (any single pixel identifies the class), templates too close make it
    unsolvable. For k_on=12 on 36 pixels a random pair overlaps by 4 on average,
    so [3, 6] keeps every pair genuinely confusable — roughly a third of each
    pattern is shared with each rival.

    Bounding PAIRWISE overlap does not stop a class owning pixels no other
    class uses: with the default seed each class keeps 3-4 private pixels, and a
    no-learning router that reads only those scores 1.00/0.98/0.92/0.69/0.38
    across the five test noise levels (pooled 0.79). That router is the
    baseline a learner must beat before its accuracy says anything beyond
    "which wire fired" — see agents.preflight.

    Returns [n_classes, n_pixels] bool.
    """
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        T = np.zeros((n_classes, n_pixels), dtype=bool)
        for c in range(n_classes):
            T[c, rng.choice(n_pixels, size=k_on, replace=False)] = True
        ov = (T.astype(int) @ T.astype(int).T)
        off = ov[~np.eye(n_classes, dtype=bool)]
        if off.min() >= min_ov and off.max() <= max_ov:
            return T
    raise RuntimeError(f"no template set with overlap in [{min_ov},{max_ov}] "
                       f"after {tries} tries — loosen the bounds")


def corrupt(template: np.ndarray, noise: float,
            rng: np.random.Generator) -> np.ndarray:
    """
    Constant-k corruption: turn OFF m = round(noise*k) active pixels and turn ON
    the same number of inactive ones. The exemplar therefore has exactly as many
    active pixels as the template at every noise level, so total sensory drive
    is constant and the decoder cannot cheat on gross activity. noise=1.0 gives
    a pattern sharing no pixel with its template.
    """
    on = np.flatnonzero(template)
    off = np.flatnonzero(~template)
    m = int(round(noise * len(on)))
    m = min(m, len(on), len(off))
    out = template.copy()
    if m > 0:
        out[rng.choice(on, size=m, replace=False)] = False
        out[rng.choice(off, size=m, replace=False)] = True
    return out


def exclusive_pixels(T: np.ndarray) -> List[np.ndarray]:
    """Pixels active in exactly one class — the basis of the selectivity matrix."""
    shared = T.sum(axis=0)
    return [np.flatnonzero(T[c] & (shared == 1)) for c in range(len(T))]


# ═════════════════════════════════════════════════════════════════
#  A smaller, interpretable alternative: oriented lines on a 3x3 grid
# ═════════════════════════════════════════════════════════════════
# Same machinery, 9 pixels instead of 36, and stimuli that are *shapes* rather
# than arbitrary pixel sets — the classic orientation stimulus (Hubel & Wiesel).
#
# 'orient4': horizontal, vertical and the two diagonals, all drawn through the
# centre pixel. Every pair overlaps in exactly one pixel — but that pixel is the
# centre, which is on for every class and therefore carries no information.
# Each class owns two PRIVATE pixels ([3,5], [1,7], [0,8], [2,6]), so any one of
# them identifies the class: a no-learning "private pixel votes for its class"
# router scores 1.00 / 0.66 / 0.19 at 0/1/2 pixels swapped, which equals the
# logistic ceiling. orient4 is therefore a ROUTING task by this battery's own
# definition, useful as a small, fast, controlled test of reward-dependent
# learning, not as evidence of recognition. See 'posinv' below for the task
# that routing cannot solve.
#
# 'line8' is the full set of 3-in-a-row lines. It is NOT recommended as a
# recognition test: the three horizontals are mutually disjoint, as are the
# three verticals, giving 6 disjoint pairs that are solvable by routing alone —
# exactly the shortcut criticised in closed_loop.demo_discrimination.
SHAPE_SETS: Dict[str, List[List[int]]] = {
    'orient4': [[3, 4, 5],           # horizontal through centre
                [1, 4, 7],           # vertical through centre
                [0, 4, 8],           # main diagonal
                [2, 4, 6]],          # anti-diagonal
    'line8':   [[0, 1, 2], [3, 4, 5], [6, 7, 8],
                [0, 3, 6], [1, 4, 7], [2, 5, 8],
                [0, 4, 8], [2, 4, 6]],
}
SHAPE_NAMES: Dict[str, List[str]] = {
    'orient4': ['0:horizontal', '1:vertical', '2:diagonal-\\', '3:diagonal-/'],
    'line8':   ['0:H-top', '1:H-mid', '2:H-bot', '3:V-left', '4:V-mid',
                '5:V-right', '6:diagonal-\\', '7:diagonal-/'],
}

# With only 3 active pixels the corruption ladder is necessarily coarse: the
# only reachable states are 0, 1 or 2 pixels swapped. Expressed as a fraction of
# k=3 so `corrupt` is reused unchanged. Measured linear ceilings for 'orient4'
# are 1.00 / 0.67 / 0.17 — m=2 falls *below* the 0.25 chance level, so it is a
# floor check rather than a generalisation test.
SHAPE_NOISE = [0.0, 1.0 / 3.0, 2.0 / 3.0]
SHAPE_TRAIN_NOISE = 1.0 / 3.0


def make_shape_templates(variant: str = 'orient4') -> np.ndarray:
    """The 3x3 oriented-line stimulus set as a [n_classes, 9] bool array."""
    if variant not in SHAPE_SETS:
        raise ValueError(f"unknown shape set {variant!r}; "
                         f"pick from {list(SHAPE_SETS)}")
    idx = SHAPE_SETS[variant]
    T = np.zeros((len(idx), 9), dtype=bool)
    for i, p in enumerate(idx):
        T[i, p] = True
    return T


def make_nonline_templates(n: int = 4, seed: int = 777) -> np.ndarray:
    """
    3-pixel patterns on the 3x3 grid that are NOT straight lines — the
    specificity control for the shape task. A network that has learned
    orientation should not report a confident, consistent class for these.
    """
    lines = {frozenset(p) for p in SHAPE_SETS['line8']}
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        p = frozenset(rng.choice(9, size=3, replace=False).tolist())
        if p in lines or p in seen:
            continue
        seen.add(p)
        t = np.zeros(9, dtype=bool)
        t[list(p)] = True
        out.append(t)
    return np.array(out)


def describe_templates(T: np.ndarray, names: Optional[Sequence[str]] = None,
                       width: Optional[int] = None) -> str:
    """Render a template set as ASCII grids — for logs and sanity checks."""
    w = width or int(round(np.sqrt(T.shape[1])))
    h = T.shape[1] // w
    rows = []
    for r in range(h):
        rows.append('   '.join(''.join('#' if t[r * w + c] else '.'
                                       for c in range(w)) for t in T))
    head = '   '.join((names[i] if names else str(i)).ljust(w)
                      for i in range(len(T)))
    return head + '\n' + '\n'.join(rows)


# ═════════════════════════════════════════════════════════════════
#  Position-invariant orientation: the first non-linearly-separable task
# ═════════════════════════════════════════════════════════════════
# Class 0 = a horizontal line in ANY row, class 1 = a vertical line in ANY
# column, on the 3x3 sheet. Every pixel lies in exactly one horizontal and one
# vertical exemplar, which has two consequences:
#   * the six exemplars are NOT linearly separable — a linear score ranking all
#     rows above threshold t and all columns below it needs sum(rows) > 3t and
#     sum(cols) < 3t, yet both sums equal the total weight;
#   * but a linear readout CAN classify 5 of the 6 (LP-verified; e.g. weight
#     only the right-hand column), so the linear bound on clean inputs is 0.833,
#     not chance. The signature of nonlinear computation is classifying all six.
# Classes therefore have several exemplars each, which is why the battery below
# carries per-class exemplar sets rather than one template per class.
POSINV_SETS: Dict[str, List[List[List[int]]]] = {
    'hv': [[[0, 1, 2], [3, 4, 5], [6, 7, 8]],      # horizontal, any row
           [[0, 3, 6], [1, 4, 7], [2, 5, 8]]],     # vertical, any column
}
POSINV_NAMES: Dict[str, List[str]] = {'hv': ['0:horizontal', '1:vertical']}
# Trained on clean exemplars: with only six distinct inputs the question is
# whether the non-separable mapping can be learned at all. m=1 probes robustness.
POSINV_NOISE = [0.0, 1.0 / 3.0]
POSINV_TRAIN_NOISE = 0.0
# Reservoir input chosen by the feasibility probe (frozen network, 50
# presentations per exemplar): pixel->reservoir probability 0.5 and weight 0.4
# put reservoir neurons near threshold for 2-pixel conjunctions, giving the
# largest nonlinear class-mean separation of the six configurations tried
# (nearest-class-mean 0.687 vs exactly 0.507 on raw pixels, where any linear
# map gives identical class means) and a linear readout that classifies all
# six exemplars. Denser/weaker input (p=1.0, w=0.25) collapses exemplar SNR
# to 0.04 and solves only 2 of 6.
POSINV_NET = dict(p_pix_res=0.5, w_ff=0.4)


# ═════════════════════════════════════════════════════════════════
#  Between row-count and position-invariant: pair-conjunction candidates
# ═════════════════════════════════════════════════════════════════
# docs/recog/PLAN.md. The ladder so far: routing (a private pixel) < association
# (a fixed per-pixel vote; rowcount) < nonlinear (posinv). posinv is the only
# rung that needs feature combination, but its reservoir representation is thin
# (nearest-class-mean 0.687, exemplar SNR < 1) and the rule does not learn it.
# These three tasks keep posinv's logic and change the stimulus geometry:
#
#   hv4       4x4 sheet. Class 0 = a horizontal line of 4 in ANY row, class 1 =
#             a vertical line of 4 in ANY column (4 exemplars per class).
#   adjpair3  3x3 TORUS. Two active pixels, adjacent horizontally (class 0, with
#             wraparound, 9 exemplars) or vertically (class 1, 9 exemplars).
#   adjpair4  the same on a 4x4 torus (16 exemplars per class).
#
# Why no pixel carries marginal class information. In hv4 every pixel lies in
# exactly one row and one column, so P(pixel on | class) = 1/4 in BOTH classes
# at EVERY pixel. In adjpair every pixel belongs to exactly two horizontal and
# two vertical adjacent pairs (that is what the torus is for: no edge pixel is
# in fewer), so P(pixel on | class) = 2/9 (3x3) or 2/16 (4x4) in both classes.
# Every class therefore uses every pixel (routing sits at chance), the counted
# per-pixel vote and Bernoulli naive Bayes see identical evidence for the two
# classes and tie on every input (exactly chance), and pixel_class_information
# is exactly 0 bits.
#
# Why they are not linearly separable. Equal per-pixel rates mean the two class
# means coincide, so the class convex hulls intersect and no hyperplane puts all
# of class 0 above and all of class 1 below it. The exact linear bound (the most
# exemplars any linear readout classifies, linear_bound_exact) is 7/8 for hv4,
# 13/18 for adjpair3 and 24/32 for adjpair4; posinv's is 5/6.
#
# Why a pairwise-product readout solves them. Two pixels in the same row (hv4),
# or horizontally adjacent (adjpair), are both on only in class 0 exemplars; the
# vertical analogue is only in class 1. The product x_i*x_j of such a pair is a
# class detector, so the quadratic ceiling is 1.0. hv4 has 6 within-line pixel
# pairs per stimulus against posinv's 3; on a 3-torus any two pixels of a row
# are adjacent, so adjpair3 is "both active pixels in one row" against "both in
# one column", and adjpair4 has 16 local pairs per class.
#
# Corruption. Swapping one of adjpair's 2 pixels deletes the pair that defines
# the class and leaves a pattern with no label, so adjpair is probed clean only
# (as rowcount is). hv4 keeps posinv's m=1 level (noise 1/4): a line with one
# pixel moved still has three same-line pixels.
RECOG_TASKS = ('hv4', 'adjpair3', 'adjpair4')
RECOG_GRID = {'hv4': 4, 'adjpair3': 3, 'adjpair4': 4}          # sheet side


def _recog_sets(task: str) -> List[List[List[int]]]:
    """Per-class exemplar pixel lists (row-major) for one of RECOG_TASKS."""
    n = RECOG_GRID[task]
    if task == 'hv4':
        return [[[r * n + c for c in range(n)] for r in range(n)],     # rows
                [[r * n + c for r in range(n)] for c in range(n)]]     # columns
    return [[sorted([r * n + c, r * n + (c + 1) % n])                  # horizontal
             for r in range(n) for c in range(n)],
            [sorted([r * n + c, ((r + 1) % n) * n + c])                # vertical
             for r in range(n) for c in range(n)]]


RECOG_SETS: Dict[str, List[List[List[int]]]] = {t: _recog_sets(t) for t in RECOG_TASKS}
RECOG_NAMES: Dict[str, List[str]] = {
    'hv4': ['0:horizontal-line', '1:vertical-line'],
    'adjpair3': ['0:horizontal-pair', '1:vertical-pair'],
    'adjpair4': ['0:horizontal-pair', '1:vertical-pair'],
}
RECOG_NOISE: Dict[str, List[float]] = {'hv4': [0.0, 0.25], 'adjpair3': [0.0],
                                       'adjpair4': [0.0]}
RECOG_TRAIN_NOISE = 0.0
# Net overrides, on top of SMALL_SHEET_NET + POSINV_NET (exactly posinv's).
# Only pixel->motor weight is adapted: SMALL_SHEET_NET's w_pix_out=0.8 was set by
# the readout-gain calibration for 3 active pixels (total pixel drive onto a
# motor neuron k*w = 2.4); 4-pixel or 2-pixel stimuli would otherwise move the
# motor groups to a different operating point, so w_pix_out = 0.8*3/k holds k*w
# fixed (hv4 k=4 -> 0.6, adjpair k=2 -> 1.2). The pixel->reservoir input needs no
# k-scaling in the wiring: pix->res is a probability (p_pix_res), not a fan-in,
# so a reservoir neuron's expected number of ACTIVE inputs is p*k whatever the
# sheet size; how that input should change with k is what the screen's
# (p_pix_res, w_ff) grid explores. stim_amp stays at SMALL_SHEET_AMP (current
# per active pixel does not depend on the sheet).
RECOG_NET: Dict[str, Dict] = {'hv4': dict(w_pix_out=0.6),
                              'adjpair3': dict(w_pix_out=1.2),
                              'adjpair4': dict(w_pix_out=1.2)}


def make_recog_novel(task: str, n: int = 2, seed: int = 777) -> np.ndarray:
    """
    Specificity control for RECOG_TASKS: `n` patterns with the task's number of
    active pixels that belong to NO class (not a line, not an adjacent pair), so
    a confident, consistent answer on them is a false positive.
    """
    side = RECOG_GRID[task]
    P = side * side
    members = {frozenset(p) for cls in RECOG_SETS[task] for p in cls}
    k = len(RECOG_SETS[task][0][0])
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        p = frozenset(rng.choice(P, size=k, replace=False).tolist())
        if p in members or p in seen:
            continue
        seen.add(p)
        t = np.zeros(P, dtype=bool)
        t[list(p)] = True
        out.append(t)
    return np.array(out)


# ═════════════════════════════════════════════════════════════════
#  The middle rung: recognition without nonlinearity
# ═════════════════════════════════════════════════════════════════
# Every other task here is either solvable by routing (each class owns a private
# pixel) or not solvable linearly at all. This one is neither. Class R is "two
# of the three active pixels lie in row R, the third lies anywhere else", for
# R in {top, middle, bottom}. Because the free pixel roams over the whole sheet,
# each class's union covers all nine pixels, so NO class owns a private pixel and
# the routing baseline sits at chance (measured 0.325 against 1/3). Yet scoring
# "how many active pixels are in row R" separates the classes perfectly: the
# one-vs-rest LP is feasible for all three, and that hand-built readout scores
# 1.000. No nonlinearity is required.
#
# What it does NOT require either is feature combination. No private pixel is
# not the same as no information: over all 54 exemplars each pixel is on in 2/3
# of its own row's exemplars and 1/6 of each rival's, so P(own row | pixel on)
# = 0.67 (0.18 of the 1.58 bits; counted on the 12/class training split the
# estimates spread to 0.58-0.82 and 0.09-0.34 bits). A fixed vote "each active
# pixel adds its train-split class association" — counted, not fitted — scores
# 1.000 on the held-out split, as does Bernoulli naive Bayes. rowcount is
# therefore an ASSOCIATION task with no private pixel: it rules out routing,
# not per-pixel weighting + summation. See association_baseline and
# agents.preflight ('association-solvable').
#
# Corruption is deliberately NOT used: swapping a pixel changes the row counts
# and can flip the true label. The generalisation axis is instead a held-out
# third of the 54 exemplars, which is a stronger test than noise robustness and
# the only genuinely unseen test set in this battery.
ROWCOUNT_ROWS = {0: [0, 1, 2], 1: [3, 4, 5], 2: [6, 7, 8]}
ROWCOUNT_NAMES = ['0:top-heavy', '1:middle-heavy', '2:bottom-heavy']


def make_rowcount_sets(split_seed: int = 0, train_frac: float = 2 / 3
                       ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Return (train_exemplars, held_out_exemplars), one array per class."""
    import itertools as _it
    rng = np.random.default_rng(split_seed)
    train, test = [], []
    for r, cells in ROWCOUNT_ROWS.items():
        others = [p for p in range(9) if p not in cells]
        pats = []
        for pair in _it.combinations(cells, 2):
            for o in others:
                t = np.zeros(9, dtype=bool)
                t[list(pair)] = True
                t[o] = True
                pats.append(t)
        pats = np.array(pats)
        idx = rng.permutation(len(pats))
        cut = int(round(train_frac * len(pats)))
        train.append(pats[idx[:cut]])
        test.append(pats[idx[cut:]])
    return train, test


def make_rowcount_novel(n: int = 3) -> np.ndarray:
    """
    Specificity control: one active pixel in each row. Such a pattern has no
    row with two pixels, so it belongs to NO class — unlike the contaminated
    'novel' set on the oriented-line task, these really are outside the grammar.
    """
    out = []
    for c0 in range(3):
        for c1 in range(3):
            for c2 in range(3):
                t = np.zeros(9, dtype=bool)
                t[[c0, 3 + c1, 6 + c2]] = True
                out.append(t)
                if len(out) >= n:
                    return np.array(out)
    return np.array(out)


def make_exemplar_sets(sets: Sequence[Sequence[Sequence[int]]],
                       n_pixels: int = 9) -> List[np.ndarray]:
    """Per-class exemplar pixel lists -> list of [n_exemplars, n_pixels] bool."""
    out = []
    for cls in sets:
        E = np.zeros((len(cls), n_pixels), dtype=bool)
        for i, p in enumerate(cls):
            E[i, list(p)] = True
        out.append(E)
    return out


def as_exemplar_sets(T: Union[np.ndarray, Sequence[np.ndarray]]) -> List[np.ndarray]:
    """Accept one template per class ([C, P] array) or per-class exemplar sets."""
    if isinstance(T, np.ndarray) and T.ndim == 2:
        return [T[c:c + 1] for c in range(T.shape[0])]
    return [np.atleast_2d(np.asarray(E, dtype=bool)) for E in T]


def draw_exemplar(E: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    """
    Pick an exemplar from one class. Draws from `rng` ONLY when the class has
    more than one exemplar, so single-template tasks consume exactly the same
    random stream as before multi-exemplar support existed — every earlier
    result reproduces bit-for-bit.
    """
    if len(E) == 1:
        return E[0], 0
    e = int(rng.integers(0, len(E)))
    return E[e], e


@dataclass
class TaskDef:
    """Everything run_session needs to know about a stimulus alphabet."""
    exemplars: List[np.ndarray]          # per class: [n_exemplars, n_pixels]
    noise_levels: List[float]            # corruption levels probed at test
    train_noise: float                   # corruption level used in training
    novel: np.ndarray                    # specificity-control patterns
    net_kw: Dict = field(default_factory=dict)   # build_pattern_net overrides
    stim_amp: float = 12.0
    labels: Optional[List[str]] = None   # symbolic name of each class
    name: str = ''
    # Exemplars the network never trains on. When present, every test block and
    # the per-exemplar probe draw from here instead of from `exemplars`, which
    # makes the reported accuracy a genuine generalisation measure rather than
    # performance on the training distribution.
    holdout: Optional[List[np.ndarray]] = None

    @property
    def n_classes(self) -> int:
        return len(self.exemplars)

    @property
    def n_pixels(self) -> int:
        return int(self.exemplars[0].shape[1])

    @property
    def k_on(self) -> int:
        return int(self.exemplars[0][0].sum())

    def class_union(self) -> np.ndarray:
        """[C, P]: pixels used by any exemplar of each class."""
        return np.stack([E.any(0) for E in self.exemplars])


# Drive overrides for the 3x3 sheet (3 active pixels instead of 12), tuned by
# the readout-gain calibration: bias 1.0/1.15/1.35/1.80 -> 0.17/0.42/0.55/0.70
# with all four groups used, against an m=1 information ceiling of 0.65.
SMALL_SHEET_NET = dict(w_pix_out=0.8, p_pix_out=1.0)
SMALL_SHEET_AMP = 24.0


def task_def(task: str = 'random', shape_variant: str = 'orient4',
             n_classes: int = 4, n_pixels: int = 36, k_on: int = 12,
             posinv_variant: str = 'hv',
             posinv_net: Optional[Dict] = None) -> TaskDef:
    """Resolve a built-in task name to its full definition."""
    if task == 'random':
        T = make_templates(n_classes, n_pixels, k_on, seed=0)   # same for all seeds
        return TaskDef(as_exemplar_sets(T), list(TEST_NOISE), TRAIN_NOISE,
                       make_templates(n_classes, n_pixels, k_on, seed=777),
                       {}, 12.0, None, 'random')
    if task == 'shapes':
        T = make_shape_templates(shape_variant)
        return TaskDef(as_exemplar_sets(T), list(SHAPE_NOISE), SHAPE_TRAIN_NOISE,
                       make_nonline_templates(T.shape[0], seed=777),
                       dict(SMALL_SHEET_NET), SMALL_SHEET_AMP,
                       list(SHAPE_NAMES[shape_variant]), f'shapes/{shape_variant}')
    if task == 'rowcount':
        train, test = make_rowcount_sets()
        return TaskDef(train, [0.0], 0.0, make_rowcount_novel(3),
                       dict(SMALL_SHEET_NET), SMALL_SHEET_AMP,
                       list(ROWCOUNT_NAMES), 'rowcount', holdout=test)
    if task == 'posinv':
        ex = make_exemplar_sets(POSINV_SETS[posinv_variant])
        net = dict(SMALL_SHEET_NET)
        net.update(POSINV_NET)
        net.update(posinv_net or {})
        return TaskDef(ex, list(POSINV_NOISE), POSINV_TRAIN_NOISE,
                       make_nonline_templates(len(ex), seed=777),
                       net, SMALL_SHEET_AMP,
                       list(POSINV_NAMES[posinv_variant]), f'posinv/{posinv_variant}')
    if task in RECOG_TASKS:
        # net = posinv's operating point + the k-adapted pixel->motor weight
        # (RECOG_NET), then any caller override (the screen's input grid and the
        # reservoir-only architecture arrive here as `posinv_net`).
        ex = make_exemplar_sets(RECOG_SETS[task], RECOG_GRID[task] ** 2)
        net = dict(SMALL_SHEET_NET)
        net.update(POSINV_NET)
        net.update(RECOG_NET[task])
        net.update(posinv_net or {})
        return TaskDef(ex, list(RECOG_NOISE[task]), RECOG_TRAIN_NOISE,
                       make_recog_novel(task, len(ex)),
                       net, SMALL_SHEET_AMP,
                       list(RECOG_NAMES[task]), task)
    raise ValueError(f"unknown task {task!r}; pick 'random', 'shapes', 'rowcount', 'posinv' "
                     f"or one of {list(RECOG_TASKS)}")


def linear_bound(exemplars: Sequence[np.ndarray]) -> Tuple[int, int]:
    """
    Exact number of CLEAN exemplars a linear (one-vs-rest, for 2 classes: a
    single hyperplane) readout can classify correctly, found by LP feasibility
    over exemplar subsets. Returns (best, total). Only defined for 2 classes;
    returns (total, total) for linearly separable multi-class sets it cannot
    certify, so callers should treat it as a 2-class diagnostic.
    """
    try:
        from scipy.optimize import linprog
    except ImportError:                                  # optional dependency
        return (-1, sum(len(E) for E in exemplars))
    import itertools
    X, y = [], []
    for c, E in enumerate(exemplars):
        for row in E:
            X.append(row.astype(float)); y.append(1.0 if c == 0 else -1.0)
    X, y = np.array(X), np.array(y)
    n = len(y)
    if len(exemplars) != 2:
        return (n, n)

    def separable(idx):
        A = np.array([-y[i] * np.r_[X[i], 1.0] for i in idx])
        r = linprog(np.zeros(X.shape[1] + 1), A_ub=A, b_ub=-np.ones(len(idx)),
                    bounds=[(None, None)] * (X.shape[1] + 1), method='highs')
        return r.status == 0

    for k in range(n, 0, -1):
        if any(separable(S) for S in itertools.combinations(range(n), k)):
            return (k, n)
    return (0, n)


def linear_bound_exact(exemplars: Sequence[np.ndarray]) -> Tuple[int, int]:
    """
    `linear_bound` without scipy. Exact number of CLEAN exemplars a single
    hyperplane can classify correctly (two classes; returns (total, total) for
    other class counts, as `linear_bound` does), in exact rational arithmetic.

    A subset is linearly separable iff the convex hulls of its two classes are
    disjoint. Whether they meet is a small feasibility LP (find lambda, mu >= 0
    summing to 1 per class with sum lambda_i x_i = sum mu_j x_j), solved by a
    Bland-rule phase-I simplex over fractions; when the hulls meet, the support
    of the solution is a set of exemplars that cannot all be classified
    correctly. The answer is total minus the size of a MINIMUM hitting set of
    such conflict sets, found by iterative deepening: once a hitting set of that
    size leaves a separable remainder it is optimal, because every conflict
    found is genuine. Agrees with `linear_bound` where scipy exists (posinv 5/6)
    and with brute force on random small sets (tests/test_recog_tasks.py).
    """
    from fractions import Fraction
    X, y = [], []
    for c, E in enumerate(exemplars):
        for row in E:
            X.append([int(v) for v in row]); y.append(1 if c == 0 else -1)
    n = len(y)
    if len(exemplars) != 2:
        return (n, n)
    d = len(X[0])

    def hulls_meet(S):
        """Support of a common point of the two class hulls on S, or None."""
        cols = [i for i in sorted(S) if y[i] > 0] + [i for i in sorted(S) if y[i] < 0]
        if all(y[i] > 0 for i in cols) or all(y[i] < 0 for i in cols):
            return None
        m_, R = len(cols), d + 2
        # rows: d coordinate equations (sum lam x - sum mu x = 0), sum lam = 1,
        # sum mu = 1; unknowns z = (lam, mu) >= 0; artificials start the basis
        T = [[Fraction(0)] * (m_ + R + 1) for _ in range(R)]
        for c_, i in enumerate(cols):
            for k_ in range(d):
                T[k_][c_] = Fraction(y[i] * X[i][k_])
            T[d if y[i] > 0 else d + 1][c_] = Fraction(1)
        for r in range(R):
            T[r][m_ + r] = Fraction(1)
        T[d][m_ + R] = T[d + 1][m_ + R] = Fraction(1)
        basis = [m_ + r for r in range(R)]
        z = [Fraction(0)] * m_ + [Fraction(1)] * R + [Fraction(0)]
        for r in range(R):
            z = [a - b for a, b in zip(z, T[r])]
        while True:
            e = next((c_ for c_ in range(m_ + R) if z[c_] < 0), None)   # Bland
            if e is None:
                break
            lv = None
            for r in range(R):
                if T[r][e] > 0:
                    q = T[r][m_ + R] / T[r][e]
                    if lv is None or q < lv[0] or (q == lv[0] and basis[r] < basis[lv[1]]):
                        lv = (q, r)
            if lv is None:
                break
            r0 = lv[1]
            pv = T[r0][e]
            T[r0] = [v / pv for v in T[r0]]
            for r in range(R):
                if r != r0 and T[r][e] != 0:
                    f = T[r][e]
                    T[r] = [a - f * b for a, b in zip(T[r], T[r0])]
            f = z[e]
            z = [a - f * b for a, b in zip(z, T[r0])]
            basis[r0] = e
        if z[m_ + R] != 0:
            return None                      # artificials cannot be driven out
        return frozenset(cols[basis[r]] for r in range(R)
                         if basis[r] < m_ and T[r][m_ + R] != 0)

    conflicts: List[frozenset] = []
    cache: Dict[frozenset, Optional[frozenset]] = {}
    everyone = frozenset(range(n))

    def conflict_of(removed):
        keep = everyone - removed
        if keep not in cache:
            cache[keep] = hulls_meet(keep)
        return cache[keep]

    def hit(chosen, banned, left):
        unhit = [c for c in conflicts if not (c & chosen)]
        if not unhit:
            c = conflict_of(chosen)
            if c is None:
                return chosen                # the remainder is separable
            conflicts.append(c)
            unhit = [c]
        if left == 0:
            return None
        c = min(unhit, key=len)
        opts = [e for e in sorted(c) if e not in banned]
        for e in opts:
            got = hit(chosen | {e}, banned | {x for x in opts if x < e}, left - 1)
            if got is not None:
                return got
        return None

    for k in range(n + 1):
        h = hit(frozenset(), frozenset(), k)
        if h is not None:
            return (n - len(h), n)
    return (0, n)


# ═════════════════════════════════════════════════════════════════
#  Network: sensory sheet -> reservoir -> competing motor groups
# ═════════════════════════════════════════════════════════════════

class Layout:
    """Index bookkeeping for the pattern-recognition network."""

    def __init__(self, N: int, n_pixels: int, n_classes: int, group_size: int):
        self.N = N
        self.n_classes = n_classes
        self.pixels = list(range(n_pixels))
        base = n_pixels
        self.groups = [list(range(base + c * group_size, base + (c + 1) * group_size))
                       for c in range(n_classes)]
        self.outputs = [i for g in self.groups for i in g]
        self.reservoir = list(range(base + n_classes * group_size, N))
        if len(self.reservoir) < 50:
            raise ValueError(f"N={N} too small: only {len(self.reservoir)} "
                             f"reservoir neurons left")


def build_pattern_net(N: int = 200, n_pixels: int = 36, n_classes: int = 4,
                      group_size: int = 20, seed: int = 0,
                      device=None, plastic: bool = True,
                      p_pix_out: float = 0.7, p_pix_res: float = 0.10,
                      k_res_out: int = 12, k_res_res: int = 8,
                      k_out_res: int = 8,
                      w_pix_out: float = 0.22, w_ff: float = 0.12,
                      w_res_e: float = 0.10, w_res_i: float = 0.80,
                      inh_frac: float = 0.20,
                      neuromod_lr: float = 0.08,
                      tau_elig: float = 300.0,
                      w_res_out: Optional[float] = None,
                      grow: bool = False,
                      extra_random: int = 0,
                      homeostasis: bool = True,
                      degree_mode: str = 'legacy_cap',
                      max_out_degree: Optional[int] = 50,
                      floor_topups: bool = True,
                      floor_protects_pruning: bool = False) -> Tuple[BrainNet, Layout]:
    """
    Build the network with explicit, deliberate connectivity rather than the
    default uniform random wiring — the library's default 5% all-to-all seed
    would bury the discriminative pathway in recurrent noise.

    Sensory and motor neurons are forced excitatory (Dale's law is applied only
    inside the reservoir, where inhibition is needed for stability). The
    pixels->outputs projection is the workhorse discriminative pathway; the
    reservoir supplies recurrent dynamics and a second, longer route.

    Reservoir projections are specified as an expected **fan-in** (`k_*`) rather
    than a probability. With a fixed probability the inhibition the reservoir
    delivers onto the motor groups grows with reservoir size while the sensory
    drive stays fixed, so the operating point silently depends on N — at fixed
    p=0.10 the motor groups collect ~98 spikes/trial at N=200 but only ~18 at
    N=240. Fixed fan-in keeps the regime N-independent.

    `plastic=False` gives the FROZEN control (no STDP, no consolidation).

    `degree_mode` defaults to 'legacy_cap', the out-degree rule of the
    published runs (GROWN, RANDOM-PLATEAU), so those stay exact. Pass
    degree_mode='floor' for new growth experiments. `max_out_degree` is the
    floor rule's out-degree cap (core.NeuronParams.max_out_degree: 50, a
    safety limit, by default); None leaves growth uncapped. `floor_topups=False` removes
    the floor top-ups and `floor_protects_pruning=True` stops pruning at the
    floor (both off the library default; see core.NeuronParams).
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p = NeuronParams(
        degree_mode=degree_mode, max_out_degree=max_out_degree,
        floor_topups=floor_topups, floor_protects_pruning=floor_protects_pruning,
        enable_reward_learning=True,
        noise_std=1.5, noise_sqrt_dt=True,
        # Structural plasticity. Off by default: every learning result in this
        # battery is attributable to weights alone unless grow=True, in which
        # case the growth cone forms synapses between correlated neurons and
        # weak synapses are pruned, at the library's default cadence.
        seek_interval=50 if grow else 10 ** 9,
        prune_interval=200 if grow else 10 ** 9,
        # Consolidation rate. The default of 0.08 changes a readout synapse by an
        # estimated >=7% of its value per trial (|dw| ~ lr*|M|*dt_ms*sum(elig)
        # ~ 6.5*e0 over the 120-step settle window), which is why the 700-trial
        # session oscillated instead of converging. Exposed so it can be swept.
        neuromod_lr=neuromod_lr if plastic else 0.0,
        A_plus=0.01 if plastic else 0.0,
        A_minus=0.012 if plastic else 0.0,
        tau_elig=tau_elig, w_max=2.0,
        # the stabilisers RESULTS.md flagged but never ran long enough to test
        enable_homeostasis=plastic and homeostasis, target_rate_hz=5.0,
        homeo_interval=500, homeo_eta=0.01,
        enable_istdp=plastic, eta_istdp=0.001, rho_target=5.0,
        inhibitory_fraction=inh_frac,
    )
    brain = BrainNet(N=N, params=p, device=device, seed=seed)
    L = Layout(N, n_pixels, n_classes, group_size)
    rng = np.random.default_rng(seed)

    # ── Dale's law only inside the reservoir ──
    is_inh = np.zeros(N, dtype=bool)
    res = np.array(L.reservoir)
    n_inh = int(round(inh_frac * len(res)))
    is_inh[rng.choice(res, size=n_inh, replace=False)] = True
    brain.population.set_cell_params(
        is_inhibitory=torch.tensor(is_inh, dtype=torch.bool))

    # ── deliberate connectivity ──
    brain.synapses.clear()
    pre_l, post_l, w_l = [], [], []

    def connect(src: Sequence[int], dst: Sequence[int], w_exc: float,
                w_inh: float, prob: Optional[float] = None,
                fanin: Optional[int] = None):
        src = np.asarray(src); dst = np.asarray(dst)
        p = prob if prob is not None else min(1.0, fanin / max(len(src), 1))
        m = rng.random((len(src), len(dst))) < p
        si, di = np.where(m)
        pre = src[si]; post = dst[di]
        keep = pre != post
        pre, post = pre[keep], post[keep]
        w = np.where(is_inh[pre], w_inh, w_exc).astype(np.float32)
        w *= rng.uniform(0.7, 1.3, len(w))                  # heterogeneity
        pre_l.append(pre); post_l.append(post); w_l.append(w)

    # the discriminative pathway: every pixel reaches every motor group,
    # initially symmetric, so reward has to decide which pixel drives which group
    connect(L.pixels, L.outputs, w_pix_out, w_pix_out, prob=p_pix_out)
    connect(L.pixels, L.reservoir, w_ff, w_ff, prob=p_pix_res)
    # w_res_out lets the reservoir->motor excitation be set independently of the
    # recurrent excitation; needed when the direct pixel->motor pathway is
    # removed and the motor readout must be driven through the reservoir.
    connect(L.reservoir, L.outputs,
            w_res_e if w_res_out is None else w_res_out, w_res_i, fanin=k_res_out)
    connect(L.reservoir, L.reservoir, w_res_e, w_res_i, fanin=k_res_res)
    connect(L.outputs, L.reservoir, w_ff, w_ff, fanin=k_out_res)

    # int64 explicitly: numpy defaults to int32 on Windows, which torch rejects
    # as an index tensor.
    pre = np.concatenate(pre_l).astype(np.int64)
    post = np.concatenate(post_l).astype(np.int64)
    w = np.concatenate(w_l).astype(np.float32)
    brain.synapses.add_synapses_bulk(
        torch.tensor(pre), torch.tensor(post), torch.tensor(w))

    if extra_random:
        # Degree-matched control for the growth cone. Adds `extra_random`
        # synapses at RANDOM, with the same weight range the growth cone uses
        # (w = correlation x 0.1, correlation > 0.35, so 0.035-0.1) and the
        # same per-neuron capacity limits. This separates 'more synapses'
        # from 'synapses placed where activity put them'.
        _add_random_synapses(brain, extra_random, rng)
    return brain, L


def _add_random_synapses(brain, n_add: int, rng: np.random.Generator,
                         w_lo: float = 0.035, w_hi: float = 0.1,
                         max_out: int = 50, max_in: int = 100) -> int:
    """Add n_add synapses uniformly at random among unconnected pairs."""
    N = brain.N
    mask = brain.synapses.mask.detach().to('cpu').numpy().copy()
    n_out = mask.sum(1); n_in = mask.sum(0)
    pre_l, post_l, w_l = [], [], []
    tries = 0
    while len(pre_l) < n_add and tries < 200 * n_add:
        tries += 1
        i, j = int(rng.integers(N)), int(rng.integers(N))
        if i == j or mask[i, j] or n_out[i] >= max_out or n_in[j] >= max_in:
            continue
        mask[i, j] = True; n_out[i] += 1; n_in[j] += 1
        pre_l.append(i); post_l.append(j)
        w_l.append(float(rng.uniform(w_lo, w_hi)))
    if pre_l:
        brain.synapses.add_synapses_bulk(
            torch.tensor(np.array(pre_l, dtype=np.int64)),
            torch.tensor(np.array(post_l, dtype=np.int64)),
            torch.tensor(np.array(w_l, dtype=np.float32)))
    return len(pre_l)


# ═════════════════════════════════════════════════════════════════
#  Trial loop over arbitrary pixel patterns
# ═════════════════════════════════════════════════════════════════

class PatternLoop(ClosedLoop):
    """
    ClosedLoop presents a *class index* that indexes a fixed neuron group. Here
    the stimulus is a pixel mask that differs on every trial, so `present` takes
    the mask itself. Winner-take-all competition and the reward-prediction-error
    dopamine baseline are inherited unchanged (RESULTS.md 6: discrimination
    needs both, plus the dedicated plastic readout built above).
    """

    def __init__(self, brain, layout: Layout, wta_delay: int = 25,
                 decode_from: int = 25, isolate_credit: bool = False, **kw):
        # Lateral inhibition is positive feedback on the group activity trace, so
        # its timing decides what the network computes. Applied from step 0 and
        # strongly, whichever group fluctuates first suppresses the rest and the
        # same group wins for every pattern (measured: winner share 0.99 but a
        # single distinct winner across all 4 classes). Applied weakly, no group
        # ever dominates and the choice is noise (winner share 0.27, choice
        # consistency 0.56 on repeats of one pattern). `wta_delay` holds
        # competition off for the first steps so sensory drive can accumulate a
        # weight-dependent lead, and `decode_from` ignores that undifferentiated
        # early window when counting spikes.
        self.wta_delay = wta_delay
        # Credit isolation (diagnostic, off by default). With a 300 ms
        # eligibility trace and a 120 ms trial, only ~1/3 of each reward lands
        # on its own trial's eligibility; the rest consolidates earlier trials'
        # residual traces, and the reward's own decaying dopamine keeps acting
        # through the next presentation. When True, every trial starts with the
        # eligibility trace cleared and dopamine/cortisol at baseline, so a
        # reward can only reach the synapses its own trial tagged.
        self.isolate_credit = isolate_credit
        self.decode_from = decode_from
        self.layout = layout
        # Read-only diagnostics. When a [N] float tensor is installed in
        # `stim_spike_tap`, present() adds every stimulus-window step's spike
        # vector to it; run_session installs one around TRAINING trials only, so
        # probes never leak into it. `last_feedback` is (rpe, dopamine) as set by
        # the most recent trial(). Neither is read by the dynamics.
        self.stim_spike_tap = None
        self.last_feedback = (float('nan'), float('nan'))
        super().__init__(brain,
                         input_groups={c: g for c, g in enumerate(layout.groups)},
                         output_groups=layout.groups, **kw)
        self._pixels = np.asarray(layout.pixels)
        # Layout allocates the motor groups as one contiguous block of equal-sized
        # ranges, so the inner loop (~350k iterations per session) can reduce and
        # write with plain slices + a reshape instead of advanced indexing, which
        # dominates the per-step cost at this network size.
        self._o0 = layout.outputs[0]
        self._o1 = layout.outputs[-1] + 1
        self._gs = len(layout.groups[0])
        assert layout.outputs == list(range(self._o0, self._o1)), \
            "output groups must be contiguous for the sliced fast path"

    # ── override: stimulus is a pixel mask, not a group index ──
    def present(self, mask: np.ndarray):                     # type: ignore[override]
        N = self.brain.N
        n_g = self.layout.n_classes
        o0, o1, gs = self._o0, self._o1, self._gs
        counts = np.zeros(n_g)
        act = np.zeros(n_g)
        stim = torch.zeros(N, device=self._dev)
        stim[torch.tensor(self._pixels[np.flatnonzero(mask)],
                          dtype=torch.long).to(self._dev)] = self.stim_amp
        zero = torch.zeros(N, device=self._dev)
        wta = self.wta_strength if n_g > 1 else 0.0
        tap = self.stim_spike_tap

        def run(use_stim: bool, k: int):
            nonlocal act, counts
            I = stim
            if wta > 0 and k >= self.wta_delay:
                # each group is inhibited in proportion to its rivals' activity
                inh = torch.from_numpy(
                    np.repeat(wta * (act.sum() - act), gs).astype(np.float32))
                I = stim.clone() if use_stim else zero.clone()
                I[o0:o1] -= inh.to(self._dev)
            elif not use_stim:
                I = zero
            sp = self.brain.step(I, dt=self.dt)[0]
            if tap is not None and use_stim:
                tap.add_(sp)                         # diagnostics only, read-only
            ga = sp[o0:o1].detach().to('cpu').numpy().reshape(n_g, gs).sum(1)
            if k >= self.decode_from:
                counts += ga
            act = 0.8 * act + 0.2 * ga

        k = 0
        for _ in range(self.stim_steps):
            run(True, k); k += 1
        for _ in range(self.response_steps):
            run(False, k); k += 1
        choice = int(np.argmax(counts)) if counts.sum() > 0 else -1
        return choice, counts

    def trial(self, mask: np.ndarray, target_class: int,               # type: ignore[override]
              reward_target: Optional[int] = None) -> dict:
        """
        Present, decode, score, apply self-generated feedback, consolidate.

        `reward_target` is what the dopamine signal is scored against; it equals
        `target_class` in LEARN and is a random class in SHUFFLED. Reporting
        stays scored against the true class, so SHUFFLED gets a truthful
        accuracy while its dopamine carries no information.
        """
        if self.isolate_credit:
            if getattr(self.brain.synapses, 'elig', None) is not None:
                self.brain.synapses.elig.zero_()
            self.brain.modulator.dopamine, self.brain.modulator.cortisol = 1.0, 0.0
        choice, counts = self.present(mask)
        correct = (choice == target_class)
        rewarded = (choice == (target_class if reward_target is None
                               else reward_target))
        # dopamine = baseline + reward-prediction error (Schultz 1997)
        outcome = 1.0 if rewarded else 0.0
        rpe = outcome - self._expected
        self._expected += 0.05 * rpe
        self.brain.modulator.dopamine = max(0.0, 1.0 + 2.0 * self.reward_mag * rpe)
        self.last_feedback = (float(rpe), float(self.brain.modulator.dopamine))
        for _ in range(self.settle_steps):
            self.brain.step(dt=self.dt)
        return dict(target=int(target_class), choice=choice,
                    correct=bool(correct), rewarded=bool(rewarded),
                    counts=counts.tolist())

    # ── probing with plasticity off ──
    def probe(self, masks: Sequence[np.ndarray]) -> List[int]:
        """
        Decode a batch of patterns with learning fully suspended, so the test
        cannot teach. Plasticity params are restored afterwards and the
        eligibility trace is cleared, so probe activity can never be
        retroactively consolidated by the next training trial's dopamine.
        """
        return [choice for choice, _ in self.probe_detail(masks)]

    def probe_detail(self, masks: Sequence[np.ndarray]) -> List[Tuple[int, np.ndarray]]:
        """As `probe`, but also returns each presentation's motor-group spike
        counts — what an agent needs to report a confidence."""
        b, p = self.brain, self.brain.params
        # Structural plasticity is frozen too: with only the weight rules
        # zeroed, the growth arms kept forming and pruning synapses while being
        # tested (+757 synapses in one seed across the final probes).
        saved = (p.neuromod_lr, p.A_plus, p.A_minus,
                 p.eta_istdp, p.enable_homeostasis,
                 p.seek_interval, p.prune_interval)
        p.neuromod_lr = 0.0; p.A_plus = 0.0; p.A_minus = 0.0
        p.eta_istdp = 0.0;   p.enable_homeostasis = False
        p.seek_interval = 10 ** 9; p.prune_interval = 10 ** 9
        da, cort = b.modulator.dopamine, b.modulator.cortisol
        b.modulator.dopamine, b.modulator.cortisol = 1.0, 0.0
        try:
            return [self.present(m) for m in masks]
        finally:
            (p.neuromod_lr, p.A_plus, p.A_minus,
             p.eta_istdp, p.enable_homeostasis,
             p.seek_interval, p.prune_interval) = saved
            if getattr(b.synapses, 'elig', None) is not None:
                b.synapses.elig.zero_()
            b.modulator.dopamine, b.modulator.cortisol = da, cort


# ═════════════════════════════════════════════════════════════════
#  Non-interfering measurement: probe a copy, never the network itself
# ═════════════════════════════════════════════════════════════════
# `probe_detail` freezes the weight and structural rules, clears the
# eligibility trace and restores dopamine, but it still runs the LIVE network:
# the STDP and iSTDP traces, the firing-rate EMA and the spike history keep the
# probe's activity, every probe step draws from the global torch noise stream,
# and the step counter that schedules homeostasis advances. In legacy mode the
# probe schedule therefore changes every later training trial. The helpers
# below run a measurement on a deep copy instead, with the global RNG state
# saved and restored around it, so the original network, its step counter and
# its noise stream are exactly as if the measurement had never happened.

class rng_isolated:
    """Save the global torch (and, if initialised, CUDA), numpy and python RNG
    states on entry and restore them on exit, whatever happens inside."""

    def __enter__(self):
        cuda = (torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() and torch.cuda.is_initialized() else None)
        self._saved = (torch.get_rng_state(), cuda,
                       np.random.get_state(), random.getstate())
        return self

    def __exit__(self, *exc):
        t, cuda, n, r = self._saved
        torch.set_rng_state(t)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(n)
        random.setstate(r)
        return False


def probe_copy(loop: 'PatternLoop') -> 'PatternLoop':
    """
    A deep copy of `loop` together with its brain, made with one memo so every
    reference shared inside the original (params, modulator, layout) is shared
    inside the copy too, and nothing is shared between copy and original.

    One attribute is deliberately NOT copied: `brain._log`, the append-only
    metrics log BrainNet.step writes every 10 steps. The copy gets fresh empty
    lists under the same keys. Nothing in the simulation reads _log (only
    get_log() does, and step() never calls it), so it cannot change a probe
    result — tests/test_long_run_harness.py checks that a block on a full copy
    and on this copy agree exactly — while copying it would make every block
    cost O(trials so far): ~1.6M list items by trial 6000.
    """
    log = loop.brain._log
    return copy.deepcopy(loop, {id(log): {k: [] for k in log}})


def isolated(loop: 'PatternLoop', fn: Callable[['PatternLoop'], object]):
    """fn(copy of loop), with the global RNG state restored afterwards."""
    with rng_isolated():
        return fn(probe_copy(loop))


def _interleaved(sets: Sequence[np.ndarray]) -> List[Tuple[int, int]]:
    """
    Every (class, exemplar) pair once, classes interleaved: c0e0, c1e0, c2e0,
    c0e1, ... Probes run back to back with no settle window, so a presentation
    inherits the previous one's residual activity; interleaving keeps any two
    consecutive presentations in different classes wherever the set sizes
    allow, so that carry-over cannot systematically favour repeating an answer.
    """
    n_max = max(len(E) for E in sets)
    return [(c, e) for e in range(n_max) for c in range(len(sets))
            if e < len(sets[c])]


def _sweep_stats(order: Sequence[Tuple[int, int]],
                 det: Sequence[Tuple[int, np.ndarray]], n_classes: int) -> dict:
    """
    Score a fixed sweep. `acc` uses the network's own decode (argmax of the
    motor-group counts, a tie going to the lowest index, silent = wrong) and is
    class-balanced: the mean of per-class accuracies. `acc_tie_credit` instead
    scores a k-way tie as 1/k when the true class is among the tied, so a
    lowest-index tie-break can never pass for learning.
    """
    cls = np.array([c for c, _ in order])
    ok = np.zeros(len(order)); cred = np.zeros(len(order))
    silent = tied = 0
    for i, ((c, _), (ch, cn)) in enumerate(zip(order, det)):
        cn = np.asarray(cn, float)
        ok[i] = float(ch == c)
        if cn.sum() <= 0:
            silent += 1
            continue
        top = np.flatnonzero(cn == cn.max())
        tied += int(len(top) > 1)
        cred[i] = float(c in top) / len(top)
    per = lambda v: [float(v[cls == k].mean()) if (cls == k).any() else float('nan')
                     for k in range(n_classes)]
    ex = {}
    for (c, e), v in zip(order, ok):
        ex.setdefault(f"{c}:{e}", []).append(v)
    return dict(acc=float(np.nanmean(per(ok))),
                acc_tie_credit=float(np.nanmean(per(cred))),
                class_acc=per(ok),
                exemplar_acc={k: float(np.mean(v)) for k, v in ex.items()},
                silent=silent, tied=tied, n=len(order))


def balanced_block(loop: 'PatternLoop', test_sets: Sequence[np.ndarray],
                   train_sets: Sequence[np.ndarray], reps: int = 4) -> dict:
    """
    One balanced, non-interfering test block. On a deep copy of the network
    (`isolated`: global RNG saved and restored), with plasticity frozen exactly
    as `probe_detail` freezes it:

      held-out  every exemplar of `test_sets`, `reps` class-interleaved passes,
                clean
      training  every exemplar of `train_sets` once, clean

    It draws no randomness of its own and leaves the original network
    bit-for-bit untouched, so the training trajectory is identical whatever the
    block schedule, and a block's result depends only on the network state at
    that trial. Per-block noise is then presentation noise over a FIXED set
    (here 18 exemplars x 4), not the class mix of 18 draws with replacement.
    """
    order_h = _interleaved(test_sets) * reps
    order_t = _interleaved(train_sets)

    def measure(lc):
        dh = lc.probe_detail([test_sets[c][e] for c, e in order_h])
        dt = lc.probe_detail([train_sets[c][e] for c, e in order_t])
        return dh, dt

    dh, dt = isolated(loop, measure)
    n_classes = len(test_sets)
    h = _sweep_stats(order_h, dh, n_classes)
    t = _sweep_stats(order_t, dt, n_classes)
    return dict(heldout_acc=h['acc'], heldout_acc_tie_credit=h['acc_tie_credit'],
                heldout_class_acc=h['class_acc'],
                heldout_exemplar_acc=h['exemplar_acc'],
                heldout_silent=h['silent'], heldout_tied=h['tied'],
                n_heldout=h['n'], block_reps=reps,
                train_sweep_acc=t['acc'],
                train_sweep_acc_tie_credit=t['acc_tie_credit'],
                train_class_acc=t['class_acc'],
                train_exemplar_acc=t['exemplar_acc'],
                train_silent=t['silent'], train_tied=t['tied'], n_train=t['n'])


# ═════════════════════════════════════════════════════════════════
#  Stability diagnostics (read-only)
# ═════════════════════════════════════════════════════════════════

def projection_masks(brain, layout: Layout) -> Dict[str, np.ndarray]:
    """
    [N, N] (pre, post) masks of the projections build_pattern_net wires,
    with the reservoir split by presynaptic cell type. 'other' is every pair
    outside them, which only grown or extra-random synapses can occupy.
    """
    N = layout.N
    inh = brain.population.is_inhibitory.detach().to('cpu').numpy().astype(bool)
    pix = np.zeros(N, bool); pix[layout.pixels] = True
    mot = np.zeros(N, bool); mot[layout.outputs] = True
    res = np.zeros(N, bool); res[layout.reservoir] = True
    resE, resI = res & ~inh, res & inh
    m = {'pix->motor': np.outer(pix, mot), 'pix->res': np.outer(pix, res),
         'resE->motor': np.outer(resE, mot), 'resI->motor': np.outer(resI, mot),
         'resE->res': np.outer(resE, res), 'resI->res': np.outer(resI, res),
         'motor->res': np.outer(mot, res)}
    covered = np.zeros((N, N), bool)
    for v in m.values():
        covered |= v
    m['other'] = ~covered
    return m


def projection_stats(brain, masks: Dict[str, np.ndarray],
                     tol: float = 1e-6) -> Dict[str, dict]:
    """
    Per projection, over EXISTING synapses: count, mean weight and the fractions
    pinned at the clamp bounds (within `tol` of w_min and of w_max). A
    projection piling up at a bound is the signature of runaway plasticity that
    a mean weight hides.
    """
    p = brain.params
    W = brain.synapses.W.detach().to('cpu').numpy()
    M = brain.synapses.mask.detach().to('cpu').numpy().astype(bool)
    out = {}
    for name, pm in masks.items():
        w = W[pm & M]
        out[name] = (dict(n=0, w_mean=float('nan'), frac_zero=float('nan'),
                          frac_wmax=float('nan')) if w.size == 0 else
                     dict(n=int(w.size), w_mean=float(w.mean()),
                          frac_zero=float((w <= p.w_min + tol).mean()),
                          frac_wmax=float((w >= p.w_max - tol).mean())))
    return out


# ═════════════════════════════════════════════════════════════════
#  Measurement helpers
# ═════════════════════════════════════════════════════════════════

def selectivity_matrix(brain, layout: Layout, excl: List[np.ndarray],
                       pixel_ids: Sequence[int]) -> np.ndarray:
    """
    S[c, g] = mean synaptic weight from the pixels unique to class c onto the
    neurons of output group g. Recognition should grow the diagonal relative to
    the off-diagonal; a uniformly rising matrix means unspecific potentiation.
    """
    W = brain.synapses.W.detach().to('cpu').numpy()
    n = layout.n_classes
    S = np.zeros((n, n))
    pix = np.asarray(pixel_ids)
    for c in range(n):
        rows = pix[excl[c]] if len(excl[c]) else np.array([], dtype=int)
        for g in range(n):
            cols = np.asarray(layout.groups[g])
            S[c, g] = W[np.ix_(rows, cols)].mean() if len(rows) else np.nan
    return S


def selectivity_index(S: np.ndarray) -> float:
    """(mean diagonal - mean off-diagonal) / (mean |S|) — 0 means unselective."""
    n = len(S)
    # Undefined — not zero — when no class has exclusive pixels (e.g. the
    # position-invariant task, where both classes cover all nine pixels).
    # Returning 0.0 there would report "unselective" for "unmeasurable".
    if not np.isfinite(S).any():
        return float('nan')
    d = np.diag(S)
    off = S[~np.eye(n, dtype=bool)]
    scale = np.nanmean(np.abs(S))
    if not np.isfinite(scale) or scale < 1e-9:
        return 0.0
    return float((np.nanmean(d) - np.nanmean(off)) / scale)


def confusion(targets: Sequence[int], choices: Sequence[int],
              n: int) -> np.ndarray:
    """[n, n+1] counts; the last column collects silent trials (choice == -1)."""
    C = np.zeros((n, n + 1), dtype=int)
    for t, c in zip(targets, choices):
        C[t, c if c >= 0 else n] += 1
    return C


def _readout_ceiling(T, noise_levels, featurize, seed, n_train, n_test,
                     train_noise, iters, holdout=None) -> Dict[str, float]:
    """Shared body of the reference-ceiling estimators (see logreg_ceiling)."""
    rng = np.random.default_rng(10_000 + seed)
    EXS = as_exemplar_sets(T)
    n_cls = len(EXS)
    # Scored on the fitted exemplars unless a held-out split is given. With
    # holdout=None the code path and random stream are exactly the old ones, so
    # every number computed before the argument existed reproduces bit-for-bit
    # (tests/test_pattern_baselines.py). With a holdout the test draws consume
    # the stream differently (draw_exemplar draws only from multi-exemplar
    # sets), so holdout numbers are not paired draw-for-draw with default ones.
    TEST = EXS if holdout is None else as_exemplar_sets(holdout)

    def batch(n, noise, sets=EXS):
        y = rng.integers(0, n_cls, size=n)
        X = np.stack([corrupt(draw_exemplar(sets[c], rng)[0], noise, rng)
                      for c in y]).astype(float)
        return featurize(X), y

    Xtr, ytr = batch(n_train, train_noise)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Xtr = (Xtr - mu) / sd
    Wm = np.zeros((Xtr.shape[1], n_cls)); b = np.zeros(n_cls)
    Y = np.eye(n_cls)[ytr]
    for _ in range(iters):
        Z = Xtr @ Wm + b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z); P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(ytr)
        Wm -= 0.5 * (Xtr.T @ G); b -= 0.5 * G.sum(0)

    out = {}
    for nu in noise_levels:
        Xte, yte = batch(n_test, nu, TEST)
        pred = ((Xte - mu) / sd @ Wm + b).argmax(1)
        out[f"{nu:.2f}"] = float((pred == yte).mean())
    return out


def logreg_ceiling(T, noise_levels: Sequence[float],
                   seed: int = 0, n_train: int = 2000, n_test: int = 400,
                   train_noise: float = TRAIN_NOISE,
                   holdout=None) -> Dict[str, float]:
    """
    Multinomial logistic regression trained on the same corrupted-exemplar
    stream, as a reference ceiling per noise level. Answers "how much of the
    remaining gap is the stimulus distribution rather than the network?" —
    without it, a spiking accuracy of 0.75 is uninterpretable.

    `T` is one template per class ([C, P]) or per-class exemplar sets. Pure
    numpy (batch gradient descent) to avoid a scikit-learn dependency.

    What it is scored on. By default (`holdout=None`) the test draws come from
    the SAME exemplars the fit was trained on: fresh corruptions, but no unseen
    exemplar, so on a task with a held-out split (rowcount) it is a
    training-distribution ceiling, not a generalisation ceiling. Pass `holdout`
    (per-class exemplar sets, e.g. `TaskDef.holdout`) to fit on `T` and score
    on those instead. The default is kept so stored numbers stay comparable.

    Caveat for symmetric tasks: on the position-invariant set the maximum-
    likelihood fit is degenerate by symmetry (transposition swaps the classes,
    row/column permutations preserve them), so this reports ~chance there even
    though a hand-built linear readout reaches 5/6. Use `linear_bound` for the
    exact linear limit on such tasks.
    """
    return _readout_ceiling(T, noise_levels, lambda X: X, seed, n_train,
                            n_test, train_noise, 600, holdout)


def routing_baseline(T, noise_levels: Sequence[float], n: int = 4000,
                     seed: int = 0) -> Dict[str, float]:
    """
    Accuracy of a NO-LEARNING router: every pixel private to one class votes for
    that class, pixels shared between classes are ignored, ties are broken
    uniformly at random. This is "which wire fired" made quantitative — the
    baseline any claim of recognition has to exceed. It is at chance only when no
    class owns a private pixel (the position-invariant and row-count tasks).

    Necessary, not sufficient: being at chance here says nothing about the
    SHARED pixels, which can still carry graded class information (rowcount).
    `association_baseline` is the next rung a claim of recognition must clear.
    """
    rng = np.random.default_rng(20_000 + seed)
    EXS = as_exemplar_sets(T)
    union = np.stack([E.any(0) for E in EXS])
    excl = exclusive_pixels(union)
    out = {}
    for nu in noise_levels:
        ok = 0
        for _ in range(n):
            c = int(rng.integers(len(EXS)))
            x = corrupt(draw_exemplar(EXS[c], rng)[0], nu, rng)
            votes = np.array([x[e].sum() for e in excl], float)
            best = np.flatnonzero(votes == votes.max())
            ok += int(rng.choice(best) == c)
        out[f"{nu:.2f}"] = ok / n
    return out


def nonlinear_ceiling(T, noise_levels: Sequence[float], seed: int = 0,
                      n_train: int = 4000, n_test: int = 800,
                      train_noise: float = TRAIN_NOISE) -> Dict[str, float]:
    """
    The same estimator on pixels plus all pairwise pixel products — a minimal
    nonlinear expansion. On the position-invariant task this reaches 1.00 on
    clean inputs where the linear fit cannot, which is what makes that task a
    test of nonlinear computation.
    """
    def quad(X):
        return np.concatenate(
            [X, (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)], axis=1)
    return _readout_ceiling(T, noise_levels, quad, seed, n_train, n_test,
                            train_noise, 1500)


# ═════════════════════════════════════════════════════════════════
#  Between routing and recognition: per-pixel association baselines
# ═════════════════════════════════════════════════════════════════
# `routing_baseline` reads only class-PRIVATE pixels, so on a task where no
# class owns one (rowcount, posinv) it sits at chance by construction — which
# says nothing about whether the SHARED pixels are informative. On rowcount
# they are: every pixel is on in 2/3 of its own row's exemplars and 1/6 of each
# rival's, so P(own row | pixel on) = 0.67 against chance 1/3. A fixed vote in
# which each active pixel adds its class association, summed and argmaxed,
# then needs no feature combination at all. These baselines measure that rung:
#
#   pixel_class_information  how informative is each pixel ON ITS OWN
#   association_baseline     fixed graded per-pixel vote (counts, no fitting)
#   naive_bayes_baseline     the same idea with likelihoods (pixels independent)
#   reward_bandit_baseline   how many reward-only trials a linear softmax needs
#
# posinv is the negative control: every pixel lies in exactly one horizontal
# and one vertical exemplar, so no pixel carries any marginal class information
# and every association baseline must sit at chance there.
#
# Each takes `task` as a TaskDef, a built-in task name, or bare templates /
# per-class exemplar sets. Bare arrays carry no noise schedule or split, so
# they are scored CLEAN only (noise_levels [0.0]), trained without corruption
# (train_noise 0.0) and evaluated on the same exemplars (no held-out split);
# pass a TaskDef (e.g. task_def(name), AgentSpec.to_taskdef()) for anything else.

# Clean expected accuracy at or above which a graded per-pixel vote is said to
# SOLVE a task (agents.preflight 'association-solvable'). Absolute rather than
# "within 0.05 of the logistic ceiling": that fit is degenerate by symmetry on
# posinv and reports ~chance there, so a relative rule would certify a
# chance-level association vote as "at ceiling".
ASSOCIATION_SOLVED = 0.95


def _as_taskdef(task) -> TaskDef:
    """
    A TaskDef, a built-in task name, or bare templates / exemplar sets. Bare
    arrays are wrapped as a clean-only task: noise_levels [0.0], train_noise
    0.0, no novel patterns and no held-out split.
    """
    if isinstance(task, TaskDef):
        return task
    if isinstance(task, str):
        return task_def(task)
    EXS = as_exemplar_sets(task)
    return TaskDef(EXS, [0.0], 0.0, np.zeros((0, EXS[0].shape[1]), dtype=bool))


def _eval_sets(td: TaskDef, eval_on: Optional[str] = None
               ) -> Tuple[List[np.ndarray], str]:
    """
    The held-out split when the task has one, else the training exemplars
    (`eval_on=None`); 'train' or 'holdout' forces one ('holdout' on a task
    without a split is an error rather than a silent fallback).
    """
    if eval_on not in (None, 'train', 'holdout'):
        raise ValueError(f"eval_on must be None, 'train' or 'holdout', not {eval_on!r}")
    if eval_on == 'holdout' and td.holdout is None:
        raise ValueError(f"task {td.name!r} has no held-out split")
    if td.holdout is not None and eval_on != 'train':
        return as_exemplar_sets(td.holdout), 'holdout'
    return as_exemplar_sets(td.exemplars), 'train'


def _tie_credit(S: np.ndarray, y: np.ndarray, tol: float = 1e-9
                ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expected correctness of argmax with ties broken uniformly at random: a true
    class among k tied maxima earns 1/k. Reported as the expectation, so the
    number never depends on a tie-breaking draw. Returns (credit, tied) per row.
    """
    top = S >= S.max(1, keepdims=True) - tol
    k = top.sum(1)
    return top[np.arange(len(y)), y] / k, k > 1


def _score_eval(td: TaskDef, score, n: int, seed: int,
                noise_levels: Optional[Sequence[float]] = None,
                eval_on: Optional[str] = None) -> Dict:
    """
    Accuracy of the fixed classifier argmax(score(X)) on the evaluation split.
    Clean level: every evaluation exemplar exactly once, averaged per class then
    across classes (the test blocks draw the class uniformly). Corrupted levels:
    `n` draws from a fixed stream — uniform class, uniform exemplar,
    constant-k corruption, exactly as run_session's test blocks sample.
    """
    EVAL, split = _eval_sets(td, eval_on)
    C = len(EVAL)
    rng = np.random.default_rng(40_000 + seed)
    acc, tie = {}, {}
    for nu in (td.noise_levels if noise_levels is None else noise_levels):
        if nu == 0.0:
            per_c, per_t = [], []
            for c, E in enumerate(EVAL):
                cr, ti = _tie_credit(score(E.astype(float)), np.full(len(E), c))
                per_c.append(cr.mean()); per_t.append(ti.mean())
            a, t = float(np.mean(per_c)), float(np.mean(per_t))
        else:
            y = rng.integers(0, C, size=n)
            X = np.stack([corrupt(draw_exemplar(EVAL[c], rng)[0], nu, rng)
                          for c in y]).astype(float)
            cr, ti = _tie_credit(score(X), y)
            a, t = float(cr.mean()), float(ti.mean())
        acc[f"{nu:.2f}"], tie[f"{nu:.2f}"] = a, t
    return dict(by_noise=acc, tie_frac=tie, eval_split=split,
                n_eval_exemplars=int(sum(len(E) for E in EVAL)), chance=1.0 / C)


def _class_pixel_rates(EXS: Sequence[np.ndarray]) -> np.ndarray:
    """[C, P]: fraction of each class's exemplars in which each pixel is on."""
    return np.stack([np.asarray(E, dtype=float).mean(0) for E in EXS])


def pixel_class_information(task) -> Dict:
    """
    How much each pixel says about the class ON ITS OWN, estimated on the clean
    TRAINING exemplars with a uniform class prior (the stimulus stream draws the
    class uniformly):

      p_class_given_on[p][c]  P(class c | pixel p on); uniform for a pixel that
                              is never on in training (it carries nothing)
      mi_bits[p]              mutual information I(class; pixel p) in bits,
                              counting both the pixel's ON and OFF state
      max_mi_bits             the most informative single pixel

    Rules out the reading "the pixels are individually uninformative". Having no
    private pixel (routing at chance) is not the same as carrying no information:
    on rowcount's training split every pixel carries 0.09-0.34 of the
    log2(3) = 1.58 bits (0.18 each over all 54 exemplars), whereas on posinv
    every pixel carries exactly 0.
    """
    td = _as_taskdef(task)
    F = _class_pixel_rates(td.exemplars)                    # P(on | c)
    C, P = F.shape
    prior = np.full(C, 1.0 / C)

    def posterior(L):                                       # L = P(state | c)
        joint = prior[:, None] * L
        z = joint.sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            post = np.where(z > 0, joint / np.where(z > 0, z, 1.0), 1.0 / C)
        return post, z

    def entropy(q):                                         # bits, per column
        with np.errstate(invalid='ignore', divide='ignore'):
            return -np.where(q > 0, q * np.log2(np.where(q > 0, q, 1.0)), 0.0).sum(0)

    post_on, p_on = posterior(F)
    post_off, p_off = posterior(1.0 - F)
    h_c = float(np.log2(C))
    mi = h_c - (p_on * entropy(post_on) + p_off * entropy(post_off))
    mi = np.clip(mi, 0.0, None)                             # float round-off only
    return dict(split='train', prior='uniform',
                p_on_given_class=F.tolist(),
                p_class_given_on=post_on.T.tolist(),
                mi_bits=mi.tolist(), max_mi_bits=float(mi.max()),
                argmax_mi_pixel=int(mi.argmax()), class_entropy_bits=h_c,
                max_p_class_given_on=float(post_on.max()))


def association_baseline(task, n: int = 4000, seed: int = 0,
                         eval_on: Optional[str] = None,
                         noise_levels: Optional[Sequence[float]] = None) -> Dict:
    """
    A fixed, graded per-pixel vote: each active pixel adds its train-split
    P(class | pixel on) (see `pixel_class_information`) to every class score,
    and the largest total wins (ties broken uniformly at random, reported as
    the expected accuracy over that tie-break). The weights are counted, not
    fitted, and no pixel interacts with any other.

    Scored on the HELD-OUT exemplars when the task has a split (`eval_split`
    says which), else on the training exemplars, at each of the task's noise
    levels (clean exactly; corrupted by `n` fixed-seed draws). `eval_on`
    ('train' / 'holdout') and `noise_levels` override those two choices;
    agents.preflight uses eval_on='train' at the clean level, where a score of
    exactly 1.0 is a constructive proof that the training set is linearly
    separable (the vote is a linear readout, so it witnesses one).

    Rules out "recognition" for any task it solves: if weighting each pixel by
    its own class association and summing already reaches the ceiling, a
    learner's success there measures association learning — the same thing
    routing measures, graded instead of all-or-none — not feature combination.
    On rowcount it scores 1.000 while `routing_baseline` sits at 0.32.
    """
    td = _as_taskdef(task)
    info = pixel_class_information(td)
    Wv = np.asarray(info['p_class_given_on'])               # [P, C]
    out = _score_eval(td, lambda X: X @ Wv, n, seed, noise_levels, eval_on)
    out.update(rule='sum over active pixels of train-split P(class | pixel on)',
               weights_from='train',
               solved=out['by_noise'].get(f"{0.0:.2f}", 0.0) >= ASSOCIATION_SOLVED)
    return out


def naive_bayes_baseline(task, alpha: float = 1.0, n: int = 4000,
                         seed: int = 0) -> Dict:
    """
    Bernoulli naive Bayes: P(pixel on | class) counted on the clean training
    exemplars with Laplace smoothing (`alpha` pseudo-counts on and off), pixels
    treated as conditionally independent given the class, uniform class prior
    (the stimulus stream draws the class uniformly). Scored like
    `association_baseline` — held-out split when present, expected accuracy
    over ties.

    Rules out the same thing more strongly: unlike the association vote it also
    uses OFF pixels and log-likelihood weighting, but it still cannot represent
    any interaction between pixels. A task NB solves on held-out exemplars is
    solvable without combining features beyond independent evidence summation.
    """
    td = _as_taskdef(task)
    EXS = as_exemplar_sets(td.exemplars)
    cnt = np.stack([np.asarray(E, dtype=float).sum(0) for E in EXS])   # [C, P]
    n_c = np.array([len(E) for E in EXS], dtype=float)[:, None]
    theta = (cnt + alpha) / (n_c + 2.0 * alpha)
    lp, lq = np.log(theta).T, np.log1p(-theta).T                        # [P, C]
    out = _score_eval(td, lambda X: X @ lp + (1.0 - X) @ lq, n, seed)
    out.update(rule='Bernoulli naive Bayes, Laplace alpha=%g, uniform prior' % alpha,
               fit_on='train')
    return out


def reward_bandit_baseline(task, n_trials: int = 600,
                           lrs: Sequence[float] = (0.05, 0.2, 1.0),
                           n_inits: int = 100, seed: int = 0,
                           checkpoints: Sequence[int] = (0, 50, 100, 200, 300, 600),
                           init_sd: float = 0.01) -> Dict:
    """
    A sample-efficiency yardstick, NOT a biological model: how many reward-only
    trials does the simplest reward-trained learner over the same pixels need to
    reach a given held-out accuracy?

    The learner is a softmax policy over a linear pixel -> class map (P x C
    weights, no bias, no hidden units — 27 weights on the 3x3, 3-class tasks).
    It samples a class; the only feedback is the scalar reward r = 1 if correct
    else 0 — never the true label — and REINFORCE (Williams 1992) updates
    W += lr * r * x (onehot(choice) - pi)^T with no reward baseline and a
    constant step, so incorrect trials change nothing. Training stimuli are
    drawn as run_session draws them: uniform class, uniform exemplar of the
    TRAIN split, corrupted at the task's train_noise (clean on rowcount).

    At each checkpoint (trials completed) the policy is scored on the
    evaluation split (held-out when present) on clean inputs, two ways:
      greedy  argmax readout, expected accuracy over ties — the most
              favourable reading of the learned weights
      policy  expected accuracy of SAMPLING the softmax — the choice the
              learner actually makes, one stochastic decision per input
    Neither IS the network's test decode (argmax of motor-group spike counts
    over one noisy presentation, a silent network scored wrong), which is a
    single stochastic decision like `policy` but read by argmax like `greedy`;
    a comparison with it should quote both. Each init has its own N(0, init_sd)
    start and its own training stream; the streams are shared across learning
    rates, so lrs are compared paired. Each summary gives the mean over inits,
    its SD and SEM, and the 10/90% quantiles. Deterministic given `seed`; the
    mean still moves with `seed` by about its SEM, so a "trials to reach X"
    read off one seed should be checked across several.

    What it rules out: if a 27-weight reward-only learner matches the spiking
    network in a few hundred trials, then neither the accuracy nor its trial
    count is evidence of anything beyond reward-driven association.
    """
    td = _as_taskdef(task)
    EXS = as_exemplar_sets(td.exemplars)
    EVAL, split = _eval_sets(td)
    C, P = len(EXS), EXS[0].shape[1]
    rng = np.random.default_rng(30_000 + seed)
    W0 = rng.normal(0.0, init_sd, size=(n_inits, P, C))
    # one training stream per init, drawn up front so every lr sees it
    ys = rng.integers(0, C, size=(n_trials, n_inits))
    Xs = np.zeros((n_trials, n_inits, P))
    for t in range(n_trials):
        for i in range(n_inits):
            Xs[t, i] = corrupt(draw_exemplar(EXS[ys[t, i]], rng)[0],
                               td.train_noise, rng)
    U = rng.random((n_trials, n_inits))                     # choice draws
    Xe = np.concatenate([np.asarray(E, dtype=float) for E in EVAL])
    ye = np.concatenate([np.full(len(E), c) for c, E in enumerate(EVAL)])
    wcls = np.concatenate([np.full(len(E), 1.0 / (C * len(E))) for E in EVAL])
    cps = sorted({int(c) for c in checkpoints if 0 <= int(c) <= n_trials})

    def softmax(Z):
        Z = Z - Z.max(-1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(-1, keepdims=True)

    def evaluate(W):
        Z = np.einsum('np,ipc->inc', Xe, W)                 # [I, n_eval, C]
        top = Z >= Z.max(-1, keepdims=True) - 1e-12
        greedy = (top[:, np.arange(len(ye)), ye] / top.sum(-1)) @ wcls
        policy = softmax(Z)[:, np.arange(len(ye)), ye] @ wcls
        return greedy, policy                               # [I] each, class-balanced

    def summary(v):
        v = np.asarray(v)
        return dict(mean=float(v.mean()), sd=float(v.std()),
                    sem=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
                    q10=float(np.quantile(v, 0.10)), q90=float(np.quantile(v, 0.90)))

    curves = {}
    rows = np.arange(n_inits)
    for lr in lrs:
        W = W0.copy()
        g_curve, p_curve = [], []
        for t in range(n_trials + 1):
            if t in cps:
                g, p = evaluate(W)
                g_curve.append(summary(g)); p_curve.append(summary(p))
            if t == n_trials:
                break
            x = Xs[t]
            pi = softmax(np.einsum('ip,ipc->ic', x, W))
            a = np.minimum((U[t][:, None] > np.cumsum(pi, 1)).sum(1), C - 1)
            r = (a == ys[t]).astype(float)                   # reward only
            g = -pi
            g[rows, a] += 1.0
            W += lr * r[:, None, None] * x[:, :, None] * g[:, None, :]
        curves[f"{lr:g}"] = dict(greedy=g_curve, policy=p_curve)
    return dict(checkpoints=cps, curves=curves, eval_split=split,
                n_eval_exemplars=int(len(ye)), n_inits=n_inits, seed=seed,
                init_sd=init_sd, train_noise=td.train_noise,
                n_weights=int(P * C), chance=1.0 / C,
                rule='softmax over linear pixel->class map; REINFORCE, reward '
                     'only, no baseline, constant lr; scored on clean inputs')


# ═════════════════════════════════════════════════════════════════
#  One session = one condition x one seed
# ═════════════════════════════════════════════════════════════════

# The trial protocol of every session (each value is justified where run_session
# builds its PatternLoop). Module-level so the study runner can record it.
SESSION_LOOP_KW = dict(dt=5e-4, stim_steps=60, response_steps=60,
                       settle_steps=120, reward_mag=1.0, warmup_steps=300,
                       wta_strength=1.0, wta_delay=25, decode_from=25)


def run_session(condition: str, n_trials: int = 1500, N: int = 200,
                n_classes: int = 4, n_pixels: int = 36, k_on: int = 12,
                group_size: int = 20, seed: int = 0, device=None,
                n_test_blocks: int = 10, probes_per_noise: int = 20,
                batch: int = 50, verbose: bool = True,
                neuromod_lr: float = 0.08, tau_elig: float = 300.0,
                task: str = 'random', shape_variant: str = 'orient4',
                taskdef: Optional[TaskDef] = None,
                posinv_net: Optional[Dict] = None,
                exemplar_reps: int = 10,
                keep_model: bool = False,
                isolate_credit: bool = False,
                grow: bool = False,
                degree_mode: str = 'legacy_cap',
                max_out_degree: Optional[int] = 50,
                floor_topups: bool = True,
                floor_protects_pruning: bool = False,
                extra_random: int = 0,
                homeostasis: bool = True,
                block_mode: str = 'legacy',
                block_reps: int = 4,
                block_every: Optional[int] = None,
                diagnostics: bool = False,
                progress: Optional[Callable[[str, dict], None]] = None,
                loop_factory: Optional[Callable] = None) -> dict:
    """
    Train one network under `condition` and probe it periodically on held-out
    exemplars. Returns every trace the study runner needs.

    Test exemplars come from a dedicated RNG stream (seed + 5000) that never
    touches training, and two of the five probed noise levels (0.40, 0.55) are
    never trained on, so the generalisation numbers are extrapolation.

    Opt-in long-run options (every default reproduces the published path
    bit-for-bit, tests/test_long_run_harness.py). `condition='HOMEO'` is one
    too: LEARN with the consolidation rate forced to 0 (the record's
    `neuromod_lr` is then 0.0 and `neuromod_lr_requested` the rate asked for).

      degree_mode  out-degree rule for grow=True: 'legacy_cap' (the published
                   rule, default) or 'floor' (core.NeuronParams.degree_mode).
      max_out_degree  floor mode's out-degree cap, a safety limit (default 50,
                   as core.NeuronParams; None = uncapped).
      floor_topups, floor_protects_pruning  floor-rule switches, as in
                   core.NeuronParams (defaults True, False).
      block_mode   'legacy' — `probes_per_noise` random probes per noise level
                   plus as many novel probes, run on the live network.
                   'balanced' — `balanced_block`: every held-out exemplar
                   `block_reps` times and every training exemplar once, clean,
                   on a deep copy with the RNG restored, so the training
                   trajectory does not depend on the block schedule. The
                   end-of-session exemplar sweep runs the same isolated way.
                   A task without a held-out split has its training
                   exemplars (clean) as the "held-out" set.
      block_every  test-block cadence in trials (blocks at 0, K, 2K, ...)
                   instead of `n_test_blocks` evenly spaced blocks; a final
                   block always follows training.
      diagnostics  per-batch stability record (`diag_trace`); always on in
                   balanced mode. Read-only: it never touches the dynamics.
      progress     progress(kind, snapshot) after every test block
                   (kind 'block') and training batch ('batch'); `snapshot`
                   holds the trajectory so far by reference — read, don't
                   mutate. An exception raised there aborts the session.
    """
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; pick from {ALL_CONDITIONS}")
    if block_mode not in BLOCK_MODES:
        raise ValueError(f"unknown block_mode {block_mode!r}; pick from {BLOCK_MODES}")
    if block_reps < 1 or (block_every is not None and block_every < 1):
        raise ValueError("block_reps and block_every must be >= 1")
    balanced = block_mode == 'balanced'
    diag_on = diagnostics or balanced
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # The stimulus alphabet comes either from a built-in `task` name or from an
    # explicit TaskDef (which is how agents.py defines new agents without
    # touching this file). Classes may carry several exemplars each.
    td = taskdef or task_def(task, shape_variant, n_classes, n_pixels, k_on,
                             posinv_net=posinv_net)
    EXS = td.exemplars
    # Test stimuli come from the held-out exemplars when the task defines them,
    # otherwise from the training alphabet (where novelty comes from fresh
    # corruption instead).
    TEST_EXS = td.holdout if td.holdout is not None else EXS
    n_classes, n_pixels = td.n_classes, td.n_pixels
    noise_levels, train_noise = td.noise_levels, td.train_noise
    T_novel = td.novel
    excl = exclusive_pixels(td.class_union())
    net_kw, stim_amp = dict(td.net_kw), td.stim_amp
    # HOMEO is LEARN with consolidation switched off: STDP still tags the
    # eligibility trace and the reward-prediction-error dopamine is still
    # delivered, but at rate 0 no tag ever becomes a weight change, so W moves
    # only through homeostatic scaling and iSTDP.
    lr_eff = 0.0 if condition == 'HOMEO' else neuromod_lr
    brain, L = build_pattern_net(N=N, n_pixels=n_pixels, n_classes=n_classes,
                                group_size=group_size, seed=seed, device=device,
                                plastic=(condition != 'FROZEN'),
                                neuromod_lr=lr_eff, tau_elig=tau_elig,
                                grow=grow, degree_mode=degree_mode,
                                max_out_degree=max_out_degree,
                                floor_topups=floor_topups,
                                floor_protects_pruning=floor_protects_pruning,
                                extra_random=extra_random,
                                homeostasis=homeostasis, **net_kw)
    # Connectivity as constructed (incl. any extra random synapses), before
    # warmup — the reference for "which synapses were grown".
    mask0 = brain.synapses.mask.detach().to('cpu').numpy().astype(bool).copy()
    n_syn_built = int(mask0.sum())
    # dt=5e-4 (0.5 ms/step): at the library default of 1e-4 a 60-step stimulus is
    # only 6 ms of simulated time, and with a 2 ms refractory each sensory pixel
    # can emit at most ~3 spikes — the motor groups then collect ~16 spikes in
    # total and the argmax decode reads noise rather than signal. 0.5 ms is still
    # far below every time constant in the model (tau_m=20 ms, tau_syn=5 ms), and
    # buys a 30 ms presentation for the same wall-clock cost.
    # wta_strength=1.0 with wta_delay=25 was chosen by measuring readout *gain*:
    # with an artificial bias of 1.0/1.15/1.35/1.80x installed on the
    # class-exclusive pixels -> matching group pathway, the frozen decode scores
    # 0.25/0.62/0.79/0.92 and uses all four groups. Unbiased sits exactly at
    # chance; a 35% asymmetry (1.35x) already yields 0.79 and 80% reaches 0.92 —
    # so any failure to learn is a credit-assignment result, not a decode that
    # could never express what was learned.
    # `loop_factory` (default None = PatternLoop) is the hook the batched engine
    # (pattern_gpu.run_sessions_batched) uses to step this network together with
    # others; with the default the session is exactly the published one.
    loop = (loop_factory or PatternLoop)(brain, L, stim_amp=stim_amp,
                                         isolate_credit=isolate_credit,
                                         **SESSION_LOOP_KW)

    rng = np.random.default_rng(seed)                 # training stream
    trng = np.random.default_rng(5000 + seed)         # held-out test stream

    if block_every is not None:
        probe_at = set(range(0, n_trials, block_every))
    else:
        probe_at = set(np.linspace(0, n_trials, n_test_blocks + 1)[:-1].astype(int))
    train_curve, test_blocks, sel_trace, rate_trace = [], [], [], []
    ro_trace = []                    # mean weight of the pixels->motor projection
    syn_trace = []                   # synapse count (moves only when grow=True)
    diag_trace = []                  # per-batch stability record (diag_on only)
    win, S0 = [], None

    # Index the discriminative pathway once. core.py's plasticity rules REBIND
    # self.W rather than mutating it, so the tensor must be re-read every time;
    # only the index arrays are cached here.
    _pix = np.asarray(L.pixels)
    _out = np.asarray(L.outputs)

    def readout_mean() -> float:
        """Mean weight over existing pixel->motor synapses (fresh read of W)."""
        W = brain.synapses.W.detach().to('cpu').numpy()
        M = brain.synapses.mask.detach().to('cpu').numpy().astype(bool)
        sub, msk = W[np.ix_(_pix, _out)], M[np.ix_(_pix, _out)]
        return float(sub[msk].mean()) if msk.any() else float('nan')

    def test_block(trial_i: int):
        accs, ent = {}, None
        for nu in noise_levels:
            y = trng.integers(0, n_classes, size=probes_per_noise)
            # exemplars drawn first, then corrupted in probe order: for
            # single-template tasks draw_exemplar consumes no randomness, so the
            # held-out stream is identical to the pre-exemplar code.
            drawn = [draw_exemplar(TEST_EXS[c], trng)[0] for c in y]
            masks = [corrupt(x, nu, trng) for x in drawn]
            pred = loop.probe(masks)
            accs[f"{nu:.2f}"] = float(np.mean([p == c for p, c in zip(pred, y)]))
        # specificity: how peaked is the choice distribution on NOVEL templates?
        yv = trng.integers(0, n_classes, size=probes_per_noise)
        pv = loop.probe([corrupt(T_novel[c], train_noise, trng) for c in yv])
        h = np.bincount([p for p in pv if p >= 0], minlength=n_classes).astype(float)
        if h.sum() > 0:
            q = h / h.sum()
            ent = float(-(q[q > 0] * np.log(q[q > 0])).sum() / np.log(n_classes))
        S = selectivity_matrix(brain, L, excl, L.pixels)
        test_blocks.append(dict(trial=trial_i, acc_by_noise=accs,
                                novel_entropy=ent,
                                selectivity=selectivity_index(S),
                                S=S.tolist()))
        if verbose:
            print(f"  [{condition} s{seed}] trial {trial_i:5d} | "
                  + " ".join(f"nu{k}={v:.2f}" for k, v in accs.items())
                  + f" | sel={selectivity_index(S):+.2f}")
        if progress is not None:
            progress('block', snapshot(trial_i))

    def balanced_test_block(trial_i: int):
        rec = balanced_block(loop, TEST_EXS, EXS, block_reps)
        S = selectivity_matrix(brain, L, excl, L.pixels)
        # acc_by_noise carries the CLEAN held-out accuracy under the key the
        # aggregator and figures already read ('0.00'); balanced blocks probe
        # clean exemplars only, and no novel patterns.
        test_blocks.append(dict(trial=trial_i,
                                acc_by_noise={f"{0.0:.2f}": rec['heldout_acc']},
                                novel_entropy=None,
                                selectivity=selectivity_index(S),
                                S=S.tolist(), mode='balanced', **rec))
        if verbose:
            print(f"  [{condition} s{seed}] trial {trial_i:5d} | "
                  f"held-out {rec['heldout_acc']:.3f} | "
                  f"train sweep {rec['train_sweep_acc']:.3f} | "
                  f"silent {rec['heldout_silent']} tied {rec['heldout_tied']}")
        if progress is not None:
            progress('block', snapshot(trial_i))

    block = balanced_test_block if balanced else test_block

    def snapshot(trial_i: int) -> dict:
        """The trajectory so far, by reference (for crash-safe partial files)."""
        snap = dict(condition=condition, seed=seed, n_trials=n_trials,
                    trial=trial_i, partial=True, block_mode=block_mode,
                    train_curve=train_curve, test_blocks=test_blocks,
                    sel_trace=sel_trace, rate_trace=rate_trace,
                    ro_trace=ro_trace, syn_trace=syn_trace)
        if diag_on:
            snap['diag_trace'] = diag_trace
        return snap

    # ── stability diagnostics: per-batch accumulators, read-only ──
    if diag_on:
        proj = projection_masks(brain, L)
        _inh = brain.population.is_inhibitory.detach().to('cpu').numpy().astype(bool)
        _res = np.asarray(L.reservoir)
        pops = {'all': np.arange(N), 'pixels': np.asarray(L.pixels),
                'motor': np.asarray(L.outputs),
                'res_exc': _res[~_inh[_res]], 'res_inh': _res[_inh[_res]]}
        tap = torch.zeros(N, device=device)       # stimulus-window spikes, summed
        acc_d = dict(n=0, counts=np.zeros(n_classes), da=[], rpe=[],
                     silent=0, tied=0)

    def batch_diag(trial_i: int) -> dict:
        n = max(acc_d['n'], 1)
        sp = tap.detach().to('cpu').numpy()
        win_s = n * loop.stim_steps * loop.dt     # stimulus-window seconds/neuron
        d = dict(trial=trial_i, train_acc=train_curve[-1],
                 rate_ema_hz=rate_trace[-1],
                 rate_stim_hz={k: (float(sp[idx].sum()) / (len(idx) * win_s)
                                   if len(idx) else float('nan'))
                               for k, idx in pops.items()},
                 # decode-window spikes per motor group, mean per trial
                 motor_counts=(acc_d['counts'] / n).tolist(),
                 readout_w=ro_trace[-1],
                 proj=projection_stats(brain, proj),
                 expected=float(loop._expected),
                 da_mean=float(np.mean(acc_d['da'])),
                 rpe_mean=float(np.mean(acc_d['rpe'])),
                 rpe_abs_mean=float(np.mean(np.abs(acc_d['rpe']))),
                 silent_frac=acc_d['silent'] / n, tied_frac=acc_d['tied'] / n)
        tap.zero_()
        acc_d.update(n=0, counts=np.zeros(n_classes), da=[], rpe=[],
                     silent=0, tied=0)
        return d

    loop.warmup()
    S0 = selectivity_matrix(brain, L, excl, L.pixels)
    targets, choices = [], []

    for i in range(n_trials):
        if i in probe_at:
            block(i)
        c = int(rng.integers(0, n_classes))
        mask = corrupt(draw_exemplar(EXS[c], rng)[0], train_noise, rng)
        if condition == 'SHUFFLED':
            rt = int(rng.integers(0, n_classes))       # dopamine carries no info
        else:
            rt = c
        if diag_on:
            loop.stim_spike_tap = tap
        r = loop.trial(mask, c, reward_target=rt)
        if diag_on:
            loop.stim_spike_tap = None
            cn = np.asarray(r['counts'], float)
            acc_d['n'] += 1
            acc_d['counts'] += cn
            acc_d['rpe'].append(loop.last_feedback[0])
            acc_d['da'].append(loop.last_feedback[1])
            acc_d['silent'] += int(cn.sum() <= 0)
            acc_d['tied'] += int(cn.sum() > 0 and (cn == cn.max()).sum() > 1)
        win.append(r['correct'])
        targets.append(c); choices.append(r['choice'])
        if len(win) >= batch:
            train_curve.append(float(np.mean(win))); win = []
            rate_trace.append(float(brain.population.firing_rate.mean()) / loop.dt)
            sel_trace.append(selectivity_index(
                selectivity_matrix(brain, L, excl, L.pixels)))
            ro_trace.append(readout_mean())
            syn_trace.append(int(brain.synapses.num_synapses()))
            if diag_on:
                diag_trace.append(batch_diag(i + 1))
            if verbose and len(train_curve) % 5 == 0:
                print(f"  [{condition} s{seed}] {len(train_curve)*batch:5d} trials"
                      f" | train acc {train_curve[-1]:.2f}"
                      f" | rate {rate_trace[-1]:.1f} Hz"
                      f" | readout w {ro_trace[-1]:.3f}")
            if progress is not None:
                progress('batch', snapshot(i + 1))

    # ── structure at the end of training, before any post-training probe ──
    W_end = brain.synapses.W.detach().to('cpu').numpy()
    M_end = brain.synapses.mask.detach().to('cpu').numpy().astype(bool)
    inh = brain.population.is_inhibitory.detach().to('cpu').numpy().astype(bool)
    pre_inh = np.broadcast_to(inh[:, None], M_end.shape)
    grown_m = M_end & ~mask0
    orig_m = M_end & mask0
    _mw = lambda m: float(W_end[m].mean()) if m.any() else float('nan')
    end_struct = dict(
        n_synapses=int(M_end.sum()),
        w_exc_mean=_mw(M_end & ~pre_inh), w_inh_mean=_mw(M_end & pre_inh),
        n_exc=int((M_end & ~pre_inh).sum()), n_inh=int((M_end & pre_inh).sum()),
        n_grown=int(grown_m.sum()), w_grown_mean=_mw(grown_m & ~pre_inh),
        n_orig=int(orig_m.sum()), w_orig_mean=_mw(orig_m & ~pre_inh),
        n_grown_inh=int((grown_m & pre_inh).sum()),
    )

    block(n_trials)
    S1 = selectivity_matrix(brain, L, excl, L.pixels)
    tail = max(1, n_trials // 5)
    wmean, wsd = brain.synapses.weight_stats()

    # ── convergence statistics: the primary endpoint of the lr sweep ──
    # The question is not "is accuracy high" but "does the weight structure
    # settle". A rule whose step is too large oscillates: sel_churn (mean
    # absolute change in the selectivity index between consecutive batches) and
    # ro_churn (the same for the readout weight, as a fraction of its mean) stay
    # large no matter how long it runs. A converging rule drives both toward 0
    # while sel_tail rises.
    def _churn(v):
        v = np.asarray(v, float)
        return float(np.abs(np.diff(v)).mean()) if len(v) > 1 else float('nan')

    # Tail = second half, but never an empty slice (short runs have <2 batches).
    # ── per-exemplar accuracy on CLEAN inputs, after training ──
    # Every exemplar of every class presented `exemplar_reps` times with
    # plasticity frozen. On the position-invariant task this is the decisive
    # measurement: a linear solution can classify at most 5 of the 6 exemplars
    # (LP-verified), so "all six above 0.5" is the signature of nonlinear
    # computation, whereas "five high, one systematically wrong" is the
    # signature of the lopsided linear solution. Clean inputs need no
    # randomness, so this consumes no RNG and cannot perturb any trace above.
    # In balanced mode it runs on an isolated copy like every other block.
    def exemplar_sweep(lp):
        acc, counts = {}, {}
        for c, E in enumerate(TEST_EXS):
            for e in range(len(E)):
                preds = lp.probe([E[e]] * exemplar_reps)
                acc[f"{c}:{e}"] = float(np.mean([p == c for p in preds]))
                counts[f"{c}:{e}"] = np.bincount(
                    [p for p in preds if p >= 0], minlength=n_classes).tolist()
        return acc, counts

    exemplar_acc, exemplar_counts = (isolated(loop, exemplar_sweep) if balanced
                                     else exemplar_sweep(loop))
    exemplars_solved = int(sum(a > 0.5 for a in exemplar_acc.values()))

    half = len(sel_trace) // 2 if len(sel_trace) > 1 else 0
    tail_sel = sel_trace[half:]
    ro_arr = np.asarray(ro_trace, float)
    stats = dict(
        sel_churn=_churn(sel_trace),
        sel_churn_tail=_churn(tail_sel),
        sel_tail=float(np.mean(tail_sel)) if tail_sel else float('nan'),
        ro_churn_frac=(_churn(ro_trace) / np.nanmean(ro_arr)
                       if len(ro_arr) and np.nanmean(ro_arr) > 1e-9 else float('nan')),
        ro_min=float(np.nanmin(ro_arr)) if len(ro_arr) else float('nan'),
        ro_max=float(np.nanmax(ro_arr)) if len(ro_arr) else float('nan'),
        rate_max=float(np.max(rate_trace)) if rate_trace else float('nan'),
    )

    out = dict(
        condition=condition, seed=seed, n_trials=n_trials,
        n_classes=n_classes, chance=1.0 / n_classes,
        neuromod_lr=lr_eff, tau_elig=tau_elig,
        task=td.name, labels=td.labels, isolate_credit=isolate_credit,
        exemplar_acc=exemplar_acc, exemplar_counts=exemplar_counts,
        exemplars_solved=exemplars_solved,
        # counts what the per-exemplar probe actually covered: the held-out set
        # when the task defines one, otherwise the training alphabet
        n_exemplars=int(sum(len(E) for E in TEST_EXS)),
        n_train_exemplars=int(sum(len(E) for E in EXS)),
        train_curve=train_curve,
        test_blocks=test_blocks,
        early_test=test_blocks[0]['acc_by_noise'],
        final_test=test_blocks[-1]['acc_by_noise'],
        sel_trace=sel_trace, rate_trace=rate_trace, ro_trace=ro_trace,
        syn_trace=syn_trace, grow=grow, extra_random=extra_random,
        homeostasis=homeostasis,
        n_synapses_initial=n_syn_built,
        syn_after_first_batch=(syn_trace[0] if syn_trace else None),
        end_struct=end_struct,
        S_initial=S0.tolist(), S_final=S1.tolist(),
        sel_initial=selectivity_index(S0), sel_final=selectivity_index(S1),
        confusion_tail=confusion(targets[-tail:], choices[-tail:], n_classes).tolist(),
        weight_mean=float(wmean), weight_sd=float(wsd),
        n_synapses=int(brain.synapses.num_synapses()),
        **stats,
    )
    # Opt-in features add keys; with every option at its default the record is
    # exactly the published one (no extra keys).
    if balanced:
        out.update(block_mode=block_mode, block_reps=block_reps)
    if block_every is not None:
        out['block_every'] = block_every
    if diag_on:
        out['diag_trace'] = diag_trace
    if condition == 'HOMEO':
        # `neuromod_lr` above is what the network actually ran with (0.0); the
        # rate that was asked for, and overridden, is kept for the record.
        out['neuromod_lr_requested'] = neuromod_lr
    if keep_model:
        # The trained network, for agents.py to answer queries with. Kept out
        # of the default record so study results stay JSON-serialisable.
        out['_model'] = dict(brain=brain, layout=L, loop=loop, taskdef=td)
    return out


def run_battery(N: int = 200, seed: int = 0, n_trials: int = 1500,
                device=None, verbose: bool = True,
                conditions: Optional[Sequence[str]] = None) -> dict:
    """Run every condition at one seed. Returns {condition: session_dict}."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = {}
    for cond in (conditions or CONDITIONS):
        if verbose:
            print(f"\n----- {cond} (seed {seed}) -----")
        rows[cond] = run_session(cond, n_trials=n_trials, N=N, seed=seed,
                                 device=device, verbose=verbose)
    return rows


if __name__ == '__main__':
    import sys, json
    cond = sys.argv[1] if len(sys.argv) > 1 else 'LEARN'
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    s = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    r = run_session(cond, n_trials=n, seed=s)
    print(f"\n{cond}: chance={r['chance']:.2f}")
    print(f"  early  {r['early_test']}")
    print(f"  final  {r['final_test']}")
    print(f"  selectivity {r['sel_initial']:+.3f} -> {r['sel_final']:+.3f}")
    print(f"  logreg ceiling {json.dumps(logreg_ceiling(make_templates(), TEST_NOISE))}")
