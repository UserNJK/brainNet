"""
agents.py — one substrate, many agents: a neurosymbolic specification layer
===========================================================================
A BrainNet *agent* is a declarative, human-readable specification (the symbolic
half) executed by one fixed spiking substrate (the neural half). The substrate
is identical for every agent: the same LIF population, the same three-factor
learning rule, the same winner-take-all readout protocol (`pattern_battery`).
An agent specifies only what makes a use case distinct:

    input grammar      which sensory patterns exist, grouped into named classes
    output vocabulary  the symbol each motor group stands for
    reward contract    what counts as a correct answer
    operating point    the few parameters that must be set per use case —
                       consolidation rate and sensory drive — each recorded with
                       the measurement that justified it

Defining a new use case means writing a new spec; no model code changes. A
trained agent answers in its own vocabulary: `Agent.respond(pattern)` returns
the symbol its winning motor group stands for, a confidence, and an explicit
abstention when the network is silent.

The procedure every agent goes through (see `AgentRegistry.admit`):

    1. VALIDATE   symbolic checks on the spec alone: unique labels, exemplars on
                  the grid, constant drive across exemplars, no pattern claimed
                  by two classes, and a warning for disjoint class pairs (the
                  "route whichever wire fired" shortcut).
    2. PREFLIGHT  analytic, no simulation: overlap, the exact linear bound (for
                  two classes), a logistic and a quadratic reference ceiling, a
                  routing baseline, per-pixel information and association /
                  naive-Bayes baselines, and a verdict — 'shortcut-solvable',
                  'routing-solvable', 'association-solvable', 'linear' or
                  'requires-nonlinear' — that predicts what the substrate must
                  do, and what its accuracy would have to beat to mean more than
                  "which wire fired" or "which pixels go with which class".
    3. CALIBRATE  simulation, plasticity frozen: install a weight bias on each
                  class's pathway and check the decode reports it. Skipped (with
                  the reason recorded) when the verdict is 'requires-nonlinear',
                  because a linear bias cannot express the target mapping, and
                  when every class's pathway spans the same pixels (row-count),
                  because the bias is then a uniform gain favouring no class.
    4. TRAIN      the shared learning loop, driven by the spec.
    5. RESPOND    tailored outputs in the agent's vocabulary.
    Controls (SHUFFLED / FROZEN) are run by run_pattern_study.py, which accepts
    the same TaskDef every agent compiles to.

Scope, stated plainly. Each agent is a separate *instance* of the substrate with
its own weights, trained from its spec: agents share architecture, mechanisms,
procedure and (as measured) most of the operating point — not weights. The
symbolic layer is declarative only; nothing symbolic is learned or reasoned
over. A single network serving several agents at once, switched by a context
signal (cf. context-dependent gating), is the natural next step and is not
implemented here.

    from agents import REGISTRY
    REGISTRY.preflight_report()                   # analytic, seconds
    agent = REGISTRY.admit('orientation-4', trials=500, seed=0)
    agent.respond(REGISTRY.spec('orientation-4').pattern('horizontal'))
    # -> {'agent': 'orientation-4', 'label': 'horizontal', 'confidence': 0.71, ...}
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import itertools
import numpy as np
import torch

try:
    from . import pattern_battery as pb
except ImportError:                                  # flat / script use
    import pattern_battery as pb


Pattern = Tuple[int, ...]                    # active pixel indices, row-major


# ═════════════════════════════════════════════════════════════════
#  The symbolic half: an agent specification
# ═════════════════════════════════════════════════════════════════

REWARD_CONTRACTS = ('match-class',)          # the only contract implemented


@dataclass(frozen=True)
class AgentSpec:
    """A use case, declared. Concrete data only — no code, no randomness."""
    name: str
    purpose: str
    grid: Tuple[int, int]                              # (rows, cols)
    classes: Tuple[Tuple[str, Tuple[Pattern, ...]], ...]  # (label, exemplars)
    train_swaps: int                                   # pixels swapped in training
    test_swaps: Tuple[int, ...]                        # levels probed at test
    novel: Tuple[Pattern, ...]                         # specificity controls
    reward_contract: str = 'match-class'
    neuromod_lr: float = 0.005
    N: int = 150
    group_size: int = 20
    net: Dict = field(default_factory=dict)            # build_pattern_net overrides
    stim_amp: float = 24.0
    provenance: str = ''                               # why the operating point is what it is
    # Per-class exemplars the agent never trains on, in class order. Empty (the
    # default) means test blocks reuse the training alphabet with fresh
    # corruption, as for every agent defined before this field existed.
    holdout: Tuple[Tuple[Pattern, ...], ...] = ()

    # ── derived views ──
    @property
    def labels(self) -> List[str]:
        return [lab for lab, _ in self.classes]

    @property
    def n_pixels(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def k_on(self) -> int:
        return len(self.classes[0][1][0])

    def exemplar_sets(self) -> List[np.ndarray]:
        return pb.make_exemplar_sets([ex for _, ex in self.classes], self.n_pixels)

    def pattern(self, label: str, exemplar: int = 0) -> np.ndarray:
        """The clean pattern for a class, by its symbolic name."""
        for lab, ex in self.classes:
            if lab == label:
                t = np.zeros(self.n_pixels, dtype=bool)
                t[list(ex[exemplar])] = True
                return t
        raise KeyError(f"{self.name}: no class labelled {label!r}")

    def to_taskdef(self) -> 'pb.TaskDef':
        """Compile the spec into what the shared substrate consumes."""
        k = self.k_on
        novel = np.zeros((len(self.novel), self.n_pixels), dtype=bool)
        for i, p in enumerate(self.novel):
            novel[i, list(p)] = True
        return pb.TaskDef(
            exemplars=self.exemplar_sets(),
            noise_levels=[m / k for m in self.test_swaps],
            train_noise=self.train_swaps / k,
            novel=novel, net_kw=dict(self.net), stim_amp=self.stim_amp,
            labels=list(self.labels), name=self.name,
            holdout=(pb.make_exemplar_sets(self.holdout, self.n_pixels)
                     if self.holdout else None))


# ═════════════════════════════════════════════════════════════════
#  Step 1 — VALIDATE (symbolic, on the spec alone)
# ═════════════════════════════════════════════════════════════════

def validate(spec: AgentSpec) -> Dict[str, List[str]]:
    """Return {'errors': [...], 'warnings': [...]}; errors make a spec invalid."""
    errors, warnings = [], []
    labels = spec.labels
    if len(set(labels)) != len(labels):
        errors.append("labels are not unique")
    if len(labels) < 2:
        errors.append("an agent needs at least two classes")
    if spec.reward_contract not in REWARD_CONTRACTS:
        errors.append(f"reward contract {spec.reward_contract!r} not implemented "
                      f"(available: {REWARD_CONTRACTS})")
    if spec.holdout and len(spec.holdout) != len(spec.classes):
        errors.append(f"holdout lists {len(spec.holdout)} classes, spec has "
                      f"{len(spec.classes)}")
    # held-out exemplars obey every check training exemplars do, and may not
    # repeat a training pattern (that would make "unseen" untrue)
    held = [(lab, ex) for (lab, _), ex in zip(spec.classes, spec.holdout)]
    seen_train = {frozenset(p) for _, ex in spec.classes for p in ex}
    for lab, ex in held:
        for p in ex:
            if frozenset(p) in seen_train:
                errors.append(f"class {lab!r}: held-out pattern {sorted(p)} is "
                              f"also a training pattern")
    sizes = {len(p) for _, ex in list(spec.classes) + held for p in ex}
    if len(sizes) != 1:
        errors.append(f"exemplars differ in active-pixel count {sorted(sizes)}: "
                      f"total drive would then carry class information")
    for lab, ex in list(spec.classes) + held:
        if not ex:
            errors.append(f"class {lab!r} has no exemplars")
        for p in ex:
            if any(not (0 <= i < spec.n_pixels) for i in p):
                errors.append(f"class {lab!r}: pixel index off the "
                              f"{spec.grid[0]}x{spec.grid[1]} grid")
            if len(set(p)) != len(p):
                errors.append(f"class {lab!r}: repeated pixel in an exemplar")
    owner: Dict[frozenset, str] = {}
    for lab, ex in list(spec.classes) + held:
        for p in ex:
            key = frozenset(p)
            if key in owner and owner[key] != lab:
                errors.append(f"pattern {sorted(key)} claimed by both "
                              f"{owner[key]!r} and {lab!r}")
            owner[key] = lab
    k = next(iter(sizes)) if len(sizes) == 1 else 0
    if k and not (0 <= spec.train_swaps <= k and all(0 <= m <= k for m in spec.test_swaps)):
        errors.append("swap counts must lie in [0, k]")
    # the routing shortcut, in its strong form (two classes whose pixel sets
    # never meet) and its general form (every class owns a private pixel)
    if not errors:
        U = pb.TaskDef(spec.exemplar_sets(), [], 0.0, np.zeros((0, spec.n_pixels), bool)).class_union()
        for a, b in itertools.combinations(range(len(labels)), 2):
            if not (U[a] & U[b]).any():
                warnings.append(f"classes {labels[a]!r} and {labels[b]!r} share no "
                                f"pixel: separable by routing alone")
        private = [len(e) for e in pb.exclusive_pixels(U)]
        if all(n > 0 for n in private):
            warnings.append(f"every class owns private pixels {private}: a no-learning "
                            f"router identifies every clean prototype, so this is a "
                            f"routing task, not a recognition test")
    return {'errors': errors, 'warnings': warnings}


# ═════════════════════════════════════════════════════════════════
#  Step 2 — PREFLIGHT (analytic, no simulation)
# ═════════════════════════════════════════════════════════════════

def preflight(spec: AgentSpec) -> Dict:
    """
    Predict, before any simulation, what the substrate must do to serve this
    agent. The verdict is the actionable part, checked in this order:
      'shortcut-solvable'     some class pair is pixel-disjoint (see validate)
      'routing-solvable'      every class owns a private pixel, so a no-learning
                              router reading those pixels identifies every clean
                              prototype; accuracy must beat `routing_baseline`
                              before it means more than "which wire fired"
      'association-solvable'  no router suffices, but a FIXED graded per-pixel
                              vote (pb.association_baseline: each active pixel
                              adds its train-split P(class | pixel on)) reaches
                              pb.ASSOCIATION_SOLVED (0.95) on clean evaluation
                              exemplars — held-out ones when the spec has them.
                              Solvable by per-pixel weighting + summation, so a
                              learned success measures association, not feature
                              combination. Only a linearly separable task can
                              get this verdict, so a vote at >= 0.95 on a task
                              not shown separable stays 'requires-nonlinear'.
                              Separability (here and for 'linear') comes from
                              the 2-class linear bound, the logistic fit, or
                              the vote itself classifying every clean TRAINING
                              exemplar — it is a linear readout, with weights
                              counted rather than fitted, so that witnesses one.
      'linear'                linearly separable, but the counted per-pixel
                              vote falls short: the weights have to be fitted
                              jointly (still a weighted sum of single pixels —
                              this verdict alone does not show feature
                              combination)
      'requires-nonlinear'    no linear readout can classify every clean exemplar
                              (as far as the linear bound, the logistic fit and
                              the vote can tell; without scipy the 2-class
                              linear bound is unavailable)
    """
    ex = spec.exemplar_sets()
    td = spec.to_taskdef()
    U = td.class_union()
    ov = (U.astype(int) @ U.astype(int).T)
    off = ov[~np.eye(len(U), dtype=bool)]
    private = [len(e) for e in pb.exclusive_pixels(U)]
    out = dict(agent=spec.name, n_classes=len(ex),
               n_exemplars=int(sum(len(E) for E in ex)),
               chance=1.0 / len(ex),
               overlap_min=int(off.min()), overlap_max=int(off.max()),
               disjoint_pairs=int((off == 0).sum() // 2),
               private_pixels=private)
    if len(ex) == 2:
        best, total = pb.linear_bound(ex)
        out['linear_bound'] = f"{best}/{total}"
        separable = best == total
    else:
        # multi-class: every class a single template with a private pixel is
        # linearly separable by template matching; otherwise use the fitted
        # ceiling below as the evidence.
        separable = None
    out['logreg_ceiling'] = pb.logreg_ceiling(ex, td.noise_levels,
                                              train_noise=td.train_noise)
    out['nonlinear_ceiling'] = pb.nonlinear_ceiling(ex, td.noise_levels,
                                                    train_noise=td.train_noise)
    # the number a learner must beat to claim more than "which wire fired"
    out['routing_baseline'] = pb.routing_baseline(ex, td.noise_levels)
    # ...and the one it must beat to claim more than per-pixel association.
    # Router at chance does not mean the shared pixels are uninformative.
    info = pb.pixel_class_information(td)
    assoc = pb.association_baseline(td)
    out['pixel_information'] = dict(max_mi_bits=info['max_mi_bits'],
                                    class_entropy_bits=info['class_entropy_bits'],
                                    max_p_class_given_on=info['max_p_class_given_on'])
    out['association_baseline'] = assoc['by_noise']
    out['naive_bayes_baseline'] = pb.naive_bayes_baseline(td)['by_noise']
    out['baseline_eval_split'] = assoc['eval_split']
    if td.holdout is not None:
        # fit on the training split, scored on exemplars it never saw
        out['logreg_ceiling_holdout'] = pb.logreg_ceiling(
            ex, td.noise_levels, train_noise=td.train_noise, holdout=td.holdout)
    clean = f"{0.0:.2f}"
    if separable is None:
        separable = out['logreg_ceiling'].get(clean, 0.0) >= 0.999
    # The vote classifying every clean TRAINING exemplar (expected accuracy
    # exactly 1: the true class the unique maximum every time) is itself a
    # linear separation, so it certifies separability even where the LP is
    # unavailable (no scipy). Association can only be "solvable" on a
    # separable task, so a non-separable one stays 'requires-nonlinear'
    # however well the vote does on the evaluation split.
    out['association_train_clean'] = pb.association_baseline(
        td, eval_on='train', noise_levels=[0.0])['by_noise'][clean]
    if out['association_train_clean'] == 1.0:
        separable = True
    if out['disjoint_pairs']:
        out['verdict'] = 'shortcut-solvable'
    elif all(n > 0 for n in private):
        out['verdict'] = 'routing-solvable'
    elif separable and assoc['by_noise'].get(clean, 0.0) >= pb.ASSOCIATION_SOLVED:
        out['verdict'] = 'association-solvable'
    elif separable:
        out['verdict'] = 'linear'
    else:
        out['verdict'] = 'requires-nonlinear'
    return out


# ═════════════════════════════════════════════════════════════════
#  Step 3 — CALIBRATE (simulation, plasticity frozen)
# ═════════════════════════════════════════════════════════════════

def calibrate(spec: AgentSpec, biases: Sequence[float] = (1.0, 1.15, 1.35, 1.80),
              n: int = 40, seed: int = 0, verdict: Optional[str] = None) -> Dict:
    """
    Readout-gain calibration: install a multiplicative bias on the pathway from
    each class's pixels to its motor group and measure the frozen decode. Proves
    the readout can *express* a solution before asking whether learning finds one.
    """
    if verdict == 'requires-nonlinear':
        return dict(skipped=True, reason=(
            "a linear bias on class pathways cannot express a mapping that no "
            "linear readout can compute; use the reservoir feasibility probe "
            "(nearest-class-mean on reservoir activity) instead"))
    td = spec.to_taskdef()
    U = td.class_union()
    if (U == U[0]).all():
        # e.g. row-count: every class's exemplars cover all 9 pixels, so the
        # bias multiplies every used pixel's weight onto EVERY motor group by
        # b — a uniform input gain that favours no class, so the frozen decode
        # cannot show the readout expresses a class preference.
        return dict(skipped=True, reason=(
            "every class's pathway spans the same pixels, so the per-class "
            "bias reduces to a uniform gain on every used pixel's weights to "
            "every motor group and cannot express a class preference; no "
            "class-specific calibration exists for this input grammar"))
    out = {}
    for b in biases:
        brain, L = pb.build_pattern_net(
            N=spec.N, n_pixels=spec.n_pixels, n_classes=td.n_classes,
            group_size=spec.group_size, seed=seed, device=torch.device('cpu'),
            plastic=False, **td.net_kw)
        if b != 1.0:
            W = brain.synapses.W
            for c in range(td.n_classes):
                pix = torch.tensor(np.flatnonzero(U[c]), dtype=torch.long)
                grp = torch.tensor(L.groups[c], dtype=torch.long)
                W[pix.unsqueeze(1), grp.unsqueeze(0)] *= b
        loop = pb.PatternLoop(brain, L, dt=5e-4, stim_amp=td.stim_amp,
                              stim_steps=60, response_steps=60, settle_steps=120,
                              warmup_steps=400, wta_strength=1.0, wta_delay=25,
                              decode_from=25)
        loop.warmup()
        rng = np.random.default_rng(seed + 1)
        y = rng.integers(0, td.n_classes, n)
        masks = [pb.corrupt(pb.draw_exemplar(td.exemplars[c], rng)[0],
                            td.train_noise, rng) for c in y]
        pred = loop.probe(masks)
        out[f"{b:.2f}"] = dict(acc=float(np.mean([p == c for p, c in zip(pred, y)])),
                               groups_used=len({p for p in pred if p >= 0}))
    return dict(skipped=False, gain=out)


# ═════════════════════════════════════════════════════════════════
#  Steps 4-5 — TRAIN and RESPOND: a trained agent
# ═════════════════════════════════════════════════════════════════

class Agent:
    """A trained instance of the shared substrate, answering in its own vocabulary."""

    def __init__(self, spec: AgentSpec, record: dict):
        self.spec = spec
        model = record.pop('_model')
        self.brain, self.layout, self.loop = model['brain'], model['layout'], model['loop']
        self.record = record                              # the training session

    def respond(self, pattern: np.ndarray, reps: int = 7) -> Dict:
        """
        Answer a query in the agent's vocabulary, with plasticity frozen.

        The decode integrates over `reps` presentations rather than one. A single
        presentation is a noisy sample of a stochastic network: on a trained
        orientation-4 agent a single look called a horizontal bar 'vertical' at
        confidence 0.50 — a near-tie — while the same agent classifies that
        exemplar correctly on a clear majority of looks. Spike counts are summed
        across presentations (a longer observation window), `confidence` is the
        winner's share of that total, and `agreement` is the fraction of
        individual looks that picked the winner. A silent network, or an exact
        tie, abstains rather than guessing — note that argmax alone would break
        ties toward the lowest-numbered group.
        """
        pattern = np.asarray(pattern, dtype=bool)
        if pattern.shape != (self.spec.n_pixels,):
            raise ValueError(f"{self.spec.name} expects a {self.spec.n_pixels}-pixel "
                             f"pattern ({self.spec.grid[0]}x{self.spec.grid[1]})")
        looks = self.loop.probe_detail([pattern] * max(1, reps))
        counts = np.sum([c for _, c in looks], axis=0).astype(float)
        votes = [ch for ch, _ in looks if ch >= 0]
        total = float(counts.sum())
        out = dict(agent=self.spec.name, reps=reps,
                   counts={lab: int(c) for lab, c in zip(self.spec.labels, counts)})
        if total == 0 or not votes:
            return dict(out, label=None, abstained=True, reason='silent',
                        confidence=0.0, agreement=0.0)
        top = np.flatnonzero(counts == counts.max())
        if len(top) > 1:
            return dict(out, label=None, abstained=True, reason='tie',
                        confidence=round(float(counts.max()) / total, 3),
                        agreement=0.0)
        choice = int(top[0])
        return dict(out, label=self.spec.labels[choice], abstained=False,
                    reason=None, confidence=round(float(counts[choice]) / total, 3),
                    agreement=round(float(np.mean([v == choice for v in votes])), 3))


# ═════════════════════════════════════════════════════════════════
#  The registry: many agents, one substrate
# ═════════════════════════════════════════════════════════════════

class AgentRegistry:
    """Holds agent specs and trained instances; routes queries to an agent."""

    def __init__(self):
        self._specs: Dict[str, AgentSpec] = {}
        self._agents: Dict[str, Agent] = {}

    def define(self, spec: AgentSpec) -> Dict[str, List[str]]:
        report = validate(spec)
        if report['errors']:
            raise ValueError(f"invalid agent {spec.name!r}: " + '; '.join(report['errors']))
        self._specs[spec.name] = spec
        return report

    def spec(self, name: str) -> AgentSpec:
        return self._specs[name]

    def names(self) -> List[str]:
        return list(self._specs)

    def preflight_report(self) -> List[Dict]:
        return [preflight(s) for s in self._specs.values()]

    def admit(self, name: str, trials: int = 500, seed: int = 0,
              calibrate_first: bool = True, verbose: bool = False) -> Agent:
        """Run the full procedure (validate -> preflight -> calibrate -> train)."""
        spec = self._specs[name]
        pf = preflight(spec)
        cal = (calibrate(spec, verdict=pf['verdict'])
               if calibrate_first else dict(skipped=True, reason='not requested'))
        rec = pb.run_session('LEARN', n_trials=trials, N=spec.N,
                             group_size=spec.group_size, seed=seed,
                             device=torch.device('cpu'), n_test_blocks=2,
                             probes_per_noise=12, verbose=verbose,
                             neuromod_lr=spec.neuromod_lr,
                             taskdef=spec.to_taskdef(), keep_model=True)
        rec['preflight'], rec['calibration'] = pf, cal
        agent = Agent(spec, rec)
        self._agents[name] = agent
        return agent

    def ask(self, name: str, pattern: np.ndarray) -> Dict:
        if name not in self._agents:
            raise KeyError(f"agent {name!r} is defined but not trained; call admit()")
        return self._agents[name].respond(pattern)


# ═════════════════════════════════════════════════════════════════
#  The agents defined in this study
# ═════════════════════════════════════════════════════════════════

def _patterns(T: np.ndarray) -> Tuple[Pattern, ...]:
    return tuple(tuple(int(i) for i in np.flatnonzero(t)) for t in np.atleast_2d(T))


def _build_registry() -> AgentRegistry:
    reg = AgentRegistry()

    # 1. overlap-36: the original 6x6 random-template task. Arbitrary symbols as
    #    labels, because the classes have no meaning beyond their pixel sets.
    T36 = pb.make_templates(4, 36, 12, seed=0)
    reg.define(AgentSpec(
        name='overlap-36',
        purpose='four arbitrary overlapping 12-pixel templates on a 6x6 sheet',
        grid=(6, 6),
        classes=tuple((lab, (p,)) for lab, p in zip(('A', 'B', 'C', 'D'), _patterns(T36))),
        train_swaps=3, test_swaps=(0, 2, 3, 5, 7),        # = noise 0/.15/.25/.40/.55 of k=12
        novel=_patterns(pb.make_templates(4, 36, 12, seed=777)),
        neuromod_lr=0.005, N=200, group_size=20, net={}, stim_amp=12.0,
        provenance='eta from the 5-rate sweep (pooled accuracy peaks at 0.005); '
                   'drive from the 36-pixel operating-point calibration'))

    # 2. orientation-4: centred oriented lines on a 3x3 sheet.
    reg.define(AgentSpec(
        name='orientation-4',
        purpose='horizontal / vertical / two diagonals, all through the centre pixel',
        grid=(3, 3),
        classes=tuple((lab, (tuple(p),)) for lab, p in zip(
            ('horizontal', 'vertical', 'diagonal-\\', 'diagonal-/'),
            pb.SHAPE_SETS['orient4'])),
        train_swaps=1, test_swaps=(0, 1, 2),
        novel=_patterns(pb.make_nonline_templates(4, seed=777)),
        neuromod_lr=0.005, N=150, group_size=20,
        net=dict(pb.SMALL_SHEET_NET), stim_amp=pb.SMALL_SHEET_AMP,
        provenance='eta re-swept on this task (0.005 again best, pooled 0.57); '
                   'drive raised for 3 active pixels, verified by gain calibration'))

    # 2b. axis-2: the SAME four stimuli as orientation-4, but a coarser output
    #     vocabulary. Two agents over one input grammar, each answering in its
    #     own symbols — the same bar is 'horizontal' to one and 'cardinal' to
    #     the other. Classes now carry two exemplars each.
    reg.define(AgentSpec(
        name='axis-2',
        purpose='same four lines, asked only whether the axis is cardinal or oblique',
        grid=(3, 3),
        classes=(('cardinal', (tuple(pb.SHAPE_SETS['orient4'][0]),
                               tuple(pb.SHAPE_SETS['orient4'][1]))),
                 ('oblique', (tuple(pb.SHAPE_SETS['orient4'][2]),
                              tuple(pb.SHAPE_SETS['orient4'][3])))),
        train_swaps=1, test_swaps=(0, 1, 2),
        novel=_patterns(pb.make_nonline_templates(2, seed=777)),
        neuromod_lr=0.005, N=150, group_size=20,
        net=dict(pb.SMALL_SHEET_NET), stim_amp=pb.SMALL_SHEET_AMP,
        provenance='same substrate and operating point as orientation-4; only '
                   'the output vocabulary and reward contract differ'))

    # 3. orientation-invariant: horizontal-in-any-row vs vertical-in-any-column.
    reg.define(AgentSpec(
        name='orientation-invariant',
        purpose='horizontal vs vertical at any position (not linearly separable)',
        grid=(3, 3),
        classes=(('horizontal', tuple(tuple(p) for p in pb.POSINV_SETS['hv'][0])),
                 ('vertical', tuple(tuple(p) for p in pb.POSINV_SETS['hv'][1]))),
        train_swaps=0, test_swaps=(0, 1),
        novel=_patterns(pb.make_nonline_templates(2, seed=777)),
        neuromod_lr=0.005, N=200, group_size=20,
        net={**pb.SMALL_SHEET_NET, **pb.POSINV_NET}, stim_amp=pb.SMALL_SHEET_AMP,
        provenance='reservoir input from the feasibility probe (NCM 0.687 vs '
                   '0.507 on pixels; all six exemplars linearly decodable)'))

    # 4. row-count: "two of the three active pixels in row R". No class owns a
    #    private pixel, so routing sits at chance — but every pixel still leans
    #    toward its own row, and preflight calls it 'association-solvable'.
    #    Trained on 12 exemplars per class, tested on the 6 it never saw
    #    (pb.make_rowcount_sets, split_seed=0, the split rowcount_study used).
    #    calibrate() skips it: every class covers all 9 pixels.
    rc_train, rc_test = pb.make_rowcount_sets()
    reg.define(AgentSpec(
        name='row-count',
        purpose='which row holds two of the three active pixels (no private pixels)',
        grid=(3, 3),
        classes=tuple((lab, _patterns(E)) for lab, E in zip(
            ('top-heavy', 'middle-heavy', 'bottom-heavy'), rc_train)),
        train_swaps=0, test_swaps=(0,),
        novel=_patterns(pb.make_rowcount_novel(3)),
        neuromod_lr=0.005, N=150, group_size=20,
        net=dict(pb.SMALL_SHEET_NET), stim_amp=pb.SMALL_SHEET_AMP,
        provenance='operating point of the 8-seed rowcount study '
                   '(docs/rowcount_study.json: N=150, eta=0.005, 600 trials)',
        holdout=tuple(_patterns(E) for E in rc_test)))
    return reg


REGISTRY = _build_registry()


if __name__ == '__main__':
    import json
    for name in REGISTRY.names():
        s = REGISTRY.spec(name)
        v = validate(s)
        print(f"\n== {name}: {s.purpose}")
        print(f"   labels {s.labels} | grid {s.grid[0]}x{s.grid[1]} | "
              f"eta {s.neuromod_lr} | N {s.N}")
        for w in v['warnings']:
            print(f"   warning: {w}")
        print('   preflight:', json.dumps(preflight(s)))
