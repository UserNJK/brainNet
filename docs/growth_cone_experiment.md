# Does grown connectivity beat matched random wiring?

**Experiment log — structural plasticity on the row-count task**
Run 2026-09-24. Analysis script: `docs/analyze_structure.py`. Raw data:
`docs/rowcount_grown.json`, `docs/rowcount_random.json`, `docs/rowcount_study.json`.

---

## 1. Why this experiment exists

Every learning result reported for BrainNet so far was produced with structural
plasticity switched **off** (`seek_interval = 10**9`, i.e. never). The growth
cone — connectivity that is itself an output of activity — is one of the two
components that make the architecture unusual, and it had never been switched on
in an evaluated run. A paper claiming the architecture as its contribution while
disabling that part of the architecture is claiming something it has not tested.

So the question is narrow and falsifiable:

> Does connectivity **grown from activity** classify better than the same number
> of synapses placed **at random**?

Not "does growth help" — growth trivially helps, because it adds synapses, and
more synapses help. The question is whether *where* the growth cone puts them
matters.

---

## 2. What is varied, and what is held fixed

Four planned arms and one post hoc probe. Reward-modulated weight learning is
**identical** in all of them (condition `LEARN`, consolidation rate 0.005); only
the *structure* differs.

| Arm | Structure | Synapses |
|---|---|---|
| **FROZEN-STRUCTURE** | fixed at the initial microcircuit | ~2663, constant |
| **RANDOM-MEAN** | +3868 random synapses added **before** training | ~6531, constant |
| **RANDOM-PLATEAU** | +5023 random synapses added **before** training | ~7660, constant |
| **GROWN** | growth cone forms synapses, pruning removes weak ones | rises to a ~7700 plateau |
| GROWN-NO-HOMEO *(post hoc)* | as GROWN, homeostatic scaling off | churns |

FROZEN-STRUCTURE vs GROWN measures **growth**.
RANDOM-PLATEAU vs GROWN measures **activity-dependent placement** at matched
density, which is the claim that actually belongs to the architecture. Only that
contrast can support it. RANDOM-MEAN is a second point on the density axis. (It
was sized to GROWN's mean final count, but that count was read after testing, and
in the first GROWN run the growth cone kept running during testing; against the
true end-of-training mean it is about 2% too large. It is described here by its
actual size, not as "mean-matched".) GROWN-NO-HOMEO was designed after seeing the
data, to test a mechanism, and is reported descriptively.

**The matching.** RANDOM-PLATEAU draws uniformly from the currently unconnected
(pre, post) pairs and assigns each new synapse a weight drawn uniformly from
0.035 to 0.1 — the range the growth cone itself produces, since it initialises
`w = corr * 0.1` and only forms a synapse when `corr > 0.35`. The same
per-neuron capacity limits apply (at most 50 outgoing, 100 incoming), so the
degree distribution stays in the same regime.

**One asymmetry, stated rather than hidden.** RANDOM-PLATEAU holds its full
synapse budget from trial 1; GROWN accumulates its budget over training. That
gives the random control *more* wiring for *more* of the run, so it biases
against the growth claim. This is deliberate — a conservative control is worth
more than a flattering one — but it means a GROWN **loss** would be weaker
evidence than a GROWN win.

---

## 3. The task: row-count

A 3x3 binary grid (9 pixels). Every pattern has exactly **3 pixels on**. The
class is defined by *how many* active pixels land in a row, not by *which*
pixels are active:

| class | label | rule |
|---|---|---|
| 0 | top-heavy | 2 of the 3 active pixels are in the top row |
| 1 | middle-heavy | 2 are in the middle row |
| 2 | bottom-heavy | 2 are in the bottom row |

```
  class 0 (top-heavy)      class 1 (middle-heavy)     class 2 (bottom-heavy)

    # # .    # . #           . . #    # . .            . . .    . # .
    . . .    . . .           # # .    . # #            # . .    . . #
    . # .    . . #           . . .    . . .            # # .    # # .
```

Each class has C(3,2) x 6 = **18 patterns**; 12 are used for training and **6
are held out** (36 training patterns, 18 held-out patterns in total). Every
accuracy reported below is on the held-out set — patterns the network was never
trained on.

**Why this task and not a simpler one.** Each class's patterns collectively touch
**all nine pixels**, so no class owns a private pixel. That is what makes the
task a recognition test rather than a routing test:

- **routing baseline 0.32** — a no-learning voter over class-private pixels does
  no better than chance (1/3), because there are no private pixels to vote with.
- **logistic ceiling 1.00** — a linear readout of the raw pixels solves every
  pattern, so the task is inside what this substrate could in principle learn.

Between those two numbers is the only band in which "it recognised the pattern"
means anything. Two earlier tasks in this project failed that check: a 6x6
four-class set with bounded overlap has a routing baseline of **0.79**, above
the 0.52 the trained network reached, so success there would have measured
wiring, not learning.

---

## 4. How a run is executed

**Network** — N = 150 neurons: 9 sensory (one per pixel), 3 motor groups, the
rest a recurrent reservoir with 20% inhibitory cells under Dale's law. Pixels
project to all motor neurons; reservoir projections are specified as fixed
fan-in rather than fixed probability, so the operating point does not drift with
network size. Initial synapse count 2596–2701 depending on seed (mean 2663); the
wiring probabilities are fixed but each seed draws its own connections.

**Timing** — `dt = 0.5 ms`. Each trial is 240 steps = **120 ms**:

| phase | steps | ms | what happens |
|---|---|---|---|
| stimulus | 60 | 30 | pixel mask injected as current |
| response | 60 | 30 | stimulus off, motor groups settle |
| consolidation | 120 | 60 | dopamine acts on the eligibility trace |

Winner-take-all inhibition between motor groups is held off for the first 25
steps and spikes are counted only from step 25: applied from step 0, the first
group to fluctuate wins every trial regardless of the input; applied too weakly,
the choice is noise. The choice is the motor group with the most spikes over the
counted window.

**Learning** — STDP lays an eligibility trace; the trial's outcome sets dopamine
via a reward-prediction error, with a running expectation updated at 0.05;
consolidation multiplies trace by dopamine at rate 0.005. Inhibitory STDP and
homeostatic scaling (5 Hz target) run throughout. **No backpropagation
anywhere.**

**Growth cone** (GROWN arm only) — every 50 steps (25 ms), z-scored spike trains
from a 500-step history window are cross-correlated across all pairs; wherever
`corr > 0.35`, no synapse exists, and neither capacity limit is hit, a synapse
forms with `w = corr * 0.1`. Every 200 steps (100 ms) synapses that have decayed
below `w = 0.005` are pruned. Growth runs from the first warmup step, so by the
first test block (trial 0) the grown network already differs from the others.
Over the 600 training trials plus warmup that is about 2890 growth sweeps and
720 pruning passes. The random arms place their extra synapses once, before
warmup, and have **neither growth nor pruning** afterwards — so a random synapse
that decays towards zero stays in the count, where a grown one would be pruned.

**Session** — 600 trials, one pattern per trial drawn uniformly from the
*training* exemplars, uncorrupted. Test blocks at 5 points during the run.
8 seeds per arm; a seed fixes the initial network, the training stream and the
probe stream, so arms are **paired** — the same seed means the same starting
network and the same test patterns in the same order.

**Probing cannot teach.** During every test block and the final exemplar sweep,
the consolidation rate, STDP amplitudes, inhibitory STDP and homeostasis are all
set to zero, **the growth cone and pruning are suspended**, dopamine is pinned to
baseline, and the eligibility trace is cleared afterwards — so probe activity can
neither change the network while it is being measured nor be consolidated later
by the next trial's reward.

> **Correction.** In the first run of the GROWN and GROWN-NO-HOMEO arms the probe
> harness froze the weight rules but *not* the growth cone, so structure kept
> changing during testing — by up to +757 synapses in a collapsed seed. About a
> quarter of all simulated steps are probe steps. The harness now suspends growth
> and pruning too, and both growth arms were rerun. The frozen and random arms
> have no structural plasticity at any time, so the fix changes nothing for them.

---

## 5. What each metric means

### Primary endpoint

**Held-out accuracy** (`final_test`) — after training, 18 probes, each made by
drawing a class uniformly at random and then one of that class's 6 **held-out**
patterns uniformly at random (with replacement), presented clean with all
plasticity suspended; the fraction classified correctly. **Chance = 0.333.** It
is a sample, not a pass over the held-out set: the class mix varies from block
to block and one seed's score moves in steps of 1/18 = 0.056. The probe stream
has its own random generator, so every arm sees the same 18 draws for a given
seed and the comparison stays paired. This is the number every comparison below
is run on, and it was fixed as the endpoint before the run.

### Secondary

**Exemplars solved** (out of 18) — every held-out pattern is presented 10 times
and counted as solved if the network names its class on more than half the
presentations. A mean does not say how the correct answers are distributed:
0.67 can mean every pattern right two times in three, or twelve patterns always
right and six always wrong. This metric separates the two by asking how
*broadly* the solution covers the held-out set. The pooled number leads; the
per-pattern count qualifies it.

**Synapse count** — the confound this whole experiment is built around, reported
for every arm because the GROWN-vs-FROZEN comparison is uninterpretable without
it. *Initial* is the count as built, before warmup; *end of training* is read
after the last training trial and before any post-training probe. (In the first
run, "initial" was actually the count after 50 trials, and "final" was read after
testing; both are fixed.)

**Mean weight, by type and origin** — `W` stores unsigned magnitudes, with the
sign set by the presynaptic cell, so one pooled mean averages excitatory
synapses (~0.1) with inhibitory ones (~0.5–0.8) and moves with the E/I
composition as much as with the weights. Reported separately for excitatory and
inhibitory synapses, and, for excitatory synapses, separately for **grown**
pairs (not connected when the network was built) and **original** ones — which
is the direct test of whether grown synapses are the weak ones. Read at the end
of training.

**Population firing rate** (Hz) — a sanity rail, not a result. It is the
population-mean firing rate as a 50 ms exponential average, read once at the end
of each 50-trial batch, which falls in the unstimulated consolidation window: 12
snapshots per session. "Peak" here means the **largest of those 12 snapshots**,
not the true peak, which can be higher. The homeostatic target is 5 Hz. If growth
pushes the network into runaway excitation, accuracy differences would be about
stability rather than connectivity, and this is what would show it.

**Novel-pattern entropy** (0 to 1) — the network is shown patterns with one
active pixel per row, which have no row containing two and therefore belong to
**no** class. A network that has learned the *classes* should spread its guesses;
a network that has latched onto one output group regardless of input collapses
to a single answer. 1.0 = uniform across classes, 0 = always the same answer.
**Weak on this task:** only three such patterns are used, and they differ from
each other by one pixel, so a network that maps all three to one class may be
consistent rather than stuck. It is recorded but no claim below rests on it.

**Training curve** — running accuracy on the *training* patterns in batches of
50, scored against the true class. (In the reward-shuffled control used
elsewhere in this project, this stays truthful even though the dopamine the
network receives is uninformative.)

**Selectivity index** — mean weight from class-private pixels onto the matching
motor group, minus the off-diagonal, normalised. **On this task it is undefined
(NaN), not zero.** No class has a private pixel — which is precisely what makes
the task a recognition test — so there is nothing for this metric to measure. It
is reported as undefined rather than as 0.0, because "unmeasurable" and
"unselective" are different claims, and it is excluded from the statistics
rather than counted as a null result.

### Task-level calibration (properties of the task, not of the network)

**Routing baseline** — accuracy of a no-learning voter in which each pixel
private to one class votes for that class and shared pixels are ignored, ties
broken at random. This is "which wire fired" made quantitative. **Any claim of
recognition has to exceed it.** 0.32 here.

**Linear separability** — the task is linearly separable by construction: score
each class by the number of active pixels in its row (a linear function of the
pixels); the class's row scores 2 and the others at most 1, so the argmax is
always right. A logistic regression fitted to the pixels also reaches 1.00 (that
fit uses a pixel-corruption level the sessions do not, so the analytic argument
is the one to rely on). Either way the task is *possible* for a linear readout.

### Statistics

**Paired difference** — arms are compared within seed, since a seed fixes the
initial network and the probe stream. Per-seed differences are reported in full,
not only their mean.

**Exact sign-flip permutation test** — with 8 paired seeds, all 2^8 = 256 sign
assignments are enumerated; p is the fraction whose |mean| is at least as large
as the observed one. No normality assumption. Both extreme sign assignments (all
`+`, all `-`) reproduce the observed |mean|, so the smallest attainable p with 8
seeds is 2/256 = **0.0078**. The test therefore certifies direction and
consistency, not a small p.

**Holm correction** — applied across the three pairwise comparisons of the
primary endpoint, controlling the family-wise error rate.

**Cohen's dz** — mean paired difference divided by its standard deviation.

**Bootstrap 95% CI** — 20000 resamples of the per-seed differences.

---

## 6. Results

*(pending — filled from `structure_stats.json` once all three arms complete)*
