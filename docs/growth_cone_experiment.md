# Does grown connectivity beat matched random wiring?

> **Note, 2026-10-14 (read this first).** This is the design note of the study and
> it has been corrected twice since it was written. The growth arms (GROWN,
> GROWN-NO-HOMEO) were first run (2026-09-24, files `rowcount_grown.json`,
> `rowcount_grown_nohomeo.json`) with a probe harness that left the growth cone
> running during tests; they were rerun on 2026-09-25
> (`rowcount_grown_v2.json`, `rowcount_grown_nohomeo_v2.json`), and the paper reports
> the reruns. **`docs/growth_v2_correction.md` is the account of what changed**, with
> every first-run number beside its corrected value. The results are reported in the
> paper (section "Turning the Growth Cone On", label `sec:growth`), not here: Section 6
> below was never filled in and is superseded. Statements below that were true only of
> the first runs, or that the repair round found unsupported, are marked
> **[Corrected 2026-10-14]**. Provenance of this note: its file time (2026-09-24
> 15:29, read before the note was edited on 2026-10-14) falls after the four first
> runs (result files 14:35 to 15:09) and before the reruns (result files 2026-09-25
> 00:01 and 00:13). Version control first records the note on 2026-10-01 (commit
> 308774b, with the data); that committed text is identical to the file as it stood
> when the 2026-10-14 repair round began, which is the text the file time belongs to.
> No earlier copy exists, and the text itself shows it was not written before the
> first runs: it sizes RANDOM-MEAN by the first GROWN run's final synapse count,
> names `rowcount_grown.json` (the first run) as the raw data, and already records
> the harness fault and the reruns (in the past tense, although the rerun result
> files are more than eight hours younger than the file time, so either that box was
> written in anticipation or the file time is not reliable). So "set in advance"
> below means at most "before the reruns", and the evidence for even that is a file
> time.

**Experiment log — structural plasticity on the row-count task**
Run 2026-09-24 (first runs) and 2026-09-25 (reruns of the growth arms). Analysis
script: `docs/analyze_structure.py`. Raw data: `docs/rowcount_grown_v2.json`
(corrected rerun; the first run `docs/rowcount_grown.json` is superseded),
`docs/rowcount_random.json`, `docs/rowcount_random_mean.json`,
`docs/rowcount_study.json`.

---

## 1. Why this experiment exists

Every learning result reported for BrainNet so far was produced with structural
plasticity switched **off** (`seek_interval = 10**9`, i.e. never **[Corrected
2026-10-14: almost never; the growth cone still sweeps at step 0, see the paper,
Limitations, "A wiring off-by-one remains in the core"]**). The growth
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
| **RANDOM-PLATEAU** | +5023 random synapses *requested*, added **before** training (realised 4961-5023, mean 4997) | ~7660, constant |
| **GROWN** | growth cone forms synapses, pruning removes weak ones | rises to a ~7700 plateau **[Corrected 2026-10-14: the plateau is the out-degree cap, see below]** |
| GROWN-NO-HOMEO *(post hoc)* | as GROWN, homeostatic scaling off | churns |

FROZEN-STRUCTURE vs GROWN measures **growth**.
RANDOM-PLATEAU vs GROWN measures **activity-dependent placement** at matched
density, which is the claim that actually belongs to the architecture. Only that
contrast can support it. **[Corrected 2026-10-14: it is a necessary contrast, not a
sufficient one. See "What the arms do not hold fixed" below; the paper says the
contrast is not a test of placement alone.]** RANDOM-MEAN is a second point on the
density axis. (It was sized to GROWN's mean final count, but that count was read
after testing, and in the first GROWN run the growth cone kept running during
testing. **[Corrected 2026-10-14:** against the first run's end-of-training mean
(6418, read from the last training-batch trace) it was about 2% too large; against
the corrected rerun's end-of-training mean (7370) it is about 11% too small (6531
against 7370). It is described by its actual size, not as "mean-matched".**]**)
GROWN-NO-HOMEO was designed after seeing the data, to test a mechanism, and is
reported descriptively.

**The matching.** RANDOM-PLATEAU draws uniformly from the currently unconnected
(pre, post) pairs and assigns each new synapse a weight drawn uniformly from
0.035 to 0.1 — the range the growth cone itself produces, since it initialises
`w = corr * 0.1` and only forms a synapse when `corr > 0.35`. The same
per-neuron capacity limits apply (at most 50 outgoing, 100 incoming), so the
degree distribution stays in the same regime. **[Corrected 2026-10-14:** the limits
are not applied the same way. The random arms enforce them per added synapse; the
growth cone reads the counts once per sweep and then adds every candidate, so its
peaks overshoot the cap by 0.4-1.1% (29-83 synapses). The requested +5023 is not
what was placed: 4961-5023 per seed (mean 4997), because in six of eight seeds
placement stopped when every neuron was at the outgoing cap.**]**

**What the arms do not hold fixed. [Added 2026-10-14, replacing "One asymmetry".]**
GROWN and the random arms differ in more than placement, and the differences were
not controlled:

1. **Pruning.** Only GROWN prunes (a random synapse that decays below 0.005 stays in
   the count).
2. **Timing.** The random arms hold their full budget from trial 1; GROWN
   accumulates it (about 5200 synapses after the first 50 trials, a near-full budget
   by trial 350). The earlier version of this note called that a conservative bias
   against the growth claim; that was **not supported**. On the study's own density
   data (RANDOM-PLATEAU, 7660 synapses, sits 0.090 below FROZEN, 2663 synapses) an
   early full budget could as easily hurt the control, so the direction is unknown and
   no claim is made about it.
3. **Pairs and weights.** Random pairs are uniform over all unconnected pairs, with
   weights uniform on [0.035, 0.1]; growth connects pairs that fired together, at
   0.1 x correlation. About 7% of RANDOM-PLATEAU's additions end on the sensory
   pixels and about 20% join motor neurons to motor neurons, pathways the frozen
   wiring does not contain (the pathway mix of the grown synapses was not measured).
4. **The cap.** For each neuron the initial wiring leaves room up to max(50, its
   initial out-degree); the sensory pixels start above 50 and so are never a
   presynaptic partner in any arm. The capacity is 7645-7680 synapses by seed (mean
   7666). RANDOM-PLATEAU fills it in six seeds; every GROWN peak is 0.4-1.1% above
   it. The "~7700 plateau" of GROWN is therefore the cap, "matched density" means
   "both at the cap", and no arm tests density above it.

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
below `w = 0.005` are pruned. Growth runs from the first warmup step.
**[Corrected 2026-10-14:** the sentence that stood here, "so by the first test block
(trial 0) the grown network already differs from the others", describes the first run
only. In the corrected reruns the trial-0 test block of GROWN, and of GROWN-NO-HOMEO,
is identical to FROZEN's in all eight seeds (the same 18 scores per seed), so the
growth cone had not changed the network's answers by then; the first run differed at
trial 0 because its probes ran the growth cone. The result files do not record the
synapse count after warmup, so whether any synapse formed during warmup is not known
from them.**]** Over the 600 training trials plus warmup that is about 2890 growth
sweeps and 720 pruning passes. The random arms place their extra synapses once, before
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
by the next trial's reward. **[Corrected 2026-10-14: that is the intent, not the
whole truth.** The probes still run the live network. The spike-history buffer (500
steps, which the growth cone reads), the STDP traces and the firing-rate average
keep probe activity; the step counter that schedules homeostasis (every 500 steps)
and growth sweeps (every 50) advances during probes, so the probe schedule changes
when those passes fall in training; every probe step draws from the global noise
stream that training uses; and these runs predate the deep-copy test blocks
(`block_mode='balanced'`, added 2026-10-02), so all tests are live-network probes. The
size of these effects was not measured.**]**

> **Correction.** In the first run of the GROWN and GROWN-NO-HOMEO arms the probe
> harness froze the weight rules but *not* the growth cone, so structure kept
> changing during testing — by up to +757 synapses in a collapsed seed. About a
> quarter of all simulated steps are probe steps **[derived 2026-10-14: 24.8%. Per
> seed, 600 training trials of 240 steps (60 stimulus, 60 response, 120
> consolidation) = 144000 steps, plus 300 warm-up steps; 396 probes of 120 steps (60
> stimulus, 60 response) = 47520 steps, the 396 being 6 test blocks of 36 (18
> held-out, 18 novel) plus the final sweep of 18 exemplars presented 10 times;
> 47520 / 191820]**. The harness now suspends growth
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
is run on, and it was set as the endpoint in this note. **[Corrected 2026-10-14: "before
the run" is not shown. The note's file time follows the four first runs and precedes
the reruns; no earlier copy exists, and the text shows parts of it were written after
the first GROWN run (see the note at the top). Each score is a fraction of 18 probes, so its
sampling noise (binomial SD about 0.11 if the draws were independent) is as large as
the between-seed SDs.**]**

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

**Bootstrap 95% CI** — 20000 resamples of the per-seed differences. **[Added
2026-10-14: a percentile bootstrap of eight differences covers about 88% on normal
data, so these intervals are descriptive and should not be read as tests. The three
intervals the paper quotes equal the exact percentile intervals over all 8^8
resamples to three decimals; the NO-HOMEO minus GROWN interval does not always, see
`docs/growth_v2_correction.md`.]**

---

## 6. Results

**Superseded, 2026-10-14.** This section was a placeholder ("pending — filled from
`structure_stats.json` once all three arms complete") and was never filled in. The
results are reported in the paper, section "Turning the Growth Cone On"
(`docs/bioneuron_pattern_arxiv.tex`, label `sec:growth`), computed from
`docs/structure_stats.json` and checked by `docs/verify_growth_numbers.py`; the
first-run numbers and their corrected values are in `docs/growth_v2_correction.md`.
The headline, from the corrected reruns: GROWN 0.590 +- 0.133 against FROZEN-STRUCTURE
0.729 +- 0.055 held-out accuracy (seven of eight seeds lower, p_Holm = 0.21); GROWN
against RANDOM-PLATEAU 0.049 lower, no detectable difference (p_Holm = 0.22).
