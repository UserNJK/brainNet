# Growth study: first runs (v1) corrected by reruns (v2)

Written 2026-10-14 while correcting `docs/bioneuron_pattern_arxiv.tex`; extended the
same day by a repair round (section 9) after an independent audit of the corrected
paper, and by a final round (section 10) after a second audit. This file says what
changed in the structural-plasticity study of the paper (Section "Turning the Growth
Cone On", label `sec:growth`), gives the first-run and corrected values of the numbers
that changed (sections 3 and 4 are the v1 to v2 correction; sections 9 and 10 record
the later repairs of wording and disclosures), and lists the claims that had to be
rewritten. Where a table row in sections 3 to 5 describes the paper's wording as of
the first correction, sections 9 and 10 supersede it (in particular the headline
phrasing in section 4, which sections 9 and 10 softened).

## 1. What was wrong

The first runs of the two growth arms (`docs/rowcount_grown.json`,
`docs/rowcount_grown_nohomeo.json`; "v1") used a probe harness that froze the
weight rules during tests but **not** the growth cone or pruning. Structure kept
changing while it was being measured (up to +757 synapses in a collapsed seed's
final probes; about a quarter of all simulated steps are probe steps: 24.8%, derived in
section 10.1).
`PatternLoop.probe_detail` now also sets `seek_interval` and `prune_interval` to
`10**9` for the duration of a probe. Both arms were rerun on the same eight seeds
(`docs/rowcount_grown_v2.json`, `docs/rowcount_grown_nohomeo_v2.json`; "v2").

The FROZEN-STRUCTURE (`rowcount_study.json`, LEARN), RANDOM-PLATEAU
(`rowcount_random.json`) and RANDOM-MEAN (`rowcount_random_mean.json`) arms have
no structural plasticity at any time, so the fix changes nothing for them.

`analyze_structure.py`, `make_structure_figs.py`, `verify_growth_numbers.py` and
`structure_stats.json` already read v2; the paper still reported v1. That mismatch
is what this correction removes.

## 2. Effect on the headline

> GROWN vs FROZEN-STRUCTURE moves from -0.167 in all eight seeds (exact p = 0.0078,
> p_Holm = 0.023, d_z = -1.10) to -0.139 in seven of eight (p = 0.070,
> p_Holm = 0.21, d_z = -0.87). **The one contrast of the study that had reached
> significance does not survive correction.** None of the three pre-specified
> contrasts does (p_Holm 0.21, 0.22, 0.21). The two seeds that had lost most of their
> connectivity become one seed that lost more than a third (seed 1, 7695 -> 4961, ending
> at 64% of its peak, above the 60% collapse line). Without homeostasis the collapse count
> goes 4/8 -> 3/8.

The sign of every conclusion that points toward "growth does not help" is
unchanged; what changed is the strength of the evidence and the collapse story.

## 3. Every first-run number beside its corrected value

All values recomputed from the per-session JSON by `docs/verify_growth_numbers.py`
and by an independent re-implementation of the analysis, cross-checked to 1e-12
against `structure_stats.json`; the v1 column reproduces every number the first
paper printed. Percentile-bootstrap CIs use 20000 resamples with seed 0, exactly as
`analyze_structure.py` does.

| Statistic | First runs (v1) | Corrected reruns (v2) |
|---|---|---|
| GROWN held-out accuracy | 0.562 ± 0.124 | 0.590 ± 0.133 |
| GROWN per-seed held-out accuracy | [0.611, 0.389, 0.667, 0.611, 0.722, 0.5, 0.611, 0.389] | [0.667, 0.444, 0.833, 0.556, 0.444, 0.667, 0.611, 0.5] |
| GROWN exemplars solved /18 | 10.1 ± 3.1 | 11.5 ± 1.8 |
| GROWN synapses, end of training (mean) | 6547 (read after testing) | 7370 |
| GROWN synapses per seed | [7763, 3471, 7731, 7710, 7734, 7695, 7668, 2602] | [7742, 4961, 7710, 7718, 7736, 7666, 7705, 7721] |
| GROWN last training-batch trace value per seed | [7763, 2714, 7731, 7710, 7734, 7695, 7646, 2351] | [7742, 4961, 7710, 7718, 7736, 7666, 7705, 7721] |
| GROWN collapse seeds (final < 60% of own peak) | 2/8 [1, 7] | 0/8 [] |
| GROWN final/peak of the dropping seeds | seed 1 0.351, seed 7 0.305 | seed 1 0.644 (above the 0.6 line) |
| GROWN drops of >1000 synapses between samples | 2 (seeds [1, 7]) | 1 (seed [1]) |
| GROWN mean weight, all seeds / dropping seeds | 0.167; seeds 1,7: 0.088, 0.074; others 0.170-0.220 | 0.180; seed 1: 0.167; others 0.163-0.205 |
| GROWN peak population-rate snapshot (mean over seeds) | 6.5 Hz | 5.8 Hz |
| GROWN rate of the dropping seed(s) | seed 7 peak 10.7 Hz (trial 500) | seed 1 peak 9.6 Hz (trial 350); last snapshot 3.0 Hz |
| GROWN accuracy trial 480 -> 600 for the dropping seed(s) | seed 1 0.67 -> 0.39; seed 7 0.89 -> 0.39 | seed 1 0.667 -> 0.444 (seeds 4, 7, with stable counts, fall by the same 0.222) |
| GROWN-NO-HOMEO held-out accuracy | 0.375 ± 0.180 | 0.340 ± 0.251 |
| GROWN-NO-HOMEO exemplars solved /18 | 5.9 ± 3.8 | 5.5 ± 4.8 |
| GROWN-NO-HOMEO synapses, end (mean) | 5124 | 3798 |
| GROWN-NO-HOMEO collapse count / seeds | 4/8 [1, 5, 6, 7] | 3/8 [0, 2, 4] (seeds 1 and 3 end at 0.62 of peak) |
| GROWN-NO-HOMEO drops >1000 | 16 (every seed >= 1) | 14 (7 of 8 seeds >= 1) |
| GROWN-NO-HOMEO top-2 rate snapshots | 61.7 and 65.1 Hz | 46.5 and 61.9 Hz |
| GROWN-NO-HOMEO mean peak rate over seeds | 21.6 Hz | 18.5 Hz |
| GROWN-NO-HOMEO mean weight | 0.135 | 0.153 |
| GROWN − FROZEN mean diff | -0.167 | -0.139 |
| GROWN − FROZEN 95% bootstrap CI | [-0.271, -0.076] | [-0.243, -0.035] |
| GROWN − FROZEN seeds | 8 lower / 0 higher / 0 tied | 7 lower / 1 higher / 0 tied |
| GROWN − FROZEN raw exact p | 0.0078 | 0.0703 |
| GROWN − FROZEN p_Holm | 0.0234 (paper 0.023) | 0.2109 (paper 0.21) |
| GROWN − FROZEN d_z | -1.10 | -0.87 |
| GROWN − RANDOM-PLATEAU mean diff | -0.076 | -0.049 |
| GROWN − RANDOM-PLATEAU 95% CI | [-0.160, +0.014] | [-0.104, +0.007] |
| GROWN − RANDOM-PLATEAU seeds | 5 lower / 1 higher / 2 tied | 4 lower / 2 higher / 2 tied |
| GROWN − RANDOM-PLATEAU raw p / p_Holm | 0.1875 / 0.1875 | 0.2188 / 0.2188 |
| GROWN − RANDOM-PLATEAU d_z | -0.58 | -0.56 |
| RANDOM-PLATEAU − FROZEN mean diff / CI | -0.090 [-0.160, -0.014] | -0.090 [-0.160, -0.014] (unchanged) |
| RANDOM-PLATEAU − FROZEN raw p / p_Holm | 0.0938 / 0.1875 (paper 0.19) | 0.0938 / 0.2109 (paper 0.21; Holm family changed) |
| RANDOM-MEAN − FROZEN diff / p | -0.014 / 0.8125 | -0.014 / 0.8125 (unchanged) |
| GROWN − RANDOM-MEAN diff / p / seeds (not in the first-run paper) | -0.153 / 0.0312 / 7 lower / 1 higher / 0 tied | -0.125 / 0.1094 / 5 lower / 2 higher / 1 tied |
| GROWN-NO-HOMEO − GROWN diff / CI / p / seeds | -0.188 [-0.278, -0.069] / 0.0312 / 7 lower / 1 higher / 0 tied | -0.250 [-0.451, -0.042] exact over all 8^8 resamples (the 20000-resample, seed-0 Monte Carlo of `analyze_structure.py`, stored in `structure_stats.json`, gives [-0.444, -0.042]; see 10.1; not quoted in the paper) / 0.0781 / 6 lower / 2 higher / 0 tied |
| GROWN-NO-HOMEO − FROZEN diff / p / d_z | -0.354 / 0.0078 / -1.84 | -0.389 / 0.0234 / -1.39 |
| GROWN − FROZEN per test block (trial: diff, #seeds favouring growth) | 120: -0.021, 2; 240: +0.028, 4; 360: +0.062, 4; 480: -0.014, 2; 600: -0.167, 0 | 120: +0.014, 2; 240: +0.007, 5; 360: +0.042, 5; 480: -0.028, 2; 600: -0.139, 1 |
| GROWN mean accuracy at trial 120 vs FROZEN | 0.49 vs 0.51 | 0.53 vs 0.51 |
| RANDOM-PLATEAU mean accuracy trial 480 -> 600 (no structural plasticity; unchanged) | 0.694 -> 0.639 | 0.694 -> 0.639 |
| SD ratio GROWN/FROZEN | 2.25 | 2.41 |
| Seeds set aside (post hoc): which | [1, 7] (collapsed) | [1] (the only seed with a >1000 drop) |
| Remaining seeds: GROWN vs RANDOM-PLATEAU acc | 0.620 vs 0.648 | 0.611 vs 0.643 |
| Remaining seeds: synapses | 7717 vs 7666 | 7714 vs 7659 |
| Remaining seeds: diff, p | -0.028, p=0.75 | -0.032, p=0.44 |
| Remaining seeds: GROWN − FROZEN | -0.093 (6 lower / 0 higher), p=0.031 | -0.119 (6 lower / 1 higher), p=0.141 |
| Placement power: d_z, power at 8 seeds, seeds for 0.8 | 0.576, 0.292, 26 | 0.564, 0.281, 27 |

Notes on the table. "Held-out accuracy" is the primary endpoint (`final_test`, clean,
18 probes). "Collapse" is the paper's descriptive rule, final synapse count below 60%
of the seed's own peak over the 12 samples. "Drop" is a fall of more than 1000
synapses between consecutive 50-trial samples. v1 `n_synapses` was read after
testing (so it includes whatever grew during the probes); v2 `n_synapses` equals the
last training-batch trace value. The power rows are for the paired t-test at an
uncorrected alpha = 0.05 (noncentral t, no scipy). A Monte Carlo of the exact
sign-flip test itself (normal differences) gives 0.2648 at d_z = 0.564 and 0.5379 at
d_z = 0.869, and, at the threshold alpha/3 of the first Holm step, 0.1203 and 0.2996
(1,000,000 replications, standard error 0.0004; section 10.1). The repair round's
40000-replication run (0.266, standard error 0.002) had rounded this to 0.27; to two
decimals it is 0.26. 0.28 is the paired t-test value.

## 4. Where the paper changed (location: old -> new)

The "New" column is the wording of the first correction. Three phrasings in it were softened later
(section 10.1): "it does not earn its place" (abstract), "Growth does not help, and may hurt" (subsection
title) and "that feature does not help" (costs subsection); "is no better than the same number of random
synapses" had already become "no detectable difference" in section 9.

| Location in `bioneuron_pattern_arxiv.tex` | Old (v1) | New (v2) |
|---|---|---|
| Abstract, growth sentences | "it does not survive the test: ... falls from 0.73±0.06 to 0.56±0.12 while synapses rise from ~2660 to ~7700, and two of eight seeds lose most of their connectivity to a late pruning collapse, which disabling homeostatic scaling makes more frequent rather than less" | "it does not earn its place: ... is 0.59±0.13 against 0.73±0.06 with the structure frozen (seven of eight seeds lower, but p_Holm = 0.21 ...) while synapses rise from ~2660 to ~7400; it is no better than the same number of randomly placed synapses, one seed of eight loses a third of its connectivity late in training, and disabling homeostatic scaling makes such losses more frequent rather than less" |
| Abstract, self-corrections | "we correct four claims of our own" (four listed) | "five claims"; fifth: growth lowers accuracy in every seed (p_Holm = 0.023), inflated by the probe-harness fault |
| Introduction | "four times, a claim we had already written down did not survive that standard" | "five times ... did not survive checking (the fifth is a fault in our own probe harness, Section sec:growth)" |
| sec:growth, Design | (no probe description, no correction) | new paragraph on what tests suspend and what they do not (spike-history buffer, STDP traces, rate average carry probe activity); new bold "Correction to the first runs" paragraph with the one-line effect |
| sec:growth, subsection title | "Growth makes the network worse" | "Growth does not help, and may hurt" |
| sec:growth, headline paragraph | 0.562±0.124 vs 0.729±0.055; -0.167; CI [-0.271,-0.076]; all eight seeds; p = 0.0078 (the floor); d_z = -1.10; 10.1±3.1 vs 13.0±3.1; "SD more than doubles, so the growth cone also makes outcomes less reliable"; "It is not close, and it is unanimous" | 0.590±0.133; -0.139; CI [-0.243,-0.035]; seven of eight (seed 2 the other way, 0.833 vs 0.722); p = 0.070 uncorrected, p_Holm = 0.21; d_z = -0.87; 11.5±1.8 vs 13.0±3.1; SD 0.133 vs 0.055 (frozen) and 0.084-0.096 (random arms), reliability claim withdrawn; caveat that percentile-bootstrap CIs at n = 8 are too narrow (about 89% coverage by simulation) |
| sec:growth, time course | within 0.07, two to four seeds favour growth, "the whole gap opens in the final 120 trials", "a run stopped at trial 480 would have found no effect", trial 120: 0.49 vs 0.51 | within 0.05, two to five seeds, -0.03 at 480 and -0.14 at 600, "would have found a difference of -0.03", plus the plateau-matched random arm (no structural plasticity) also falls 0.694 -> 0.639 over the same 120 trials, so timing alone does not implicate growth; trial 120: 0.53 vs 0.51 |
| sec:growth, placement | GROWN 0.562±0.124; -0.076; CI [-0.160,+0.014]; p_Holm = 0.19; five seeds favour random, one grown, two tie | 0.590±0.133; -0.049; CI [-0.104,+0.007]; p_Holm = 0.22; four favour random, two grown, two tie; density now "nearly matched (7660 vs 7370 on average)" |
| sec:growth, density | RANDOM-PLATEAU - FROZEN p_Holm = 0.19 | 0.21; added GROWN - RANDOM-MEAN -0.125 (p = 0.11, descriptive, not density-matched); threshold sentence unchanged |
| sec:growth, "what remains is the collapse" | six stable grown networks 0.620 vs 0.648 (7717 vs 7666 syn), -0.028, p = 0.75; "behaves like a random one"; "added density plus an instability, not poor placement, and not good placement either" | seven seeds with seed 1 set aside: 0.611 vs 0.643 (7714 vs 7659), -0.032, p = 0.44, and -0.119 below frozen (six lower, one higher); the causal decomposition is replaced by "compatible with density accounting for most of the deficit and with placement adding a little; eight seeds cannot tell these apart" |
| tab:growth | GROWN 0.562±0.124 / 10.1±3.1 / 6547† / 2/8; no-homeo 0.375±0.180 / 5.9±3.8 / 5124 / 4/8; contrasts -0.167 (0.023), -0.076 (0.19), -0.090 (0.19); footnote "bimodal, six near 7700, collapsed seeds 3471 and 2602" | GROWN 0.590±0.133 / 11.5±1.8 / 7370† / 0/8; no-homeo 0.340±0.251 / 5.5±4.8 / 3798 / 3/8; contrasts -0.139 (0.21), -0.049 (0.22), -0.090 (0.21); footnote "skewed, seven seeds 7666-7742, seed 1 at 4961 (64% of its peak, not a collapse)"; caption says both GROWN rows are corrected reruns |
| fig:synapses caption and figure | two seeds (vermilion) collapse; 16 drops against 2; four seeds below 60% | seed 1 labelled (loses 2734, ends at 64%), no seed below 60%; 14 drops against 1; three seeds (vermilion) below 60% |
| sec:growth, collapse subsection (title "A pruning collapse, and the hypothesis it refuted") | all eight plateau near 7700 by trial 300, seeds 1 and 7 fall 7693 -> 2714 and 7647 -> 2351, "exactly the two worst seeds, both 0.389", 0.67 and 0.89 at trial 480, "destroys networks that had learned", mean weight 0.074 and 0.088 vs 0.17-0.22, seed 7 rate 10.7 Hz; interaction hypothesis (growth lifts rate above target, homeostasis shrinks weights, new synapses reach the prune threshold first); no-homeo: 2 -> 16 drops, every seed, four of eight below 60%, rates 61.7 and 65.1 Hz, 0.375±0.180, 5.9±3.8, 0.188 below GROWN, seven of eight seeds lower; "homeostatic scaling was containing the instability, not causing it"; STDP asymmetry A- vs A+ as next hypothesis | new title "A late loss of synapses in one seed, and what removing homeostasis does": all eight between 7570 and 7730 by trial 350; only seed 1 falls (7695 -> 4961, 64%); no collapse; seed 1 0.667 -> 0.444 but seeds 4 and 7 fall by the same 0.222 with stable counts; seed 1 mean weight 0.167 inside 0.163-0.205, last rate 3.0 Hz (largest 9.6 Hz at trial 350); the interaction premise (rate above target) fails (grown networks average 3.2 Hz, 5 of 96 snapshots above 5 Hz vs 7 for random-plateau); no-homeo: 1 -> 14 drops, seven of eight seeds, three of eight below 60% (two more at 62%), rates 61.9 and 46.5 Hz, 0.340±0.251, 5.5±4.8, 0.250 below GROWN, six of eight lower (p = 0.078); conclusion softened to "not what makes growth unstable and, if anything, limits it", explicitly not about any one seed's route; A- vs A+ removed (with reward learning on, the depressive STDP term is computed but never applied) |
| sec:growth, "What this costs the paper" | "lowers accuracy on every seed, widens the spread, and in a quarter of runs collapses its own connectivity; without the homeostatic scaling that turns out to be holding it together, in half"; "homeostatic scaling only partly contains it" | "ends below frozen structure in seven of eight seeds (mean -0.139, not significant after correction), is no better than the same number of random synapses, and in one run of eight loses a third of its connectivity; without the homeostatic scaling that appears to be limiting it, three of eight fall below 60% and accuracy is at chance"; "unstable in its own right, and more so without homeostatic scaling" |
| tab:inventory | growth -0.17 vs frozen, every seed; placement null; tested (p = 0.023) / collapses 2 -> 4 of 8; near chance; refutes our mechanism | (rerun) growth -0.14 vs frozen, 7/8 seeds; placement null; tested (p_Holm >= 0.21) / (rerun) collapses 0 -> 3 of 8; at chance; not homeostasis-driven; caption defines "rerun" |
| Limitations, "Only four studies are tested" | "only one of the three pre-specified contrasts survives correction" | "none of the three ... survives correction (smallest p_Holm = 0.21)" |
| Limitations, "The placement null is weak evidence" | d_z = -0.58; power about 0.28; roughly 26 seeds | d_z = -0.56; power about 0.28 (uncorrected alpha, Holm lowers it); roughly 27 seeds; added: the headline contrast (d_z = -0.87) has power about 0.56, so the data neither establish a deficit nor rule one out |
| Limitations, new paragraph | (none) | "The growth study was corrected after the fact": harness fault, p_Holm 0.023 -> 0.21, corrected numbers seen twice, rerun is a single replicate, corrected harness still leaves probe activity in the spike-history buffer (about ten sweeps), STDP traces and rate average, unmeasured |
| Resources | growth files not listed | rerun files, superseded files, analysis/verify/figure scripts and this document listed |
| Closing | four checks overturned something written down | added: a fifth overturning was a fault in our own probe harness; rerunning removed the one significant result of the section |
| Declarations (compute) | "superseded runs included" | "for growth, both the first runs and the corrected reruns" (the 19.1 h of that version did not reproduce; the repair round gives 19.0 h, 23.4 h with the stray run, 38.8 h and 34.4 h with the 6000-trial run, section 9) |

## 5. Claims that changed meaning

1. **"Growth lowers held-out accuracy on every seed, p = 0.0078, p_Holm = 0.023"** is
   withdrawn. v2: seven of eight, p_Holm = 0.21. The point estimate is large
   (d_z = -0.87, power at eight seeds about 0.56), so the data neither show a deficit nor
   exclude one of the observed size.
2. **"Growth also makes outcomes less reliable (SD more than doubles)"** is withdrawn:
   the ratio is 2.4 in v2 but the random arms sit at 0.084-0.096 against frozen's 0.055.
3. **"Two seeds collapse; the collapse destroys networks that had learned; they share a
   low-weight, high-rate signature"** is withdrawn. One seed loses 36% of its synapses,
   has an ordinary mean weight, and falls in accuracy by the same 0.222 as two seeds
   with stable counts.
4. **The homeostasis-pruning interaction** (growth raises rate above target, scaling
   shrinks weights, new synapses are pruned first) lost its premise: grown networks
   average 3.2 Hz, below the 5 Hz target. The no-homeostasis probe still points the
   other way (more drops), so the paper keeps "homeostasis is not what makes growth
   unstable" but no longer says it "was containing the instability".
5. **"The growth cone's deficit is added density plus an instability"** is replaced by a
   statement that the ordering frozen > random-plateau > grown is compatible with
   density doing most of the work but that eight seeds cannot separate density from
   placement. The instability half had depended on the two collapsed seeds.
6. **The STDP-asymmetry next hypothesis (A- = 0.012 > A+ = 0.010)** is removed: with
   reward learning on, `apply_stdp` computes the LTD term and discards it (src/core.py,
   the `enable_reward_learning` branch), so it cannot depress a weight. (This was true
   under v1 as well; it is fixed here because the paragraph was being rewritten.)
7. **Inventory "tested (p = 0.023)"** now reads p_Holm >= 0.21: the study is still a
   tested one (the three contrasts were pre-specified and corrected), but no contrast is
   significant.
8. **No-homeostasis probe, "near chance, 4/8 collapse"** is now "at chance on average,
   3/8 below 60% of peak" (two more at 62%; the count is sensitive to the cutoff).

## 6. Unchanged

FROZEN-STRUCTURE, RANDOM-MEAN and RANDOM-PLATEAU outcome numbers (0.729±0.055, 0.715±0.096,
0.639±0.084; 13.0±3.1, 12.5±1.8, 11.6±2.0; 2663, 6531, 7660 synapses); RANDOM-PLATEAU
minus FROZEN (-0.090, CI [-0.160, -0.014], six lower, one tied, one higher, raw
p = 0.094) and RANDOM-MEAN minus FROZEN (-0.014, p = 0.81); the arms' mechanics (sweep
every 50 steps, prune every 200, weights from [0.035, 0.1]) and the 600-trial endpoint.

No longer "unchanged" after the repair round (section 9): the "5023 extra synapses" (that is the
request; 4961-5023 were placed), the single-seed pilot sentence (removed), the density-threshold
sentence (replaced by the cap and by the finer per-exemplar sweep), and "pre-specified".

## 7. Caveats left open

- **Probe activity still reaches training.** The paper now lists four routes in Design and
  Limitations: the 500-step spike-history buffer the growth cone reads (about ten sweeps after
  each test block see probe activity), the STDP traces and rate average, the step counter that
  schedules homeostasis (every 500 steps) and growth sweeps (every 50) and advances during probes,
  and the global noise stream; and all tests are legacy live-network probes (the deep-copy
  `block_mode='balanced'` was added 2026-10-02, after these runs). None of it is measured.
- **Step 0.** The growth cone sweeps at step 0 even when the interval is 10**9. The paper
  says the effect on the 600-trial studies is unmeasured (a separate measurement is under way,
  `docs/step0_check/`) and makes no claim about its size. Skipping the step-0 sweep also shifts the
  prune cadence of the grown arms, so a core fix could change these numbers.
- **The grown synapses' pathway mix was not measured** (only the random arms' was: about 7% of
  RANDOM-PLATEAU's additions end on the sensory pixels and about 20% join motor neurons to
  motor neurons, which the frozen wiring does not do). Per-type structure metrics exist only for
  the grown arms (`end_struct`).
- **Percentile-bootstrap 95% CIs at n = 8 under-cover**: 0.885 for normal data, 0.880 for t(4) data,
  0.911 for discrete uniform data (20000 simulations x 2000 resamples each). The paper now says
  "about 88%" and that the caveat applies to every interval in the section. The three
  intervals the paper quotes equal the exact percentile intervals over all 8^8 resamples to
  three decimals (section 10.1).
- **Single replicate.** The reruns differ from the first runs in the fix and in the random
  trajectories the fix produces; the v1-to-v2 shift (-0.167 to -0.139 in the mean, p_Holm 0.023 to
  0.21) cannot be assigned to the fault alone. The paper says "may have inflated".
- **`docs/_audit_growth_findings.json`** (42 findings on the v1 text): see section 9.3 for which were
  applied (in v2 or in the repair round) and which were not.
- **Files not in this correction's remit**: `docs/analyze_structure.py` still has the docstring
  wording "The decisive contrast" and "Pre-specified Holm family", and "plateaus ~7700 syn"; it
  computes the right numbers. `docs/paper_summary.json` is a snapshot from before the growth study
  (28 nodes ending at `e.agent_demo`) and still carries claim `k.recognition` with status TESTED,
  which the paper overturns; the paper now says it does not cover growth and is not kept in step.

## 8. Reproduce

```
cd docs
python analyze_structure.py          # structure_stats.json (v2)
python make_structure_figs.py        # pattern_figs/figS1_synapses.png, figS2_arms.png (v2)
python verify_growth_numbers.py      # string checks, stale-string checks, numeric assertions;
                                     # rebuilds the 8 x 3 initial wirings (about a minute) and runs
                                     # two small Monte Carlo checks (bootstrap coverage, exact-test power)
pdflatex bioneuron_pattern_arxiv.tex # twice
```

## 9. Repair round, 2026-10-14

An auditor read the corrected paper and raised findings in `growth_audit.json` (10 "mismatches",
7 "v1 remnants", 17 "unsupported"). The v2 numbers were all confirmed; the open findings were
interpretive. Each was checked against the result files and the code; this section records what was
done. Scratch scripts (`m1`-`m10`) are under the session scratchpad, `growthfix/repair/`.

### 9.1 Accepted and fixed

| Finding | Evidence | What the paper now says |
|---|---|---|
| "Collapses do not reproduce" overstated (mismatch 1, remnant 2) | v2 seed 1 still falls 7695 -> 4961 (-2734, 64% of peak); v1 seed 1 fell 7693 -> 2714 (-4979); v1 seed 7 fell 7647 -> 2351 (-5296), v2 seed 7 stays at 7720 -> 7721 | "Only part of the first runs' loss reappears" with the four numbers; the fix may not be what removed it (single replicate, different trajectories) |
| "differing only in how connectivity is determined"; random arms neither grow nor prune and hold their full budget from trial 1 (mismatch 2) | `grow=False` sets seek and prune intervals to 10**9 (`pattern_battery.py:786-787`); random synapses are added once before warmup; GROWN has 5190 synapses on average after the first 50 trials (`syn_after_first_batch`) and 7570-7730 by trial 350 | New Design paragraph "What the arms do not hold fixed" (pruning, timing, pairs and weights, cap) |
| "favours the controls" unsupported (unsupported 3) | On the study's own data RANDOM-PLATEAU (7660 synapses) is 0.090 below FROZEN (2663); an early full budget could hurt the control as easily as help it | Claim dropped; "we do not know in which direction (i) and (ii) bias the comparison and make no claim about it" |
| "5023 extra synapses" (mismatch 3) | Rebuilt the eight initial networks with `build_pattern_net` (the rebuilt counts equal the stored `n_synapses_initial` in every seed). Realised additions: 4999, 4974, 4961, 4996, 5023, 4991, 5011, 5023 (range 4961-5023, mean 4997). Seeds 4 and 7 receive all 5023; in the other six the final count equals the capacity under the outgoing cap. RANDOM-MEAN receives its 3868 in every seed | "5023 requested"; realised range and mean given |
| **The ~7700 plateau is the out-degree cap** (unsupported 4; old audit #1, #8, #11) | Capacity of the initial wiring = sum over neurons of max(50, initial out-degree) = 7678, 7664, 7662, 7680, 7678, 7660, 7645, 7661 (mean 7666). RANDOM-PLATEAU final counts: 7678, 7664, 7662, 7680, 7672, 7660, 7645, 7619 (equal to capacity in six seeds). GROWN peaks: 7742, 7706, 7724, 7742, 7761, 7689, 7705, 7729, i.e. 29-83 synapses (0.4-1.1%) above capacity, because `GrowthCone.sweep` reads the counts once and then adds all candidates. Sensory pixels start with out-degree above 50, so no arm ever adds a synapse from a pixel (checked on the random arms: 0 of ~5000). In-degree cap (100) is not binding (capacity 15000) | Design (iv); Fig. S1 caption; the "density threshold between 6500 and 7700" sentence is removed |
| Random arms add pathways the frozen wiring lacks (old audit #9) | RANDOM-PLATEAU additions per seed: 313-335 end on the sensory pixels (6.2-6.8%), 962-1060 join motor neurons to motor neurons (19-21%; 645-721 across different motor groups), 0 from a pixel. Frozen wiring has no synapse onto a pixel and none motor-to-motor. RANDOM-MEAN: 6.6% and 18.9% | Design (iii); "about 27% join pathways the frozen wiring does not contain" |
| "Density alone has a cost, but a small one" (unsupported 2) | RANDOM-PLATEAU - FROZEN = -0.090, CI [-0.160, -0.014], six of eight lower, about two thirds (0.65) of the GROWN deficit. Per-exemplar sweep (mean of `exemplar_acc`, 18 exemplars x 10 presentations; secondary, post hoc): FROZEN 0.713, RANDOM-MEAN 0.673, RANDOM-PLATEAU 0.633, GROWN 0.619; each step lower in 7 of 8 seeds (uncorrected p = 0.125, 0.039, 0.016); GROWN - RANDOM-PLATEAU on the sweep is -0.015 (p = 0.66). In RANDOM-PLATEAU the 18-probe score and the sweep mean correlate at r = -0.01 across seeds (FROZEN 0.48) | "Adding random synapses has a cost in these data, which we cannot attribute to density alone"; both measures reported; threshold sentence removed (the sweep shows a graded cost) |
| "Decisive" contrast "holds synapse count fixed" (unsupported 4) | See the four rows above: pruning, timing, pairs and weights, cap are not held fixed | "decisive" removed; the paper states what the contrast holds fixed and what it does not, and that it "is not a test of placement alone" (also Limitations) |
| Equivalence wording "no better than random" (unsupported 1) | GROWN is 0.049 below RANDOM-PLATEAU, CI [-0.104, +0.007], p_Holm = 0.22, 4/2/2; power about 0.26 (exact test; 0.28 paired t-test) at that effect size | "no detectable difference (a weak null at eight seeds)" in abstract, section and "what this costs" |
| Single-seed 100-trial pilot (unsupported 5) | No record in `docs/`, the repo history or any JSON (`grow` true appears only in the study files and the discarded stray run) | The sentence and its 0.67/0.33 numbers are removed. The trial-120 means of the study (0.53 vs 0.51) are kept without the pilot comparison. The inventory now says "every simulation run ... whose output we kept" |
| "Pre-specified" (unsupported 6; old audit #26) | `growth_cone_experiment.md` first committed 2026-10-01 together with the data (commit 308774b); file time 2026-09-24 15:29, after the four first runs (14:35 grown, 14:46 random, 14:57 random-mean, 15:09 no-homeostasis) and before the reruns (2026-09-25 00:01 and 00:13); the note also says GROWN-NO-HOMEO was designed after seeing the data | New Design paragraph defines the word as "fixed before the reruns, not before any data had been seen"; table row, inventory caption and Limitations qualified; "fixed in advance" for the 600-trial endpoint replaced by "chosen to match" |
| p = 0.44 test unnamed (mismatch 7) | Exact sign-flip on the seven pairs 0.4375; paired t 0.32 | "exact sign-flip test on the seven pairs" |
| paper_summary.json described as covering growth (mismatch 6) | `paper_summary.json` has 28 nodes ending at `e.agent_demo`, 5 claims, 5 corrections; no growth entry; its file time (2026-09-24 14:20) is before the first growth run finished | Inventory, Resources and Code and Data now say it is a snapshot that predates, and does not cover, the growth study, the 6000-trial run, the baselines and the passkey study |
| Compute totals (mismatch 5) | Rule: sum `wall_s` over top-level `docs/*.json`, byte-identical copies once (`lr_sweep.json` = `lr_sweep_random.json`), stray run excluded. Sum 19.005 h (including `posinv_feasibility.json`, 0.178 h; the auditor's 18.8 excludes it). With the stray run (4.382 h): 23.39 h. The 6000-trial run (subdirectories): 14.919 h + 0.511 h = 15.43 h. Totals: 38.8 h with the discarded run, 34.4 h without | Paper: 19.0, 23.4, 15.4, 38.8 and 34.4 (it said 19.1, 23.5, "about 39"); the rule is stated; `verify_growth_numbers.py` asserts all of them |
| Probe leakage incompletely disclosed (unsupported 9) | `pattern_battery.py` comment above `rng_isolated` (committed 2026-10-02): probes keep the STDP and iSTDP traces, rate EMA and spike history, draw from the global torch noise stream, and the step counter that schedules homeostasis advances; `core.py:1388-1401` schedules homeostasis (`step_i % 500`) and growth (`step_i % 50`) on the global step; `block_mode` did not exist before 2026-10-02 and no growth JSON has the key | Design and Limitations list four routes and the legacy live-network probes |
| Step-0 "should be small" (unsupported 10) | Untested | Both occurrences (Limitations, Section on the lobe) now say the effect on the 600-trial studies is unmeasured, "a separate measurement is under way", and make no claim about size |
| 18-probe sampling noise (unsupported 11) | `probes_per_noise` 18 drawn with replacement; binomial SD = 0.105 at 0.729, 0.116 at 0.590; frozen arm's SD is 0.055 (smaller than binomial) so probes are not independent draws | New "Measurement noise" paragraph in Design; Limitations points to it |
| Bootstrap undercoverage not applied to every interval (unsupported 14) | Simulation (20000 x 2000): 0.885 normal | Stated once with "every other bootstrap interval in this section"; placement CI marked "with the caveat above" |
| "Density alone"/seed-1 wording (unsupported 15) | Without seed 1: GROWN-RANDOM -0.032 (was -0.049), GROWN-FROZEN -0.119 (was -0.139) | "Seed 1 accounts for part of the gap to random wiring but not for the deficit against frozen structure" with both pairs of numbers |
| Intro/abstract present plastic connectivity as a contribution (unsupported 12; old audit #29) | Section result: no benefit | Kept as what the package contains; abstract and introduction say the one test here finds no benefit |
| "inflated" (unsupported 13) and the fifth correction differing across abstract, introduction, closing (mismatch 4) | The shift is 0.028 in the mean and p_Holm 0.023 -> 0.21; the fix changes the random trajectories, one replicate | One formulation in all three places: the fifth overturning is the growth claim "in every seed (p_Holm = 0.023)", which a probe-harness fault "may have inflated" and which the corrected reruns weaken to seven of eight seeds, p_Holm = 0.21 |
| Figure S1: "multiplied" (unsupported 7), "unstable in its own right" (unsupported 8) | 14 drops against 1; the no-homeostasis arm is post hoc with synapse counts averaging 3798 (no matched counterpart); one seed still loses synapses with homeostasis on | "more losses, not fewer"; "suggestive ... but it is a conjecture" |
| "Verify script checks every figure"; "maps each first-run number" (unsupported 16) | The script's checks are substring checks scoped to sections (now documented in its docstring and in Resources); this note's table covers the numbers that changed, not every number | Resources reworded |
| Figure S1 label overlap (unsupported 17) | Seen in the PNG | `make_structure_figs.py` places the "frozen structure" label below its line; PNG regenerated; Fig. S2 is byte-identical |
| Power 0.26 vs 0.28 (mismatch 9) | Exact sign-flip test, normal differences, 40000 replications, seed 20261014: 0.266 (SE 0.002) at d_z 0.564, 0.538 at d_z 0.87; at alpha/3 (first Holm step) 0.122 and 0.298. Paired t-test (noncentral t): 0.281 and 0.56. The earlier 0.26 was a lower-precision run; the auditor's 0.28 (2000 replications, SE 0.01) was the t-test value within error. **Superseded by 10.1: at 1,000,000 replications the exact-test power is 0.2648, i.e. 0.26 to two decimals** | This note and the paper: 0.26 for the exact test itself, 0.28 for the paired t-test (the paper quotes both in Limitations) |
| Bootstrap coverage 89% (mismatch 8) | 20000 simulations x 2000 resamples, normal data: 0.8847 (SE 0.0023) | "about 88%" |

### 9.2 Rejected, with evidence

- **Mismatch 10 (NO-HOMEO minus GROWN interval [-0.444, -0.042] vs [-0.451, -0.042]).** Not a
  data error, but the repair round's reading ("[-0.444, -0.042] is the procedure's value") left a
  Monte Carlo variant as the headline. **Superseded by 10.1**: the exact value, from all 8^8
  resamples, is [-0.451, -0.042]; the 20000-resample, seed-0 run stored in `structure_stats.json`
  happens to land on the neighbouring atom (-0.444) at the lower end. The paper does not quote this
  interval.
- **Remnant 3 ("a density threshold ... between roughly 6500 and 7700")** is not left as a
  harmless historical line: it is removed (see "Density alone" above), because 7700 is the cap and
  the finer sweep shows a graded cost, not a threshold.
- **Remnant 5 ("the p = 0.023 strings of other experiments could be confused with the growth
  Holm value")**. Not a growth remnant; those strings (abstract, routing, long-run and
  orientation-4 results, inventory rows) belong to other experiments, and a Holm value of 0.023
  arises whenever the smallest of three exact p-values is the floor 0.0078 (0.0078 x 3 = 0.023).
  No change; the growth inventory row now reads p_Holm >= 0.21.
- **Remnant 4 (`_audit_growth_findings.json` still partly unaddressed)** is answered in 9.3, not by
  editing that file.
- **Unsupported 17 as "cosmetic only"**: accepted as stated and fixed (above); no change to the
  caption.

### 9.3 Disposition of the 42 findings of `docs/_audit_growth_findings.json` (v1 text)

Applied in v2 or in this round: 0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 17 (reading labelled post hoc),
18 and 40 (finer sweep reported; threshold sentence removed), 19, 20 (power at the first Holm step),
15 (the step-0 sweep: paper Limitations, and a correction note in `growth_cone_experiment.md`
section 1), 21, 22, 23, 24 (cutoff stated as descriptive; "two more at 62%"), 25, 26, 29, 30, 31, 32,
33, 34, 35, 36, 37, 38, 39, 41. Not applied: 3 (already moot, the A-minus sentence is gone), 5
(needs a run to record the pathway composition of the grown arm), 14 (the growth rule's behaviour
at low firing rates; not verified here, not claimed in the paper), 16 (consolidation timing as
described in `growth_cone_experiment.md` section 4; not verified), 27 (documented, not fixed: the
script cannot check wording), 28 (code mixing: FROZEN and random arms were not re-run).

## 10. Final round, 2026-10-14

A second auditor read the repaired paper. It re-ran `verify_growth_numbers.py` (it passed), recomputed
every v2 headline number from the result files (all matched), and found the repair "largely sound":
of its 10 mismatches it counted 7 as fixed (one of them, the power figure, on a rounding edge), 1 as
correct in the repair (the compute totals) and 2 as partly fixed (the fifth self-correction in the
Closing, and the NO-HOMEO interval); the open items were interpretive. This round verified each remaining item against the data
and the code. Scratch scripts are under the session scratchpad, `corrector-final/`.

### 10.1 Accepted and fixed

| Finding | Evidence | What the paper and this folder now say |
|---|---|---|
| Headline framing stronger than the data: "it does not earn its place" (abstract), "Growth does not help, and may hurt" (subsection title), "that feature does not help" (costs subsection) | GROWN - FROZEN is -0.139 in 7 of 8 seeds, exact p = 0.0703, p_Holm = 0.21; power of the headline contrast at 8 seeds is about 0.56 (paired t) or 0.54 (exact test); the placement contrast is a weak null (power about 0.28 / 0.26, about 27 seeds for 0.8). The paper's own Limitations say the data neither establish harm nor rule out a deficit | Abstract: "find no demonstrated benefit from it". Title: "No demonstrated benefit from growth, and a possible deficit". Costs: "we have no evidence that feature helps". The same over-reach in the next title, "Placement neither rescues it nor explains it" (the section itself says the data are compatible with the added synapses accounting for most of the deficit), became "Placement: no detectable difference from random wiring" |
| Inventory row says "no placement effect seen" | Stronger than the section's "no detectable difference" | "placement: weak null" (the longer "no detectable difference from random placement" overflowed the full-width table by 73 pt, and "no detectable placement effect" by 13 pt; the old phrase had no slack) |
| Abstract and costs subsection: "the same number of random synapses" | RANDOM-PLATEAU 7660 synapses (realised extras 4961-5023), GROWN 7370 on average (7666-7742 in seven seeds, 4961 in seed 1) | "randomly placed synapses at nearly the same count (7660 against 7370)" in the abstract; "random synapses at nearly the same count" in the costs subsection; Limitations: "random wiring at nearly the same density" (it said "density-matched") |
| Closing names the fifth overturning as the fault, abstract and introduction name the claim (mismatch 4) | Abstract: the fifth claim is "growth lowers held-out accuracy in every seed (p_Holm = 0.023)", which a probe-harness fault "may have inflated" | Closing: "A fifth claim, that growth lowers held-out accuracy in every seed (p_Holm = 0.023), was undone by a fault rather than by a baseline ... may have inflated it. In the corrected reruns it is seven of eight seeds, p_Holm = 0.21" |
| Exact-test power "0.27" sits on a rounding edge (mismatch 9) | Exact sign-flip test, normal paired differences, 1,000,000 replications (`power_mc.py`, seed 424242): d_z 0.564 -> 0.2648 (SE 0.0004), at alpha/3 0.1203; d_z 0.869 -> 0.5379, at alpha/3 0.2996. So 0.26 to two decimals (0.265 to three); the earlier 0.27 rounded a 40000-replication estimate of 0.266 (SE 0.002). Paired t-test unchanged (0.281, 0.56) | Paper (Limitations) and this note: 0.26; `verify_growth_numbers.py` asserts 0.265 within 0.012 (its own 20000-replication run) |
| NO-HOMEO - GROWN interval: the headline [-0.444, -0.042] is a Monte Carlo variant (mismatch 10) | Exact enumeration of all 8^8 ordered resamples (via the 6435 count vectors and their multinomial weights, with numpy's linear percentile rule): [-0.4514, -0.0417]. The distribution is a grid in steps of 1/144; the exact probability of a resampled mean <= -65/144 = -0.4514 is 0.0258, only 0.0008 above 0.025 (0.7 standard errors of a 20000-resample estimate, SE 0.0011), and 0.0216 below that atom. So a 20000-resample run returns -0.4514 or the neighbouring atom -0.4444: over 200 seeds, -0.451 in 148 and -0.444 in 52. The seed-0 run stored in `structure_stats.json` is one of the 52. The three intervals the paper quotes (GROWN - FROZEN [-0.243, -0.035], GROWN - RANDOM-PLATEAU [-0.104, +0.007], RANDOM-PLATEAU - FROZEN [-0.160, -0.014]) equal the exact ones to three decimals | The interval is not quoted in the paper. Here the exact value is given, with the Monte Carlo value as a variant; `verify_growth_numbers.py` asserts the three quoted intervals and the NO-HOMEO - GROWN one against the exact enumeration. Added to the design note's Statistics section |
| "About a quarter of all simulated steps are probe steps" is not stored in the growth JSON | Derived from the protocol and the stored sessions. Per seed: 600 training trials of 240 steps (60 stimulus, 60 response, 120 consolidation; `SESSION_LOOP_KW`) = 144000, plus 300 warm-up steps. Probes of 120 steps (`PatternLoop.present`: stimulus and response, no consolidation): 6 legacy test blocks at trials 0, 120, ..., 480 and the final one at 600, each 18 held-out + 18 novel probes = 216, plus the final exemplar sweep of 18 exemplars x 10 presentations = 180, so 396 probes = 47520 steps. 47520 / (144000 + 300 + 47520) = 24.77%. Checked in the JSON: six blocks per session, novel-pattern entropy present in every block, every score a multiple of 1/18 (odd multiples occur, so 18 and not 9 or 6 probes), every exemplar accuracy a multiple of 1/10 | The paper states the derivation in the Design correction paragraph ("24.8%: per seed, 396 probes of 120 steps against 600 training trials of 240 steps and a 300-step warm-up"); the design note has it in its Correction box; the script asserts it (and the two source lines it depends on in `run_session`) |
| Seed 1 "loses a third" | Falls 7695 -> 4961 (-2734) in the final batch: 35.5% of the count before the batch; its peak is 7706, so it ends 4961/7706 = 64.4% of its peak, 35.6% below it | "more than a third" in the abstract and the costs subsection (the figure caption and the subsection already said "64% of its peak"); no percentage is printed because 35.5% rounds to 35 or 36 depending on the base |
| Provenance of "pre-specified": the file time of the design note cannot be checked now that it was rewritten, and the paper's formulation ("the last write ... precedes the corrected reruns") leaves out what the note's own text shows | The only committed copy (commit 308774b, 2026-10-01 15:32, with the data) is identical to the file as it stood when the repair round began (diff empty against the round's backup), and the repair round read the file time 2026-09-24 15:29 before editing it, so the file time belongs to that text. The first runs' result files are 14:35, 14:46, 14:57 and 15:09 that day, the reruns' 2026-09-25 00:01 and 00:13. But the text itself shows it was written after the first GROWN run: it sizes RANDOM-MEAN to "GROWN's mean final count ... read after testing" and knows the "true end-of-training mean"; it says GROWN-NO-HOMEO "was designed after seeing the data"; it names `rowcount_grown.json` (the first run) as raw data. It also contains the Correction box saying both arms "were rerun", although the rerun result files are more than eight hours younger than the file time (so that box was written in anticipation, or the file time is not reliable) | Design paragraph of the paper: "The note is not a registration. Version control first records it on 2026-10-01 ... the text shows that parts of it were written after the first grown run ... We therefore cannot show that the endpoint and the contrasts predate any result. 'Pre-specified' in this section means only that they stand in the note, which we take from its file time to have been fixed before the reruns". Limitations and the inventory caption say "a design note that cannot be shown to predate the first runs' results". The design note's header carries the same account |
| Bootstrap caveat: stated once for the section, not attached to each interval | The headline paragraph carries the 88% statement and "every other bootstrap interval in this section"; the placement CI had "with the caveat above"; the RANDOM-PLATEAU - FROZEN CI had no marker | "same caveat" added to that interval; the other intervals in the section already carry it |

### 10.2 Rejected or left, with evidence

- **Compute totals 18.8 h (mismatch 5).** The repair's 19.0 h is right: the auditor's figure leaves out
  `posinv_feasibility.json` (six timed runs, 0.178 h; 19.005 - 0.178 = 18.83). Verified again by the
  second auditor, who accepted 19.0 / 23.4 / 15.4 / 38.8 / 34.4 h.
- **"Pre-specified" kept as a word** where it is defined at the point of use (growth Design paragraph,
  Limitations, inventory caption). The other studies' uses are not about growth and rest on a PLAN.md
  or on named contrasts (the paper says which). Replacing the word in the growth sections by
  "design-note contrasts" would not change what is disclosed; the disclosure is the point.
- **The figure S1 caption** ("more losses, not fewer"; 14 drops against 1): supported by the figure and
  the JSON; no change.
- **The 42 findings of `_audit_growth_findings.json`:** unchanged from 9.3 (the second auditor checked
  that dispositions exist, not each one).

### 10.3 Still open

- The paper's "weak null" and "possible deficit" rest on eight seeds; only more seeds or a longer run
  can change that. The random-plateau arm is also not a placement-only control (Design lists why).
- The corrected harness still leaves probe activity in the spike-history buffer, the STDP traces and the
  rate average; the step-0 growth sweep is unmeasured (`docs/step0_check/`). Nothing in this round
  measured either.
