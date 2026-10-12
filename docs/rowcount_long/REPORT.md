# Rowcount, 6000 training trials: what the long run shows

*Independently verified: an adversarial check recomputed 38 load-bearing numbers from the raw JSON (30 confirmed; the rest corrected below), and wording it flagged as stronger than the data has been softened.*

Run finished 2026-10-02 08:50, harness commit `7b2e2d2`. Raw data: `docs/rowcount_long/sessions/*.json` (LEARN, SHUFFLED, HOMEO x 8 seeds x 6000 trials), `docs/rowcount_long_frozen/sessions/*.json` (FROZEN x 8 seeds x 600 trials). Figures: `figs/report_trajectory.png`, `figs/report_mechanism.png` (made by `make_report_figs.py` straight from the session JSONs).

**How to read the numbers.** All means are pooled over the 8 seeds (each seed weighted equally). "+-" is the sample SD across seeds (ddof=1). The console summary prints the population SD, which is why it shows 0.66 +- 0.05 where this report shows 0.658 +- 0.057. Tests are exact two-sided sign-flip permutation tests on paired per-seed differences over all 2^8 sign assignments (minimum possible p = 0.0078).

Labels:
- **[PRE]**: named as the primary endpoint before the run (600-vs-6000 change in the 2026-09-29 run plan) or in the analysis brief before any analysis (the three LEARN-vs-reference contrasts; the FROZEN reference definition is an analyst choice). No registration file exists in the repository.
- **[POST]**: post hoc and descriptive. About 25 post hoc tests were run on the trajectory alone, and only small families were Holm-corrected.

I recomputed the trajectory tables, per-seed table, key tests, control comparisons, late-window diagnostic means, behavioural readout split, error-direction counts and association-margin relation from the raw JSON. Numbers that could not be recomputed cheaply (permutation nulls, test-inversion CIs, coupling correlations, stabilisation times) are tagged **[A-traj]**, **[A-mech]** or **[A-ex]** for the analyst they came from.

---

## 1. Question and design

The 600-trial rowcount study (8 seeds) ended with LEARN at 0.729 held-out. It was unclear whether that was a plateau, a slow rise or the top of a drift. A 1200-trial, 2-seed pilot hinted at a peak near trial 300 followed by decline, with inhibitory-to-reservoir weights at `w_max` and reservoir rates rising from about 2 to 22-31 Hz. This run asks:

1. Does reward-modulated STDP keep improving over 10x more trials, plateau, or degrade?
2. Is any effect attributable to informative reward (vs SHUFFLED, HOMEO, FROZEN)?
3. What happens inside the network (rates, weights, saturation, dopamine)?
4. Which patterns fail, and why?

**Task and parameters.** Task `rowcount`: 3x3 pixels, class = "two of the three active pixels lie in row R". There are 12 training and 6 held-out exemplars per class, and the same 18 held-out exemplars for every seed. N = 150, consolidation lr 0.005, tau_elig 300 ms, dt 0.5 ms.

**Conditions.**
- **LEARN**: reward learning.
- **SHUFFLED**: reward uninformative.
- **HOMEO**: homeostasis + iSTDP on, reward consolidation 0.
- **FROZEN**: no plasticity. Weights are verified constant, so it is a stationary reference and equals the initial network.

**Measurements.**
- Test blocks every 200 trials (0, 200, ..., 6000) in balanced mode: every held-out exemplar x 4 clean reps (72 presentations) plus every training exemplar x 1, run on a deep copy so testing cannot touch training.
- Per-batch (50-trial) diagnostics.
- An end-of-session sweep (each held-out exemplar x 10).
- FROZEN and LEARN with the same seed share the identical initial network (block-0 values are identical), so comparisons are paired by seed.

---

## 2. Answer up front

More training does not help, and it does not collapse the network either. Pooled held-out accuracy of LEARN rises from 0.344 (trial 0) to 0.726 (trial 600), peaks at 0.750 at trial 800, then settles to a flat plateau of 0.684 +- 0.071 (26 blocks, trials 1000-6000). The last block is 0.658 +- 0.057.

The pre-specified [PRE] 600-vs-6000 change is -0.068 (6 of 8 seeds down, p = 0.031 uncorrected), but that endpoint is one low block. Noise-averaged windows give -0.038 to -0.045 (p = 0.06-0.10), and nothing changes after about trial 1400 (late window minus mid window = -0.001). The curve is most consistent with a modest early overshoot followed by a plateau, but that shape rests on windows chosen after viewing the curve, and no post hoc test survives Holm. What is solid is that there is no gain after about trial 1000.

The learning effect is real and durable. At trial 6000 LEARN beats SHUFFLED (+0.319), HOMEO (+0.323) and FROZEN (+0.299) in 8/8 seeds each [PRE] (p = 0.0078, Holm 0.023).

But the plateau is far below what the task allows. A fixed per-pixel association vote and naive Bayes score 1.000 held-out, and a reward-only 27-weight bandit reaches about 0.99 greedy by trial 600. The cap is not a runaway or silencing failure (no silent trials, no runaway), although inhibitory weights saturate transiently and reservoir rates rise about 7.5x (Section 5). Behaviourally it shows up as a per-seed class imbalance plus weak 2-versus-1 discrimination. One output group is under-chosen in most seeds, and which class is hurt drifts over thousands of trials. Most internal change also happens in the chance-level controls (HOMEO, SHUFFLED).

![trajectory](figs/report_trajectory.png)

*Figure 1. Held-out accuracy vs trial. Bands are mean +- SD over 8 seeds; thin blue lines are the 8 LEARN seeds; open diamonds are the published 600-trial LEARN means (legacy 18-random-probe blocks). Panel (b) zooms on the first 1200 trials.*

---

## 3. Held-out trajectory

### 3.1 Pooled trajectory (balanced held-out accuracy, mean +- SD over 8 seeds)

| trial | LEARN | SHUFFLED | HOMEO | FROZEN |
|---|---|---|---|---|
| 0 | 0.344 +- 0.057 | 0.344 +- 0.057 | 0.344 +- 0.057 | 0.344 +- 0.057 |
| 200 | 0.571 +- 0.057 | 0.306 +- 0.058 | 0.356 +- 0.067 | 0.361 +- 0.086 |
| 400 | 0.693 +- 0.109 | 0.319 +- 0.107 | 0.354 +- 0.117 | 0.347 +- 0.100 |
| 600 | 0.726 +- 0.069 | 0.295 +- 0.059 | 0.340 +- 0.031 | 0.384 +- 0.065 |
| **800 (pooled peak)** | **0.750 +- 0.078** | 0.312 +- 0.068 | 0.352 +- 0.040 | - |
| 1000 | 0.712 +- 0.094 | 0.316 +- 0.086 | 0.373 +- 0.069 | - |
| 2000 | 0.682 +- 0.081 | 0.309 +- 0.089 | 0.354 +- 0.049 | - |
| 3000 | 0.694 +- 0.068 | 0.312 +- 0.087 | 0.344 +- 0.045 | - |
| 4000 | 0.705 +- 0.086 | 0.311 +- 0.049 | 0.356 +- 0.080 | - |
| 5000 | 0.656 +- 0.073 | 0.314 +- 0.088 | 0.358 +- 0.051 | - |
| 6000 | 0.658 +- 0.057 | 0.339 +- 0.126 | 0.335 +- 0.097 | - |
| *window means (SD of per-seed window means)* | | | | |
| 600-1200 (4 blocks) | 0.724 +- 0.068 | 0.309 +- 0.048 | 0.346 +- 0.027 | |
| 1400-3000 (9) | 0.687 +- 0.067 | 0.322 +- 0.040 | 0.350 +- 0.035 | |
| 3200-5000 (10) | 0.674 +- 0.078 | 0.307 +- 0.039 | 0.349 +- 0.039 | |
| 5400-6000 (4) | 0.686 +- 0.072 | 0.361 +- 0.109 | 0.344 +- 0.047 | |
| **plateau 1000-6000 (26)** | **0.684 +- 0.071** | 0.323 +- 0.042 | 0.348 +- 0.030 | |
| FROZEN, its 4 blocks (0-600) | | | | 0.359 +- 0.067 |

Chance is 0.333. A single block has 72 presentations (binomial SD about 0.054), so a pooled single-block mean has an SE of roughly 0.02-0.04. The window means are the better summary. The peak at 800 is a maximum over 31 blocks and is biased upward.

### 3.2 Per seed (LEARN, held-out)

| seed | peak (trial) | @600 | @1000 | plateau 1000-6000 | @6000 | 6000 - 600 | exemplars solved (of 18) |
|---|---|---|---|---|---|---|---|
| 0 | 0.861 (400) | 0.722 | 0.597 | 0.644 | 0.639 | -0.083 | 12 |
| 1 | 0.778 (800) | 0.667 | 0.708 | 0.615 | 0.597 | -0.069 | 12 |
| 2 | 0.736 (2200) | 0.681 | 0.681 | 0.627 | 0.611 | -0.069 | 12 |
| 3 | 0.833 (800) | 0.764 | 0.639 | 0.714 | 0.667 | -0.097 | 12 |
| 4 | 0.903 (3800) | 0.875 | 0.875 | 0.798 | 0.750 | -0.125 | 11 |
| 5 | 0.833 (1400) | 0.708 | 0.819 | 0.736 | 0.722 | +0.014 | 12 |
| 6 | 0.861 (5800) | 0.667 | 0.722 | 0.736 | 0.681 | +0.014 | 11 |
| 7 | 0.722 (600) | 0.722 | 0.653 | 0.601 | 0.597 | -0.125 | 9 |
| **pooled** | 0.816 +- 0.064 (median trial 1100) | 0.726 +- 0.069 | 0.712 +- 0.094 | 0.684 +- 0.071 | 0.658 +- 0.057 | -0.068 +- 0.055 | 11.4 |

Per-seed peaks are maxima over 31 noisy blocks (trials 400 to 5800, no consistent peak time) and are not a summary of anything. The pooled-mean peak is 0.750. A flat-plus-noise simulation (noise SD 0.0556, the empirical late residual) expects peak minus final of 0.112 (8-seed range 0.071-0.155) against 0.144 observed, one-sided p = 0.068 **[A-traj]**. Peak over all 31 blocks minus final averages 0.158 (the table); peak over blocks >= 600 minus final averages 0.144, against 0.110-0.114 expected from flat-plus-noise (one-sided p about 0.06-0.07, independently recomputed). So most of the peak-to-final drop is what noise alone produces.

Seeds do differ in shape. Seed 6 is still rising (slope +0.024 per 1000 trials over 600-6000). Seed 4 peaks late (3800) and falls from 0.875 at 600 to 0.750 at 6000. The pilot's 2-seed pattern appears in individual seeds (seed 0: 0.861 at trial 400, 0.597 at 1000), and seed 0 shows it is a class redistribution (Section 6), not block noise.

### 3.3 Tests

| contrast (LEARN held-out unless stated) | status | mean change | seeds down / up | p (exact) | note |
|---|---|---|---|---|---|
| acc(6000) - acc(600) | **[PRE]** | -0.068 | 6 / 2 | 0.031 | 95% test-inversion CI [-0.111, -0.019] [A-traj]; tie-credit scoring -0.059, p = 0.047 [A-traj] |
| LEARN - SHUFFLED at 6000 | **[PRE]** | +0.319 | 0 / 8 | 0.0078 | Holm (family of 3) 0.0234; CI [+0.201, +0.451] [A-traj] |
| LEARN - HOMEO at 6000 | **[PRE]** | +0.323 | 0 / 8 | 0.0078 | Holm 0.0234; CI [+0.255, +0.394] [A-traj] |
| LEARN - FROZEN (per-seed mean of its 4 blocks) | **[PRE]** | +0.299 | 0 / 8 | 0.0078 | Holm 0.0234; CI [+0.243, +0.358] [A-traj]; the pooled scalar 0.359 gives the same p |
| acc(600) - acc(0) (rise) | descriptive | +0.382 | 0 / 8 | 0.0078 | |
| mean(3000-6000) - mean(600-1200) | [POST] | -0.045 | 7 / 1 | 0.0625 | |
| mean(5400-6000) - mean(600-1200) | [POST] | -0.038 | 7 / 1 | 0.102 | |
| mean(1400-3000) - mean(600-1200) | [POST] | -0.037 | 7 / 1 | 0.039 | the decline is concentrated here |
| mean(5400-6000) - mean(1400-3000) | [POST] | -0.001 | 6 / 1 (1 zero) | 0.95 | no further decline |
| acc(6000) - acc(3000) | [POST] | -0.0365 | 7 / 1 | 0.031 | |
| OLS slope 600-6000 (per 1000 trials) | [POST] | -0.0072 | 7 / 1 | 0.148 | [A-traj] |
| OLS slope 3000-6000 (per 1000 trials) | [POST] | -0.0011 | 4 / 4 | 0.77 | [A-traj] |

Holm over the five-test post hoc family {slope 600-6000, slope 3000-6000, acc 1000->6000, acc 3000->6000, window 5400-6000 vs 600-1200} gives adjusted 0.305 / 0.766 / 0.250 / 0.156 / 0.305 **[A-traj]**. None survives. A sign-flip test on peak -> 6000 is invalid (non-positive by construction) and is not reported as a test.

The one pre-specified change test is sensitive to its endpoint. Block 6000 (0.658) sits among low late blocks (neighbours 0.724 / 0.656 / 0.707 at 5400 / 5600 / 5800). The smoothed comparison acc(6000) minus mean(blocks 400, 600, 800) is -0.065 (p = 0.016) **[A-traj, POST]**, while the window-based contrasts above are weaker.

The defensible reading is a modest decline of about 0.04 (plausible range about 0 to -0.07) between the early overshoot and the plateau. It is concentrated in trials 600-1400, with no evidence of continuing drift.

### 3.4 Other trajectory facts

- **Published run reproduced.**
  - The balanced estimator on the new run gives 0.344 / 0.726 at trials 0 / 600 against 0.319 / 0.729 for the published legacy-probe run.
  - Per-seed paired difference at 600 is -0.004, p = 0.91 **[A-traj]**.
  - Interpolating the published curve to trials 200 / 400 gives 0.574 / 0.667 vs 0.571 / 0.693 here.
  - Mean online training accuracy over trials 1-600 is 0.643 in both. Training streams are not bit-identical, so this is a replicate, not a re-run.
  - Exemplars solved (>50% of 10 reps) fell from 13.0 (published, 600 trials) to 11.4 (6000 trials), paired p = 0.22 **[A-traj, POST]**. This assumes the same sweep protocol, which I did not verify.
- **The pilot's peak at trial ~300 is not seen at 8 seeds.** The pooled curve is still rising at 400 (0.693) and peaks at 800. Blocks are every 200 trials, so a narrow peak at 300 cannot be excluded. The pilot also used legacy probes on the live network, which perturb STDP traces and the homeostasis schedule, so the protocols differ.
- **Online accuracy is flat from about 600 to 6000** in the pooled mean (last 50-trial batch 0.750; trials 5401-6000: 0.755 +- 0.122), with widening seed spread. Per-seed values at trials 5401-6000 fall into two groups: seeds 3-6 at 0.82-0.89, seeds 0, 1, 2, 7 at 0.62-0.68. SHUFFLED and HOMEO online accuracy stay at chance (0.338, 0.343).
- **Generalisation gap, train-sweep minus held-out (LEARN), grows [POST].**
  - 0.027 (trials 600-1200, p = 0.13), 0.060 (1400-3000, p = 0.016), 0.077 (3000-6000, 8/8 seeds, p = 0.0078).
  - 0.106 at trial 6000 (8/8, p = 0.0078; train-sweep 0.764 vs held-out 0.658).
  - The gap comes mostly from held-out slipping (0.724 -> 0.679) while the train-sweep stays level (0.752 -> 0.756). The rise to 0.793 in 5400-6000 is not significant (p = 0.37 **[A-traj]**).
  - The gap is about 0 in the three controls.
  - The dominant limit is under-fitting, not memorisation: the training exemplars themselves are only about 75% correct.

---

## 4. Controls and baselines

- **SHUFFLED, HOMEO, FROZEN stay at chance and are flat.**
  - Plateau (1000-6000): SHUFFLED 0.323 +- 0.042, HOMEO 0.348 +- 0.030; FROZEN (its 4 blocks) 0.359 +- 0.067.
  - HOMEO slope 600-6000 is 0.0000 per 1000 trials (p = 0.99) **[A-traj]**.
  - SHUFFLED shows a non-significant late upward wobble with growing seed spread: SD about 0.05 early and 0.10-0.14 at 5200-6000, one seed rising to about 0.5 and one falling to 0.125. Its slope over 3000-6000 is +0.020 per 1000 trials (p = 0.17) **[A-traj]**.
  - LEARN exceeds both trained controls (SHUFFLED and HOMEO) in 240 of 240 seed-block cells over the 30 trained blocks (FROZEN has only four blocks) **[A-traj]**. The LEARN sag is therefore not generic estimator drift: the controls do not sag.
- **Association baseline = 1.000.**
  - Every pixel leans toward its own row (P(own row | pixel on) = 0.67 over the 54 patterns).
  - A fixed per-pixel vote scores 1.000 on all 54 patterns and on the held-out split. Naive Bayes and the held-out logistic fit also score 1.000 (`docs/rowcount_baselines.json`).
  - The private-pixel router sits at chance (0.323) by construction.
  - Rowcount therefore measures learned per-pixel weighting plus summation (perceptron-level), not feature combination. The network's 0.66-0.72 is well below a solution that exists in the 27 pixel-by-group weights.
- **Reward-only bandit yardstick** (27-weight softmax, REINFORCE, 100 initialisations, 5 replicate seeds; `docs/rowcount_baselines.json`).
  - Greedy readout (argmax of learned weights) first reaches the published 0.729 at 110 / 90 / 60 trials for lr 0.05 / 0.2 / 1.0, and scores 0.992 / 1.000 / 0.997 at trial 600.
  - The matched stochastic readout (the SNN also makes one stochastic decision per presentation) scores 0.713 / 0.905 / 0.969 at trial 600. It first reaches 0.729 at 200 / 90 trials for lr 0.2 / 1.0, and never within 600 trials at lr 0.05.
  - The bandit receives a direct per-weight gradient and its lr is arbitrary, so it is a sample-efficiency yardstick, not a biological model.
  - It still shows that the reward signal alone supports far higher accuracy than the network reaches. The SNN's 0.726 at trial 600 is only matched by the slowest sampled-policy bandit (0.713) and exceeded by the faster ones. The SNN's 6000-trial plateau (0.68) is below that slowest bandit's 600-trial score.

---

## 5. What happens inside the network (observational)

Everything here is observational and post hoc, with n = 8 seeds. No manipulation was done. The per-pixel readout weights were not stored: only per-projection `n`, mean, fraction at 0 and fraction at `w_max` every 50 trials. `S_final` is all-NaN on rowcount because no class owns a private pixel. Direction counts are seeds out of 8, and p = 0.0078 is the floor.

![mechanism](figs/report_mechanism.png)

*Figure 2. Three diagnostics vs trial on a log axis, mean +- SD over 8 seeds, 50-trial batches. (a) reservoir-E firing rate in the 30 ms stimulus window; (b) mean inhibitory-to-reservoir weight (annotation: share of those synapses at `w_max`); (c) coefficient of variation of the three motor-group decode counts. The green line is the initial (FROZEN) network.*

### 5.1 Most of the internal change is shared with the chance-level arms

Late window (trials 3001-6000), mean over 8 seeds. FROZEN = the initial network.

| diagnostic | FROZEN (initial) | HOMEO | SHUFFLED | LEARN | reading |
|---|---|---|---|---|---|
| motor stimulus-window rate (Hz) | 73.3 | 16.8 | 16.9 | 34.1 | shared drop; LEARN keeps more |
| mean pix->motor weight | 0.800 | 0.279 | 0.275 | 0.397 | shared drop; LEARN keeps more |
| reservoir-E stimulus-window rate (Hz) | 2.96 | 12.9 | 12.7 | 22.3 | shared rise (about 4.3x); LEARN about 7.5x |
| mean pix->res weight | 0.119 | 0.525 | 0.202 | 0.972 | LEARN about 8x its start |
| mean resE->res weight | 0.100 | 0.558 | 0.699 | 0.226 | shared rise; LEARN attenuated |
| mean motor->res weight | 0.120 | 0.675 | 0.793 | 0.334 | shared rise; LEARN attenuated |
| mean resI->res weight | 0.805 | 1.685 | 1.711 | 0.344 | HOMEO/SHUFFLED stay high; LEARN falls below start |
| resI->res fraction at `w_max` (late) | 0 | 0.005 | 0.009 | 0.000 | transient pile-up (5.2), not persistent |
| mean resI->motor weight | 0.804 | 0.596 | 1.268 | 0.172 | arms diverge; HOMEO/SHUFFLED still drifting at 6000 [A-mech] |
| motor-group imbalance (CV of 3 counts) | 0.028 | 0.040 | 0.057 | 0.132 | LEARN-specific |
| fraction of tied choices | 0.119 | 0.113 | 0.121 | 0.025 | LEARN-specific |
| mean dopamine - 1 | - | 0.002 | 0.000 | 0.099 | LEARN-specific |
| reward expectation | 0.356 | 0.354 | 0.329 | 0.733 | outcome |

Each plastic arm differs from the initial network in 8/8 seeds, in its own direction, on the six primary diagnostics (motor rate, reservoir-E rate, pix->motor w, pix->res w, resE->res w, resI->res w). Each has p = 0.0078, and Holm within that family of six gives 0.047, the minimum attainable with 8 seeds **[A-mech]**.

The motor-rate fall starts inside the first 50 trials (batch 1: 73.3 Hz initial vs 54.5 HOMEO / 47.1 SHUFFLED); the reservoir-E rise comes later (it first dips, and exceeds its initial level only around trial 250-300). Because these changes also occur at chance accuracy in HOMEO and SHUFFLED, they do not require informative reward; they come from the plasticity all plastic arms share (homeostasis, iSTDP, STDP traces). No arm removes homeostasis or iSTDP alone, so which of these drives them is not separated, and 'shared' is partial (e.g. pix->res 0.525 HOMEO vs 0.202 SHUFFLED). Activity is moved from the motor population to the reservoir. The whole-network rate does not run away: 3.77 FROZEN, 2.45 HOMEO, 2.42 SHUFFLED, 3.56 Hz LEARN **[A-mech]**.

LEARN differs from both HOMEO and SHUFFLED in 8/8 seeds (p = 0.0078) on reservoir rate, motor rate, pix->motor weight, resI->res weight, motor-group imbalance, tied fraction and dopamine (recomputed).

The mean readout weight carries no information about learning. LEARN's mean pix->motor weight is 0.434 / 0.385 / 0.413 / 0.417 / 0.415 / 0.412 / 0.397 in windows of trials 1-50 / 51-200 / 201-400 / 401-800 / 801-1600 / 1601-3000 / 3001-6000, while batch accuracy goes 0.38 -> 0.51 -> 0.71 -> 0.75. Whatever the readout learns lives in the pixel-by-group pattern, which was not recorded.

### 5.2 The pilot's hints, checked

- **"I->reservoir weights pin at `w_max`" is a transient shared by all plastic arms**, not a persistent LEARN failure.
  - Peak fraction of resI->res synapses at `w_max` (mean over seeds): LEARN 0.28 (about trial 290), HOMEO 0.48 (about 325), SHUFFLED 0.55 (about 340). The late fraction is about 0 in all (0.000 / 0.005 / 0.009).
  - In LEARN the mean resI->res weight rises to about 1.8 by trial 400, then falls to 0.34 and stays there (0.47 at trial 2000, 0.34 at 4000-6000). In HOMEO/SHUFFLED it stays at 1.7.
  - pix->motor is at 0 fraction at `w_max` in every batch. pix->res reaches 8% in a single batch and is 0.2% late. resE->motor and resE->res are also 0 at `w_max` **[A-mech]**.
  - The trajectory analyst saw no `w_max` pinning in the pix->motor / pix->res projections, and the mechanism analyst saw a transient in resI->res. Both statements concern different projections and are both right.
- **"Reservoir rates rise from about 2 to 22-31 Hz" reproduces for LEARN's stimulus-window reservoir-E rate.** Late per-seed means are 20.0-24.7 Hz, with single-batch maxima up to 39.6 Hz in seed 0. But about 4.3x of the roughly 7.5x rise is shared with HOMEO and SHUFFLED. The rate is already 19.7 Hz at trial 600 and plateaus within about 1000-2000 trials (50% of the rise at about trial 400, 90% at about 700 **[A-mech]**).
- **No runaway, no silencing, no readout pruning in any arm.**
  - 0 silent trials in 24 x 6000 training trials and in all held-out presentations.
  - LEARN's maximum single-batch whole-network EMA rate is 7.15 Hz against a 5 Hz set-point **[A-mech]**.
  - pix->motor fraction at zero is 0.3% late in LEARN (single-batch max 12.6%, one seed).

### 5.3 LEARN-specific changes, and a confound

LEARN differs from both controls in 8/8 seeds on four changes:
- Reservoir hyper-excitation is amplified about 1.75x over the shared level.
- Motor drive and readout weight are partly preserved.
- Reservoir input weights (pix->res) are inflated.
- Reservoir inhibition collapses below its starting value, the opposite sign to HOMEO/SHUFFLED, which end at about 2.1x their start.

A candidate mechanism is the RPE-to-dopamine map, dopamine = max(0, 1 + 2 rpe). Once expected accuracy exceeds 0.5 it clamps wrong-trial dips, so mean dopamine is net positive: +0.099 observed late in LEARN against 0.002 / 0.000, and a clamp model gives +0.096 +- 0.008 **[A-mech]**. Consolidation would then carry an unspecific potentiation bias on strongly co-active (eligible) synapses. That fits the pix->res inflation but **is a hypothesis; nothing here manipulates it.**

It also means the LEARN-vs-SHUFFLED contrast confounds "informative reward" with "mean-dopamine bias and reward rate (0.73 vs 0.33)". I could not establish why resI->res and resI->motor fall in LEARN.

### 5.4 Consolidation noise sets the weight-churn floor

Batch-to-batch change of the pix->motor mean weight (mean |delta| / weight per 50-trial batch, trials >3000), recomputed: LEARN 0.093 +- 0.024, SHUFFLED 0.086 +- 0.010, HOMEO 0.004 +- 0.000. Churn is as large with uninformative reward as with informative reward, and about 20x larger than with consolidation off. It is therefore set by the consolidation step, not by learning.

In SHUFFLED, random-sign consolidation also prunes synapses (late fraction at zero 1.2% pix->motor, 2.7% pix->res; single-batch maximum 40.5% in one seed), and pix->res falls steadily (8/8 seeds) **[A-mech]**.

### 5.5 Time course and coupling to accuracy

The diagnostics reorganise within the first 500-1000 trials. LEARN's reservoir-weight reversal settles by about 2000-3300 trials (resI->res within 10% of its final level from median trial 3251, range 2001-4001, at 500-trial resolution **[A-mech]**; definition-dependent: an independent recomputation gave median 3500, with two seeds never settling). There is no systematic late drift in LEARN.

Within LEARN, per-seed held-out accuracy does **not** track the diagnostics.
- Block-level Spearman couplings (level, lag and first-difference) are small.
- None survives Holm over the five declared features (adjusted p 0.43-0.66).
- The few raw hits are positive (the reward -> weights direction), not the "rates / inhibition loss hurt accuracy" direction **[A-mech]**.

The strongest association is between outcome and weights within the same batch. Same-batch change in accuracy goes with change in reservoir rate, pix->motor weight and dopamine (mean Spearman +0.6, 8/8 seeds), and this is absent in SHUFFLED and HOMEO. Previous-batch weights do not predict the next batch's accuracy (|r| <= 0.10). These are correlations between autocorrelated series and cannot establish direction. The design cannot detect within-seed couplings below |r| of about 0.15-0.2, so these nulls are not evidence of absence.

---

## 6. Which patterns fail

### 6.1 The dominant failure is a per-seed class collapse

**End-of-training class accuracies.** The end sweep covers the 18 held-out exemplars x 10 presentations. Pooled class accuracy is 0.760 / 0.498 / 0.677 for classes 0 / 1 / 2 (class 1 = middle row).
- In 7 of 8 seeds exactly one class sits below 50%. Seed 5 has none (its weakest class is exactly 0.50).
- The weakest class per seed 0-7 is 0, 1, 2, 1, 1, 2, 0, 1.
- Class-balanced end-sweep accuracy per seed is 0.656, 0.633, 0.661, 0.656, 0.617, 0.717, 0.683, 0.539 (pooled 0.645).

**Variance decomposition** of the 8 x 18 per-exemplar sweep accuracies **[A-ex]**:

| source | share |
|---|---|
| seed x class interaction | 41.9% |
| class main effect | 7.4% |
| seed main effect | 1.5% |
| exemplar-within-class shared across seeds | 20.6% (permutation p = 0.0002) |
| residual | 28.7% |

**Choice shares in the last 1200 training trials.** The least-chosen motor group receives 0.17, 0.13, 0.11, 0.26, 0.29, 0.30, 0.31, 0.07 of the choices in seeds 0-7 (33% expected). Tail training accuracy per seed is 0.660, 0.642, 0.677, 0.795, 0.859, 0.894, 0.844, 0.623.

Seeds {3,4,5,6} have a held-out plateau of 0.746 against 0.622 for {0,1,2,7}. That split was chosen after seeing the data at a natural gap, n = 4 each [POST].

Across seeds, plateau accuracy correlates with the least-chosen group's share (Spearman +0.90, exact p = 0.005). This is close to a tautology: a group chosen 7% of the time cannot be correct more than about 21% of the time for its class. It restates the collapse rather than explaining it.

Seeds with the strongest collapse also have higher late reservoir-E rate (23.9 vs 20.7 Hz, perfect rank separation, p = 0.029, not Holm-protected **[A-mech]**). The same split shows nothing in HOMEO or FROZEN, so it is not a static wiring property.

**The collapsed class migrates.**
- In seed 0, class 0 is 0.92-1.0 and class 2 is 0.04-0.21 over trials 800-1800.
- From trial 4000 on, class 0 falls to 0.12-0.38 while class 2 sits at 1.0.
- Class 1 stays 0.54-1.0 throughout (from trial 200).
- Class-accuracy spread (max minus min, pooled) grows from 0.30 at trial 0 to 0.42 (trials 200-600) and 0.63 (5200-6000), up in 7/8 seeds (p = 0.0156 **[A-ex, POST]**).
- It is flat or small in SHUFFLED (0.29 -> 0.34) and HOMEO (0.23 -> 0.21).

### 6.2 What it learned, behaviourally: routing and presence, weaker 2-vs-1 discrimination

Each held-out pattern has one row with 2 active pixels, one with 1, and one empty. Recomputed from `exemplar_counts` and the held-out pixel patterns:

| arm | P(choice = 2-pixel row) | P(1-pixel row) | P(empty row) |
|---|---|---|---|
| oracle | 1 | 0 | 0 |
| LEARN | 0.645 +- 0.052 | 0.308 +- 0.037 | 0.047 +- 0.067 |
| HOMEO | 0.366 +- 0.047 | 0.331 +- 0.039 | 0.303 +- 0.055 |
| SHUFFLED | 0.333 +- 0.099 | 0.322 +- 0.058 | 0.345 +- 0.119 |
| FROZEN | 0.347 +- 0.047 | 0.351 +- 0.056 | 0.303 +- 0.085 |

LEARN almost never chooses the empty row (0.047 vs 0.303 for HOMEO, 8/8 seeds, p = 0.0078), so it learned routing / presence nearly completely. Among non-empty choices it picks the 2-pixel row only 0.677 +- 0.029 of the time (all 8 seeds above 0.5; 0.5 means no counting), so 2-versus-1 discrimination is weak. A perfect counter with a biased readout (Section 6.1) would also score below 1 here, so weak counting and class bias cannot be separated with the stored data.

A linear-probability fit gives an effective in-row advantage of 0.69 +- 0.09 of an oracle's **[A-mech]**. Spike-count decision noise (about 16 spikes per group per trial) then leaves 2-vs-1 discrimination near 0.68. This is a behavioural inference, not a weight measurement.

### 6.3 Errors follow the geometry

When LEARN is wrong it overwhelmingly answers with the class of the off-row pixel (the rival row that holds the third, single active pixel), not with the empty row.
- That is 443 of 511 end-sweep errors (86.7%), against a null of 51.3% when the rival role is shuffled within seed x class (Monte Carlo p < 5e-5, 20000 permutations **[A-ex]**).
- Per-seed shares are 0.94, 0.85, 0.79, 1.00, 0.96, 1.00, 0.96, 0.57.
- The published 600-trial run had 91.5% of 413 errors in the same direction.
- The three non-learning arms do not show it: FROZEN 53.7%, SHUFFLED 48.2%, HOMEO 52.1% (recomputed counts).

In every seed the least-chosen group is the weakest class. With balanced classes that is nearly tautological. The informative quantities are the off-row share above and the per-seed choice marginals: pooled end-sweep choice shares are 0.401 / 0.235 / 0.364, with group 1 strictly below 1/3 in 6/8 seeds (seed 0 exactly 1/3, seed 2 above; sign-flip p = 0.031, Holm-adjusted 0.094).

### 6.4 Which exemplars: the train split's association strengths

Within a class, accuracy follows the margin of a fixed per-pixel association vote counted on the 36 *training* exemplars. Vote = sum over active pixels of P(class | pixel on); margin = true-class vote minus best rival.

Over all 54 patterns every pixel is exactly 0.667 own-row, so all margin variation comes from the finite train/held-out split. P(own row | pixel on) on the training split is 0.73, 0.69, 0.64, 0.67, 0.67, 0.60, 0.82, 0.58, 0.62 for pixels 0-8.

Recomputed:
- The pooled within-class correlation between end-sweep accuracy and margin is r = +0.762 (18 exemplars; permutation p = 0.0005 **[A-ex]**).
- The per-seed mean is +0.483 (8/8 seeds positive, p = 0.0078).
- The four class-1 exemplars the console flagged (1:0, 1:3, 1:4, 1:5; pooled sweep accuracy 0.350, 0.350, 0.388, 0.350) are exactly those whose off-row pixel is 6, 6, 0, 1. Those pixels are strongly associated with their own (other) rows on the training split, pulling the answer toward the rival row.
- The two class-1 survivors (1:1, 1:2) have the weakest off pixels.
- Class 1 also has the thinnest margins (mean held-out margin 0.469 / 0.332 / 0.449 for classes 0 / 1 / 2).

The relation is learned, not wired in. Within-class r(margin, held-out exemplar accuracy) per seed is +0.067 at trial 0, +0.141 (trials 200-600), +0.299 (1000-2000) and +0.366 (5200-6000), and about 0 in SHUFFLED and HOMEO **[A-ex]**. This suggests the network partly fits the idiosyncratic pixel-class associations of this particular 36-exemplar training split rather than the rule, a generalisation problem on top of the class-bias problem. It is correlational: margins are tied to a handful of pixel identities.

### 6.5 Compared with 600 trials, and training exemplars

- **Flagged four vs the 600-trial run.** The flagged four class-1 exemplars fell from about 0.67 pooled (published 600-trial sweep: 0.69, 0.66, 0.76, 0.55) to about 0.36, but the paired change is not established at 8 seeds. Both of these are [POST], **[A-ex]**:
  - -0.306, p = 0.133 for the flagged four;
  - class 1 overall 0.723 -> 0.498, p = 0.164.
  - The other 14 exemplars change by -0.00. Balanced accuracy goes 0.713 -> 0.645 (p = 0.086).
- **Class-1 held-out sag is window-dependent** (both recomputed, both [POST]):
  - mean(3000-6000) minus mean(600-1200) is -0.160 in 8/8 seeds (p = 0.0078), while classes 0 and 2 move +0.001 and +0.023 with opposite signs across seeds;
  - mean(5200-6000) minus mean(400-1000) is -0.189 in 6/8 seeds (p = 0.0625).
  - Class 1's decline is suggestive but not settled.
- **Training exemplars share the failure.**
  - 4 of the 5 (seed, class) cells below 50% on held-out are also below 50% on training exemplars, and none is training-only.
  - r = 0.92 across the 24 (seed, class) cells **[A-ex]**.
  - This is consistent with under-fitting and class bias rather than memorisation.
- **Individual exemplars cannot be certified one by one.** With 8 seeds the minimum p is 0.0078, above the Holm threshold for 18 exemplars.

---

## 7. What this means for the project

**What the run supports.**
- Reward-modulated STDP with homeostasis and iSTDP learns the rowcount association above chance and holds it for 6000 trials. The effect is +0.30 to +0.32 over SHUFFLED, HOMEO and FROZEN in 8/8 seeds, with no collapse, no runaway, no silent trials and only transient saturation. This extends the stability evidence from 600 to 6000 trials and answers the pilot's worry that the effect drifts to chance.
- The reportable level is the plateau, 0.68 +- 0.07 pooled (final block 0.66). It is not the 0.729 of the 600-trial run, which sits on the early overshoot, and not the best seed (0.90). Per-seed plateaus run 0.60-0.80 (a post hoc split at a natural gap gives about 0.62 vs 0.75; 8 seeds are too few to call this bimodal).
- The network learned routing / presence (the empty row is avoided) but 2-vs-1 discrimination is weak, and its within-class errors correlate with the train split's pixel associations (r = +0.76 over 18 exemplars; correlational).

**What it does not support.**
- **Convergence.** 10x more trials gave no gain after about trial 1000, so running longer at the same settings is not an informative next step.
- **Any "recognition" reading of rowcount.** A fixed per-pixel association vote and naive Bayes score 1.000, and a reward-only 27-weight bandit reaches 0.99 greedy (0.71-0.97 sampled) by trial 600. The network reaches 0.66-0.72 on the same task. This is perceptron-level learning. A plain reward-only learner on the same 27 weights reaches higher accuracy, but it gets a direct per-weight gradient and its learning rate is arbitrary; at its slowest setting its sampled-policy accuracy at trial 600 (0.713) is about the network's.
- **A mechanistic claim that reservoir hyper-excitation, inhibitory collapse or the dopamine clamp causes the cap.** The diagnostics do not track accuracy within a seed, and nothing was manipulated. The one thing that does match accuracy is the class collapse, which restates the failure.

**What experiment it points to next.** The data narrow the suspects to the consolidation step and the dopamine map, and they say the current harness cannot see the readout.
1. *Harness fix first (cheap).* Store the pixel-by-group readout weights (27 pixel-group means, or the full pix->motor matrix) at every test block, plus the per-group choice shares of the held-out sweep. Without them every readout statement here is a behavioural inference.
2. *A factorial on the two LEARN-specific suspects, 8 seeds x 3000 trials.*
   - Cross consolidation lr constant 0.005 vs annealed to 0.001 after trial 1000 with the dopamine map clamped (current) vs unclamped / zero-mean.
   - The lr factor tests whether the cap is a step-noise floor: LEARN churn equals SHUFFLED churn and is 20x HOMEO.
   - The dopamine factor tests the potentiation-bias hypothesis and removes the reward-rate confound.
   - Add a SHUFFLED arm whose reward rate is matched to LEARN's 0.73.
   - That is about 40 sessions, roughly 3 h at 4 workers (scaled from this run's 37 min per 6000-trial session; not measured).
   - Pre-specify one primary outcome (mean balanced held-out accuracy of the blocks at trials 2000-3000, paired by seed) and a secondary class-collapse metric (least-chosen group's share).
   - If neither factor moves the plateau by more than about 0.03, the cap lies in the readout / decision stage (spike-count noise, weak counting, split-specific associations). The next lever is then the decoder or input code rather than plasticity tuning.

---

## 8. Caveats

- **n = 8 seeds, floor p = 0.0078.** A p of 0.031 means 6 of 8 seeds. Holm over more than 8 tests can never reject. Only two families were formed: the three LEARN-vs-reference comparisons, and small post hoc families. Everything outside [PRE] is post hoc and descriptive.
- **Single-block endpoints are noisy.** A block has 72 held-out presentations (SD about 0.054). The late within-seed block SD is 0.057. Because the 18 exemplars are fixed and many sit near 0 or 1, presentation noise is below the naive binomial 0.054 (about 0.043), leaving an excess of about 0.037: consistent with real weight / state wander, but not separated. The [PRE] 600-vs-6000 contrast is sensitive to block 6000 being low.
- **Per-seed peaks are upward-biased maxima.** The seed split {0,1,2,7} vs {3,4,5,6} was chosen after seeing the data at a natural gap.
- **Reference definitions.** FROZEN has 4 blocks per seed (per-seed values 0.219-0.424; seed 7 sits well below chance, a biased initial network) and is defined as the per-seed mean of those blocks. The pooled scalar gives the same p. Its reward statistics are start-up transients.
- **Protocol differences.** This run uses balanced deep-copy blocks with RNG restored. The published run and the pilot used legacy probes on the live network, which perturb STDP traces. Comparisons are therefore replicate-level. The exemplars-solved comparison assumes the same 10-rep sweep, which was not verified for the published run.
- **LEARN-vs-SHUFFLED is confounded** with reward rate and with the dopamine clamp's mean bias. "LEARN-specific" does not mean "information-specific".
- **No weights beyond per-projection summaries.** In-row : off-row weight ratios and their time course are unavailable. Readout structure is inferred from one end-of-session sweep.
- **Measurement semantics.** Stimulus-window rates are 30 ms-window batch averages. `rate_ema` is a 50 ms population EMA read at the end of the settle window. Weight statistics are batch-end snapshots. Online accuracy (live plastic network) and sweep / held-out accuracy (frozen copy) are not the same measurement, so only trends are compared.
- **Exemplar-level numbers are noisy.** There are 10 presentations per seed-exemplar in the end sweep, 4 in a block, and 1 for training exemplars. Association margins are computed on the train split and correlate with pixel position and pair identity, so the margin relation is not causal.

### Where the analysts disagreed, and what the raw data say

| issue | analyst A | analyst B | recomputed |
|---|---|---|---|
| Class-1 sag | trajectory: 8/8 seeds, p = 0.0078 (mean 3000-6000 minus 600-1200 = -0.160) | exemplars: p = 0.0625, Holm 0.19 (5200-6000 vs 400-1000) | both correct for their windows (-0.160, 8/8, p = 0.0078; -0.189, 6/8, p = 0.0625); window-dependent, so treated as suggestive [POST] |
| Is the weakest class inherited from the initial network? | mechanism: LEARN plateau-weakest class equals the FROZEN-weakest in 7/8 seeds (p = 0.0026) | exemplars: end-state worst class matches FROZEN-worst in only 4/8 (p = 0.26; class-accuracy r = 0.002) | both right. Plateau (1000-6000) 7/8, 3000-6000 8/8, last five blocks 5/8, last block and end sweep 4/8. Cell-level correlation with FROZEN class accuracy is +0.47 (plateau) vs +0.02 (last block) and +0.05 (end sweep). The initial bias shapes the time-averaged class profile weakly but does not fix which class is worst at a given moment (class weakness migrates, seed 0). The 8/8 for 3000-6000 is window-picked and should not be quoted as a test |
| `w_max` pinning | trajectory: none in these projections | mechanism: transient pile-up of resI->res | both right (different projections); transient in all arms, 0 late |
| Plateau vs sag | mechanism: flat from about 1000-1400 | trajectory: sag of 0.04-0.07 early | consistent: the sag is the 600-1200 window to the 1400-3000 window (-0.037, 7/8, p = 0.039), flat afterwards (-0.001) |
| Reservoir rise timing | trajectory: 600-3000 | mechanism: mostly by 500-1000, settled 1000-2000 | consistent: 19.7 Hz at trial 600 vs 22.3 Hz late (88% done), coarse resolution |

---

**Files.** `docs/rowcount_long/REPORT.md` (this report), `docs/rowcount_long/make_report_figs.py`, `docs/rowcount_long/figs/report_trajectory.png`, `docs/rowcount_long/figs/report_mechanism.png`.