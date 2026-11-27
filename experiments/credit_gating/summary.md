# Credit-gating test: summary

**Status (2026-11-27, 07:00).**
- **T2 (primary) is complete:** 40 runs, 01:55–06:37.
- **T1 (secondary) is running.** It started at 06:37; its section will be added when it finishes.

**Registration.**
- The design is in `PLAN.md`. You delegated the decisions, so you did not review it; §7 lists
  the decisions I took.
- The criteria are in `CRITERIA.md`, committed (`56854f5`) before any code ran.

**Sources.** Every number comes from `results.csv`, `stats.json` and `curves.csv` (written by
`fit.py` from `runs/*.json`) or from `runtime.csv`. Figures: `fig_endpoint.png` and
`fig_curves.png`.

**Conventions.**
- Anything not in `CRITERIA.md` is labelled **post hoc**.
- ± is the sample SD across seeds 0–7 (ddof = 1). For contrasts it is the SD of the per-seed
  difference.

## Answer up front (T2 row-count)

**Q1. Is the paper's learning mostly in the pixel → motor pathway? Rejected by the registered
rule.**
- With the paper's rule acting on P→M alone, P1 = 0.510 ± 0.090.
  - That is above R→M alone: O1r = 0.403 ± 0.053, so P1 − O1r = +0.107 ± 0.094, positive in
    7 of 8 seeds.
  - It does not clear 2·SD = 0.188, the rule's bar.
- P1 is also 0.142 short of D′ = 0.652, the paper's rule on all pathways.
  - D′ − P1 = +0.142 ± 0.112, 7 of 8 (post hoc).
- **What it means.** Neither motor pathway learning alone reproduces the paper's 0.65. P→M
  carries a little more than R→M does, but most of what the paper's rule achieved needs both
  pathways together, or their interaction. The output-stage inference that "most of it is in
  P→M" does not hold.

**Q2. Does winner-gated eligibility let a scalar reward train R→M? Not interpretable by the
registered rule, and it would fail the bar anyway.**
- **G1 = 0.528 ± 0.094.**
- **The control fails its validity check.** G2's mean is fine (0.360, within 0.333 ± 0.05), but
  seed 1 reaches 0.494, above the 0.483 ceiling. By `CRITERIA.md`, G1 is therefore **not
  interpreted** on T2.
  - Post hoc: seed 1's own starting network already scores 0.506, and its G2 run ends 0.011
    *below* that. This looks like a high-starting seed rather than leakage, but the registered
    rule does not make that distinction.
- **Even read descriptively,** "gating helps" is not met. G1 − O1r = +0.126 ± 0.094, positive in
  7 of 8 seeds, but under the 2·SD bar of 0.188.
- **Gating is far from closing the gap:** |G1 − O3r| = 0.319, and O3r beats G1 in 8 of 8 seeds.
- **What gating does do (post hoc)** is move the scalar-reward rule off its starting point.
  G1 − O_start = +0.147 ± 0.102 (8 of 8), against +0.021 ± 0.080 (5 of 8) for O1r. Some seeds
  then lock onto one motor group (see "Surprises" 1).

**The reruns reproduce the output-stage result.** O3r − O1r = +0.445 ± 0.075 (8 of 8), against
+0.444 ± 0.068 before. The noise-RNG bug moved the means by less than 0.01 (rerun section).

## Results (T2, D's held-out trials: 18 exemplars × 10; chance 0.333; no silent trials in any run)

| condition | mean ± SD | range |
|---|---|---|
| **P1** paper rule, P→M only (R→M at trial-0) | **0.510 ± 0.090** | 0.422–0.694 |
| **O1r** paper rule, R→M only (rerun with the RNG fix) | **0.403 ± 0.053** | 0.333–0.517 |
| **O3r** local perceptron η 3e-3, R→M only (rerun) | **0.848 ± 0.073** | 0.711–0.933 |
| **G1** paper rule + winner-gated consolidation, R→M only | **0.528 ± 0.094** | 0.333–0.650 |
| **G2** G1 with the reward scored against a random class | **0.360 ± 0.065** | 0.272–0.494 |
| *references reused from the output-stage test* | | |
| D′: the trained network (the paper's rule on all pathways) | 0.652 ± 0.052 | 0.578–0.733 |
| O_start: the shared starting network | 0.382 ± 0.097 | 0.239–0.522 |
| old O1 (before the RNG fix) | 0.410 ± 0.054 | 0.339–0.506 |
| old O3 (before the RNG fix) | 0.853 ± 0.071 | 0.711–0.939 |

**Per seed**

| seed | P1 | O1r | O3r | G1 | G2 | D′ | O_start | P1 − O1r | G1 − O1r |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.578 | 0.394 | 0.828 | 0.544 | 0.272 | 0.656 | 0.333 | +0.183 | +0.150 |
| 1 | 0.694 | 0.422 | 0.789 | 0.511 | 0.494 | 0.600 | 0.506 | +0.272 | +0.089 |
| 2 | 0.428 | 0.372 | 0.894 | 0.522 | 0.344 | 0.644 | 0.339 | +0.056 | +0.150 |
| 3 | 0.422 | 0.394 | 0.917 | 0.594 | 0.311 | 0.628 | 0.311 | +0.028 | +0.200 |
| 4 | 0.456 | 0.400 | 0.867 | 0.650 | 0.367 | 0.667 | 0.389 | +0.056 | +0.250 |
| 5 | 0.511 | 0.517 | 0.933 | 0.578 | 0.383 | 0.733 | 0.522 | −0.006 | +0.061 |
| 6 | 0.506 | 0.333 | 0.844 | 0.494 | 0.333 | 0.711 | 0.417 | +0.172 | +0.161 |
| 7 | 0.483 | 0.389 | 0.711 | 0.333 | 0.372 | 0.578 | 0.239 | +0.094 | −0.056 |

![endpoint](fig_endpoint.png)

![curves](fig_curves.png)

## Verdict per `CRITERIA.md` (T2)

**Integrity**

| check | result |
|---|---|
| Masking: max \|ΔW\| outside the learning pathway | **pass.** Exactly 0 in all 40 runs. The learning pathway changed in every run (the smallest max \|ΔW\| is 0.41) |
| G2 validity: mean within 0.333 ± 0.05 **and** no seed > 0.483 | **fail.** The mean of 0.360 passes; seed 1 at 0.494 fails |

**Verdicts**

| question | rule | quantity | result |
|---|---|---|---|
| Q1 | confirmed: \|P1 − D′\| ≤ 0.05 and P1 − O1r > 2·SD, ≥ 7/8 | gap 0.142; +0.107 vs 2·SD 0.188, 7/8 | not met |
| Q1 | rejected: mean(P1 − O1r) ≤ 2·SD | 0.107 ≤ 0.188 | **REJECTED** |
| Q2 | gating helps: G1 − O1r > 2·SD, ≥ 7/8 | +0.126 vs 2·SD 0.188, 7/8 | **not interpreted** (G2 invalid); not met in any case |
| Q2 | gating closes the gap: also \|G1 − O3r\| ≤ 0.05 | 0.319 | not met |

## Rerun check (descriptive): how much did the noise-RNG bug matter on T2?

| seed | O1 old | O1r | same decisions | O3 old | O3r | same decisions |
|---|---|---|---|---|---|---|
| 0 | 0.417 | 0.394 | 137/180 | 0.811 | 0.828 | 165/180 |
| 1 | 0.422 | 0.422 | 145/180 | 0.839 | 0.789 | 142/180 |
| 2 | 0.367 | 0.372 | 119/180 | 0.878 | 0.894 | 155/180 |
| 3 | 0.450 | 0.394 | 127/180 | 0.900 | 0.917 | 167/180 |
| 4 | 0.417 | 0.400 | 126/180 | 0.844 | 0.867 | 158/180 |
| 5 | 0.506 | 0.517 | 125/180 | 0.939 | 0.933 | 169/180 |
| 6 | 0.339 | 0.333 | 177/180 | 0.906 | 0.844 | 157/180 |
| 7 | 0.361 | 0.389 | 132/180 | 0.711 | 0.711 | 144/180 |

- **Means.** O1r − O1 = −0.007 ± 0.025 and O3r − O3 = −0.006 ± 0.032.
- **The bug is a per-seed noise source of a few hundredths:** the largest single shifts are
  −0.056 (O1, seed 3) and −0.061 (O3, seed 6). It changes no output-stage verdict.
- **No run is bit-identical, as expected:** the old T2 runs had unseeded training noise.
- **The fix holds on T2.** The trial-0 balanced block is now identical in all five conditions
  (0.351, mean of 8 seeds). Before, it was 0.342, 0.368, 0.368 and 0.332.
- **O_start** recorded by each run here equals the output-stage O_start in all 40 runs.

## Post hoc observations (descriptive; not registered)

1. **Learning curves** (balanced block, mean of 8 seeds):

   | trial | 0 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 |
   |---|---|---|---|---|---|---|---|
   | P1 | 0.351 | 0.557 | 0.507 | 0.514 | 0.503 | 0.552 | 0.526 |
   | O1r | 0.351 | 0.436 | 0.418 | 0.410 | 0.401 | 0.422 | 0.406 |
   | O3r | 0.351 | 0.693 | 0.738 | 0.797 | 0.842 | 0.863 | 0.851 |
   | G1 | 0.351 | 0.543 | 0.530 | 0.571 | 0.517 | 0.530 | 0.526 |
   | G2 | 0.351 | 0.337 | 0.384 | 0.377 | 0.366 | 0.354 | 0.359 |

   - **P1 and G1 both plateau within about 1000 trials,** at about 0.53, and gain nothing after.
   - **O3r keeps rising to about 5000 trials.**
   - **P1 and G1 are indistinguishable** at the endpoint: P1 − G1 = −0.019 ± 0.139, 4 of 8 seeds.
2. **Against controls:**
   - G1 − G2 = +0.169 ± 0.122, 7 of 8.
   - O1r − G2 = +0.043 ± 0.068, 6 of 8.
3. **Starting points:** G1 − O_start = +0.147 ± 0.102 (8 of 8), P1 − O_start = +0.128 ± 0.090
   (7 of 8) and O1r − O_start = +0.021 ± 0.080 (5 of 8).

## Surprises and bugs

1. **Under winner gating, some seeds stop choosing one motor group.** Training-trial winner
   counts (out of 6000) per group:

   | seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
   |---|---|---|---|---|---|---|---|---|
   | G1 | 65/3830/2105 | 112/3385/2503 | 3291/2599/110 | 2731/157/3112 | 2251/1940/1809 | 1807/1879/2314 | 249/2845/2906 | 51/29/5920 |

   - **Six of 8 seeds** (0, 1, 2, 3, 6, 7) have a group that wins fewer than 5% of trials
     (300 of 6000).
   - **Seed 7 is the extreme.** Group 2 wins 98.7% of trials, and the endpoint is exactly chance
     (0.333).
   - **A plausible mechanism** (an inference, not tested): a gated rule only ever updates the
     group that wins. A group whose synapses are depressed after wrong wins stops winning, and
     after that nothing can potentiate it again. AGREL avoids this with stochastic action
     selection (exploration). The WTA here is nearly deterministic.
   - **This bears on Q2.** The test measured gating on a deterministic WTA. A gated rule with
     exploration is untested.
2. **The G2 validity failure comes from one high-starting seed** (Answer, Q2).
   - The output-stage O5 on the same seed scored 0.444, also the highest of its condition.
   - The bar "no seed above chance + 0.15" does not account for a seed whose starting network is
     already 0.17 above chance.
3. **The runs were faster than in the output-stage test.** T2 training took 3227–3322 s per
   condition (mean over seeds), against 5557–6292 s there. Same code path, CPU, 8 workers. I
   don't know why: possibly other load on the machine during the earlier runs. This does not
   affect results; runs are seeded.
4. **My earlier time estimate was wrong.** I said T2 would end around 05:35; it ended at 06:37
   (5 batches of about 56 min).
5. **The fix commit.** The seeding fix is `2f36e05`; `6557a3c` is the branch tip (PLAN §7.7).

## Runtime (CPU, 8 workers, N = 150)

T2 wall time 16 896 s (01:55–06:37). Per condition, mean over seeds, seconds:

| condition | setup | train (6000 trials + 31 blocks) | endpoint |
|---|---|---|---|
| G1 | 40 | 3227 | 39 |
| P1 | 40 | 3307 | 40 |
| O1r | 40 | 3275 | 40 |
| G2 | 40 | 3309 | 40 |
| O3r | 40 | 3322 | 34 |

## T1 XOR (secondary)

Running; added when complete.
