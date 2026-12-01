# Supervised-pair test: summary

**Status (2026-12-01).** Complete. T2, seeds 0–7. 24 runs, 2026-11-30 19:35:42 to 2026-12-01
02:00:06 (wall time 23 064 s).

**Registration.**
- You approved `PLAN.md` as drafted, with no changes.
- `CRITERIA.md` was committed (`db07511`) before any main-seed run. The only runs before it
  were the seed-100 pilots (`pilot/*.json`).
- `fit.py`, `make_figs.py` and `tables.py` were committed (`7ca8d9e`) before any result
  existed.
  - After seeing the figures I changed only their layout. The endpoint figure's title now wraps
    onto two lines, and the "chance" label moved into the caption because it covered a data
    point.

**Sources.** Every number comes from these files:
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `runtime.csv`, `window.csv`;
- `tables.py`, which prints the tables below from `stats.json` and `runs/*.json`;
- `log_main.txt` for wall times.

**Conventions.** Anything not in `CRITERIA.md` is labelled **post hoc**. ± is the sample SD
over seeds 0–7 (ddof = 1). For a contrast it is the SD of the per-seed difference.

## Answer up front

**Balanced, correctly aimed credit gave the best result any version of the rule has reached
on T2: S1 0.628 ± 0.086, against 0.528 for G1 and 0.403 for the paper rule. But it is still
0.219 below the local perceptron (0.848). It stops improving after about 2000 trials, and none
of the registered verdicts is met.**

- **No saturation this time.** The design kept credit balanced, as intended.
  - On error trials in the last 1000, the wrong group's drive fell by 1.743 per trial and the
    target's rose by 1.814.
  - Nothing changed on correct trials.
  - The most any S1 run had at w_max was 14.8% of excitatory R→M entries and 25.0% of
    inhibitory ones. The limit was 25%, so one seed sat exactly on it (seed 4, inhibitory).
- **The validity check failed.** The shuffled-label control S3 scored 0.500 on seed 5, above
  the registered limit of 0.483. Under the criteria, "rescues", "the firing is what helps" and
  "closes the gap" are therefore **not interpreted**.
  - Post hoc: seed 5's starting network already scored 0.522. S3 lowered it to 0.500.
  - Across seeds S3 did not learn: its mean is 0.353, and S3 − O_start = −0.028 ± 0.093.
  - The failure comes from a high starting point, not from shuffled labels being learnable.
    The criterion still stands as registered.
- **The numbers behind the uninterpreted verdicts:**
  - S1 beat G1 by +0.100 ± 0.075, positive in 7 of 8 seeds. That is under the 2·SD bar of
    0.149, so "rescues" would not have been met even with a valid control.
  - S1 beat the sham S2 by +0.169 ± 0.053, positive in 8 of 8 seeds. That clears the 2·SD bar
    of 0.106. This is the contrast the validity failure leaves uninterpreted.

| verdict (registered) | result |
|---|---|
| The supervised pair rescues the gated rule | **not met**, and not interpreted (validity failed). S1 − G1 = +0.100 ± 0.075 (7/8; 2·SD = 0.149). S1 − S3 = +0.275 ± 0.078 (8/8; 2·SD = 0.156) |
| The firing is what helps | **not interpreted** (validity failed). S1 − S2 = +0.169 ± 0.053 (8/8; 2·SD = 0.106) would have passed |
| Closes the gap to O3r | **not met**, and not interpreted. "Rescues" fails, and \|S1 − O3r\| = 0.219 (S1 below O3r in 8/8) |
| No collapse (S1) | **met.** 8 of 8 seeds (S2: 8 of 8; S3: 8 of 8; C1 for reference: 1 of 8) |

**Against the plan's four outcomes,** the result looks most like "G1 < S1 < O3r". Correct
credit helps, but something else in the rule limits it. The verdict that would have said so
failed its bar, so that reading is descriptive, not a registered result.

## Integrity

| check (registered) | result |
|---|---|
| Masking | **pass.** Max \|ΔW\| outside R→M = 0.0 in all 24 runs; R→M changed (smallest max change 1.865). Starting scores match O_start |
| Manipulation, S1 | **pass.** Target spikes per window over the errors among trials 5000–5999: 96.7–100.6 in 8/8 seeds (threshold 19.6). Rivals fired 0 spikes |
| Manipulation, S2 | **pass.** 0.0 motor spikes per window in every seed |
| No saturation, S1 | **pass.** Largest fractions at w_max: excitatory 0.148, inhibitory 0.250 (limit 0.25; seed 4 sits exactly on it) |
| Validity, S3 | **fail.** Mean 0.353 (within 0.05 of chance: pass), but seed 5 = 0.500 > 0.483 |

Silent trials: 0 in training, 0 at the endpoint.

## Endpoint accuracy (180 held-out trials, deterministic WTA; chance 0.333)

![endpoint](fig_endpoint.png)

| condition | mean ± SD | min | max |
|---|---|---|---|
| S1 | 0.628 ± 0.086 | 0.539 | 0.789 |
| S2 | 0.459 ± 0.075 | 0.378 | 0.600 |
| S3 | 0.353 ± 0.079 | 0.239 | 0.500 |
| G1 | 0.528 ± 0.094 | 0.333 | 0.650 |
| O1r | 0.403 ± 0.053 | 0.333 | 0.517 |
| O3r | 0.848 ± 0.073 | 0.711 | 0.933 |
| C1 | 0.357 ± 0.067 | 0.278 | 0.483 |
| O_start | 0.382 ± 0.097 | 0.239 | 0.522 |

| seed | O_start | S1 | S2 | S3 | G1 | O1r | O3r | C1 | S1 − G1 | S1 − S3 | S1 − S2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.333 | 0.633 | 0.422 | 0.394 | 0.544 | 0.394 | 0.828 | 0.383 | +0.089 | +0.239 | +0.211 |
| 1 | 0.506 | 0.633 | 0.439 | 0.367 | 0.511 | 0.422 | 0.789 | 0.278 | +0.122 | +0.267 | +0.194 |
| 2 | 0.339 | 0.622 | 0.489 | 0.383 | 0.522 | 0.372 | 0.894 | 0.328 | +0.100 | +0.239 | +0.133 |
| 3 | 0.311 | 0.539 | 0.417 | 0.278 | 0.594 | 0.394 | 0.917 | 0.350 | -0.056 | +0.261 | +0.122 |
| 4 | 0.389 | 0.789 | 0.528 | 0.344 | 0.650 | 0.400 | 0.867 | 0.294 | +0.139 | +0.444 | +0.261 |
| 5 | 0.522 | 0.706 | 0.600 | 0.500 | 0.578 | 0.517 | 0.933 | 0.483 | +0.128 | +0.206 | +0.106 |
| 6 | 0.417 | 0.567 | 0.378 | 0.239 | 0.494 | 0.333 | 0.844 | 0.411 | +0.072 | +0.328 | +0.189 |
| 7 | 0.239 | 0.539 | 0.400 | 0.322 | 0.333 | 0.389 | 0.711 | 0.328 | +0.206 | +0.217 | +0.139 |

**Reported contrasts (registered as reported, not verdicts):**

| contrast | mean ± SD | d > 0 | d < 0 |
|---|---|---|---|
| S1 − O3r | -0.219 ± 0.091 | 0/8 | 8/8 |
| S2 − G1 | -0.069 ± 0.083 | 2/8 | 6/8 |
| S1 − C1 | +0.272 ± 0.110 | 8/8 | 0/8 |
| S1 − O1r | +0.226 ± 0.077 | 8/8 | 0/8 |
| S1 − O_start | +0.247 ± 0.091 | 8/8 | 0/8 |
| S2 − O_start | +0.077 ± 0.086 | 6/8 | 2/8 |
| S3 − O_start | -0.028 ± 0.093 | 3/8 | 5/8 |
| G1 − O_start | +0.147 ± 0.102 | 8/8 | 0/8 |
| O3r − O_start | +0.466 ± 0.097 | 8/8 | 0/8 |

S3 seeds below chance: 3, 6 and 7.

## Learning curves

![curves](fig_curves.png)

- **S1 learns early, then stops.** Its mean balanced-block accuracy is 0.351 at trial 0, 0.531
  at 600, 0.589 at 1200 and 0.622 at 1800. From then to trial 6000 every block mean lies
  between 0.602 and 0.656, and the last is 0.634. These figures are mean-over-seeds block
  accuracies from `curves.csv`.
- **The error rate stops falling too.** S1 averaged 444 errors in its first 1000 trials. In
  every later 1000-trial block it averaged 326–344.
- **S2 (sham) learns part of the way.** From trial 1800 on its block means lie between 0.439
  and 0.524, with the peak at trial 3200. The last is 0.457.
- **S3 stays near chance.** Every block mean lies between 0.323 and 0.417.

| condition | 0–999 | 1000–1999 | 2000–2999 | 3000–3999 | 4000–4999 | 5000–5999 | total |
|---|---|---|---|---|---|---|---|
| S1 | 444 [349, 580] | 344 [251, 478] | 335 [213, 459] | 326 [213, 445] | 341 [230, 489] | 344 [218, 482] | 2134 [1495, 2933] |
| S2 | 614 [516, 729] | 557 [469, 755] | 524 [425, 671] | 514 [376, 666] | 520 [375, 665] | 535 [377, 641] | 3263 [2596, 4127] |
| S3 | 663 [657, 674] | 664 [645, 686] | 661 [631, 683] | 654 [621, 668] | 669 [651, 696] | 656 [631, 670] | 3968 [3879, 4023] |

Error trials per 1000-trial block: mean over seeds, with [min, max].

## Window and credit bookkeeping (reported, not verdicts)

**The credit was balanced.** In the last 1000 trials, the drive change per trial
(Σ ΔW from E presynaptic neurons − Σ ΔW from I presynaptic neurons, mean over seeds) was:

| condition | trials | onto | W phase | T phase | rest | next presentation | total |
|---|---|---|---|---|---|---|---|
| S1 | error | chosen (wrong) group | -1.743 | +0.000 | +0.000 | +0.000 | -1.743 |
| S1 | error | target group | +0.000 | +1.814 | +0.000 | +0.000 | +1.814 |
| S1 | correct | chosen (right) group | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| S2 | error | chosen (wrong) group | -0.602 | +0.000 | +0.000 | +0.000 | -0.602 |
| S2 | error | target group | +0.000 | +0.605 | +0.000 | +0.000 | +0.605 |
| S2 | correct | chosen (right) group | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| S3 | error | chosen (wrong) group | -2.046 | +0.000 | +0.000 | +0.000 | -2.046 |
| S3 | error | target group | +0.000 | +2.060 | +0.000 | +0.000 | +2.060 |
| S3 | correct | chosen (right) group | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |

- **Every change landed in its own phase.** Nothing changed during the rest steps, during the
  next presentation, or on correct trials. That removes the spill-over that blurred G1's credit.
- **Making the target fire triples the update.** With the target firing (S1), each error moves
  about 3× as much drive as the sham (S2), where the target is silent.
  - This shows in the eligibility (last 1000 trials, mean over seeds): onto the target at the
    window start → end, S1 3.91 → 5.87 and S2 1.98 → 1.79. Onto the wrong group at the W start,
    S1 6.02 and S2 3.16.
- **The weights grew on both sides but did not saturate.** The mean R→M weight went from start
  to end as follows:

  | condition | from E neurons | from I neurons |
  |---|---|---|
  | S1 | 0.100 → 0.774 | 0.804 → 1.101 |
  | S2 | 0.100 → 0.183 | 0.804 → 0.505 |
  | S3 | 0.100 → 1.157 | 0.804 → 1.455 |

  The net drive stays balanced, but S1 and S3 build up weight on both sides.

**Fractions of R→M entries at the bounds at the end (E / I presynaptic):**

| seed | S1 at w_max | S1 at w_min | S2 at w_max | S2 at w_min | S3 at w_max | S3 at w_min |
|---|---|---|---|---|---|---|
| 0 | 0.034 / 0.064 | 0.106 / 0.106 | 0.003 / 0.021 | 0.268 / 0.199 | 0.018 / 0.085 | 0.111 / 0.035 |
| 1 | 0.014 / 0.020 | 0.014 / 0.020 | 0.000 / 0.020 | 0.310 / 0.375 | 0.064 / 0.086 | 0.055 / 0.171 |
| 2 | 0.063 / 0.110 | 0.080 / 0.123 | 0.002 / 0.000 | 0.173 / 0.136 | 0.023 / 0.084 | 0.016 / 0.000 |
| 3 | 0.076 / 0.169 | 0.065 / 0.162 | 0.000 / 0.000 | 0.328 / 0.221 | 0.041 / 0.110 | 0.035 / 0.026 |
| 4 | 0.148 / 0.250 | 0.111 / 0.162 | 0.005 / 0.014 | 0.223 / 0.264 | 0.026 / 0.034 | 0.005 / 0.020 |
| 5 | 0.047 / 0.085 | 0.101 / 0.085 | 0.005 / 0.007 | 0.154 / 0.078 | 0.074 / 0.131 | 0.023 / 0.026 |
| 6 | 0.072 / 0.118 | 0.043 / 0.031 | 0.000 / 0.000 | 0.096 / 0.019 | 0.104 / 0.236 | 0.048 / 0.025 |
| 7 | 0.054 / 0.071 | 0.054 / 0.091 | 0.000 / 0.000 | 0.121 / 0.091 | 0.014 / 0.052 | 0.022 / 0.071 |

**Window, last 1000 trials (means over seeds):**

| condition | target spikes / window | rival spikes | reservoir spikes |
|---|---|---|---|
| S1 | 98.3 | 0.0 | 70.9 |
| S2 | 0.0 | 0.0 | 31.2 |
| S3 | 100.9 | 0.0 | 73.0 |

**No carry-over toward the target.** After an error, the next decision went to that trial's
target less often than after a correct trial: S1 0.263 vs 0.330, S2 0.326 vs 0.338, S3 0.242 vs
0.353. The window does not push the next trial's decision toward the group it just drove.

**Winners in the last 1000 trials (g0 / g1 / g2), deterministic WTA:**

| seed | S1 | S2 | S3 | C1 (ref) |
|---|---|---|---|---|
| 0 | 323 / 350 / 327 | 291 / 452 / 257 | 334 / 340 / 326 | 942 / 58 / 0 |
| 1 | 356 / 345 / 299 | 366 / 390 / 244 | 357 / 352 / 291 | 0 / 163 / 837 |
| 2 | 353 / 320 / 327 | 294 / 287 / 419 | 313 / 349 / 338 | 0 / 6 / 994 |
| 3 | 371 / 311 / 318 | 317 / 296 / 387 | 390 / 335 / 275 | 955 / 19 / 26 |
| 4 | 379 / 312 / 309 | 399 / 319 / 282 | 382 / 307 / 311 | 727 / 95 / 178 |
| 5 | 361 / 330 / 309 | 423 / 300 / 277 | 380 / 278 / 342 | 212 / 438 / 350 |
| 6 | 306 / 364 / 330 | 267 / 438 / 295 | 347 / 352 / 301 | 0 / 881 / 119 |
| 7 | 353 / 297 / 350 | 449 / 222 / 329 | 359 / 311 / 330 | 490 / 5 / 505 |

## What this leaves open (not tested; for your decision)

- **Why S1 stops at about 0.63.** The credit is now balanced, aimed at the right groups, and
  confined to its phases, yet the error rate is flat from trial 1000 on. The plan named one
  candidate, which this test did not isolate: the rule's eligibility is tagged by activity
  after the WTA decision, while O3 learns from the stimulus-window activity directly.
- **Whether the firing is what helps.** S1 − S2 cleared its bar in 8 of 8 seeds. The control
  that would let it count failed on one seed that started high. Answering this properly needs a
  new registered test. Changing this one's criterion now would be post hoc.

## Runtime

- **Wall time** was 23 064 s (6.4 h) on the CPU with 8 workers. The plan estimated 4–5 h from
  the pilots.
  - The second-round S3 jobs took 8 201–8 592 s, against about 7 450 s in the first round.
  - From 00:56 another session's Python process (`eq_detect.py`) shared the CPU. It may have
    slowed the last jobs slightly.

| condition | training time, mean [min, max] | per training trial | error fraction |
|---|---|---|---|
| S1 | 6 212 s [5 810, 7 000] | 874.8 ms | 0.356 |
| S2 | 7 207 s [6 881, 7 612] | 1 044.9 ms | 0.544 |
| S3 | 7 856 s [6 729, 8 592] | 1 153.4 ms | 0.661 |

- Error trials are 690 steps and correct trials 240, so a condition with more errors runs
  longer. S2 took 1.164× as long as S1, and S3 1.270×.
- For reference, G1 trained in 3 227 s on average and C1 in 5 776 s.

## Surprises, caveats and bugs

- **Validity failed on one seed** (above). The registered rule compares S3 with chance, not
  with each seed's starting network. Seed 5 starts at 0.522, so it can fail the check without
  learning anything.
- **The saturation check passed at its limit.** S1 seed 4's inhibitory fraction at w_max is
  exactly 0.250, equal to the limit.
- **A documentation mismatch, checked post hoc.** `CRITERIA.md` takes S3's targets from G4's
  permutation, while pre-run check 5 compares them with G6's. I confirmed that G4's and G6's
  reward-target sequences are identical for seed 0. I did not check the other seeds; both come
  from `default_rng([seed, 999]).permutation`.
- **No bugs were found in the run.** All 24 jobs exited cleanly (rc 0).

## Files

- `PLAN.md`, `CRITERIA.md`: the approved plan and the registered criteria.
- `supervised_pair.py`: PairLoop and the conditions. `run.py`, `run_main.py`: the run driver.
  `test_supervised_pair.py`: the pre-run checks.
- `pilot.py` → `pilot/*.json`: the seed-100 pilots. `carryover.json`: pre-run check 6.
- `runs/T2_{S1,S2,S3}_s{0..7}.json`: per-run results. `log_main.txt`: the run log.
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `runtime.csv`, `window.csv`. `make_figs.py` →
  `fig_endpoint.png`, `fig_curves.png`. `tables.py`: the tables above.
