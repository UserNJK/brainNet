# Corrective-credit test: summary

**Status (2026-11-29).** Complete. T2, seeds 0–7. 24 runs, 01:00–05:57 (wall time 17 772 s).

**Registration.**
- You approved `PLAN.md` as drafted. Its §9 lists the ten design choices.
- `CRITERIA.md` was committed (`6976c54`) before any code ran.
- Pre-run check 6 found that the registered window carried over into the next decision.
  You approved **Amendment 1** (`PLAN.md`, end) before any training run, and `CRITERIA.md`'s
  conditions paragraph was amended (`460daff`):
  - the window's rivals get −8 instead of −24;
  - error trials get 240 rest steps.
- `fit.py`, `make_figs.py` and `tables.py` were committed (`0958871`) before any result existed.

**Sources.** Every number comes from these files:
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `window.csv`;
- `tables.py`, which prints the tables from `stats.json` and `runs/*.json`;
- the post hoc `posthoc_saturation.py` → `posthoc_saturation.json` (written after the results;
  not registered);
- the pre-run measurements `carryover.json` and `carryover_variants.json`.

**Conventions.** Anything not in `CRITERIA.md` is labelled **post hoc**. ± is the sample SD
over seeds 0–7 (ddof = 1). For a contrast it is the SD of the per-seed difference.

## Answer up front

**This run does not answer its question. The teacher signal, as designed, drove every
reservoir→motor weight to its upper bound, in every condition, within the first 500–2000
trials. After that the three conditions are the same network, and they sit at chance.**

- **All three conditions end at chance:** C1 (corrective window) **0.357 ± 0.067**, C2 (sham)
  0.350 ± 0.071, C3 (shuffled labels) 0.367 ± 0.068. G1, the base without any window, reached
  0.528.
- **No verdict is met.** The manipulation check and the validity check both passed, so by the
  criteria the verdicts are interpreted. But they say nothing about credit assignment, because
  of the saturation below.

| verdict (registered) | result |
|---|---|
| Corrective credit rescues the gated rule | **not met.** C1 − G1 = −0.172 ± 0.110 (0/8 seeds positive). C1 − C3 = −0.010 ± 0.014 (1/8) |
| The firing is what helps | **not met.** C1 − C2 = +0.007 ± 0.012 (5/8; 2·SD = 0.024) |
| Closes the gap to O3r | **not met.** "Rescues" fails, and \|C1 − O3r\| = 0.491 |
| No collapse (C1) | **not met.** 1 of 8 seeds (C2: 2 of 8; C3: 1 of 8) |

**What happened (post hoc, `posthoc_saturation.py`).**
- **Every synapse hit the ceiling.** In all 72 group × run cases, the logged drive change onto
  the group reached 99% of the value it has when every R→M weight onto that group, from
  excitatory and inhibitory neurons alike, sits at w_max = 2.0.
  - C1 got there at a median of trial 754 (range 411–1939), C3 at trial 490, C2 at trial 1914.
  - In the chosen-fires runs, by contrast, only 6–8% of these weights ended at w_max.
- **The conditions became one network.** Once saturated, R→M carries no class information,
  and C1, C2 and C3 make almost the same decisions on every seed. Seed 0's winners in the last
  1000 trials: C1 942 / 58 / 0, C2 942 / 58 / 0, C3 945 / 55 / 0.
- **The cause is the teacher dopamine.**
  - The rule's own reward signal stays balanced: the dopamine set at the decision averages
    +0.004 above baseline, because the EMA tracks the outcomes.
  - The teacher signal adds about +1.33 above baseline on the 65% of trials that are errors.
  - It is held on the target's gate for 450 steps, until the next decision: the window, the
    trailing and rest steps, and the next presentation.
  - Eligibility is mostly positive, so a net-positive signal potentiates everything until it
    hits the bound.
  - This follows from the approved choice §9.3 ("teacher dopamine = 1 + 2·(1 − EMA), with the
    EMA not updated"). I did not foresee it.
- **It learned briefly before it saturated.** At trial 200, C1 was at 0.451 and C2 at 0.415,
  close to G1's 0.438, while C3 stayed at 0.361. By trial 800, when most of C1's weights were
  at the bound, it was back at 0.349. The corrective signal carried label information while
  the weights could still move, but it learned no faster than G1.

**So the question is still open:** does the three-factor rule learn if credit is aimed at the
correct group? A rerun needs a teacher signal that does not shift the rule's reward balance
(see *What would make this a real test*).

## Integrity

| check | result |
|---|---|
| Masking: max \|ΔW\| outside R→M | **0.0** in all 24 runs. R→M changed in every run (smallest max \|ΔW\| on R→M: 1.93) |
| Start network = output-stage O_start | yes, every seed |
| Silent trials | 0 in training, 0 at the endpoint |
| Manipulation, C1 (target ≥ 19.6 in ≥ 7/8) | **pass, 8/8.** 97.2–105.1 spikes per window. Rivals 0.1–2.7 |
| Manipulation, C2 (motor ≤ 1 in every seed) | **pass.** 0.00–0.05 per window |
| Validity, C3 | **pass.** Mean 0.367 (+0.033 from chance); max 0.478 (seed 5; limit 0.483). Seeds below chance: 1, 2, 4 |

The C3 max of 0.478 is close to the limit. Seed 5 scores 0.478–0.489 in all three conditions,
so it reflects that seed's saturated network, not the labels.

## Endpoint accuracy (180 held-out trials, deterministic WTA; chance 0.333)

![endpoint](fig_endpoint.png)

| condition | mean ± SD | min | max |
|---|---|---|---|
| **C1** corrective window | **0.357 ± 0.067** | 0.278 | 0.483 |
| **C2** sham window | **0.350 ± 0.071** | 0.283 | 0.489 |
| **C3** C1, shuffled labels | **0.367 ± 0.068** | 0.289 | 0.478 |
| G1 gated, no window (ref.) | 0.528 ± 0.094 | 0.333 | 0.650 |
| O1r paper rule (ref.) | 0.403 ± 0.053 | 0.333 | 0.517 |
| O3r local perceptron (ref.) | 0.848 ± 0.073 | 0.711 | 0.933 |
| G7 chosen fires (ref.) | 0.524 ± 0.141 | 0.333 | 0.783 |
| G8 its sham (ref.) | 0.517 ± 0.103 | 0.333 | 0.672 |
| O_start starting network | 0.382 ± 0.097 | 0.239 | 0.522 |

Per seed:

| seed | O_start | C1 | C2 | C3 | G1 | O1r | O3r | G7 | C1 − G1 | C1 − C3 | C1 − C2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.333 | 0.383 | 0.372 | 0.394 | 0.544 | 0.394 | 0.828 | 0.411 | −0.161 | −0.011 | +0.011 |
| 1 | 0.506 | 0.278 | 0.283 | 0.289 | 0.511 | 0.422 | 0.789 | 0.539 | −0.233 | −0.011 | −0.006 |
| 2 | 0.339 | 0.328 | 0.333 | 0.328 | 0.522 | 0.372 | 0.894 | 0.439 | −0.194 | +0.000 | −0.006 |
| 3 | 0.311 | 0.350 | 0.333 | 0.350 | 0.594 | 0.394 | 0.917 | 0.572 | −0.244 | +0.000 | +0.017 |
| 4 | 0.389 | 0.294 | 0.283 | 0.306 | 0.650 | 0.400 | 0.867 | 0.783 | −0.356 | −0.011 | +0.011 |
| 5 | 0.522 | 0.483 | 0.489 | 0.478 | 0.578 | 0.517 | 0.933 | 0.633 | −0.094 | +0.006 | −0.006 |
| 6 | 0.417 | 0.411 | 0.406 | 0.450 | 0.494 | 0.333 | 0.844 | 0.483 | −0.083 | −0.039 | +0.006 |
| 7 | 0.239 | 0.328 | 0.300 | 0.339 | 0.333 | 0.389 | 0.711 | 0.333 | −0.006 | −0.011 | +0.028 |

The three conditions differ by at most 0.044 within any seed (seed 6). Across seeds they
range from 0.278 to 0.489.

![curves](fig_curves.png)

Held-out accuracy over the first trials (balanced blocks, mean over seeds; post hoc read-out
of `curves.csv`):

| trial | 0 | 200 | 400 | 600 | 800 | 1000 | 2000 | 6000 |
|---|---|---|---|---|---|---|---|---|
| C1 | 0.351 | **0.451** | 0.436 | 0.401 | 0.349 | 0.368 | 0.361 | 0.363 |
| C2 | 0.351 | 0.415 | 0.427 | 0.411 | 0.378 | 0.372 | 0.354 | 0.370 |
| C3 | 0.351 | 0.361 | 0.361 | 0.363 | 0.340 | 0.380 | 0.370 | 0.361 |
| G1 (ref.) | 0.351 | 0.438 | 0.497 | 0.521 | 0.531 | 0.543 | 0.530 | 0.526 |
| O3r (ref.) | 0.351 | 0.535 | 0.573 | 0.656 | 0.674 | 0.693 | 0.738 | 0.851 |

Fraction of the saturation ceiling reached (mean over groups and seeds; post hoc):

| trial | 250 | 500 | 1000 | 2000 | 6000 |
|---|---|---|---|---|---|
| C1 | 0.701 | 0.944 | 0.994 | 0.998 | 0.998 |
| C2 | 0.517 | 0.851 | 0.952 | 0.986 | 0.998 |
| C3 | 0.854 | 0.983 | 0.995 | 0.998 | 0.997 |

C1's accuracy fell back to chance as its weights reached the bound, between trials 400 and
800.

## Verdicts (as registered)

| contrast | mean ± SD | 2·SD | seeds > 0 | passes |
|---|---|---|---|---|
| C1 − G1 | −0.172 ± 0.110 | 0.220 | 0/8 | no |
| C1 − C3 | −0.010 ± 0.014 | 0.027 | 1/8 | no |
| C1 − C2 | +0.007 ± 0.012 | 0.024 | 5/8 | no |

- **Corrective credit rescues the gated rule: not met.**
- **The firing is what helps: not met.**
- **Closes the gap: not met.** The gap to O3r is 0.491.
- **No collapse (C1): not met.** 1 of 8 seeds (C2 2/8, C3 1/8; references G7 2/8, G8 1/8).

Deterministic winners (g0 / g1 / g2), last 1000 training trials:

| seed | C1 | C2 | C3 | G7 (ref.) | G8 (ref.) |
|---|---|---|---|---|---|
| 0 | 942 / 58 / 0 | 942 / 58 / 0 | 945 / 55 / 0 | 0 / 965 / 35 | 0 / 739 / 261 |
| 1 | 0 / 163 / 837 | 0 / 167 / 833 | 0 / 170 / 830 | 552 / 448 / 0 | 0 / 609 / 391 |
| 2 | 0 / 6 / 994 | 1 / 2 / 997 | 0 / 3 / 997 | 828 / 172 / 0 | 779 / 221 / 0 |
| 3 | 955 / 19 / 26 | 947 / 21 / 32 | 949 / 18 / 33 | 484 / 1 / 515 | 510 / 0 / 490 |
| 4 | 727 / 95 / 178 | 723 / 100 / 177 | 729 / 93 / 178 | 439 / 316 / 245 | 462 / 301 / 237 |
| 5 | 212 / 438 / 350 | 217 / 442 / 341 | 217 / 437 / 346 | 332 / 335 / 333 | 600 / 0 / 400 |
| 6 | 0 / 881 / 119 | 0 / 868 / 132 | 0 / 860 / 140 | 0 / 533 / 467 | 0 / 547 / 453 |
| 7 | 490 / 5 / 505 | 504 / 4 / 492 | 493 / 1 / 506 | 1 / 1 / 998 | 0 / 0 / 1000 |

## Window and credit bookkeeping (reported, not verdicts)

Error trials (windows) per 1000-trial block, mean over seeds [min, max]:

| condition | 0–999 | 1000–1999 | 2000–2999 | 3000–3999 | 4000–4999 | 5000–5999 | total |
|---|---|---|---|---|---|---|---|
| C1 | 596 [489, 698] | 661 [534, 736] | 651 [535, 715] | 655 [572, 708] | 654 [562, 717] | 664 [577, 735] | 3881 [3304, 4284] |
| C2 | 602 [503, 683] | 645 [477, 717] | 654 [572, 702] | 655 [580, 706] | 654 [567, 715] | 663 [588, 729] | 3874 [3338, 4233] |
| C3 | 665 [651, 689] | 674 [649, 702] | 657 [632, 681] | 672 [657, 694] | 661 [639, 676] | 665 [655, 674] | 3993 [3930, 4034] |

Last 1000 trials, means over seeds:

| condition | target spikes / window | rival spikes | reservoir spikes | eligibility onto target, window start → end | dopamine at decision (error) → teacher value | dopamine at decision (correct) |
|---|---|---|---|---|---|---|
| C1 | 100.8 | 0.9 | 73.9 | 17.06 → 19.69 | 0.331 → 2.362 | 2.331 |
| C2 | 0.0 | 0.0 | 33.4 | 14.71 → 13.31 | 0.329 → 2.360 | 2.328 |
| C3 | 100.3 | 0.7 | 71.8 | 16.76 → 19.28 | 0.330 → 2.363 | 2.330 |

Dopamine relative to baseline (1.0), over all training trials (post hoc):

| condition | error rate | at the decision, all trials | at the decision, errors | at the decision, correct | teacher value (errors) |
|---|---|---|---|---|---|
| C1 | 0.647 | +0.004 | −0.695 | +1.285 | +1.332 |
| C2 | 0.646 | +0.003 | −0.699 | +1.285 | +1.328 |
| C3 | 0.666 | −0.000 | −0.669 | +1.330 | +1.364 |

The decision signal is balanced: the EMA does its job. The teacher signal is an extra
positive term on about two thirds of the trials.

Carry-over: how often the next decision goes to this trial's target (means over seeds):

| condition | after an error (window) | after a correct trial |
|---|---|---|
| C1 | 0.118 | 0.690 |
| C2 | 0.146 | 0.696 |
| C3 | 0.124 | 0.699 |

After a correct trial the same group usually wins again, because the saturated networks have a
dominant group. After a window the previous target rarely wins next. This run cannot separate
that from the saturation.

Drive change by phase, last 1000 trials (mean per trial; Σ ΔW from E minus I presynaptic):

| condition | trials | onto | error phase | window | trailing + rest | next presentation | total |
|---|---|---|---|---|---|---|---|
| C1 | error | chosen (wrong) group | −0.891 | 0 | 0 | 0 | −0.891 |
| C1 | error | target group | 0 | +0.158 | +0.016 | +0.000 | +0.174 |
| C1 | correct | chosen (right) group | +0.779 | +0.442 | +0.068 | +0.079 | +1.368 |
| C2 | error | target group | 0 | +0.147 | +0.021 | +0.001 | +0.168 |
| C3 | error | target group | 0 | +0.183 | +0.023 | +0.001 | +0.206 |

These are steady-state numbers at the bound. Weights pulled below w_max on one trial are pushed
back on the next, so they show the churn, not learning.

Reported contrasts (not verdicts):

| contrast | mean ± SD | d > 0 | d < 0 |
|---|---|---|---|
| C1 − O3r | −0.491 ± 0.073 | 0/8 | 8/8 |
| C2 − G1 | −0.178 ± 0.108 | 0/8 | 8/8 |
| C1 − G7 | −0.167 ± 0.157 | 0/8 | 8/8 |
| C1 − O1r | −0.046 ± 0.066 | 1/8 | 7/8 |
| C1 − O_start | −0.025 ± 0.100 | 3/8 | 5/8 |
| C2 − O_start | −0.032 ± 0.092 | 3/8 | 5/8 |
| C3 − O_start | −0.015 ± 0.100 | 4/8 | 4/8 |
| G1 − O_start | +0.147 ± 0.102 | 8/8 | 0/8 |

## What would make this a real test (not tested; for your decision)

The question needs a teacher signal that aims credit at the correct group without adding net
reward. Options, each a new design that needs its own plan:
1. **Count the teacher reward in the EMA.** The baseline would then rise to absorb it, and its
   mean effect would go to about zero.
2. **Pair the teacher's potentiation with matched depression.** For example, set the
   wrongly chosen group's error dopamine for the same number of steps the target holds the
   teacher's. Each error would then move the two groups by equal and opposite amounts, as the
   perceptron does.
3. **Shorten how long the teacher dopamine is held.** Here it held for 450 steps. Amendment 1's
   rest steps lengthened it; the registered design held it for 210. Shortening it reduces the
   bias but does not remove it.

Option 2 is closest to the perceptron (O3r), which the question is about.

## Runtime

| condition | training time, mean [min, max] | time inside a training trial |
|---|---|---|
| C1 | 5776 s [5335, 6581] | 814.6 ms |
| C2 | 5673 s [5171, 6833] | 799.4 ms |
| C3 | 5863 s [5268, 6789] | 828.3 ms |

- G1 trained in 3227 s on average and G7 in 3311 s. The extra time is the 240 rest steps on
  about 65% of trials. The networks never learned, so the error rate stayed high.
- C2 / C1 training time = 0.982 [0.847, 1.047]; C3 / C1 = 1.018 [0.870, 1.251].
- Wall time was 17 772 s (4 h 56 min), longer than my 4–4½ h estimate, because the error rate
  stayed near two thirds. No job failed or restarted.

## Surprises, caveats and bugs

- **The design flaw is mine.** I proposed choice §9.3 without checking what an extra,
  never-baselined reward does to a rule whose eligibility is mostly positive. A short pilot
  (a few hundred trials, watching the weights) would have caught it. The pre-run checks tested
  the mechanics (gate, currents, timing, masking), not the learning dynamics.
- **Pre-run check 6 earned its keep.** It caught the −24 window's carry-over (226/226 next
  decisions to the previous target) before any training. The same effect, smaller, had gone
  unnoticed in the chosen-fires test (G7 42.9% vs G8 21.1%); a caveat is now in its summary.
- **No code bugs found.** All 8 pre-run checks passed after the amendment. Every integrity
  check passed. At the end the logged drive averaged 0.997–0.998 of the saturation ceiling
  per condition; the lowest single group was at 0.972.

## Files

- `PLAN.md` (with Amendment 1), `CRITERIA.md`: design and registered criteria.
- `corrective_credit.py`, `run.py`, `run_main.py`, `test_corrective_credit.py`: the code and checks.
- `carryover.json`, `carryover_variants.py` → `carryover_variants.json`: the carry-over
  measurements behind Amendment 1.
- `runs/T2_{C1,C2,C3}_s{0..7}.json`: per-run results with full training logs.
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `window.csv`.
- `make_figs.py` → `fig_endpoint.png`, `fig_curves.png`.
- `tables.py`: prints the registered tables above.
- `posthoc_saturation.py` → `posthoc_saturation.json`: the saturation, dopamine and early-curve
  analysis (post hoc).
- `log_main.txt`, `runtime.csv`: run log and per-stage timings.
