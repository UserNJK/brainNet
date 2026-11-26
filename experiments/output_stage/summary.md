# Output-stage credit test: summary

**Status (2026-11-26).** T2 (primary) and T1 (secondary) are both complete. The T1 runs were
restarted at your request after the earlier stop.

**Registration.** The design is in `PLAN.md` (approved with the recommended choices). The
criteria are in `CRITERIA.md`, committed before any run, including the pilot. `RUNLOG.md` has
the timing, the pilot, and the reproducibility bug below.

**Sources.** Every number comes from `results.csv`, `stats.json` and `curves.csv` (written by
`fit.py`) or from `runtime.csv`. Figures: `fig_endpoint.png` and `fig_curves.png`.

**Conventions.**
- Anything not in `CRITERIA.md` is labelled **post hoc**.
- ± is the sample SD across seeds 0–7 (ddof = 1).

## Answer up front (T2 row-count)

In these runs only the reservoir → motor weights learn, starting from their untrained values;
everything else is frozen. The motor winner-take-all decision is the same in every condition.
Under those conditions:

- **The paper's three-factor rule (O1) barely learns:** 0.410 ± 0.054 against a chance of
  0.333.
- **A local perceptron on the same synapses (O3) reaches 0.853 ± 0.071.** It uses the teacher
  signal and only pre/post activity.
  - O3 − O1 = **+0.444 ± 0.068**, with O3 ahead in **8 of 8 seeds**.
  - By `CRITERIA.md`, **output-stage credit assignment by the scalar reward is the bottleneck.**
- **A per-stimulus reward baseline (O2) does not fix it:** 0.386 ± 0.059.
  - O2 − O1 = −0.024 ± 0.069, with O2 ahead in 1 of 8 seeds.
  - O2 sits 0.467 below O3.
- **The spiking motor WTA is not what limits the rule.** With a teacher signal, the same WTA
  decision reaches 0.85.
  - It does still leave a gap of 0.142 ± 0.069 (8 of 8 seeds) to the 0.995 of a logistic
    readout (O4).
  - That gap is *not* a registered test, and O3's learning rate sits at the edge of its pilot
    grid. See "Surprises".
- **The control is valid:** O5 (shuffled reward) = 0.355 ± 0.069.

**T1 XOR (secondary) shows the same pattern on the 3 driven patterns.**
- O1 = 0.464 and O3 = 0.699.
- O3 − O1 = +0.235 ± 0.056, 8 of 8 seeds.
- O2 does not fix it: O2 − O1 = +0.064 ± 0.076, 5 of 8 seeds.
- Details are in the last section.

## Results (T2, held-out D trials: 18 exemplars × 10; chance 0.333)

| condition | mean ± SD | range |
|---|---|---|
| **O1** paper rule (global EMA baseline), R→M only | **0.410 ± 0.054** | 0.339–0.506 |
| **O2** per-exemplar EMA baseline, R→M only | **0.386 ± 0.059** | 0.317–0.472 |
| **O3** local perceptron, η = 3e-3, R→M only | **0.853 ± 0.071** | 0.711–0.939 |
| **O4** linear readout ceiling (readout test B; a logistic readout, not the WTA) | **0.995 ± 0.014** | 0.961–1.000 |
| **O5** O2 with shuffled reward (control) | **0.355 ± 0.069** | 0.228–0.444 |
| *reference, not used in any verdict* | | |
| O4_res: readout test B on reservoir neurons only | 0.997 ± 0.010 | 0.972–1.000 |
| O_start: the shared starting network (R→M and P→M at trial-0 values) | 0.382 ± 0.097 | 0.239–0.522 |
| D′: the regenerated trained network (the paper's rule on all pathways), same trials and noise seed | 0.652 ± 0.052 | 0.578–0.733 |

There were no silent trials in any T2 run.

**Per seed**

| seed | O1 | O2 | O3 | O4 | O5 | O3 − O1 | O2 − O1 |
|---|---|---|---|---|---|---|---|
| 0 | 0.417 | 0.383 | 0.811 | 0.961 | 0.344 | +0.394 | −0.033 |
| 1 | 0.422 | 0.361 | 0.839 | 1.000 | 0.444 | +0.417 | −0.061 |
| 2 | 0.367 | 0.356 | 0.878 | 1.000 | 0.361 | +0.511 | −0.011 |
| 3 | 0.450 | 0.422 | 0.900 | 1.000 | 0.411 | +0.450 | −0.028 |
| 4 | 0.417 | 0.317 | 0.844 | 1.000 | 0.317 | +0.428 | −0.100 |
| 5 | 0.506 | 0.456 | 0.939 | 1.000 | 0.411 | +0.433 | −0.050 |
| 6 | 0.339 | 0.472 | 0.906 | 1.000 | 0.322 | +0.567 | +0.133 |
| 7 | 0.361 | 0.322 | 0.711 | 1.000 | 0.228 | +0.350 | −0.039 |

![endpoint](fig_endpoint.png)

![curves](fig_curves.png)

## Verdict per `CRITERIA.md` (T2)

**Integrity checks**

| check | result |
|---|---|
| Regeneration is bit-exact against the readout features | **pass**, 8 of 8 seeds (`train_X`, `test_X`, `test_decision`, `train_decision`) |
| Masking | **pass.** The maximum \|ΔW\| outside R→M is exactly 0 in all 32 runs. R→M changed in every O1, O2 and O5 run (the smallest maximum \|ΔW\| is 0.85) |
| O5 valid (mean within 0.333 ± 0.05, no seed > 0.483) | **pass**: 0.355, maximum 0.444 |

**Verdicts**

| rule | quantity | result |
|---|---|---|
| Output-stage credit is the bottleneck: O3 − O1 > 2·SD and ≥ 7 of 8 | +0.444 vs 2·SD = 0.135; 8 of 8 | **MET** |
| The baseline fixes it: O2 − O1 > 2·SD, ≥ 7 of 8, **and** \|O2 − O3\| ≤ 0.05 | −0.024 (1 of 8); gap 0.467 | **not met** |
| WTA mechanism: O3 near O1 (\|mean\| ≤ 2·SD) | 0.444 > 0.135 | **not met** |

**Verdict: output-stage credit is the bottleneck.** A single scalar reward, even with a
per-stimulus expectation subtracted, cannot assign credit to the reservoir → motor weights
in these networks. A local rule with a per-trial teacher signal can, through the same spiking WTA.

## Post hoc observations (descriptive; not registered)

1. **O1 learns very little.**
   - Its learning curve rises from 0.342 at trial 0 to about 0.44 by trial 2000, then
     drifts back to 0.41.
   - Against O5 it gains +0.055 ± 0.054 (7 of 8 seeds); against its own starting point,
     +0.028 ± 0.084 (5 of 8).
   - O2's curve stays flat: 0.368 at trial 0 and 0.380 at trial 6000.
2. **Where the paper's 0.64 came from.**
   - The same networks with the paper's rule acting on *all* pathways score D′ = 0.652.
   - With only reservoir → motor learning from scratch, the rule scores 0.410.
   - D′ − O1 = +0.242 ± 0.063, 8 of 8 seeds.
   - This suggests (an inference, not a test) that most of what the rule learned in the paper
     sits in the direct pixel → motor pathway, where a per-pixel association suffices. Its
     output-stage credit through the reservoir is close to nil.
3. **O3 is still rising at trial 6000.** Its curve reads 0.707 at trial 1000, 0.793 at 3000,
   0.844 at 5000 and 0.854 at 6000. The 0.853 endpoint is therefore a lower bound on what this
   local rule reaches.

## Surprises and bugs

1. **The paper's rule already had a global reward baseline.**
   - `PatternLoop.trial` sets M = 2·(reward − EMA expected reward).
   - The requested O2, a global EMA baseline, would therefore have been O1. At your choice, O2
     became a per-training-exemplar baseline (`PLAN.md` decision 1a).
2. **O3's η is at the edge of its grid.** The pilot (seed 100, 1500 trials) picked η = 3e-3,
   the largest of {1e-4, 3e-4, 1e-3, 3e-3}. A larger η might do better, so O3 may underestimate
   a local rule's ceiling. That does not affect the verdict, since O3 already clears the bar
   by 3×, but it limits any reading of the O3–O4 gap.
3. **Noise-RNG reproducibility bug (T2).**
   - **What went wrong.** `job_cond` never seeded the global torch RNG. A worker's membrane-noise
     stream therefore depended on which job it had run before. It shows in the trial-0 blocks:
     O1 0.342, O2 0.368, O3 0.368 and O5 0.332, all from the same network.
   - **What still holds.** The stimulus sequence and the endpoint noise were identical across
     conditions, so the pairing by network, stimulus order and test trials holds.
   - **What doesn't.** The training noise realisations differ between conditions, and T2 is
     not bit-reproducible.
   - **Fix.** The fix (seed 2000 + seed per job) went in before T1's conditions. T2 was not
     rerun; a rerun would take about 7 h.
   - **The fix is confirmed on T1.** The trial-0 blocks are identical across O1, O2, O3 and O5
     in every seed.
4. **The trained networks had not been saved by the readout test.** They were regenerated, and
   bit-exactness was verified (above).
   - They are now saved in `nets/*.pt` (git-ignored, local only).
5. **The pixel → motor pathway** dominates motor drive (all-to-all at about 0.8, against
   about 0.1 for excitatory reservoir → motor). Per decision 2i it was reset to trial-0 values
   and frozen, so these results are about the reservoir → motor stage only.

## Runtime (CPU, 8 workers; CPU 446 ms/trial vs CUDA 1283 ms/trial in the timing run)

| stage (T2, per seed, mean) | seconds |
|---|---|
| regenerate: untrained session / 6000-trial training / verification | 165 / 8793 / 260 (9 workers) |
| O1, O2, O5, O3 training, 6000 trials + 31 blocks | 5557 / 6190 / 6292 / 6229 |
| O3 pilot training, 1500 trials, no blocks (4 runs, 4 workers) | 705 |
| setup, endpoint recording | about 75 each |

The T2 wall time from regeneration to the last condition was about 10 h: regeneration
9357 s, pilot about 800 s, conditions 24936 s.

## T1 XOR (secondary)

**Design.**
- **Runs.** The same design as T2, run 2026-11-26 after the earlier stop, with the noise-RNG fix
  in place. O3 uses T2's η of 3e-3; there was no separate T1 pilot.
- **Test set.** The readout test's test half: 30 trials per pattern, 120 in all, 90 of them
  driven.
- **Silent trials.** The 00 pattern gives no input. Every condition is silent on 16–32 of the
  120 test trials. 915 of the 932 silent trials across all T1 runs (98%) are 00 trials.

**Integrity**
- **Regeneration is bit-exact** in 8 of 8 seeds.
- **Masking holds.** The maximum |ΔW| outside R→M is exactly 0 in all 32 runs. R→M changed in
  every O1, O2 and O5 run (the smallest maximum |ΔW| is 0.67).
- **O5 validity:**
  - **Driven patterns: passes.** 0.492 ± 0.036, with a maximum of 0.556.
  - **All 4 patterns: fails the letter of the bar.** 0.402 ± 0.033 is more than 0.05 *below*
    chance. That is because silent 00 trials count as wrong: O_start and D′ sit at the same
    0.40. It is not leakage, which would push O5 above chance. By `CRITERIA.md`, O1 and O2 are
    not interpreted on the all-patterns subset, and the driven subset is the informative one,
    as `PLAN.md` §4 anticipated.

| condition | driven (01, 10, 11), chance 0.5 | all 4 patterns |
|---|---|---|
| **O1** paper rule, R→M only | **0.464 ± 0.073** | 0.382 ± 0.058 |
| **O2** per-exemplar baseline | **0.528 ± 0.068** | 0.430 ± 0.062 |
| **O3** local perceptron | **0.699 ± 0.058** | 0.560 ± 0.044 |
| **O4** readout test B (logistic; driven = refit at its chosen C on driven test trials) | **0.774 ± 0.164** | 0.786 ± 0.155 |
| **O5** shuffled reward | **0.492 ± 0.036** | 0.402 ± 0.033 |
| O_start (reference) | 0.479 ± 0.043 | 0.400 ± 0.031 |
| D′: trained network, all pathways (reference) | 0.485 ± 0.061 | 0.401 ± 0.037 |

**Per seed, driven patterns**

| seed | O1 | O2 | O3 | O4 | O5 | O3 − O1 | O2 − O1 |
|---|---|---|---|---|---|---|---|
| 0 | 0.500 | 0.589 | 0.700 | 0.722 | 0.478 | +0.200 | +0.089 |
| 1 | 0.411 | 0.411 | 0.622 | 0.567 | 0.456 | +0.211 | +0.000 |
| 2 | 0.444 | 0.578 | 0.744 | 0.933 | 0.478 | +0.300 | +0.133 |
| 3 | 0.333 | 0.478 | 0.667 | 0.811 | 0.456 | +0.333 | +0.144 |
| 4 | 0.578 | 0.533 | 0.778 | 0.911 | 0.489 | +0.200 | −0.044 |
| 5 | 0.511 | 0.489 | 0.767 | 0.900 | 0.556 | +0.256 | −0.022 |
| 6 | 0.489 | 0.622 | 0.667 | 0.844 | 0.489 | +0.178 | +0.133 |
| 7 | 0.444 | 0.522 | 0.644 | 0.500 | 0.533 | +0.200 | +0.078 |

**Rules applied descriptively** (T1 is secondary):

| rule | driven | all 4 patterns |
|---|---|---|
| O3 − O1 > 2·SD, ≥ 7 of 8 | +0.235 ± 0.056, 8 of 8: **met** | +0.178 ± 0.032, 8 of 8: met (O5 invalid on this subset) |
| O2 − O1 > 2·SD, ≥ 7 of 8, and \|O2 − O3\| ≤ 0.05 | +0.064 ± 0.076, 5 of 8; gap 0.171: **not met** | +0.048 ± 0.055, 5 of 8; gap 0.130: not met |
| O3 near O1 | no | no |

**Reading.**
- **The scalar-reward rule does not learn XOR at the output stage.** On driven patterns, O1 is
  at O5's level: O1 − O5 = −0.028 ± 0.066 (post hoc).
- **The paper's rule on all pathways didn't learn it either:** D′ = 0.485.
- **The per-stimulus baseline does not clearly help.** O2 is 0.528, and only 5 of 8 seeds beat
  O1.
- **The local perceptron learns it,** reaching 0.699 on driven patterns.
- **The gap to the linear ceiling (post hoc)** is O4 − O3 = +0.075 ± 0.121 on driven patterns,
  with O4 ahead in 6 of 8 seeds. In seeds 1 and 7, O3 beats the logistic readout.

**Learning curves** (balanced block over the 4 clean patterns, mean of 8 seeds):

| trial | 0 | 1000 | 3000 | 5000 | 6000 |
|---|---|---|---|---|---|
| O1 | 0.367 | 0.406 | 0.398 | 0.414 | 0.352 |
| O2 | 0.367 | 0.391 | 0.477 | 0.453 | 0.461 |
| O3 | 0.367 | 0.477 | 0.508 | 0.602 | 0.578 |
| O5 | 0.367 | 0.383 | 0.430 | 0.438 | 0.383 |

**T1 runtime** (8 workers, per seed, mean):
- regeneration: 3200 s training plus 63 s verification;
- O1, O2, O5 and O3 training: 2738, 2679, 2696 and 2700 s;
- setup and endpoint: about 50 s each.
