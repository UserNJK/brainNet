# Supervised-pair test: pre-registered criteria

Registered 2026-11-30, after the user approved `PLAN.md` as drafted and before any main-seed
run. The only runs before it were the seed-100 pilots. This file does not change after
results are seen. Anything applied that is not written here is labelled **post hoc**.

## Quantities

**Endpoint accuracy.** For every condition and seed, the fraction of D's 180 held-out T2 test
trials (18 exemplars × 10) on which the **deterministic** motor WTA decision equals the true
class. A silent trial counts as wrong. The trials, their order and the endpoint noise seed are
the output-stage test's. Chance is 1/3. Testing is unchanged: there is no window at test.

**O_start_s.** Seed s's starting-network endpoint accuracy, from
`output_stage/runs/T2_O1_s{s}.json` `start_score['all']`. Reported, not used for any verdict.

**Error trial.** A training trial whose action differs from its reward target. The action is
the deterministic WTA winner, with ties to the lowest group.

**Conditions** (T2, seeds 0–7). Only R→M learns, starting from its trial-0 values; everything
else is frozen. 6000 training trials. There is no reward event and no EMA. Outside the two
phases below, the consolidation gate is closed and dopamine is 1.0.
- **S1.** Correct trials: 120 plain settle steps. After an error:
  - **W phase**, 240 plain steps: the gate is R→M ∩ the action's columns, and dopamine is set
    to 0.0 (1 − m, m = 1);
  - **T phase**, 240 steps: the gate is R→M ∩ the reward target's columns, and dopamine is set
    to 2.0 (1 + m).
    - The first 60 steps re-present the trial's stimulus, with the target group at +2.0 and the
      other two groups at −8.0.
    - The remaining 180 steps are plain.
  - **Rest**, 90 plain steps, with the gate closed and dopamine reset to 1.0.

  Dopamine decays with the rule's own kinetics within each phase. An error trial is 690 steps;
  a correct trial is 240.
- **S2 (sham).** S1, except that in the window all three groups get −8.0, so the target group
  does not fire.
- **S3.** S1, with the reward target (both the error test and the corrected group) taken from
  G4's fixed permutation of the training label sequence
  (`default_rng([seed, 999]).permutation`). The class frequencies are the same.
- **References, reused:**
  - G1, O1r and O3r (`credit_gating/runs/T2_*.json`);
  - C1 (`corrective_credit/runs/T2_*.json`).

**Window firing.** On an error trial, each motor group's spike count over the 60 window steps.
The threshold is the chosen-fires test's: half of a trained winner's rate over 60 steps,
**19.6**.

**Bound fractions.** At the end of training, the fraction of R→M entries (masked synapses)
whose weight is ≥ w_max − 10⁻⁶. It is computed separately for excitatory and for inhibitory
presynaptic reservoir neurons.

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × SD in ≥ 7 of 8"** means mean(d) > 2·SD(d) **and** d_s > 0 in at least 7 of 8
  seeds.
- **|X − Y| ≤ 0.05** compares the means over seeds.

## Integrity (checked before any verdict)

1. **Masking.** After training, max |ΔW| outside R→M is exactly 0 against the run's starting
   network, and R→M changed. A failure invalidates that run's condition.
2. **Manipulation (S1 and S2):**
   - In S1, over the error trials among trials 5000–5999, the target group's mean window spike
     count is ≥ 19.6 in ≥ 7 of 8 seeds.
   - In S2, the motor groups' summed window spike count averages ≤ 1 per window, in every
     seed.
   - A seed with fewer than 20 error trials among trials 5000–5999 is judged on its last 20
     error trials instead.

   If either fails, the verdicts below are **not interpreted**. "No collapse" is still reported.
3. **No saturation (S1).** In every S1 run, both bound fractions at w_max are ≤ 0.25. If any
   S1 run fails, the verdicts below are **not interpreted**. "No collapse" is still reported.
   The fractions for S2 and S3 are reported.
4. **Validity (S3), relative to chance (1/3):**
   - |mean(S3) − 1/3| ≤ 0.05, **and**
   - no seed with S3_s > 1/3 + 0.15 (0.483).

   If it fails, "rescues", "the firing is what helps" and "closes the gap" are **not
   interpreted**.

## Verdicts

- **The supervised pair rescues the gated rule** if S1 − G1 > 2 × SD in ≥ 7 of 8 **and**
  S1 − S3 > 2 × SD in ≥ 7 of 8.
- **The firing is what helps** if S1 − S2 > 2 × SD in ≥ 7 of 8.
- **Closes the gap** if "rescues" holds **and** |mean(S1) − mean(O3r)| ≤ 0.05.
- **No collapse (S1; a separate verdict, not a precondition):** in ≥ 7 of 8 seeds, every motor
  group is the deterministic-WTA winner on ≥ 10% of the last 1000 training trials
  (trials 5000–5999).
  - The denominator is 1000. A silent trial has no winner.
  - Ties go to the lowest group (`np.argmax`, as in the test decision).
  - The same quantity is reported for S2 and S3.
- **Otherwise** each verdict is "not met", and the result is described as it is.

**Reported, not used for any verdict:**
- learning curves;
- error-trial counts per 1000-trial block;
- window firing per group, and reservoir window spikes;
- eligibility onto the wrong group at the W start, and onto the target at the window start
  and end;
- per-group drive change by phase (W, T, rest, next presentation), and the bound fractions
  (w_max and w_min, E and I) for all conditions;
- carry-over: how often the next decision goes to the previous target, after an error and
  after a correct trial;
- silent and tie counts, and runtime;
- S1 − O3r, S2 − G1, S1 − C1, S1 − O1r, and each condition − O_start;
- S3 seeds below chance.
