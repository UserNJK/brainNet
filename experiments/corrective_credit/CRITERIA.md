# Corrective-credit test: pre-registered criteria

Registered 2026-11-29, after the user approved `PLAN.md` as drafted and before any code ran.
**Amended 2026-11-29, before any training run,** with the user's approval of `PLAN.md`
Amendment 1. Only the conditions paragraph changed: the window's rivals get −8.0 instead of
−24.0, and error trials get 240 rest steps. This file does not change after results are seen.
Anything applied that is not written here is labelled **post hoc**.

## Quantities

**Endpoint accuracy.** For every condition and seed, the fraction of D's 180 held-out T2 test
trials (18 exemplars × 10) on which the **deterministic** motor WTA decision equals the true
class. A silent trial counts as wrong. The trials, their order and the endpoint noise seed are
the output-stage test's. Chance is 1/3. Testing is unchanged: there is no window at test.

**O_start_s.** Seed s's starting-network endpoint accuracy, from
`output_stage/runs/T2_O1_s{s}.json` `start_score['all']`. Reported, not used for any verdict.

**Error trial.** A training trial whose action differs from its reward target. The action is
the deterministic WTA winner, with ties to the lowest group. A silent trial counts as an
error.

**Conditions** (T2, seeds 0–7). Only R→M learns, starting from its trial-0 values; everything
else is frozen. The paper's global EMA baseline is used, with 6000 training trials. The action
and the gate are G1's: the WTA winner, and R→M ∩ its columns, set at each decision.
- **C1.** After an error, the 120 settle steps are split, and 240 rest steps follow:
  - 30 plain steps, with the action's gate under the error's dopamine;
  - a 60-step **corrective window**:
    - the gate moves to R→M ∩ the reward target's columns;
    - dopamine is set to 1 + 2·(1 − EMA), with the EMA not updated;
    - the trial's stimulus is re-presented, with the target group at +2.0 and the other two
      groups at −8.0;
  - 30 plain steps;
  - 240 plain rest steps (amended).

  An error trial is 480 steps. The target's gate holds until the next decision. Correct trials
  are G1's.
- **C2 (sham).** C1, except that in the window all three groups get −8.0, so the target group
  does not fire.
- **C3.** C1, with the reward and the corrected group both taken from G4's fixed permutation
  of the training label sequence (`default_rng([seed, 999]).permutation`). The class
  frequencies are the same.
- **References, reused:**
  - G1, O1r and O3r (`credit_gating/runs/T2_*.json`);
  - G7 and G8 (`chosen_fires/runs/T2_*.json`).

**Window firing.** On an error trial, each motor group's spike count over the 60 window steps.
The threshold is the chosen-fires test's: half of a trained winner's rate over 60 steps,
**19.6**.

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × SD in ≥ 7 of 8"** means mean(d) > 2·SD(d) **and** d_s > 0 in at least 7 of 8
  seeds.
- **|X − Y| ≤ 0.05** compares the means over seeds.

## Integrity (checked before any verdict)

1. **Masking.** After training, max |ΔW| outside R→M is exactly 0 against the run's starting
   network, and R→M changed. A failure invalidates that run's condition.
2. **Manipulation (C1 and C2):**
   - In C1, over the error trials among trials 5000–5999, the target group's mean window spike
     count is ≥ 19.6 in ≥ 7 of 8 seeds.
   - In C2, the motor groups' summed window spike count averages ≤ 1 per window, in every
     seed.
   - A seed with fewer than 20 error trials among trials 5000–5999 is judged on its last 20
     error trials instead.

   If either fails, the verdicts below are **not interpreted**. "No collapse" is still reported.
3. **Validity (C3), relative to chance (1/3):**
   - |mean(C3) − 1/3| ≤ 0.05, **and**
   - no seed with C3_s > 1/3 + 0.15 (0.483).

   If it fails, "rescues", "the firing is what helps" and "closes the gap" are **not
   interpreted**.

## Verdicts

- **Corrective credit rescues the gated rule** if C1 − G1 > 2 × SD in ≥ 7 of 8 **and**
  C1 − C3 > 2 × SD in ≥ 7 of 8.
- **The firing is what helps** if C1 − C2 > 2 × SD in ≥ 7 of 8.
- **Closes the gap** if "rescues" holds **and** |mean(C1) − mean(O3r)| ≤ 0.05.
- **No collapse (C1; a separate verdict, not a precondition):** in ≥ 7 of 8 seeds, every motor
  group is the deterministic-WTA winner on ≥ 10% of the last 1000 training trials
  (trials 5000–5999).
  - The denominator is 1000. A silent trial has no winner.
  - Ties go to the lowest group (`np.argmax`, as in the test decision).
  - The same quantity is reported for C2 and C3.
- **Otherwise** each verdict is "not met", and the result is described as it is.

**Reported, not used for any verdict:**
- learning curves;
- error-trial counts per run and per 1000-trial block;
- window firing per group, and reservoir window spikes;
- eligibility onto the corrected group at the window start and end;
- dopamine at the decision and at the window start;
- per-group drive change by phase (error phase, window, trailing steps, next presentation);
- carry-over: on the trials after a window, how often the decision goes to the previous
  target, against the trials after a correct trial;
- silent and tie counts, and runtime;
- C1 − O3r, C2 − G1, C1 − G7, and each condition − O_start;
- C3 seeds below chance.
