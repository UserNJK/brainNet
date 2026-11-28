# Chosen-fires test: criteria (DRAFT)

**Status: draft, not registered.** This file becomes the registered version in the commit made
after you approve `PLAN.md` and before the first run. From that commit on it does not change.
Anything applied that is not written here is labelled **post hoc**.

## Quantities

**Endpoint accuracy.** For every condition and seed, the fraction of D's 180 held-out T2 test
trials (18 exemplars × 10) on which the **deterministic** motor WTA decision equals the true
class. A silent trial counts as wrong. The trials, their order and the endpoint noise seed are
the output-stage test's. Chance is 1/3. Testing is unchanged: no execution window at test.

**O_start_s.** Seed s's starting-network endpoint accuracy, from
`output_stage/runs/T2_O1_s{s}.json` `start_score['all']`. Reported, not used for any verdict.

**Window trial.** A training trial on which the chosen action's decode-window spike count is
below the trial's top count (`counts[action] < max(counts)`). Ties are not window trials: on a
tie the chosen group already fired as much as any group.

**Conditions** (T2, seeds 0–7). Only R→M learns, starting from its trial-0 values; everything
else is frozen. The paper's global EMA baseline is used. 6000 training trials. The training
action is G5's: ε-greedy with ε = 0.1 and the same two draws per trial from
`default_rng([seed, 4242])`. The consolidation gate is G5's: R→M ∩ the chosen group's columns.
- **G7.** G5 plus an **execution window** on window trials. The first 60 of the 120 settle
  steps re-present the trial's stimulus. The chosen group gets +2.0 and the other two groups
  −24.0. The last 60 settle steps are the plain settle. Other trials are G5's.
- **G8 (sham).** G7, except that in the window all three groups get −24.0, so the chosen
  group does not fire.
- **G9.** G7, with the reward scored against G4's fixed permutation of the training label
  sequence (`default_rng([seed, 999]).permutation`), with the same class frequencies.
- **References, reused:**
  - G5 and G6 (`epsilon_greedy/runs/T2_*.json`);
  - O1r, O3r and G1 (`credit_gating/runs/T2_*.json`);
  - G3 and E0 (`gating_exploration/runs/T2_*.json`).

**Window firing.** On a window trial, each motor group's spike count over the 60 window steps.
The **target rate** is a trained natural winner's firing, rescaled to 60 steps. It is the median
deterministic-winner decode-window count on G5's greedy trials 5000–5999, pooled over seeds
(62.0 spikes in 95 steps, from the G5 replay), times 60 / 95: **39.2**.

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × SD in ≥ 7 of 8"** means mean(d) > 2·SD(d) **and** d_s > 0 in at least 7 of 8
  seeds.
- **|X − Y| ≤ 0.05** compares the means over seeds.

## Integrity (checked before any verdict)

1. **Masking.** After training, max |ΔW| outside R→M is exactly 0 against the run's starting
   network, and R→M changed. A failure invalidates that run's condition.
2. **Manipulation (G7 and G8):**
   - In G7, over the window trials among trials 5000–5999, the chosen group's mean window
     spike count is ≥ 19.6 (half the target rate) in ≥ 7 of 8 seeds.
   - In G8, the motor groups' summed window spike count averages ≤ 1 per window trial, in
     every seed.

   If either fails, the verdicts below are **not interpreted**. "No collapse" is still reported.
3. **Validity (G9), relative to chance (1/3):**
   - |mean(G9) − 1/3| ≤ 0.05, **and**
   - no seed with G9_s > 1/3 + 0.15 (0.483).

   If it fails, "rescues", "the firing is what helps" and "closes the gap" are **not
   interpreted**.

## Verdicts

- **Firing rescues gating** if G7 − O1r > 2 × SD in ≥ 7 of 8 **and** G7 − G9 > 2 × SD in
  ≥ 7 of 8.
- **The firing is what helps** if G7 − G8 > 2 × SD in ≥ 7 of 8.
- **Closes the gap** if "rescues" holds **and** |mean(G7) − mean(O3r)| ≤ 0.05.
- **No collapse (G7; a separate verdict, not a precondition):** in ≥ 7 of 8 seeds, every motor
  group is the deterministic-WTA winner on ≥ 10% of the last 1000 training trials
  (trials 5000–5999).
  - The denominator is 1000. A silent trial has no winner.
  - Ties go to the lowest group (`np.argmax`, as in the test decision).
  - The same quantity is reported for G8 and G9.
- **Otherwise** each verdict is "not met", and the result is described as it is.

**Reported, not used for any verdict:**
- learning curves;
- window-trial counts per run;
- window firing per group, for all window trials and for dead groups alone;
- reservoir window spikes;
- eligibility onto the chosen group at the decision and at the end of the window;
- explore counts, the off-winner rate, action and winner counts per group, and silent and
  tie counts;
- runtime;
- G7 − G5, G8 − G5, G7 − G1, G7 − G3, and each condition − O_start;
- G9 seeds below chance.
