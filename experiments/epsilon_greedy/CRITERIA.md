# Epsilon-greedy test: pre-registered criteria

Registered 2026-11-28, before any run. This file does not change after results are seen.
Anything applied that is not written here is labelled **post hoc**. The design is in `PLAN.md`
(written while the user was asleep and not reviewed before the run; see its status line).

## Quantities

**Endpoint accuracy.** For every condition and seed, the fraction of D's 180 held-out T2 test
trials (18 exemplars × 10) on which the **deterministic** motor WTA decision equals the true
class. A silent trial counts as wrong. The trials, their order and the endpoint noise seed are
the output-stage test's. Chance is 1/3.

**O_start_s.** Seed s's starting-network endpoint accuracy (R→M at its trial-0 values), from
`output_stage/runs/T2_O1_s{s}.json` `start_score['all']`. Reported, not used for any verdict.

**Conditions** (T2, seeds 0–7). Only R→M learns, starting from its trial-0 values; everything
else is frozen. The paper's global EMA baseline is used throughout. 6000 training trials.
- **G5.** The three-factor rule with winner-gated consolidation. The "winner" is the training
  action chosen ε-greedily with ε = 0.1, fixed in advance:
  - with probability ε, a motor group picked uniformly at random;
  - otherwise, the deterministic WTA winner;
  - on silent or tied trials, the pick is uniform among the tied top groups.
- **E1.** The three-factor rule, ungated (all of R→M), with the same ε-greedy action.
- **G6.** G5, with the reward scored against a fixed permutation of the training label
  sequence, with the same class frequencies.
- **References, reused:** O1r, O3r and G1 (`credit_gating/runs/T2_*.json`), and G3 and E0
  (`gating_exploration/runs/T2_*.json`).

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × SD in ≥ 7 of 8"** means mean(d) > 2·SD(d) **and** d_s > 0 in at least 7 of 8
  seeds.
- **|X − Y| ≤ 0.05** compares the means over seeds.

## Integrity (checked before any verdict)

1. **Masking.** After training, max |ΔW| outside R→M is exactly 0 against the run's starting
   network, and R→M changed. A failure invalidates that run's condition.
2. **Validity (G6), relative to chance (1/3):**
   - |mean(G6) − 1/3| ≤ 0.05, **and**
   - no seed with G6_s > 1/3 + 0.15 (0.483).

   If it fails, the three G5 verdicts below ("rescues", "closes the gap", "gating beyond
   exploration") are **not interpreted**. "No collapse" is still reported.

## Verdicts

- **Exploration rescues gating** if G5 − O1r > 2 × SD in ≥ 7 of 8 **and** G5 − G6 > 2 × SD in
  ≥ 7 of 8.
- **Closes the gap** if "rescues" holds **and** |mean(G5) − mean(O3r)| ≤ 0.05.
- **Gating matters beyond exploration** if G5 − E1 > 2 × SD in ≥ 7 of 8.
- **No collapse (G5; a separate verdict, not a precondition):** in ≥ 7 of 8 seeds, every motor
  group is the deterministic-WTA winner on ≥ 10% of the last 1000 training trials
  (trials 5000–5999).
  - The denominator is 1000. A silent trial has no winner.
  - Ties go to the lowest group (`np.argmax`, as in the test decision).
  - The deterministic winner is recorded on those trials, not acted on.
  - The same quantity is reported for E1 and G6.
- **Otherwise** each verdict is "not met", and the result is described as it is.

**Reported, not used for any verdict:**
- learning curves;
- explore counts and the off-winner rate (action ≠ deterministic winner);
- action and winner counts per group;
- silent and tie counts;
- runtime and the runtime diagnostics;
- E1 − O1r, G5 − G1, G5 − G3, E1 − E0, and each condition − O_start;
- G6 seeds below chance.
