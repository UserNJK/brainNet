# Gating + exploration test: pre-registered criteria

Registered 2026-11-27, before the pilot or any run. This file does not change after results are
seen. Anything applied that is not written here is labelled **post hoc**. The design is in
`PLAN.md` (reviewed and approved by the user).

## Quantities

**Endpoint accuracy.** For every condition and seed: the fraction of D's 180 held-out T2 test
trials (18 exemplars × 10) on which the **deterministic** motor WTA decision equals the true
class. A silent trial counts as wrong. The trials, their order and the endpoint noise seed are
the output-stage test's. Chance is 1/3.

**O_start_s.** Seed s's starting-network endpoint accuracy (R→M at trial-0), taken from
`output_stage/runs/T2_O1_s{s}.json` `start_score['all']`.

**Conditions** (T2, seeds 0–7; only R→M learns, from trial-0; everything else frozen):
- **G3.** The three-factor rule with winner-gated consolidation, where the "winner" is the
  softmax-sampled action (temperature τ, fixed by the pilot).
- **E0.** The three-factor rule, ungated (all of R→M), with the same softmax-sampled action.
- **G4.** G3 with the reward scored against a fixed permutation of the training label sequence.
- **References, reused:** O1r, O3r and G1 from `credit_gating/runs/T2_*.json`.

**τ.** Chosen by the pilot in `PLAN.md` §5: seed 100, G3, 1500 trials, grid {0.5, 2, 8, 32},
highest held-out endpoint accuracy, ties to the larger τ. If the best is at an edge, the grid is
extended once by one ×4 step in that direction. τ is frozen in `RUNLOG.md` before the main run.

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × SD in ≥ 7 of 8"** means mean(d) > 2·SD(d) **and** d_s > 0 in at least 7 of
  8 seeds.
- **|X − Y| ≤ 0.05** compares the means over seeds.

## Integrity (checked before any verdict)

1. **Masking.** After training, max |ΔW| outside R→M is exactly 0 against the run's starting
   network, and R→M changed. A failure invalidates that run's condition.
2. **Validity (G4), relative to each seed's own start.** mean_s(G4_s − O_start_s) is within
   ± 0.05, **and** no seed has G4_s − O_start_s > +0.15. If it fails, the G3 verdicts below are
   **not interpreted**, and "no collapse" is still reported.

## Verdicts

- **Exploration rescues gating** if G3 − O1r > 2 × SD in ≥ 7 of 8 **and** G3 − G4 > 2 × SD in
  ≥ 7 of 8.
- **Closes the gap** if "rescues" holds **and** |mean(G3) − mean(O3r)| ≤ 0.05.
- **Gating matters beyond exploration** if G3 − E0 > 2 × SD in ≥ 7 of 8.
- **No collapse (G3; a separate verdict, not a precondition):** in ≥ 7 of 8 seeds, every motor
  group is the deterministic-WTA winner on ≥ 10% of the last 1000 training trials (trials
  5000–5999).
  - The denominator is 1000. A silent trial has no winner.
  - Ties go to the lowest group (`np.argmax`, as in the test decision).
  - The deterministic winner is recorded on those trials but not acted on.
  - The same quantity is reported for E0 and G4.
- **Otherwise** each verdict is "not met", and the result is described as it is.

**Reported, not used for any verdict:**
- learning curves;
- the exploration rate (action ≠ deterministic winner);
- action and winner counts per group;
- silent and tie counts;
- E0 − O1r, G3 − G1, and each condition − O_start;
- the pilot table.
