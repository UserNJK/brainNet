# Credit-gating test: pre-registered criteria

Registered 2026-11-27, before any run. This file does not change after results are seen.
Anything applied that is not written here is labelled **post hoc**. The design is in `PLAN.md`
(not reviewed by the user, who delegated the decisions).

## Quantities

**Endpoint accuracy.** For every condition and seed: the fraction of D's held-out test trials on
which the motor WTA decision equals the true class. A silent trial counts as wrong. The trials,
their order and the endpoint noise seed are the output-stage test's:
- **T2:** 18 held-out exemplars × 10; chance 1/3.
- **T1:** the test half of 60 presentations per pattern (120 trials, 90 driven); chance 1/2.

**Conditions** (seeds 0–7):
- **P1.** The paper's rule; P→M learns; R→M frozen at trial-0.
- **O1r.** The paper's rule; R→M learns. A rerun of O1 with the noise-RNG fix.
- **O3r.** The local perceptron, η = 3e-3; R→M learns. A rerun of O3 with the fix.
- **G1.** The paper's rule with winner-gated consolidation; R→M learns.
- **G2.** G1 with the reward scored against a random class.
- **D′** (reused): the trained network with the paper's rule on all pathways, same test trials
  and noise seed (`output_stage/runs/{task}_regen_s*.json`).

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × SD in ≥ 7 of 8"** means mean(d) > 2·SD(d) **and** d_s > 0 in at least 7 of
  8 seeds.
- **|X − Y| ≤ 0.05** compares the means over seeds.

## Integrity (checked before any verdict)

1. **Masking.** After training, max |ΔW| outside the condition's learning pathway (P→M for P1,
   R→M otherwise) is exactly 0, against the condition's starting network. The learning pathway
   must have changed. A failure invalidates that condition.
2. **Validity (G2), per task.** The G2 mean is within chance ± 0.05, and no seed is above
   chance + 0.15. On T1 this is judged on the driven subset (01, 10, 11), as in the output-stage
   test. If it fails, G1 is not interpreted on that task.

## Verdicts (primary: T2)

**Q1 (is the paper's learning mostly in P→M?)**
- **Confirmed** if |mean(P1) − mean(D′)| ≤ 0.05 **and** P1 − O1r > 2 × SD in ≥ 7 of 8.
- **Rejected** if mean(P1 − O1r) ≤ 2·SD(P1 − O1r).
- **Otherwise** (P1 clears O1r but is more than 0.05 from D′, or the 7-of-8 count fails): "no
  pre-registered verdict", described as it is.

**Q2 (does winner gating let a scalar reward train R→M?)**
- **Gating helps** if G1 − O1r > 2 × SD in ≥ 7 of 8.
- **Gating closes the gap** if, in addition, |mean(G1) − mean(O3r)| ≤ 0.05.
- **Otherwise:** gating does not help by this bar; described as it is.

**T1 (secondary).** The same rules, applied descriptively, on the driven patterns and on all 4.

**Reported, not used for any verdict:**
- **The rerun check:** O1r vs old O1 and O3r vs old O3, per seed, and whether the endpoint
  decisions are identical (expected on T1, which already had the fix; not on T2).
- Learning curves, O_start, silent-trial counts, per-class accuracy, and G1 − G2.
