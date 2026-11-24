# Output-stage credit test: pre-registered criteria

Registered 2026-11-25, before any run, including the O3 pilot. This file does not change after
results are seen. Anything applied that is not written here is labelled **post hoc**. The design
is in `PLAN.md`, approved with the recommended choices.

## Quantities

**Endpoint accuracy.** For every condition and seed, the endpoint is the fraction of D's
held-out test trials on which the motor winner-take-all decision equals the true class. A silent
trial counts as wrong. The test trials are:
- **T2:** 18 held-out exemplars × 10.
- **T1:** the test half of 60 presentations per pattern.

Every condition sees the same order and the same fixed noise seed. Chance is 1/3 for T2 and
1/2 for T1.

**Conditions:**
- **O1.** The paper's three-factor rule (global EMA reward baseline), on reservoir → motor
  synapses only.
- **O2.** The same, with a per-training-exemplar EMA baseline.
- **O3.** A local perceptron on reservoir → motor synapses, with η fixed by the seed-100 pilot.
- **O4.** Readout-test condition B, the ceiling for a linear readout.
- **O5.** O2 with the reward scored against a random class.

In O1, O2, O3 and O5, pixel → motor is reset to its trial-0 values and frozen. Every other
synapse is frozen at its trained value.

**Statistics.** SD is the sample SD over seeds 0–7 (ddof = 1). For a paired contrast
d_s = X_s − Y_s:
- **"X − Y > 2 × seed SD in ≥ 7 of 8 seeds"** means mean(d) > 2·SD(d) **and** d_s > 0 in at
  least 7 of 8 seeds.
- **"X near Y"** means |mean(d)| ≤ 2·SD(d).

## Integrity (checked before any verdict)

1. **Regeneration.** Every regenerated trained network reproduces the readout test's saved
   features bit for bit: `T_train_X`, `T_test_X` and `T_test_decision`, in every seed. If not,
   work stops and is reported.
2. **Masking.** After training, every synapse outside reservoir → motor is bit-identical to the
   condition's starting network.
   - For O1, O2 and O5, reservoir → motor must have changed.
   - A failure invalidates that condition.
3. **Validity (O5), per task.** The O5 mean is within chance ± 0.05, and no seed is above
   chance + 0.15. If not, O1 and O2 are not interpreted for that task.

## Verdicts (primary: T2)

- **Output-stage credit is the bottleneck** if O3 − O1 > 2 × seed SD in ≥ 7 of 8 seeds.
- **The reward baseline fixes it** if O2 − O1 > 2 × seed SD in ≥ 7 of 8 seeds **and**
  |mean(O2) − mean(O3)| ≤ 0.05.
- **The problem is the spiking motor winner-take-all mechanism, not the reward signal,** if
  O3 is near O1.
- **Otherwise** (for example, O3 above O1 but short of the bar): "no pre-registered verdict",
  described as it is.

**T1 (secondary)** gets the same rules, applied descriptively. It is reported twice: all 4
patterns, and the 3 driven patterns (01, 10, 11).

**Reported, not used for any verdict:**
- the learning curves;
- O_start and D′;
- B_res;
- silent-trial counts;
- per-class accuracy.
