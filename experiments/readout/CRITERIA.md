# Frozen-network readout test: pre-registered criteria

Registered on 2026-11-24, before any network run. Nothing in this file may change after results
are seen. Anything the report applies that is not written here is labelled **post hoc**. The
design is in `PLAN.md`, which was approved as drafted.

## Quantities

These are computed per task, over seeds s = 0…7. The same seeds are used in every condition.

- **A**: logistic regression on the raw clean pixels.
- **B**: logistic regression on the stimulus-window spike counts of every non-input neuron
  (reservoir + motor) of the **trained** network, frozen.
- **C**: the same as B, from the **untrained** network (after warm-up, at trial 0), frozen.
- **D**: the trained network's own decision on the **same test trials** as B. The decision is
  the argmax of the motor-group counts from `decode_from` on, and a silent trial counts as wrong.
- **E**: the same as B, but with the training labels shuffled before fitting. The test is scored
  against the true labels.

Fitting and scoring rules:
- **Regularisation.** C is chosen by 5-fold inner cross-validation on the training split only:
  stratified folds for T0 and T1, folds grouped by exemplar for T2. The grid is 13 log-spaced
  values from 1e-3 to 1e3.
- **Accuracy.** All accuracies are on the held-out test split:
  - T0 and T1: held-out trials of the same patterns;
  - T2: the paper's 18 held-out exemplars.
- **Spread.** SD means the sample SD across the 8 seeds (ddof = 1).

Definitions:
- **Chance** is 1/n_classes: 0.5 for T0 and T1, 1/3 for T2.
- **Per-seed differences.** d_s = B_s − D_s. For C against B, the difference is C_s − B_s.

## Integrity checks (must pass before any verdict is read)

1. **T0 sanity.** Each of A, B and C has a mean of at least 0.95, and no seed is below 0.90.
   - E has a mean within 0.5 ± 0.05.
   - If any of these fails, it is treated as a bug: work stops and is reported before T1 or T2
     are run.
   - D on T0 is reported with its silent-trial count, but it does **not** trigger the stop. A
     black pixel gives no input, so D can fail for a structural reason.
2. **E valid (every task).** E has a mean within chance ± 0.05, and no seed is above
   chance + 0.15.
   - If this fails, there is leakage, and B is not interpreted for that task until the cause is
     found and reported.
3. **The untrained network is the trial-0 network.** C's network matches the LEARN network of
   the same seed before its first training trial, with identical W and mask.
   - Otherwise C is reported with that caveat.

## Verdict rules (per task; the central question is T1)

- **RULE is the limit.** This holds if mean(d) > 2 × SD(d) **and** d_s > 0 in at least 7 of
  8 seeds.
  - Reading: the representation separates the classes, but the rule fails to use it.
- **REPRESENTATION is the limit (XOR, T1).** This holds if all three of the following are
  true:
  - B ≈ D, meaning |mean(d)| ≤ 2 × SD(d);
  - B and D are both near chance (mean within chance ± 0.10);
  - A is near chance (mean within chance ± 0.10).

  Reading: the representation does not separate the classes.
- **C ≈ B.** This holds if |mean(C − B)| ≤ 2 × SD(C − B).
  - Reading: learning did not change the representation in a way the readout can use.
  - It is reported alongside whichever verdict applies.
- **Anything else** gets "no pre-registered verdict" and is described as it is, without being
  forced into a category.
  - This covers, for example: B well above chance without clearing the RULE bar; B ≈ D with
    both above chance; or A not at chance on XOR.

## What is reported but not used for the verdict

- **A_spk:** a readout of the pixel-neuron spike counts.
- B and C on **reservoir neurons only**.
- **D_paper:** the trained session's final balanced test block, as the paper scores it.
- Silent-trial counts.
- The chosen C per fit.
- Runtime per stage.
