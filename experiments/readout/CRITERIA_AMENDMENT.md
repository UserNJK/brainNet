# Amendment 1 to `CRITERIA.md`: condition E

Made on 2026-11-24, **after the T0 results were seen** (`T0_STOP.md`) and before T1 or T2 were run.
The user chose this option. `CRITERIA.md` itself is left unchanged. This file overrides it only
where stated.

## Why

The registered E used a single label permutation per seed. On a task with very few distinct
inputs (T0 has 2, T1 has 4), one permutation decides each input cluster's predicted label all at
once, so the per-seed E is close to 0 or close to 1. That is a property of the control, not
leakage; `T0_STOP.md` gives the evidence. Whether a T0/T1 readout is a valid baseline can
therefore not be judged from one shuffle per seed.

## Change

- **E, per seed.** E becomes the mean test accuracy over **100** independent label permutations
  of the training split. Permutation k of seed s uses `np.random.default_rng([1000, s, k])`.
  - Each fit uses the same pipeline as B: the same features, the same inner-CV choice of C on
    the shuffled training labels, and scoring on the true test labels.
- **What stays the same:**
  - the E-valid bar: the mean over seeds within chance ± 0.05, and no seed above chance + 0.15;
  - the T0 sanity bar for E: the mean within 0.5 ± 0.05.
- **The old single-shuffle E** is still computed and reported as `E_single`, outside every
  criterion.

Nothing else in `CRITERIA.md` changes. Results on T0 that use the amended E are labelled as
post-amendment in `summary.md`.
