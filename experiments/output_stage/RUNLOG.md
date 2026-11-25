# Run log

## 2026-11-25: device timing
- The test was T2, the masked O1 loop, N = 150, 100 trials.
- CPU took 446 ms per trial and CUDA 1283 ms per trial, so everything runs on CPU.

## 2026-11-25: T2 regeneration (seeds 0–7, plus 100 for the pilot)
- All 8 seeds are **bit-exact** against `experiments/readout/features/T2_s*.npz`. The check
  covered `train_X`, `test_X`, `test_decision` and `train_decision`.
- D_paper per seed reproduces the readout test's values.
- Seed 100 has no saved features, so nothing could be compared. Its `bit_exact` flag is
  therefore vacuous.

## 2026-11-25: O3 learning-rate pilot (T2, seed 100, 1500 trials; rule fixed in `PLAN.md` §3)

| η | final training-exemplar block (`train_sweep_acc`) | held-out block | D-trial endpoint |
|---|---|---|---|
| 1e-4 | 0.500 | 0.500 | 0.544 |
| 3e-4 | 0.528 | 0.625 | 0.567 |
| 1e-3 | 0.611 | 0.681 | 0.617 |
| **3e-3** | **0.778** | 0.708 | 0.717 |

- **Frozen choice: η = 3e-3.** It has the best `train_sweep_acc`, as the registered rule
  requires.
- **Flag.** It is the largest value in the grid. A larger η might do better, so O3 may
  underestimate what a local rule can reach. The grid is not extended, because the rule
  was fixed before the pilot.
- **Why the scores don't line up.** The selection criterion is training-exemplar accuracy. The
  held-out and endpoint columns are for information only.

## 2026-11-26: noise-RNG reproducibility bug (found after T2, fixed before the T1 conditions)
- **The symptom.** T2's trial-0 balanced blocks differ across conditions that start from the
  same network. The means over seeds are O1 0.342, O2 0.368, O3 0.368 and O5 0.332.
- **The cause.** `job_cond` never seeded the global torch RNG. A pool worker carried its RNG
  state over from whichever job it had run before, so the membrane-noise stream during
  training depended on scheduling.
- **What still holds for T2.** The stimulus sequence was identical across conditions (its own
  numpy Generator), and so were the endpoint noise draws (seeded inside the isolated copy).
  The pairing by network, stimulus order and test trials therefore holds.
- **What doesn't.** T2's training noise realisations differ between conditions, and the T2
  runs are not bit-reproducible.
- **The fix.** `job_cond` now seeds torch, numpy and python `random` to 2000 + seed right
  after loading the network, before setup. The fix applies to T1 and to any rerun. T2 was
  not rerun.
