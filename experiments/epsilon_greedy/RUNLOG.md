# Run log

- 2026-11-28 ~02:40. Step 0 committed on `gating-exploration` (`4dc15a5`): post hoc section in
  `gating_exploration/summary.md`. Branch `epsilon-greedy` cut from it.
- `PLAN.md` and `CRITERIA.md` committed (`72abe33`) before any code ran. The plan was not
  reviewed: the user was asleep and asked not to be woken.
- Tests: 6 of 6 pass (`test_epsilon_greedy.py`, about 2.5 min).
- Environment check, before the run: `D:\Projects\itsAlive\env\python.exe` (torch 2.6.0,
  numpy 2.2.6) reproduces the saved `gating_exploration` G3 seed-0 run's first 150 training
  trials exactly (identical deterministic winners and sampled actions). The scratch script is in
  the session scratchpad.
- Smoke run: 40 trials × 3 conditions, seed 0. Outputs were deleted; they were not results.
- Code committed (`458c817`).
- **Main run started 02:50:13**: pid 25592, `run_main.py`, 24 jobs, 8 workers, interleaved by
  seed. Log: `log_main.txt`.
- **Batch 1 done 03:49** (G5 s0–2, E1 s0–2, G6 s0–1). Masking passes, every start equals
  O_start, 0 silent trials. Training took 3389–3423 s in every run; G6 was **not** slower than
  G5 or E1 in the same batch (G6/G5 = 0.996, 0.994). Per-trial time is flat at about 415–435 ms
  per 500-trial bin, then jumps to about 530 ms for trials 5000–5999. It does so in every run
  at the same time, so it marks a wall-clock window (about 03:38–03:49) of machine-wide
  slowdown, not growth inside a run. Spikes per trial differ (G5 s0 333, G6 s0 282) with equal
  cost. `ThoughtDetector.detect` takes about 88 s of about 2640 s of trial time. Subnormal floats:
  0–5 in total at any checkpoint.
