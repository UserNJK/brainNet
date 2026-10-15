# Did the step-0 growth-cone sweep touch the tested studies?

Measured 2026-10-14 against `PLAN.md`, which was registered before any measurement. This was
measurement only: `src/` and `tests/` were not edited.

**Code measured.** `git archive` of `src/` at c5698ca, with `src/` identical at 5d22e15, which
`step0_check.json` records as `head_commit`. Later commits changed `src/pattern_battery.py`
(additive recognition-task code), `src/run_pattern_study.py` and the lobe files. `src/core.py` and
`src/closed_loop.py` are unchanged since.

**Where the numbers are.**
- **Machine record:** `step0_check.json`. The exception is the prune-ledger steps quoted under
  "Summary"; they come from the scratch traces and `RUNLOG.md`.
- **Tables:** `TABLES.md`, assembled from the fragments that `make_tables.py step0_check.json`
  writes.
- **Rebuilding:** `make_report.py` rebuilds `step0_check.json` only from the per-session traces,
  which are not committed (`--work` points at them). The JSON is the stored record.

## Answer up front

**Fixed-structure conditions: no effect; the registered bar is met in all eight.** The eight are
orientation-4 LEARN, SHUFFLED and FROZEN; row-count LEARN, SHUFFLED and FROZEN; and the
RANDOM-PLATEAU and RANDOM-MEAN growth controls.

- In all 64 sessions no neuron spikes at step 0, and the step-0 sweep forms nothing, prunes
  nothing and draws no random numbers.
- Patch A, the registered counterfactual, skips the sweep at step 0. Under it the first 50 trials
  are bit-identical in 64 of 64 sessions.
- Post hoc, whole 600-trial runs are also identical. A row-count LEARN session (seed 0) under
  patch A matches the result file field by field.
- In these arms the step-0 sweep is the only sweep that ever runs. It is a no-op on every
  measured output. It does advance the growth cone's counter, but nothing reads that counter in
  these arms.

**Grown arms: the sweep adds no synapse at step 0, but it sets the prune cadence.** The step-0
sweep advances the sweep counter.

- **Patch A.** Every later prune pass falls one sweep (50 steps) later, and trajectories diverge
  in all 34 grown sessions run. The first differing spike count falls at:
  - trials 6–21 in the 16 v2 reruns;
  - trials 4–12 in the 16 reconstructions of the superseded first runs;
  - trials 8 and 15 in the 2 seed-0 runs of the first-run configuration under the current harness.
- **Patch B (post hoc).** It skips only the wiring and keeps the counter. It is bit-identical to
  the unpatched code over the first 50 trials in all 34. No 600-trial patch-B run was made.
- **Bar.** The registered bar for these arms is reporting only, so no pass or fail is claimed.

**Re-running paper numbers.** Under the registered bars, no paper number has to be re-run.

- The paper's numbers come from the code as it is, step-0 sweep included.
- The wiring half of the bug is inert there: zero synapses, and patch B is identical over
  50 trials.
- For the grown arms, "no re-run" is a judgement, not a registered result. The natural fix would
  move their trajectories:
  - synapse counts at trial 50 change by −9.7% to +2.7% (GROWN) and −18.6% to +28.6% (no
    homeostasis);
  - one whole GROWN session (seed 0) ends at 0.556 instead of 0.667.
- Its effect on their population statistics (mean, SD, collapse count, GROWN − FROZEN) is **not
  measured**.

**Step-0 spikes are measured, not proven to be impossible.** There were zero in 112 of 112
sessions. The closest neuron at build is 8.18 mV below threshold, against about 1 mV of per-step
noise. This holds at the default norepinephrine and acetylcholine levels, which the pattern studies
never change.

## The bug, as measured

`BrainNet.step` calls `GrowthCone.sweep` whenever `step_i % seek_interval == 0`, which includes
step 0 even when `seek_interval = 10**9`.

- **Wiring at step 0.** The spike-history buffer holds one column at step 0. Two neurons that both
  fired on that step would correlate at (T−1)/T = 0.998 (unbiased std, T = 500) and be wired
  (threshold 0.35).
- **What step 0 is.** The first step of every session is the first step of an unstimulated warm-up:
  V = V_rest + N(0, 2 mV), threshold −55 mV.
- **The sweep also prunes.** `prune_every = max(1, prune_interval // seek_interval)`.
  - **Fixed-structure arms** (both intervals 10⁹): the step-0 sweep calls `prune()`, which removes
    W < 0.005. No build has a weight below 0.005. The smallest existing weight is 0.035 in the
    random-control builds and 0.070 in the others, so nothing is removed.
  - **Grown arms** (seek 50, prune 200, so prune_every 4): the step-0 sweep does not prune, but it
    counts as sweep 1 toward the cadence. This is the route by which step 0 touches them, and
    neither the paper nor `PLAN.md` named it.

## Patches (applied only to scratch copies)

Patch A (registered counterfactual):

```diff
-        if self.step_i % self.params.seek_interval == 0:
+        if self.step_i > 0 and self.step_i % self.params.seek_interval == 0:
             new_synapses = self.growth.sweep(self.population, self.synapses)
```

Patch B (**post hoc**, chosen after patch A diverged, to isolate the cause):

```diff
         if self.step_i % self.params.seek_interval == 0:
-            new_synapses = self.growth.sweep(self.population, self.synapses)
+            if self.step_i == 0:
+                self.growth.step_count += 1   # skip the wiring, keep the prune cadence
+            else:
+                new_synapses = self.growth.sweep(self.population, self.synapses)
```

**v1 probe-harness reconstruction.** This is post hoc and used only for the superseded first-run
growth files. It is the current `pattern_battery.py` minus the line that suspends seek and prune
during probes, `p.seek_interval = 10 ** 9; p.prune_interval = 10 ** 9` in
`PatternLoop.probe_detail`. The full diff is in `step0_check.json` → `patch_diffs`.

## Method

- **Rebuilding.** For every (result file, condition, seed), the network and loop were rebuilt as
  `run_session` builds them, from each file's own configuration. `group_size` 20 and
  `exemplar_reps` 10 are not stored in the files; they use the harness defaults, which exact
  reproduction confirms.
- **What was recorded:**
  - synapse counts after build, after step 0, after the 300-step warm-up, after trial 1 and after
    50 trials;
  - spikes at step 0;
  - a hash of the RNG state around every sweep;
  - per-step spike counts, choices and motor counts.
- **Reproduction.** Each session was compared with its result file on block-0 accuracy,
  first-batch training accuracy and the recorded synapse counts.
  - The orientation-4, row-count, random-control and v2 growth files reproduce exactly on these
    fields: six files (ten file-condition rows), every session.
  - The superseded first-run growth files reproduce 0 of 16 under the current harness and 16 of 16
    under the v1 reconstruction.
  - Post hoc, whole 600-trial equality with the result file was checked for four sessions: row-count
    LEARN seed 0, GROWN v2 seed 0, and v1 seeds 0 and 1.
- **Counterfactual.** Patched vs pristine from the same seed over the first 50 trials.
  "Bit-identical" means equal per-step spike counts, choices, motor counts, per-trial synapse counts
  and final state hashes.
- **Instrumentation neutrality.** Uninstrumented `run_session` runs gave the same final state hashes,
  training accuracy and synapse counts as the instrumented ones in 4 of 4 sessions (row-count
  LEARN, SHUFFLED and FROZEN, and GROWN v2, all seed 0).
- **Coverage and compute.** 2 workers, 1 torch thread each; 112 session rows.
  - Patch A was run for the registered seed 0 of every condition. It was **extended** beyond the
    plan to all seeds wherever the harness reproduces the file (98 rows).
  - Patch B was run for seed 0 of every condition and all seeds of the grown arms.

## Summary

| study | conditions | sessions | spikes at step 0 | formed / pruned at step 0 | patch A, 50 trials | patch B |
|---|---|---|---|---|---|---|
| orientation-4 controls (`pattern_study8.json`, **500** trials) | LEARN, SHUFFLED, FROZEN | 24 | 0 | 0 / 0 | identical 24/24 | identical (seed 0) |
| row-count controls (`rowcount_study.json`) | LEARN, SHUFFLED, FROZEN | 24 | 0 | 0 / 0 | identical 24/24 | identical (seed 0) |
| growth controls (`rowcount_random.json`, `rowcount_random_mean.json`) | RANDOM-PLATEAU, RANDOM-MEAN | 16 | 0 | 0 / 0 | identical 16/16 | identical (seed 0) |
| GROWN, v2 rerun (`rowcount_grown_v2.json`) | LEARN | 8 | 0 | 0 / 0 | **diverges 8/8** (trial 8–21) | identical 8/8 |
| GROWN no-homeostasis, v2 (`rowcount_grown_nohomeo_v2.json`) | LEARN | 8 | 0 | 0 / 0 | **diverges 8/8** (trial 6–14) | identical 8/8 |
| superseded first-run grown files, v1-harness reconstruction | LEARN | 16 | 0 | 0 / 0 | diverges 16/16 (trial 4–12) | identical 16/16 |
| superseded first-run grown files, current harness (file not reproduced) | LEARN | 16 | 0 | 0 / 0 | seed 0 only: diverges 2/2 | seed 0: identical 2/2 |

That is 112 sessions in total: 64 fixed-structure and 48 grown, 34 of them with patch A run.
`PLAN.md` calls the orientation-4 controls a 600-trial study. They ran 500 trials, as their file
and the paper's method say; `PLAN.md` is left unedited.

**Grown-arm divergence under patch A (descriptive).** Synapse change at trial 50, by seed:

- **GROWN v2:** −1.0, −1.1, +0.3, +2.7, +0.3, +0.7, +0.4 and −9.7% (mean absolute 2.0%).
- **No-homeostasis v2:** +13.1, −5.9, +28.6, −18.6, −15.5, +13.5, +3.7 and −5.1% (mean absolute
  13.0%).

The prune ledgers of GROWN v2 seed 0 show the mechanism. These are from the scratch traces, not
the JSON.
- **Prune passes:** the first non-empty ones fall at steps 5500, 5700 and 5900 in the original and
  under patch B, and at 5550, 5750 and 5950 under patch A.
- **Growth events:** the first ones (step 4650) are identical in all three.

How removing a few sub-0.005 synapses alters later spikes was not isolated. The trajectories
decorrelate within a few trials.

**One whole grown session under patch A (n = 1, post hoc).** GROWN v2 seed 0 ends at 0.556
instead of 0.667 held-out, a difference of 2 of 18 probes. That is 0.84 of the between-seed SD
(0.133). One session cannot say whether the distribution moves.

## Scope

**Not measured:**
- the position-invariant runs and their credit-isolation variants;
- the consolidation-rate and isolation sweeps;
- the per-pixel baselines;
- the agent demonstration and task comparison;
- the passkey-lobe runs under `docs/passkey/`;
- the recognition-task screen and study under `docs/recog/`.

"Unmeasured" is the right label for these, not "unaffected".

**Other notes on scope:**
- The 6000-trial run's constant synapse count (32 of 32 sessions) is a check of its stored files,
  not a re-run.
- The passkey lobe sets `seek_corr_threshold = 2.0`. That stops the step-0 sweep from wiring
  anything, but the sweep, and its prune pass, still run.
- The no-op claim for the fixed arms is bounded to two measured facts, in the configurations
  measured: zero step-0 spikes, and no built weight below the prune threshold.

## A provenance finding outside the registered question (already acted on)

While reproducing the result files, this check found that the paper's growth numbers came from the
**first** runs of the two growth arms, not the reruns:

| statistic | first runs (`rowcount_grown.json`, `_nohomeo.json`) | reruns (`_v2.json`) | where the paper printed it |
|---|---|---|---|
| GROWN held-out accuracy | 0.562 ± 0.124 | 0.590 ± 0.133 | abstract, table, text |
| GROWN synapses (mean) | 6547 | 7370 | table |
| GROWN − FROZEN | −0.167, 8 of 8, p_Holm 0.023 | −0.139, 7 of 8, p_Holm 0.21 | abstract, table, text |
| GROWN collapses | 2 of 8 | 0 of 8 | abstract, table, text |
| no-homeostasis collapses | 4 of 8 | 3 of 8 | table, text |

- **Why the first runs differ.** Their probe harness froze the weight rules but not the growth
  cone (`docs/growth_cone_experiment.md`, Correction box).
- **Reproduction.** The first-run files reproduce 0 of 16 under the current harness and 16 of 16
  with the one-line harness difference restored. Whole 600-trial equality also holds for two of
  them (seeds 0 and 1). This strongly supports, but does not prove, that this line is the only
  difference.
- **Where it stands now.** The analysis scripts already read v2. The paper has since been corrected
  to v2 (`docs/growth_v2_correction.md`), and `docs/verify_growth_numbers.py` now passes against
  it.

## Housekeeping

- **`RUNLOG.md`** records every step. It also records one mistake: for about a minute a syntax
  error in `check_step0.py` made nine workers exit with no output. They were re-run in a repair
  pass; no result was affected.
- **Files:**
  - `check_step0.py` (worker and driver);
  - `make_report.py` (builds `step0_check.json` from the uncommitted traces);
  - `make_tables.py`;
  - `min_weight_margin.py` and its `.json` (build-margin measurement).
- **Authorship.** This report was written by the orchestrator from the investigator's output; an
  independent audit's corrections were applied on 2026-10-15.
