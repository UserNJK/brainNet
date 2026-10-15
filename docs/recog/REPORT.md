# A task between row-count and position-invariant: screen and study

Run 2026-10-14 against `PLAN.md`, which was registered before any code or run. The screen is
reported in full in `SCREEN.md`. The study's numbers come from `results.json`, which `analyze.py`
writes from the 24 session files in `study/sessions/`. The figure is `fig_recog.png`
(`make_figs.py`). Anything not in `PLAN.md` is labelled **post hoc**.

## Answer up front

- **The chosen task.** The registered selection rule picked `hv4`: horizontal vs vertical lines of
  four pixels on a 4×4 sheet. The configuration has the direct pixel→motor pathway plus the
  reservoir, `p_pix_res` 0.5, `w_ff` 0.6 and pixel→motor weight 0.6.
- **It meets all four screening criteria:**
  - routing baseline 0.51;
  - per-pixel association vote and naive Bayes exactly 0.50;
  - not linearly separable (the best linear readout of pixels gets 7 of 8 exemplars);
  - pair-product readout 1.00.
- **Feasibility bar (NCM ≥ 0.75 and SNR ≥ 1): not met by any of the 24 configurations.** The chosen
  one has a frozen-reservoir nearest-class-mean (NCM) of 0.680 and an exemplar SNR of 2.75.
  - On the study's own eight network seeds (**post hoc**), its NCM is 0.597 ± 0.058.
  - Its offline linear readout of reservoir counts is 0.691 ± 0.044 (range 0.628–0.755).
- **"Learned" bar: not met.** Both contrasts are significant in the wrong direction.

  | | LEARN | SHUFFLED | FROZEN |
  |---|---|---|---|
  | final-block accuracy (chance 0.50) | 0.359 ± 0.126 | 0.522 ± 0.062 | 0.497 ± 0.048 |

  - LEARN − SHUFFLED = −0.162 and LEARN − FROZEN = −0.137.
  - LEARN is lower in 8 of 8 seeds in both comparisons (exact two-sided p = 0.0078 each,
    p_Holm = 0.016 each).
  - The bar asks for positive contrasts.
- **"Beyond a linear readout" bar: not met.** LEARN's mean endpoint (0.359) is far below the linear
  bound (0.875). No seed solves all 8 exemplars (7 of 8 seeds were needed); LEARN solves 1–3.
  - **Post hoc:** this bar sits above every offline linear readout of the frozen reservoir that we
    measured. A failure of this bar alone could therefore not separate the rule from the
    representation.
- **Outcome under `PLAN.md`: not learned.** The plan names the representation as the first suspect
  when the feasibility bar is missed. Two further points are not registered:
  - **Post hoc:** LEARN is also below chance in all 8 seeds (−0.141, exact p = 0.0078).
  - **Inference, not a test:** a weak representation with unbiased learning would leave LEARN near
    chance, where both controls sit. Going below chance needs a learning process that is
    systematically wrong (see Interpretation).

## The study

**Design.**
- Eight paired network seeds × LEARN / SHUFFLED / FROZEN; η = 0.005; 600 trials; `N` 200.
- Training and testing both use the eight clean exemplars; no held-out split, for the reason
  `PLAN.md` gives.
- Balanced test blocks at trials 0, 120, …, 600, each of 80 presentations (`--block-reps 10`, a
  precision choice not fixed by the plan).
- "Exemplars solved" counts the exemplars answered correctly on more than half of a 20-presentation
  sweep at the end of the session.
- The command is in `results.json` → `provenance.argv`. The study took 63 minutes on 4 workers.

| condition | endpoint (trial 600) | mean of last two blocks (registered secondary) | exemplars solved (of 8) | seeds above chance |
|---|---|---|---|---|
| LEARN | **0.359 ± 0.126** | 0.383 ± 0.111 | 1.75 (1–3) | 0 of 8 |
| SHUFFLED | 0.522 ± 0.062 | 0.532 ± 0.020 | 3.62 | 5 of 8 |
| FROZEN | 0.497 ± 0.048 | 0.485 ± 0.043 | 3.75 | 4 of 8 |

| contrast (endpoint) | mean | 95% bootstrap CI | seeds lower | exact p | p_Holm | d_z |
|---|---|---|---|---|---|---|
| LEARN − SHUFFLED | −0.162 | −0.239 to −0.092 | 8 of 8 | 0.0078 | 0.016 | −1.41 |
| LEARN − FROZEN | −0.137 | −0.208 to −0.073 | 8 of 8 | 0.0078 | 0.016 | −1.30 |

- **The CIs** are percentile bootstraps over seeds (20,000 resamples, `analyze.py`). At n = 8 such
  intervals cover about 88% for a nominal 95%. That figure comes from the simulation in
  `docs/verify_growth_numbers.py`, which gives 0.885 on normal data.
- **Secondary endpoint, outside the Holm family.** On the last-two-block mean, LEARN − SHUFFLED is
  −0.149 (8 of 8 lower, p = 0.0078) and LEARN − FROZEN is −0.102 (7 of 8 lower, p = 0.016).

**Post hoc: the decline is gradual.** LEARN − SHUFFLED by trial:

| trial | 0 | 120 | 240 | 360 | 480 | 600 |
|---|---|---|---|---|---|---|
| LEARN − SHUFFLED | 0.000 | −0.008 | −0.066 | −0.109 | −0.136 | −0.162 |

**Post hoc: training reward falls too.**
- **The drop.** LEARN's training-trial accuracy, which is the reward it receives, falls from 0.46
  in the first batch to 0.34–0.41 in the last three. SHUFFLED and FROZEN stay near 0.5.
- **Why this is not a mapping error.** Training reward and test scoring share the label definition
  (the class index is the index of the exemplar set in both). So their agreement cannot, on its
  own, exclude a mapping error. What does argue against one: the same label and reward code path
  learns orientation-4 and row-count in the right direction.

**One integrity check failed.** The trial-0 block is not identical across conditions for every
seed:
- LEARN and SHUFFLED are identical in all 8 seeds.
- FROZEN differs in seeds 0, 4 and 5 by 1, 3 and 2 presentations of 80 (0.550 vs 0.5625; 0.475 vs
  0.4375; 0.5875 vs 0.5625), presumably because its warm-up runs with plasticity off.
- This does not touch the LEARN − SHUFFLED contrast.

## The screen, in brief (full account in `SCREEN.md`)

- **What was screened.** Four candidate tasks (the position-invariant reference, `hv4`, and adjacent
  pairs on a 3×3 and a 4×4 torus) × two architectures × three input settings = 24 configurations.
  - Two of the input settings are shared by all tasks. The third is task-specific: fixed in
    `screen.py` by a rule that matches the fraction of reservoir neurons receiving two or more
    active pixels.
  - Each configuration was probed once (network seed 0) on the frozen network, with 50
    presentations per exemplar.
- **Pixel→motor weight.** The new tasks run with the weight rescaled to 0.8·3/k (0.6 for `hv4`, 1.2
  for the pair tasks). This keeps the total pixel drive at the value calibrated for three active
  pixels. The plan does not register this change.
- **Selection.** All four tasks pass criteria 1–4, so all 24 configurations were eligible. The
  highest NCM is `hv4`-full at (0.5, 0.6): 0.680, one presentation ahead of the runner-up. One seed
  per configuration does not resolve the top three.
- **Feature window.** The plan does not name one. The `all` window (the full 120 steps) was chosen
  from the validation. `validation.json` was written 25 minutes before `screen.json`, but the
  RUNLOG entry for the screen was written afterwards, so this timing is not independently
  registered. With the 60-step stimulus window, the rule would have picked the reference task.
- **The probe's validation.**
  - It reproduces the stored position-invariant NCM of 0.517, but **not** the stored 0.687 (ours is
    0.543 ± 0.027 at the same configuration).
  - The stored pixel NCM of 0.507 should be exactly 0.5, because the class pixel means are
    identical.
  - No definition of the earlier exemplar SNR survives. Here it is between-exemplar variance over
    within-exemplar variance.
- **Readout-gain calibration (diagnostic, not in the plan).** It asks whether a solution installed in
  the existing reservoir→motor synapses would be visible to the decode. Only weakly:
  - at n = 960 presentations, accuracy rises from 0.520 (b = 1) to at most 0.591;
  - at n = 320 the best is 0.609, against a b = 1 baseline of 0.559;
  - the same gains on randomly permuted preferences give 0.50–0.55.

## Comparison

| task | private pixels | per-pixel vote | linearly separable | outcome | source |
|---|---|---|---|---|---|
| orientation-4 | yes | — | yes | learned (0.88 vs 0.26 / 0.24, 8 seeds) | `pattern_study8.json` |
| row-count | none | 1.000 | yes | learned (0.73 at 600 trials; 0.68 plateau) | `rowcount_stats.json`, `rowcount_baselines.json`, `rowcount_long/` |
| position-invariant (3×3) | none | 0.50 | no (5 of 6) | not learned (LEARN 0.55 / 0.60 in two architectures, 3 seeds; controls 1 seed each; earlier protocol with live-network test blocks) | `posinv_full.json`, `posinv_resonly.json` |
| **hv4 (4×4)** | **none** | **0.50** | **no (7 of 8)** | **not learned; LEARN below both controls and below chance, 8 of 8 seeds** | `recog/results.json` |

`docs/task_comparison.json` gives other learner values for orientation-4 and position-invariant
(0.5625, 0.583 and 0.575). That file is a separate summary that this report does not reconcile, and
its values are not used here.

## Interpretation (observational; nothing here was manipulated)

**The representation.**
- The reservoir tells the eight exemplars apart (SNR 2.75) but barely separates the two classes
  (class SNR 0.002), so a readout must map each exemplar to its class one by one.
- **Conjecture:** that could be harder for a reward-driven winner-take-all readout than for an offline
  fit. The comparison is not like for like: the offline readout uses reservoir counts only, while
  LEARN also has the direct pixel→motor pathway.

**Why LEARN might go below chance (a candidate explanation, untested).**
- Two lines of the same class share no pixel, and each horizontal line shares exactly one pixel with
  each vertical line.
- A reward-driven update after a horizontal line strengthens the drive of that line's pixels (and
  their reservoir partners) toward "horizontal". That does nothing for the other horizontal lines,
  and it pushes every vertical line toward the wrong answer through the shared pixel.
- Repeated over training, per-pixel association from recent trials would generalise in the wrong
  direction. That could explain a rule that lowers its own reward.
- The 3×3 position-invariant task has the same geometry. There LEARN was not below chance in three
  seeds, too small a study to say whether the effect is new.
- **Tests:** record the pixel→motor and reservoir→motor weights by class over training, or remove the
  direct pixel→motor pathway (the reservoir-only architecture).

## Deviations from `PLAN.md` and notes

- **Block repetitions.** `--block-reps 10` was a precision choice; the plan does not fix it.
- **Pixel→motor weight.** It was rescaled to 0.8·3/k for the new tasks (see the screen).
- **Input grid.** The third input point of the screen grid is task-specific (see the screen).
- **Feature window.** `all` was chosen from the validation; the plan does not name a window.
- **Probe and SNR.** The feasibility probe is a re-implementation, because the original script is not
  in the repository, and the SNR definition is new. The stored file validates both only partly
  (above).
- **Linear-bar ceiling.** The second bar (0.875) lies above every offline linear readout of the frozen
  reservoir we measured (post hoc):
  - 0.691 ± 0.044 over the eight study seeds;
  - 0.7475 for seed 0 at the default penalty;
  - up to 0.78 for seed 0 when the penalty is tuned on the same folds.

  This was not known when the plan was registered.
- **Source tree.** The study ran from the then-uncommitted source: `provenance` records git SHA
  5d22e15 with `git_dirty: true`. Every session's `code_sha256` matches the source committed
  afterwards in 0117c67.
  - The uncommitted changes touched `src/pattern_battery.py` (the additive task definitions and
    `linear_bound_exact`), `src/run_pattern_study.py` (the `--task` choices and net overrides;
    position-invariant behaviour preserved), and `src/lobe.py`, `src/lobe_gpu.py` and
    `src/run_passkey.py` (the sparse lobe code, not used by this study).
- **Linear bound.** `scipy` is absent, so `pattern_battery.linear_bound` returns −1 here. The exact
  solver `linear_bound_exact` gives 7 of 8 for `hv4` and matches brute force on small cases
  (`tests/test_recog_tasks.py`).
