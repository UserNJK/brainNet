# A task between row-count and position-invariant: screen and study

Run 2026-10-14 against `PLAN.md`, which was registered before any code or run. The screen is
described in full in `SCREEN.md`. The study's numbers come from `results.json`, written by
`analyze.py` from the 24 session files in `study/sessions/`. The figure is `fig_recog.png`
(`make_figs.py`). Anything not in `PLAN.md` is labelled **post hoc**.

## Answer up front

- **The task.** The registered selection rule chose `hv4`: horizontal vs vertical lines of four
  pixels on a 4×4 sheet, with the direct pixel→motor pathway plus reservoir, `p_pix_res` 0.5 and
  `w_ff` 0.6. It meets all four screening criteria:
  - routing 0.51;
  - per-pixel association vote and naive Bayes exactly 0.50;
  - not linearly separable (best linear readout of pixels 7 of 8 exemplars);
  - pair-product readout 1.00.
- **Feasibility bar (NCM ≥ 0.75 and SNR ≥ 1): not met by any of the 24 configurations.** The
  chosen one has a frozen-reservoir nearest-class-mean (NCM) of 0.680 and an exemplar SNR of 2.75.
  - On the study's own eight network seeds (**post hoc**) its NCM is 0.597 ± 0.058, and its
    offline linear readout is 0.691 ± 0.044.
- **"Learned" bar: not met, and the contrasts go the wrong way.** LEARN ends at 0.359 ± 0.126
  against 0.522 ± 0.062 for SHUFFLED and 0.497 ± 0.048 for FROZEN (chance 0.50).
  - LEARN − SHUFFLED is −0.162 and LEARN − FROZEN is −0.137. LEARN is lower in 8 of 8 seeds in
    both, exact two-sided p = 0.0078 each, p_Holm = 0.016 each.
  - The registered bar asks for positive contrasts, so it fails. The rule makes the network
    significantly *worse* than either control.
- **"Beyond a linear readout" bar: not met.** LEARN's mean endpoint, 0.359, is far below the
  linear bound (0.875). No seed solves all 8 exemplars (7 of 8 seeds needed); LEARN solves 1–3
  of 8.
  - This bar was out of reach of the representation itself. The best offline linear readout of
    the frozen reservoir's counts reaches only about 0.75–0.78 (`SCREEN.md`, section 7). A
    failure of this bar alone would not separate the rule from the representation, but the
    "learned" bar settles it here.
- **Outcome under `PLAN.md`: not learned.**
  - The plan names the representation as the first suspect when the feasibility bar is missed.
  - The data add something the plan did not anticipate: LEARN is below chance in all 8 seeds
    (**post hoc**: −0.141, p = 0.0078 two-sided). A weak representation predicts chance, which is
    where SHUFFLED and FROZEN sit. It does not predict below chance.

## The study

- **Design.** Eight paired network seeds × LEARN / SHUFFLED / FROZEN; η = 0.005; 600 trials;
  `N` 200.
- **Training and test.** Training and testing both use the eight clean exemplars. A held-out
  split was not used, as `PLAN.md` explains.
- **Test blocks.** Balanced blocks at trials 0, 120, …, 600, each with 80 presentations
  (`--block-reps 10`, a precision choice not fixed by the plan).
- **Run.** The exact command is in `results.json` → `provenance.argv`. It took 63 minutes on 4
  workers, and all 24 sessions ran from one source version (`sessions_match_current_src`).

| condition | endpoint (trial 600) | mean of last two blocks | exemplars solved (of 8) | seeds above chance |
|---|---|---|---|---|
| LEARN | **0.359 ± 0.126** | 0.383 ± 0.111 | 1.75 (1–3) | 0 of 8 |
| SHUFFLED | 0.522 ± 0.062 | 0.532 ± 0.020 | 3.62 | 5 of 8 |
| FROZEN | 0.497 ± 0.048 | 0.485 ± 0.043 | 3.75 | 4 of 8 |

| contrast (endpoint) | mean | 95% bootstrap CI | seeds lower | exact p | p_Holm | d_z |
|---|---|---|---|---|---|---|
| LEARN − SHUFFLED | −0.162 | −0.239 to −0.092 | 8 of 8 | 0.0078 | 0.016 | −1.41 |
| LEARN − FROZEN | −0.137 | −0.208 to −0.073 | 8 of 8 | 0.0078 | 0.016 | −1.30 |

The bootstrap intervals at n = 8 under-cover (about 88% for a nominal 95%).

**The decline is gradual.** LEARN's block means are 0.494, 0.461, 0.433, 0.395, 0.406 and 0.359.
LEARN − SHUFFLED grows from 0.000 at trial 0 to −0.066, −0.109, −0.136 and −0.162 (post hoc).

**It is in the reward too, not only the test.** LEARN's training-trial accuracy (the reward
it receives) falls from 0.46 in the first batch to 0.34–0.41 in the last batches. SHUFFLED and
FROZEN stay near 0.5. Training reward and test scoring use the same labels, and the two agree
seed by seed. So this is anti-learning by the network, not a scoring inversion.

**One integrity check failed.** The trial-0 block is not identical across conditions for every
seed:
- LEARN and SHUFFLED are identical in all 8 seeds.
- FROZEN differs slightly in seeds 0, 4 and 5 (0.550 vs 0.5625; 0.475 vs 0.4375; 0.5875 vs
  0.5625), presumably because its warm-up runs with plasticity off.
- This does not touch the LEARN − SHUFFLED contrast, and the FROZEN differences are within one
  presentation-level step.

## The screen, in brief (full account in `SCREEN.md`)

- **Candidates.** Four candidate tasks (the position-invariant reference, `hv4`, and adjacent
  pairs on a 3×3 and a 4×4 torus) × two architectures × three input settings = 24 configurations,
  each probed on the frozen network with 50 presentations per exemplar.
- **Criteria.** All four tasks pass criteria 1–4, so all 24 were eligible. The highest NCM is
  `hv4`-full at (0.5, 0.6), 0.680, one presentation ahead of the runner-up.
- **Feature window.** The plan does not name it. The window (`all`, the full 120 steps) was fixed
  before the screen, from the validation. With the 60-step stimulus window the rule would have
  picked the reference task.
- **Validation of the probe.**
  - It reproduces the stored position-invariant NCM of 0.517, but **not** the stored 0.687 (ours
    0.543 ± 0.027 at the same configuration).
  - The stored pixel NCM of 0.507 should be exactly 0.5, because the class pixel means are
    identical.
  - No definition of the earlier exemplar SNR survives. This work defines it as
    between-exemplar over within-exemplar variance.
- **Readout-gain calibration (diagnostic, not in the plan).** A solution installed in the existing
  reservoir→motor synapses would be visible to the decode only weakly. Accuracy rises from 0.52 to
  about 0.59–0.61, against 0.50–0.55 for the same gains on permuted preferences.

## Comparison

| task | private pixels | per-pixel vote | linearly separable | outcome |
|---|---|---|---|---|
| orientation-4 | yes | — | yes | learned (0.88 vs 0.26 / 0.24) |
| row-count | none | 1.000 | yes | learned (0.73 at 600 trials; 0.68 plateau) |
| position-invariant (3×3) | none | 0.50 | no (5 of 6) | not learned (3 seeds; LEARN 0.55 / 0.60 in two architectures) |
| **hv4 (4×4)** | **none** | **0.50** | **no (7 of 8)** | **not learned; LEARN below both controls and below chance, 8 of 8 seeds** |

## Interpretation (observational; nothing here was manipulated)

**What the screen says about the representation.** The reservoir tells the eight exemplars apart
(SNR 2.75) but barely separates the two classes (class SNR 0.002). A readout has to map each
exemplar to its class one by one. That is a harder job for a reward-driven winner-take-all readout
than for an offline fit.

**Why LEARN might go below chance.** A candidate explanation, untested, lies in the task's
geometry:
- Two lines of the same class share no pixel.
- Each horizontal line shares exactly one pixel with each vertical line.
- A reward-driven update after a horizontal line strengthens that line's pixels' (and their
  reservoir partners') drive toward "horizontal". This does nothing for the other horizontal
  lines, and it pushes every vertical line toward the wrong answer through the shared pixel.
- Repeated over training, per-pixel association learned from recent trials generalises in the
  wrong direction, which would explain a rule that lowers its own reward.
- The position-invariant task has the same geometry on a 3×3 sheet, where LEARN was not below
  chance in three seeds. That study is too small to say whether the effect is new here.
- A test would record the pixel→motor and reservoir→motor weights by class over training, or
  remove the direct pixel→motor pathway (the reservoir-only architecture).

## Deviations from `PLAN.md` and notes

- **Block repetitions.** `--block-reps 10` was a precision choice; the plan does not fix it.
- **Feature window.** `all` was fixed before the screen. The plan does not name a window.
- **Probe and SNR.** The feasibility probe is a re-implementation (the original script is not in
  the repository), and the SNR definition is new. Both are validated against the stored file only
  partly, as above.
- **The linear bar.** The second bar (0.875) is above the representation's own offline linear
  ceiling (about 0.75–0.78). The plan did not know this when it was registered.
- **Working tree.** The study ran from a working tree with uncommitted changes to `src/`. Every
  session records the same source hash, and the changes it contains are the additive task
  definitions and the lobe code.
- **Linear bound.** `scipy` is absent, so `pattern_battery.linear_bound` returns −1 here. The new
  exact solver `linear_bound_exact` gives 7 of 8 for `hv4`. It matches brute force on small cases
  (`tests/test_recog_tasks.py`).
