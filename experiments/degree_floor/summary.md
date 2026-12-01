# Degree floor vs legacy cap: result

Run 2026-12-01 on the RTX 3070 with the batched GPU engine: three arms from
21:21 to 21:46, then the capped-floor addendum arm from 21:58 to 22:00. The design was set in `PLAN.md` before any results. The command is in
`run_all.sh`, the analysis in `analyze.py`, and every number below is in `stats.json`.

## Answer

**The floor rule makes grown networks learn worse.** On the paper's growth setup
(rowcount, N = 150, lr 0.005, 600 trials, 32 paired seeds), held-out accuracy falls
from 0.634 (legacy cap) to 0.489 (floor), a paired difference of
**-0.145 [-0.217, -0.075]**, p_Holm = 0.0012, d_z = -0.69. Floor is worse in 20 of 32
seeds, better in 6, and tied in 6. It is also worse than the fixed-structure
reference, by -0.188 [-0.263, -0.111] (p_Holm = 0.0002). The legacy-cap growth arm
does not differ from fixed structure: -0.042 [-0.097, +0.012], p_Holm = 0.17. That
matches the sign the paper reports.

All three validity checks passed:

- **V1:** legacy plateaus at 7696 synapses (CPU v2: 7370).
- **V2:** no floor network ever fell below 7500 = 50 × 150.
- **V3:** fixed-structure networks never changed.

## Addendum: floor with the cap restored (GROWN-FLOOR-CAP)

This arm was added after the result above, with its contrasts and check written
into `PLAN.md` first. Its flags are `--degree-mode floor --max-out-degree 50`.

**Restoring the cap does not help, and neither density nor collapse explains the
deficit.** At legacy's density (7520 synapses at the end, vs 7696) and with no
collapses (0/32), the capped floor scores 0.494:

- **Capped floor vs legacy:** -0.141 [-0.220, -0.059], p_Holm = 0.0052,
  d_z = -0.60. It is worse in 25 seeds and better in 7.
- **Capped floor vs uncapped floor:** +0.005 [-0.095, +0.106], p_Holm = 0.95.

The capped and uncapped floor arms both fall behind legacy by trial 180, as
`fig_curves.png` shows. What the two floor arms share is the floor rule itself:

- **Top-ups.** From the first sweep after step 0, every neuron is filled to 50
  outgoing synapses, ranked by correlation with no threshold, at weight
  `prune_threshold`. Legacy reaches the same density gradually, by about trial 300.
- **Protected pruning.** Pruning never takes a neuron below 50.

This study does not separate those two.

**V4 failed as written, but the cap works.** The check said every count would be
<= 7500. The maximum was 7680. Nine neurons per network are built with more than
50 outgoing synapses (162-178 extra in seeds 0-2). `max_out_degree` stops growth; it does not remove
synapses a neuron already has, so those extras leave only through pruning.
Seed 1, for example, goes 7660 → 7581 across the session. The bound I wrote
should have been 7500 plus the built excess. The minimum, 7500, confirms the floor.

## Arms

| arm | held-out acc | exemplars /18 | synapses: start / peak / end | median peak rate | mean w | collapses |
|---|---|---|---|---|---|---|
| FIXED | 0.677 ± 0.111 | 12.7 | 2627 / 2627 / 2627 | 3.9 Hz | 0.379 | 0/32 |
| GROWN-LEGACY | 0.634 ± 0.127 | 10.6 | 2627 / 7718 / 7696 | 5.6 Hz | 0.178 | 0/32 |
| GROWN-FLOOR | 0.489 ± 0.195 | 7.6 | 2627 / 12842 / 10590 | 5.2 Hz | 0.102 | 7/32 |
| GROWN-FLOOR-CAP | 0.494 ± 0.195 | 8.0 | 2627 / 7631 / 7520 | 4.2 Hz | 0.123 | 0/32 |

Chance is 0.333. A collapse means the network ends below 60% of its own peak
synapse count. "Peak rate" is each session's peak population rate.

## Pre-specified family (paired sign-flip, Holm)

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| GROWN-FLOOR - GROWN-LEGACY | -0.145 | [-0.217, -0.075] | 0.0006 | 0.0012 | -0.69 | 6 / 6 / 20 |
| GROWN-LEGACY - FIXED | -0.042 | [-0.097, +0.012] | 0.166 | 0.166 | -0.26 | 12 / 6 / 14 |
| GROWN-FLOOR - FIXED | -0.188 | [-0.263, -0.111] | 0.0001 | 0.0002 | -0.84 | 5 / 4 / 23 |

Addendum family (Holm over two):

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| GROWN-FLOOR-CAP - GROWN-LEGACY | -0.141 | [-0.220, -0.059] | 0.0026 | 0.0052 | -0.60 | 7 / 0 / 25 |
| GROWN-FLOOR-CAP - GROWN-FLOOR | +0.005 | [-0.095, +0.106] | 0.95 | 0.95 | +0.02 | 15 / 1 / 16 |

## What the uncapped floor does to structure (descriptive, not pre-specified)

- **Density.** Without a cap, growth does not stop near 50 outgoing synapses per
  neuron. The median peak is 14431 synapses, about 96 per neuron, against legacy's
  7718. Mean weight falls to 0.102, from 0.178 under legacy.
- **Grow-then-crash.** Seven of 32 floor networks grow to roughly 12-15k synapses
  and are then pruned down to about half (end/peak 0.51-0.61). Pruning stops at the
  floor; the lowest end count is exactly 7500. Legacy networks never do this.
  Smaller crashes are common too. Seed 0's count went 10364 → 12490 → 7841 across
  two 50-trial samples. It is not counted as a collapse because it regrew to 9281.
- **The collapses carry much of the effect, but not all of it.** The 7 collapsed
  seeds finish at 0.279, below chance, and are -0.314 against their legacy pairs.
  The 25 intact floor seeds are still -0.098 against legacy. Within the floor arm,
  accuracy tracks the final synapse count (Spearman ρ = 0.67), which mostly
  separates collapsed from intact seeds. It does not track the peak count
  (ρ = 0.25) or the peak rate (ρ = 0.28).
- **Firing rate is not the mechanism on average.** Median peak rates are
  similar (5.2 Hz floor, 5.6 Hz legacy). A few floor seeds run away, with a
  maximum of 348 Hz, which is why the floor arm's mean peak rate is 16.8 Hz.

## Limits

- GPU records are repeatable, but they are not the CPU runner's numbers, because
  the noise comes from a different generator. The legacy and fixed arms land close
  to the published CPU values (legacy plateau 7696 vs 7370), but the paper's
  numbers are not reproduced here and should not be compared directly.
- One setup only: one task, one N, one learning rate, one trial count. The floor
  may behave differently at another density or with homeostasis tuned for denser
  networks. That was not tested.
- The capped arm rules out density and collapse, but it does not say which part
  of the floor rule hurts. Separating the top-ups from protected pruning needs
  two more arms: floor top-ups with unprotected pruning, and protected pruning
  without top-ups.
- Timing: each arm takes about 2 minutes on the GPU when nothing else is
  running. The first floor and legacy arms took about 11 minutes because other
  work was running on the machine at the same time. A rerun of the legacy arm
  alone took 121 s and reproduced all 32 records exactly (`wall_s` aside).

## Files

- `PLAN.md`: the design, set before the run.
- `run_all.sh`: the three arms.
- `log_run.txt`, `log_run_cap.txt`: the run logs.
- `analysis_output.txt`: what `analyze.py` prints.
- `runs/<arm>/`: per-session records (`sessions/`), logs, `aggregate.json` and the
  runner's figures.
- `analyze.py`: the analysis; it writes `stats.json`, `fig_endpoint.png` and `fig_curves.png`.
