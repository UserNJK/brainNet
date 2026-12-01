# Degree floor vs legacy cap: result

Run 2026-12-01, 21:21-21:46 (24 min for 96 sessions on the RTX 3070, batched GPU
engine). The design was set in `PLAN.md` before any results. The command is in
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

## Arms

| arm | held-out acc | exemplars /18 | synapses: start / peak / end | median peak rate | mean w | collapses |
|---|---|---|---|---|---|---|
| FIXED | 0.677 ± 0.111 | 12.7 | 2627 / 2627 / 2627 | 3.9 Hz | 0.379 | 0/32 |
| GROWN-LEGACY | 0.634 ± 0.127 | 10.6 | 2627 / 7718 / 7696 | 5.6 Hz | 0.178 | 0/32 |
| GROWN-FLOOR | 0.489 ± 0.195 | 7.6 | 2627 / 12842 / 10590 | 5.2 Hz | 0.102 | 7/32 |

Chance is 0.333. A collapse means the network ends below 60% of its own peak
synapse count. "Peak rate" is each session's peak population rate.

## Pre-specified family (paired sign-flip, Holm)

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| GROWN-FLOOR - GROWN-LEGACY | -0.145 | [-0.217, -0.075] | 0.0006 | 0.0012 | -0.69 | 6 / 6 / 20 |
| GROWN-LEGACY - FIXED | -0.042 | [-0.097, +0.012] | 0.166 | 0.166 | -0.26 | 12 / 6 / 14 |
| GROWN-FLOOR - FIXED | -0.188 | [-0.263, -0.111] | 0.0001 | 0.0002 | -0.84 | 5 / 4 / 23 |

## What the floor does to structure (descriptive, not pre-specified)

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
- The mechanism notes above are post hoc. The study was not designed to tell
  "too dense" apart from "grow-then-prune instability". The obvious next test is a
  floor arm with `max_out_degree = 50`, which keeps the floor but restores the cap.

## Files

- `PLAN.md`: the design, set before the run.
- `run_all.sh`: the three arms.
- `log_run.txt`: the run log.
- `runs/<arm>/`: per-session records (`sessions/`), logs, `aggregate.json` and the
  runner's figures.
- `analyze.py`: the analysis; it writes `stats.json`, `fig_endpoint.png` and `fig_curves.png`.
