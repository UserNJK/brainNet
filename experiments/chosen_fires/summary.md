# Chosen-fires test: summary

**Status (2026-11-28).** Complete. T2, seeds 0–7, ε = 0.1, window drive +2.
24 runs, 15:22–18:11 (wall time 10 167 s).

**Registration.**
- You approved `PLAN.md` as drafted. Its §9 lists the ten design choices.
- The criteria are in `CRITERIA.md`, committed (`627e2f5`) before any training run.
- The analysis scripts (`fit.py`, `make_figs.py`, `tables.py`) were committed (`46ed39d`)
  before any result existed.

**Sources.** Every number comes from these files:
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `window.csv`;
- `tables.py`, which prints the tables from `stats.json` and `runs/*.json`;
- the post hoc `posthoc.py` → `posthoc.json` (written after the results; not registered).

**Conventions.** Anything not in `CRITERIA.md` is labelled **post hoc**. ± is the sample SD
over seeds 0–7 (ddof = 1). For a contrast it is the SD of the per-seed difference.

## Answer up front

**Making the chosen group fire does not rescue winner-gated learning.**

- **The manipulation worked.** On window trials the chosen group fired 86–97 spikes per window
  in every seed, and its rivals fired 0. In the sham, no motor group fired at all.
- **The control is valid,** so every verdict is interpreted. mean(G9) = 0.329; the highest
  seed is 0.356 (limit 0.483).
- **The firing changed nothing on average.** G7 (chosen group fires) scores
  **0.524 ± 0.141**. G8 (the same window with no firing) scores **0.517 ± 0.103**.
  G7 − G8 = +0.007 ± 0.108, positive in only 3 of 8 seeds.
- G7 is also no better than G5, the ε-greedy test it extends (0.506; G7 − G5 = +0.019 ± 0.109).
- None of the four verdicts is met.

| verdict (registered) | result |
|---|---|
| Firing rescues gating | **not met.** G7 − O1r = +0.122 ± 0.130 (7/8 seeds positive; 2·SD = 0.260). G7 − G9 = +0.195 ± 0.147 (7/8; 2·SD = 0.293). Both have the sign count but neither clears 2·SD |
| The firing is what helps | **not met.** G7 − G8 = +0.007 ± 0.108 (3/8; 2·SD = 0.216) |
| Closes the gap to O3r | **not met.** "Rescues" fails, and \|G7 − O3r\| = 0.324 |
| No collapse (G7) | **not met.** 2 of 8 seeds (G8: 1 of 8; G9: 3 of 8) |

**Dead groups stay dead even when they fire** (descriptive; post hoc counts).
- In the last 1000 training trials, 8 groups across 6 of 8 G7 seeds won fewer than 100
  deterministic decisions. G8 and G5 both have 8 such groups, across 7 of 8 seeds.
- On those dead groups' window trials in G7, the group fired 84–94 spikes per window. That is
  more than twice a trained winner's rate (39.2). Yet four of the eight won 0 times in the last
  1000 trials, and the other four won 1, 1, 1 and 35 times.
- A group that died and later came back (≥ 10% of the wins in a later 1000-trial block)
  happened 2 times in G7, 1 time in G8 and 1 time in G5.

The last test found that an explored dead group barely fires, so the three-factor rule barely
tags its synapses. That cause is now removed. It fires hard and its eligibility rises, but
learning does not improve. **So silence was not the only reason dead groups stay dead.** This
run does not measure what the extra firing does to the weights. See *What this run cannot
say*.

## Integrity

| check | result |
|---|---|
| Masking: max \|ΔW\| outside R→M | **0.0** in all 24 runs. R→M changed in every run (smallest max \|ΔW\| on R→M: 0.448) |
| Start network = output-stage O_start | yes, every seed |
| Silent trials | 0 in training, 0 at the endpoint |
| Manipulation, G7 (chosen ≥ 19.6 in ≥ 7/8) | **pass, 8/8.** 86.4–96.6 spikes per window |
| Manipulation, G8 (motor ≤ 1 in every seed) | **pass.** 0.0 in every seed |
| Validity, G9 | **pass.** mean 0.329 (−0.004 from chance); max 0.356 (seed 7). Seeds below chance: 0, 1, 4, 5 |

Manipulation per seed (window trials among training trials 5000–5999):

| seed | G7 window trials | G7 chosen-group spikes / window | G7 rival spikes | G8 window trials | G8 motor spikes / window |
|---|---|---|---|---|---|
| 0 | 66 | 90.7 | 0.0 | 64 | 0.0 |
| 1 | 68 | 90.4 | 0.0 | 71 | 0.0 |
| 2 | 72 | 92.1 | 0.0 | 67 | 0.0 |
| 3 | 62 | 92.4 | 0.0 | 63 | 0.0 |
| 4 | 64 | 94.1 | 0.0 | 75 | 0.0 |
| 5 | 63 | 96.6 | 0.0 | 60 | 0.0 |
| 6 | 75 | 92.2 | 0.0 | 73 | 0.0 |
| 7 | 68 | 86.4 | 0.0 | 69 | 0.0 |

The chosen group fired about 2.3× the target rate (39.2). That was expected: the
pre-measurement gave 87.8 for +2 at trial 0 (`PLAN.md` §2), and the threshold was only a floor.

## Endpoint accuracy (180 held-out trials, deterministic WTA; chance 0.333)

![endpoint](fig_endpoint.png)

| condition | mean ± SD | min | max |
|---|---|---|---|
| **G7** chosen group fires | **0.524 ± 0.141** | 0.333 | 0.783 |
| **G8** sham window | **0.517 ± 0.103** | 0.333 | 0.672 |
| **G9** G7, shuffled labels | **0.329 ± 0.018** | 0.300 | 0.356 |
| G5 gated + ε-greedy (ref.) | 0.506 ± 0.110 | 0.333 | 0.700 |
| G6 G5, shuffled labels (ref.) | 0.328 ± 0.070 | 0.239 | 0.422 |
| G1 gated, deterministic (ref.) | 0.528 ± 0.094 | 0.333 | 0.650 |
| G3 gated + softmax (ref.) | 0.529 ± 0.109 | 0.333 | 0.694 |
| E0 ungated + softmax (ref.) | 0.396 ± 0.048 | 0.333 | 0.478 |
| O1r paper rule (ref.) | 0.403 ± 0.053 | 0.333 | 0.517 |
| O3r local perceptron (ref.) | 0.848 ± 0.073 | 0.711 | 0.933 |
| O_start starting network | 0.382 ± 0.097 | 0.239 | 0.522 |

Per seed:

| seed | O_start | G7 | G8 | G9 | G5 | O1r | G1 | O3r | G7 − O1r | G7 − G9 | G7 − G8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.333 | 0.411 | 0.539 | 0.300 | 0.550 | 0.394 | 0.544 | 0.828 | +0.017 | +0.111 | −0.128 |
| 1 | 0.506 | 0.539 | 0.494 | 0.317 | 0.478 | 0.422 | 0.511 | 0.789 | +0.117 | +0.222 | +0.044 |
| 2 | 0.339 | 0.439 | 0.506 | 0.339 | 0.500 | 0.372 | 0.522 | 0.894 | +0.067 | +0.100 | −0.067 |
| 3 | 0.311 | 0.572 | 0.600 | 0.339 | 0.567 | 0.394 | 0.594 | 0.917 | +0.178 | +0.233 | −0.028 |
| 4 | 0.389 | 0.783 | 0.672 | 0.328 | 0.700 | 0.400 | 0.650 | 0.867 | +0.383 | +0.456 | +0.111 |
| 5 | 0.522 | 0.633 | 0.433 | 0.317 | 0.406 | 0.517 | 0.578 | 0.933 | +0.117 | +0.317 | +0.200 |
| 6 | 0.417 | 0.483 | 0.561 | 0.339 | 0.511 | 0.333 | 0.494 | 0.844 | +0.150 | +0.144 | −0.078 |
| 7 | 0.239 | 0.333 | 0.333 | 0.356 | 0.333 | 0.389 | 0.333 | 0.711 | −0.056 | −0.022 | +0.000 |

- **The firing moves single seeds both ways.** G7 − G8 runs from −0.128 (seed 0) to +0.200
  (seed 5). That is why G7's SD (0.141) is larger than G8's (0.103).
- **Seed 4** gives the best gated score so far (0.783).
- **Seed 7** is stuck in every gated condition. g2 wins 998–1000 of the last 1000 decisions in
  G7, G8 and G5, and all three end at 0.333.
- **The sham is a faithful baseline.** G8 − G5 = +0.012 ± 0.025. Re-presenting the stimulus
  with the motor layer silenced leaves learning almost exactly as in G5.

![curves](fig_curves.png)

The learning curves of G7, G8, G5 and G1 overlap from about trial 800 to the end.

## Verdicts (as registered)

| contrast | mean ± SD | 2·SD | seeds > 0 | passes |
|---|---|---|---|---|
| G7 − O1r | +0.122 ± 0.130 | 0.260 | 7/8 | no |
| G7 − G9 | +0.195 ± 0.147 | 0.293 | 7/8 | no |
| G7 − G8 | +0.007 ± 0.108 | 0.216 | 3/8 | no |

- **Firing rescues gating: not met.** Both contrasts are positive in 7 of 8 seeds, but neither
  mean exceeds 2·SD.
- **The firing is what helps: not met.**
- **Closes the gap: not met.** The gap to O3r is 0.324.
- **No collapse (G7): not met.** In 2 of 8 seeds every group wins ≥ 10% of the last 1000
  decisions (G8: 1/8, G9: 3/8; references G5 1/8, G6 4/8, G3 2/8, E0 2/8).

## Who wins, and what happens to the dead groups

Deterministic winner counts (g0 / g1 / g2), last 1000 training trials:

| seed | G7 det | G7 action | G8 det | G9 det | G5 det (ref.) |
|---|---|---|---|---|---|
| 0 | 0 / 965 / 35 | 34 / 902 / 64 | 0 / 739 / 261 | 613 / 286 / 101 | 0 / 771 / 229 |
| 1 | 552 / 448 / 0 | 496 / 473 / 31 | 0 / 609 / 391 | 11 / 75 / 914 | 0 / 654 / 346 |
| 2 | 828 / 172 / 0 | 768 / 192 / 40 | 779 / 221 / 0 | 26 / 839 / 135 | 711 / 289 / 0 |
| 3 | 484 / 1 / 515 | 455 / 36 / 509 | 510 / 0 / 490 | 783 / 28 / 189 | 501 / 0 / 499 |
| 4 | 439 / 316 / 245 | 408 / 316 / 276 | 462 / 301 / 237 | 633 / 230 / 137 | 486 / 307 / 207 |
| 5 | 332 / 335 / 333 | 317 / 339 / 344 | 600 / 0 / 400 | 375 / 49 / 576 | 581 / 0 / 419 |
| 6 | 0 / 533 / 467 | 39 / 490 / 471 | 0 / 547 / 453 | 126 / 720 / 154 | 191 / 809 / 0 |
| 7 | 1 / 1 / 998 | 33 / 37 / 930 | 0 / 0 / 1000 | 77 / 74 / 849 | 0 / 0 / 1000 |

Groups with fewer than 100 deterministic wins in the last 1000 trials, G7 and G8:

| condition | seed | group | det wins, last 1000 | window trials on it, last 1000 | its spikes / window | rewarded of those | last det win (trial) |
|---|---|---|---|---|---|---|---|
| G7 | 0 | g0 | 0 | 34 | 87.4 | 7 | 828 |
| G7 | 0 | g2 | 35 | 31 | 93.9 | 6 | 5987 |
| G7 | 1 | g2 | 0 | 31 | 86.9 | 10 | 3603 |
| G7 | 2 | g2 | 0 | 40 | 89.5 | 14 | 1847 |
| G7 | 3 | g1 | 1 | 35 | 86.0 | 18 | 5597 |
| G7 | 6 | g0 | 0 | 39 | 84.3 | 17 | 1456 |
| G7 | 7 | g0 | 1 | 32 | 87.8 | 13 | 5722 |
| G7 | 7 | g1 | 1 | 36 | 85.1 | 14 | 5343 |
| G8 | 0 | g0 | 0 | 34 | 0.0 | 7 | 368 |
| G8 | 1 | g0 | 0 | 29 | 0.0 | 11 | 4437 |
| G8 | 2 | g2 | 0 | 40 | 0.0 | 14 | 1242 |
| G8 | 3 | g1 | 0 | 35 | 0.0 | 18 | 1451 |
| G8 | 5 | g1 | 0 | 36 | 0.0 | 12 | 2841 |
| G8 | 6 | g0 | 0 | 39 | 0.0 | 17 | 1456 |
| G8 | 7 | g0 | 0 | 33 | 0.0 | 13 | 2812 |
| G8 | 7 | g1 | 0 | 36 | 0.0 | 14 | 786 |

(G9's dead groups are in `tables.py`'s output; they are not interpreted, because G9's reward
does not follow the input.)

- **Each dead group is explored about as often as in G5,** 31–40 window trials per 1000, and
  in G7 it fires on every one of them.
- **When explored, a dead group is right about a third of the time** (post hoc, pooled over
  the last 1000 trials). In G7 it was rewarded on 99 of 278 window trials (0.356); in G8 on
  106 of 282 (0.376). That is about how often its class comes up.
- **G7's dead groups did win a little later in training.** Their last deterministic wins fall
  at trials 828–5987; G8's fall at 368–4437. Four of G7's eight still won 1–35 times in the
  last 1000 trials. None of G8's did.
- **Seed 5 is the one clear difference** (post hoc, 1000-trial blocks, `posthoc.json`). In G8
  and G5, g1 died in the third block (41 and 20 wins) and never came back. In G7, g1 never
  dropped below 253 wins in any block, and seed 5 ended balanced (332 / 335 / 333) at 0.633.
  So in this seed the firing kept a group alive, rather than reviving a dead one.
- **Revivals are rare in every condition.** A group dead in one block and alive in a later
  block: G7 2 times, G8 1, G5 1, G9 6.

## Window bookkeeping

Means over seeds:

| condition | window trials, of 6000 [min, max] | chosen spikes / window, last 1000 | reservoir spikes / window, last 1000 | eligibility onto chosen, decision → window end (window trials, last 1000) | same, non-window trials |
|---|---|---|---|---|---|
| G7 | 399 [370, 430] | 91.8 | 68.1 | 7.53 → 10.50 | 13.09 → 11.86 |
| G8 | 401 [366, 430] | 0.0 | 32.5 | 6.43 → 5.82 | 12.68 → 11.49 |
| G9 | 392 [352, 425] | 89.3 | 66.8 | 3.75 → 6.24 | 5.20 → 4.71 |

- **The firing raises the eligibility onto the chosen group.** In G7 it rises 7.53 → 10.50 over
  the window. In the sham it decays 6.43 → 5.82. So by the end of the window the chosen group
  carries 1.8× the sham's eligibility.
- **It still carries less than a winner does.** A winner's eligibility on an ordinary trial is
  13.09 at the decision. The window brings an explored group to 10.50.
- The reservoir fires about twice as much in G7's window as in the sham's (68.1 against 32.5).
  This is the motor → reservoir feedback the plan expected (`PLAN.md` §2).

Exploration bookkeeping:
- G7: 572–642 explore trials of 6000; off-winner rate 0.085 [0.069, 0.092]; ties 227 [21, 348].
- G8: 572–642 explore trials; off-winner rate 0.087 [0.069, 0.103]; ties 256 [29, 388].
- G9: 572–642 explore trials; off-winner rate 0.095 [0.080, 0.108]; ties 374 [271, 535].

The explore trials are identical across conditions by construction: the same two draws per
trial from the same generator.

## Post hoc contrasts (reported, not verdicts)

| contrast | mean ± SD | d > 0 | d < 0 |
|---|---|---|---|
| G7 − G5 | +0.019 ± 0.109 | 4/8 | 3/8 |
| G8 − G5 | +0.012 ± 0.025 | 5/8 | 2/8 |
| G7 − G1 | −0.004 ± 0.082 | 3/8 | 4/8 |
| G7 − G3 | −0.005 ± 0.075 | 4/8 | 3/8 |
| G9 − G6 | +0.001 ± 0.069 | 4/8 | 3/8 |
| O3r − G7 | +0.324 ± 0.116 | 8/8 | 0/8 |
| G7 − O_start | +0.142 ± 0.122 | 8/8 | 0/8 |
| G8 − O_start | +0.135 ± 0.134 | 6/8 | 2/8 |
| G9 − O_start | −0.053 ± 0.108 | 2/8 | 5/8 |
| G5 − O_start | +0.124 ± 0.144 | 6/8 | 2/8 |
| G1 − O_start | +0.147 ± 0.102 | 8/8 | 0/8 |
| O1r − O_start | +0.021 ± 0.080 | 5/8 | 3/8 |

Four tests now land in the same place. Gating with no exploration (G1), softmax (G3),
ε-greedy (G5) and ε-greedy with forced firing (G7) all end at 0.506–0.529. That is 0.32–0.34
below the local perceptron (0.848).

## What this run cannot say

- **Why the firing does not help.** The runs log eligibility, not the weight change it produces.
  So this run cannot show whether a rewarded window raises the dead group's drive, or whether
  the unrewarded windows (about two thirds) undo it.
  - One candidate (not tested): the extra eligibility is multiplied by a negative dopamine
    signal as often as by a positive one. The previous test's replay method (net drive onto
    the group before and after each trial) would measure this directly.
- **Whether a gentler window would differ.** Only +2 with the stimulus on was run. The
  pre-measurement put "+2, stimulus off" near the target rate (35.1 spikes at trial 0); it was
  not trained.

## Runtime

| condition | training time, mean [min, max] | time inside a training trial |
|---|---|---|
| G7 | 3311 s [3231, 3447] | 426.9 ms |
| G8 | 3303 s [3226, 3424] | 425.7 ms |
| G9 | 3279 s [3217, 3423] | 422.5 ms |

- G5 from the last test trained in 3342 s on average, so the window costs nothing measurable.
- G8 / G7 training time = 0.998 per seed [0.990, 1.002]. G9 / G7 = 0.991 [0.945, 1.002].
- The training time also includes the held-out blocks every 200 trials. The per-trial time
  comes from the per-trial log.
- The three batches of eight jobs finished at 3492–3529 s, 6802–6861 s and 10 114–10 163 s
  after the start. The wall time was 10 167 s (from the log; the jobs themselves span 10 159 s). No job failed or
  restarted.

## Surprises, caveats and bugs

- **No bugs found.**
  - All eight pre-run checks passed (`test_chosen_fires.py`).
  - Every integrity check passed.
  - The window opened on 352–430 trials per run, against 572–642 explore trials. That fits the
    predicate: a window opens only when exploration picks a non-winner, and a uniform pick
    lands on a non-winner about two times in three.
- **The overshoot was planned.** The chosen group fired at 2.3× the target rate. A weaker
  drive was considered and not run (`PLAN.md` §9).
- **Seed 5 is the only seed where the firing changed which groups survive.** One seed is an
  anecdote, not a pattern. It is reported because it is the largest per-seed gain (+0.200
  over G8).

## Files

- `PLAN.md`, `CRITERIA.md`: design and registered criteria.
- `chosen_fires.py`, `run.py`, `run_main.py`, `test_chosen_fires.py`: the code and checks.
- `premeasure.py`, `premeasure.json`: the read-only pre-measurement.
- `runs/T2_{G7,G8,G9}_s{0..7}.json`: per-run results with full training logs.
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `window.csv`.
- `make_figs.py` → `fig_endpoint.png`, `fig_curves.png`.
- `tables.py`: prints every table above.
- `posthoc.py` → `posthoc.json`: block-wise dead-group counts (post hoc).
- `log_main.txt`, `runtime.csv`: run log and per-stage timings.
