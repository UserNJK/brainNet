# Gating + exploration test: summary

Status (2026-11-27, 23:50). Complete. T2, seeds 0–7, τ = 2. Design: `PLAN.md`. Registered
criteria: `CRITERIA.md`. Every number below comes from `fit.py` (`stats.json`, `results.csv`)
or from a short script over the same files.

## Answer

**The registered validity check failed, so the G3 verdicts are not interpreted.** G4 is the
shuffled-label control, and it did not stay at its starting accuracy: mean(G4 − O_start) =
−0.081 ± 0.069, outside the registered ±0.05. The control *lost* accuracy: G4 was below
O_start in 6 seeds, equal in 1 and above in 1 (by +0.011). It did not gain any. The other half of the check passed (largest G4 − O_start
= +0.011, against the ≤ +0.15 limit).

**"No collapse" is reported regardless, and it is not met.** Only 2 of 8 G3 seeds keep every
motor group winning on ≥ 10% of the last 1000 training trials; 7 of 8 were needed.

**Descriptive only, not a verdict:**
- G3's mean endpoint (0.529 ± 0.109) equals that of G1, the deterministic-gated reference
  (0.528 ± 0.094). G3 − G1 = +0.001 ± 0.040, positive in 4 of 8 seeds.
- At τ = 2, exploration never sampled a group that had stopped winning. In the 6 collapsed G3
  seeds, the dead group was the sampled action on 0 of the last 1000 trials.
- Even with G4 ignored, no positive verdict would be met. G3 − O1r and G3 − E0 both miss the
  2·SD bar (see the verdict table).

## Integrity

| check | result |
|---|---|
| Masking (24 runs) | **pass.** Max \|ΔW\| outside R→M = 0.0 in every run. R→M changed in every run (smallest max \|ΔW\| on R→M = 0.464, a G4 run). |
| Validity: mean(G4 − O_start) within ±0.05 | **fail:** −0.081 (SD 0.069; positive in 1 of 8) |
| Validity: no seed with G4 − O_start > +0.15 | pass (max +0.011) |
| Run starts equal O_start | yes. Each run's own `start_score` matches the output-stage O_start for its seed. |
| Silent trials | 0 in training and 0 at the endpoint, in all 24 runs. The silent-trial rule never fired. |

## Endpoint accuracy (180 held-out trials, deterministic WTA; chance 0.333)

| condition | mean ± SD | min | max |
|---|---|---|---|
| G3: gated + exploration | 0.529 ± 0.109 | 0.333 | 0.694 |
| E0: ungated + exploration | 0.396 ± 0.048 | 0.333 | 0.478 |
| G4: G3 with shuffled labels | 0.301 ± 0.066 | 0.172 | 0.356 |
| O1r: paper rule (reused) | 0.403 ± 0.053 | 0.333 | 0.517 |
| G1: gated, deterministic (reused) | 0.528 ± 0.094 | 0.333 | 0.650 |
| O3r: local perceptron (reused) | 0.848 ± 0.073 | 0.711 | 0.933 |
| O_start: starting network | 0.382 ± 0.097 | 0.239 | 0.522 |

Per seed:

| seed | O_start | G3 | E0 | G4 | O1r | G1 | O3r |
|---|---|---|---|---|---|---|---|
| 0 | 0.333 | 0.550 | 0.400 | 0.283 | 0.394 | 0.544 | 0.828 |
| 1 | 0.506 | 0.500 | 0.478 | 0.350 | 0.422 | 0.511 | 0.789 |
| 2 | 0.339 | 0.528 | 0.344 | 0.350 | 0.372 | 0.522 | 0.894 |
| 3 | 0.311 | 0.528 | 0.422 | 0.172 | 0.394 | 0.594 | 0.917 |
| 4 | 0.389 | 0.694 | 0.411 | 0.306 | 0.400 | 0.650 | 0.867 |
| 5 | 0.522 | 0.639 | 0.417 | 0.350 | 0.517 | 0.578 | 0.933 |
| 6 | 0.417 | 0.461 | 0.333 | 0.356 | 0.333 | 0.494 | 0.844 |
| 7 | 0.239 | 0.333 | 0.361 | 0.239 | 0.389 | 0.333 | 0.711 |

![endpoint](fig_endpoint.png)

![curves](fig_curves.png)

## Verdicts (as registered)

Because validity failed, the first three rows are **not interpreted**. The numbers are listed
so the reader can see them. They are not results.

| verdict | contrast | mean ± SD | 2·SD | d > 0 | bar met? | status |
|---|---|---|---|---|---|---|
| Rescues (part 1) | G3 − O1r | +0.126 ± 0.097 | 0.193 | 7/8 | no (mean < 2·SD) | not interpreted |
| Rescues (part 2) | G3 − G4 | +0.228 ± 0.113 | 0.225 | 8/8 | yes | not interpreted |
| Rescues | both parts | | | | no | not interpreted |
| Closes the gap | \|G3 − O3r\| ≤ 0.05 | gap 0.319 | | | no | not interpreted |
| Gating beyond exploration | G3 − E0 | +0.133 ± 0.102 | 0.203 | 7/8 | no (mean < 2·SD) | not interpreted |
| **No collapse (G3)** | every group ≥ 100/1000 | 2/8 seeds | | | **no** | **not met** |

No collapse for the other conditions (reported, not a verdict): E0 2/8, G4 1/8.

## POST HOC: G4 checked against chance (added 2026-11-28; not registered)

**Everything in this section is post hoc.** The registered verdict above does not change:
validity failed, so the G3 verdicts are **not interpreted**.

**Why the registered validity rule was mis-specified (post hoc).** The rule expected a clean
shuffled-label control to stay near each seed's starting accuracy. But training R→M on shuffled
labels erases the structure the starting network already had and pulls each seed toward chance.
So a clean control is expected to fall below O_start, by about O_start − 0.333 (0.049 on
average here), not stay near it. A rule referenced to chance tests the control's actual
purpose: that no information from the true labels reaches the learner.

| check (post hoc) | quantity | limit | post hoc result |
|---|---|---|---|
| mean(G4) vs chance | 0.301 (mean − 0.333 = −0.033) | 0.333 ± 0.05 | **pass (post hoc)** |
| highest seed vs chance + 0.15 | 0.356 (seed 6) | ≤ 0.483 | **pass (post hoc)** |
| **G4 as a control, judged against chance** | | | **valid (post hoc)** |

- **What it would change (post hoc):** nothing positive. Read under this rule, every G3 verdict
  in the table above is still **not met (post hoc)**: G3 − O1r and G3 − E0 both miss their 2·SD
  bars, and the gap to O3r is 0.319.
- **Caveat (post hoc): G4 does not sit at chance in every seed.** 4 of 8 seeds end below
  chance. Seed 3 ends at 0.172, which is 0.161 below chance, and seed 7 ends at 0.239.
  Neither rule bounds the low side per seed. On a balanced test, accuracy below chance means
  systematically wrong answers. That is not leakage of the true labels, but it is not a
  network sitting at chance either.
- The chance-referenced form of the rule is the one registered for the next test (control G6
  in `experiments/epsilon_greedy/CRITERIA.md`, on branch `epsilon-greedy`).

## Who wins the deterministic decision

Win counts per group (g0 / g1 / g2). The first three columns cover the last 1000 training
trials. "Sampled" is the action actually taken. The full per-group counts for training and for
the last 1000 trials, deterministic and sampled, are in `results.csv`.

| seed | G3 deterministic | E0 deterministic | G4 deterministic | G3 deterministic, all 6000 | G3 sampled, last 1000 |
|---|---|---|---|---|---|
| 0 | 0 / 766 / 234 | 793 / 207 / 0 | 977 / 22 / 1 | 78 / 3918 / 2004 | 0 / 752 / 248 |
| 1 | 0 / 670 / 330 | 63 / 417 / 520 | 62 / 813 / 125 | 151 / 3757 / 2092 | 0 / 632 / 368 |
| 2 | 694 / 306 / 0 | 209 / 251 / 540 | 150 / 754 / 96 | 3009 / 2850 / 141 | 687 / 313 / 0 |
| 3 | 493 / 0 / 507 | 665 / 18 / 317 | 12 / 267 / 721 | 2850 / 118 / 3032 | 461 / 0 / 539 |
| 4 | 474 / 311 / 215 | 329 / 594 / 77 | 552 / 310 / 138 | 2535 / 1992 / 1473 | 437 / 304 / 259 |
| 5 | 277 / 346 / 377 | 553 / 174 / 273 | 171 / 98 / 731 | 1878 / 1784 / 2338 | 264 / 347 / 389 |
| 6 | 0 / 543 / 457 | 0 / 1000 / 0 | 330 / 668 / 2 | 224 / 3139 / 2637 | 0 / 526 / 474 |
| 7 | 0 / 0 / 1000 | 370 / 0 / 630 | 185 / 751 / 64 | 53 / 37 / 5910 | 0 / 0 / 1000 |

Exploration and ties during training, mean [min, max] over seeds. The exploration rate is the
fraction of trials on which the sampled action differs from the deterministic winner. A tie is
a trial where two or more groups share the top spike count.

| condition | exploration rate | ties (of 6000) |
|---|---|---|
| G3 | 0.121 [0.009, 0.175] | 265 [16, 384] |
| E0 | 0.203 [0.066, 0.260] | 478 [136, 650] |
| G4 | 0.201 [0.143, 0.250] | 440 [281, 577] |

## Post hoc contrasts (reported, not verdicts)

| contrast | mean ± SD | d > 0 |
|---|---|---|
| G3 − G1 | +0.001 ± 0.040 | 4/8 |
| E0 − O1r | −0.007 ± 0.047 | 4/8 |
| E0 − G4 | +0.095 ± 0.085 | 6/8 |
| O3r − G3 | +0.319 ± 0.075 | 8/8 |
| G3 − O_start | +0.147 ± 0.103 | 7/8 |
| G1 − O_start | +0.147 ± 0.102 | 8/8 |
| E0 − O_start | +0.014 ± 0.084 | 5/8 |
| O1r − O_start | +0.021 ± 0.080 | 5/8 |
| G4 − O_start | −0.081 ± 0.069 | 1/8 |

G4 relative to chance: mean(G4 − 1/3) = −0.033. 4 of 8 seeds are below chance, and seed 3
reaches 0.172.

## τ pilot (seed 100, G3, 1500 trials; from `RUNLOG.md` and `pilot.csv`)

| τ (spikes) | held-out acc | start acc | exploration rate | silent | ties | deterministic-winner share, last 500 (g0 / g1 / g2) |
|---|---|---|---|---|---|---|
| 0.5 | 0.550 | 0.433 | 0.048 | 0 | 99 | 0.516 / 0.484 / 0.000 |
| **2** | **0.572** | 0.433 | 0.175 | 0 | 108 | 0.566 / 0.434 / 0.000 |
| 8 | 0.539 | 0.433 | 0.435 | 0 | 95 | 0.484 / 0.508 / 0.008 |
| 32 | 0.467 | 0.433 | 0.611 | 0 | 90 | 0.226 / 0.770 / 0.004 |

τ = 2 was frozen. It lies inside the grid, so the grid was not extended.

## Surprises, caveats and bugs

1. **The control drifts down, not sideways.** The validity rule assumed that shuffled-label
   training would leave a seed near its own starting accuracy. Instead G4 lost ground: 6 of
   8 seeds fell below O_start, and the mean landed near chance (0.301). The two seeds that
   started highest lost the most (seed 5: 0.522 → 0.350; seed 1: 0.506 → 0.350). By the registered rule
   this makes G4 an invalid control. The user decided (2026-11-28) to leave the result as
   registered, with no post hoc chance-referenced analysis. Later on 2026-11-28 the user asked
   for that analysis, clearly labelled. It is in the POST HOC section above and does not
   change the registered verdict.
2. **Exploration at τ = 2 cannot revive a dead group.** τ is measured in spikes. Once a group
   falls well behind in spike count, its softmax probability is effectively 0. In every
   collapsed G3 seed, the dead group was sampled 0 times in the last 1000 trials. G3 seed 7
   collapsed completely onto group 2 (5910 of 6000 deterministic wins), and its exploration
   rate was only 0.009. The pilot had already hinted at this: on seed 100, group 2 was almost
   never the winner at any τ.
3. **G3 ≈ G1.** Per-seed endpoints track each other closely (largest gap 0.067, on seed 3).
   By eye, the mean learning curves overlap from about trial 600 on. Exploration at the chosen τ added no
   accuracy over deterministic gating.
4. **E0 ≈ O1r.** Ungated learning with exploration is indistinguishable from the paper rule
   without it (−0.007 ± 0.047).
5. **The tie rule.** `np.argmax` sends ties to group 0. Ties occurred on 16–650 of the 6000
   training trials per run (means: G3 265, E0 478, G4 440). This biases deterministic-winner counts toward
   lower-indexed groups. It does not explain the collapses: the dead group is g0 in some seeds
   and g1 or g2 in others.
6. **G4 trained more slowly.** The G4 batch's training took 5045–5104 s per run, against
   3308–3388 s for G3 and E0. The code path is the same apart from the reward targets. The
   cause was not determined; other load on the machine is likely. Results are unaffected
   (the runs are seeded).
7. **ETA miss.** I predicted the run would finish around 23:11. Because of item 6, it ended
   at 23:40.
8. **No code bugs found.** The 6 unit tests passed before the run, and masking passed in all
   24 runs.

## Runtime (CPU, 8 workers)

| stage | wall time |
|---|---|
| τ pilot (4 runs, 4 workers) | 494 s |
| Main run (24 runs, 8 workers, 3 batches) | 12063 s (20:19:31 → 23:40:34) |
| Per-run training: G3 / E0 / G4 | 3361–3388 s / 3308–3341 s / 5045–5104 s |

Per-run setup, training and endpoint times are in `runtime.csv`.

## Files

`results.csv`, `curves.csv`, `stats.json`, `pilot.csv`, `fig_endpoint.png`, `fig_curves.png`,
`runs/T2_{G3,E0,G4}_s{0..7}.json`, `log_main.txt`, `runtime.csv`.
