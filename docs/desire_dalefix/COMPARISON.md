# Desire study: July 2026 results vs the Dale's-law sign fix

Date: 2026-10-01. Code: HEAD `d669bd4` plus the `src/core.py` sign fix (nothing else changed).

## What changed and why

`NeuronPopulation.sign` used to be a tensor cached from `is_inhibitory` in `__init__`, and it was refreshed only by `set_cell_params()`. `desire_battery.build()` sets its 100 pathway neurons excitatory with an in-place write (`brain.population.is_inhibitory[cue + ctrl + action + ctrl_out] = False`). That write changed the flag but left the cached sign alone, so some of those "excitatory" neurons kept transmitting as inhibitory. `sign` is now a read-only property that is recomputed from `is_inhibitory` on every access (Dale's principle: a neuron's output sign belongs to its identity). `desire_battery.py` is unchanged, and its in-place write now does what its comment says it does.

**Stale signs under the old code** (HEAD core, `desire_battery.build(160, cpu, seed)`; the counts are the same in all three conditions because `build` is identical apart from `da_gain`):

| seed | pathway neurons transmitting as inhibitory (of 100) | cue (20) | ctrl (20) | action (30) | ctrl_out (30) | neurons flagged inhibitory (all 160) | neurons transmitting inhibitory (all 160) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23 | 1 | 3 | 9 | 10 | 9 | 32 |
| 1 | 18 | 5 | 3 | 5 | 5 | 14 | 32 |
| 2 | 22 | 2 | 7 | 8 | 5 | 10 | 32 |
| 3 | 20 | 3 | 4 | 5 | 8 | 12 | 32 |
| 4 | 20 | 2 | 5 | 5 | 8 | 12 | 32 |

Mean 20.6 of 100 (range 18 to 23). With the fix the count is 0 for every seed, and every neuron's transmitting sign matches its flag (`tests/test_dale.py`, plus the same counting script run against the fixed core).

A side effect matters for interpreting the results. Under the old code the network still transmitted with the intended 20% inhibitory population (32 of 160 neurons), purely by accident. With the fix, the inhibitory neurons are the ones the battery actually leaves flagged, which is 9 to 14 of 160 (5.6% to 8.8%). The battery's own design ("make the pathway neurons excitatory") removes most of the inhibition from the network once that design is actually carried out. So the fixed network is a different, much less inhibited circuit than the one measured in July. Part of every change below could come from this E/I shift rather than from the pathway signs themselves. I did not separate the two.

## How the numbers were produced

* **Old** = `docs/desire_study.json`, written 2026-07-11 and not modified by this work. I re-ran the study with the HEAD core in a temp copy (output redirected), and the parsed JSON matched July's exactly (`HEAD rerun == July (whole file): True`). The per-seed "old" values below come from that re-run, because July only stored mean ± s.d.; the copy is in `head_reproduction/`.
* **Fixed** = `docs/desire_dalefix/desire_study.json` (and `per_seed.json`, `figs/`). This is `src/run_desire_study.py` unchanged (seeds 0 to 4, N = 160, CPU), run through a wrapper that only redirects `DOCS`/`FIGS` (`scripts/run_desire_redirect.py`). Before writing this file I ran it twice with the final core: once while the property used `torch.tensor` scalars and once with the final `torch.where(is_inhibitory, -1.0, 1.0)`. Both runs gave identical JSON.
* All tables are printed by `scripts/make_comparison_tables.py` straight from the JSONs. They are rounded to 3 dp, and the appendix gives full precision. s.d. is the population s.d. over 5 seeds, as `run_desire_study.py` computes it.
* **Desire index caveat:** each marker is z-scored across the 3 conditions and then averaged. With 3 conditions, one condition's z-score cannot exceed √2 ≈ 1.414 (that happens when it leads and the other two tie), so the index is capped at √2. July's INTACT +1.410 sits at that ceiling: INTACT led every marker and the two controls were nearly equal. The index therefore says nothing about effect size, so compare the raw markers.

## T1. Raw markers and desire index, mean ± s.d. over seeds 0 to 4

| condition | marker | July (old code) | Dale-fixed | Δ (fixed − July) |
|---|---|---:|---:|---:|
| INTACT | salience_gain | 71.833 ± 13.755 | 99.667 ± 0.675 | +27.833 |
| INTACT | pursuit_asymptote | 92.100 ± 18.919 | 130.367 ± 0.340 | +38.267 |
| INTACT | reinstatement | 73.500 ± 31.816 | 129.933 ± 0.226 | +56.433 |
| INTACT | directed_credit | 1.090 ± 0.373 | 0.027 ± 0.035 | -1.063 |
| INTACT | **desire index** (capped at √2 = 1.414) | 1.410 ± 0.004 | 0.926 ± 0.062 | -0.484 |
| DA-LESION | salience_gain | -0.300 ± 2.225 | -1.400 ± 0.750 | -1.100 |
| DA-LESION | pursuit_asymptote | 19.967 ± 4.907 | 29.300 ± 0.306 | +9.333 |
| DA-LESION | reinstatement | 0.033 ± 1.271 | -0.333 ± 0.183 | -0.367 |
| DA-LESION | directed_credit | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 |
| DA-LESION | **desire index** (capped at √2 = 1.414) | -0.773 ± 0.032 | -0.818 ± 0.045 | -0.045 |
| DECOUPLED | salience_gain | 4.167 ± 2.735 | 12.000 ± 1.574 | +7.833 |
| DECOUPLED | pursuit_asymptote | 24.433 ± 7.932 | 42.700 ± 1.301 | +18.267 |
| DECOUPLED | reinstatement | 0.000 ± 0.183 | 0.033 ± 0.163 | +0.033 |
| DECOUPLED | directed_credit | 0.108 ± 0.032 | 0.197 ± 0.007 | +0.089 |
| DECOUPLED | **desire index** (capped at √2 = 1.414) | -0.637 ± 0.035 | -0.108 ± 0.018 | +0.529 |

## T2. Probe phases and pathway weight change, mean ± s.d.

| condition | quantity | July (old code) | Dale-fixed |
|---|---|---:|---:|
| INTACT | probe: naive | 20.267 ± 6.132 | 30.700 ± 0.678 |
| INTACT | probe: trained | 92.100 ± 18.919 | 130.367 ± 0.340 |
| INTACT | probe: extinguished | 5.500 ± 4.014 | 0.300 ± 0.125 |
| INTACT | probe: reinstated | 79.000 ± 30.428 | 130.233 ± 0.226 |
| INTACT | dW_cue | 1.699 ± 0.002 | 1.700 ± 0.000 |
| INTACT | dW_ctrl | 0.609 ± 0.374 | 1.673 ± 0.035 |
| DA-LESION | probe: naive | 20.267 ± 6.132 | 30.700 ± 0.678 |
| DA-LESION | probe: trained | 19.967 ± 4.907 | 29.300 ± 0.306 |
| DA-LESION | probe: extinguished | 19.200 ± 4.720 | 29.367 ± 0.163 |
| DA-LESION | probe: reinstated | 19.233 ± 5.502 | 29.033 ± 0.194 |
| DA-LESION | dW_cue | 0.000 ± 0.000 | 0.000 ± 0.000 |
| DA-LESION | dW_ctrl | 0.000 ± 0.000 | 0.000 ± 0.000 |
| DECOUPLED | probe: naive | 20.267 ± 6.132 | 30.700 ± 0.678 |
| DECOUPLED | probe: trained | 24.433 ± 7.932 | 42.700 ± 1.301 |
| DECOUPLED | probe: extinguished | 0.333 ± 0.211 | 0.333 ± 0.149 |
| DECOUPLED | probe: reinstated | 0.333 ± 0.211 | 0.367 ± 0.245 |
| DECOUPLED | dW_cue | 0.109 ± 0.032 | 0.198 ± 0.007 |
| DECOUPLED | dW_ctrl | 0.000 ± 0.000 | 0.000 ± 0.000 |

## T3. Per seed (old = HEAD re-run, which is identical to July)

| seed | INTACT DI old → fixed | DA-LESION DI old → fixed | DECOUPLED DI old → fixed | INTACT directed credit old → fixed | DECOUPLED directed credit old → fixed | INTACT tops DI? old / fixed |
|---:|---|---|---|---|---|---|
| 0 | 1.404 → 0.878 | -0.821 → -0.784 | -0.582 → -0.094 | 0.682 → 0.000 | 0.146 → 0.205 | True / True |
| 1 | 1.413 → 0.879 | -0.725 → -0.777 | -0.688 → -0.102 | 1.688 → 0.000 | 0.051 → 0.193 | True / True |
| 2 | 1.409 → 0.877 | -0.785 → -0.789 | -0.624 → -0.088 | 0.752 → 0.000 | 0.121 → 0.207 | True / True |
| 3 | 1.413 → 1.030 | -0.756 → -0.892 | -0.656 → -0.138 | 1.314 → 0.085 | 0.099 → 0.195 | True / True |
| 4 | 1.411 → 0.965 | -0.776 → -0.847 | -0.635 → -0.118 | 1.012 → 0.050 | 0.124 → 0.187 | True / True |

## T4. Which condition scores highest on each marker, seed by seed (seeds 0, 1, 2, 3, 4)

| marker | old (HEAD re-run = July) | Dale-fixed |
|---|---|---|
| salience_gain | INTACT, INTACT, INTACT, INTACT, INTACT | INTACT, INTACT, INTACT, INTACT, INTACT |
| pursuit_asymptote | INTACT, INTACT, INTACT, INTACT, INTACT | INTACT, INTACT, INTACT, INTACT, INTACT |
| reinstatement | INTACT, INTACT, INTACT, INTACT, INTACT | INTACT, INTACT, INTACT, INTACT, INTACT |
| directed_credit | INTACT, INTACT, INTACT, INTACT, INTACT | DECOUPLED, DECOUPLED, DECOUPLED, DECOUPLED, DECOUPLED |

## Which July conclusions survive

**Survive (same direction, every seed):**

1. **"INTACT dissociates from both controls on the aggregate desire index."** INTACT still has the highest index in 5 of 5 seeds: +0.926 ± 0.062, against −0.818 ± 0.045 for DA-LESION and −0.108 ± 0.018 for DECOUPLED. The margin is smaller: July had +1.410, which is the √2 ceiling, against −0.773 and −0.637. DECOUPLED is now only slightly below zero.
2. **H1, acquisition.** INTACT salience gain is 99.667 ± 0.675, against −1.400 for DA-LESION and 12.000 for DECOUPLED. INTACT leads in every seed.
3. **H2, dopamine dependence.** DA-LESION keeps spiking (trained pursuit 29.300) but acquires nothing: salience gain −1.400 ± 0.750, dW_cue = dW_ctrl = 0.000.
4. **H3, contingency.** DECOUPLED stays far below INTACT on salience gain, pursuit asymptote and reinstatement in every seed. The control is weaker, though. DECOUPLED now acquires some pursuit: gain 12.000 ± 1.574 vs 4.167 ± 2.735 in July, and dW_cue 0.198 vs 0.109.
5. **H4, lability (extinction and reinstatement).** These are stronger than in July. INTACT extinguishes to 0.300 ± 0.125 and reinstates to 130.233 ± 0.226, for a reinstatement marker of 129.933 vs 73.500. Both controls stay near 0.

**Do not survive:**

6. **H4, directedness ("reward strengthens the pathway that earned it"; "INTACT leads on all four markers").** This is refuted with the fix. INTACT directed credit falls from 1.090 ± 0.373 to 0.027 ± 0.035, and it is exactly 0.000 in seeds 0 to 2. The unpaired ctrl→ctrl_out projection potentiates almost as much as the paired one (dW_ctrl 1.673 ± 0.035 vs dW_cue 1.700 ± 0.000). DECOUPLED now leads this marker in 5 of 5 seeds. July's "partial, not perfect, specificity" caveat becomes "no measurable specificity". July's directed credit therefore depended on the stale-sign bug. Under the old code 3 to 7 of the 20 ctrl neurons and 5 to 10 of the 30 ctrl_out neurons were transmitting as inhibitory, which plausibly damped the control pathway; but the fix also cut network-wide inhibition from 32 to 9-14 neurons, and the two effects were not separated (see Caveats), so the mechanism is a hypothesis, not a finding.
7. **The reported size and spread of the INTACT effect.** July's large between-seed s.d. (salience gain ± 13.755, reinstatement ± 31.816) mostly disappears (± 0.675, ± 0.226). Naive pursuit rises from 20.267 ± 6.132 to 30.700 ± 0.678. In July the seed with the most stale-inhibitory cue neurons (seed 1, 5 of 20) had the lowest naive pursuit (10.0), and seed 0 (1 of 20) had the highest (28.5). Much of July's seed-to-seed variance looks like it came from the random number of mis-signed pathway neurons. That is an observation from 5 seeds, not a tested claim.

## Caveats on the fixed numbers (not resolved here)

* **INTACT is close to a measured ceiling.** The pursuit count covers a 100-step × 0.1 ms = 10 ms window. Driving the 30 action neurons with a saturating current gives exactly 150 spikes (5.00 per neuron; seeds 0 to 2, `scripts/ceiling.py`), a limit set by the 2 ms refractory period. Fixed INTACT trained pursuit is 130.367, about 87% of that ceiling (July: 92.100, about 61%). The near-zero s.d. of INTACT's markers reflects this compression as well as reduced variance. The cue→action weight is also at `w_max` in both versions (dW_cue 1.700 from 0.30 to 2.0). With the fix, the ctrl pathway is at or near `w_max` too, so directed credit is the difference of two saturated quantities.
* **E/I balance.** As noted above, the fixed network has 9 to 14 inhibitory neurons (5.6% to 8.8%) instead of 32 (20%). A build that keeps the pathway excitatory but restores ~20% inhibition among the 60 non-pathway neurons would show how much of the directed-credit loss is due to correct pathway signs and how much to lost inhibition. That is a `desire_battery.py` design decision for the owner and was not run.
* **Dopamine time scale (pre-existing, affects both versions).** One training trial is 60 + 40 probe steps + 60 settle + 40 rest = 200 steps = 20 ms at dt = 0.1 ms, while `tau_dopamine` = 200 ms. A reward therefore leaves dopamine elevated across the next several trials, so consolidation acts on whatever is eligible during them, including spontaneous ctrl→ctrl_out co-activity in INTACT and post-reward cue presentations in DECOUPLED. This is a likely contributor to both the loss of directed credit and DECOUPLED's residual acquisition. It is untested.

## Files

* `desire_study.json`, `per_seed.json`, `figs/fig1-5.png`: the fixed-core study (output of `run_desire_study.run()`, redirected).
* `head_reproduction/desire_study.json`, `head_reproduction/per_seed.json`: the HEAD re-run, identical to July's `docs/desire_study.json`.
* `scripts/run_desire_redirect.py <src_dir> <out_dir>`: runs `run_desire_study.run()` from a given source tree with `DOCS`/`FIGS` redirected, and also dumps per-seed values.
* `scripts/stale_count.py <src_dir> <out_json>`: the stale-sign counts above.
* `scripts/ceiling.py <src_dir>`: the refractory ceiling of the pursuit count.
* `scripts/make_comparison_tables.py`: prints every table in this file from the JSONs.
* `scripts/bitid.py <src_dir> <out_json>`: the bit-identity harness for the core change (spike-raster SHA-1 and final weights on workloads that never had a stale sign).

## Appendix: full-precision values from the JSONs

```
JULY docs/desire_study.json
  INTACT: desire_index=[1.4098302359576, 0.003555808498505506]
    salience_gain=[71.83333333333333, 13.7554029788702]
    pursuit_asymptote=[92.1, 18.9190086655958]
    reinstatement=[73.5, 31.81578923183337]
    directed_credit=[1.0896248042583465, 0.3728880014348782]
  DA-LESION: desire_index=[-0.7726516166423955, 0.03177775922316399]
    salience_gain=[-0.29999999999999966, 2.2246098284618108]
    pursuit_asymptote=[19.96666666666667, 4.907364080870933]
    reinstatement=[0.03333333333333251, 1.2710450643291742]
    directed_credit=[0.0, 0.0]
  DECOUPLED: desire_index=[-0.6371786193152047, 0.035169151059743074]
    salience_gain=[4.166666666666667, 2.7345525735991574]
    pursuit_asymptote=[24.43333333333333, 7.932072728976821]
    reinstatement=[2.2204460492503132e-17, 0.18257418583505539]
    directed_credit=[0.10835621953010559, 0.032197800833893474]
FIXED docs/desire_dalefix/desire_study.json
  INTACT: desire_index=[0.9257424540683352, 0.06198205021049325]
    salience_gain=[99.66666666666666, 0.6749485577105461]
    pursuit_asymptote=[130.36666666666667, 0.33993463423951975]
    reinstatement=[129.93333333333334, 0.22607766610418203]
    directed_credit=[0.0270282506942749, 0.03488987326211426]
  DA-LESION: desire_index=[-0.8177076215904506, 0.04461791206306293]
    salience_gain=[-1.4, 0.7498147919467992]
    pursuit_asymptote=[29.3, 0.3055050463303898]
    reinstatement=[-0.33333333333333287, 0.18257418583505536]
    directed_credit=[0.0, 0.0]
  DECOUPLED: desire_index=[-0.10803483247788466, 0.01805514140344689]
    salience_gain=[12.0, 1.5740958604156798]
    pursuit_asymptote=[42.7, 1.3012814197295433]
    reinstatement=[0.03333333333333333, 0.1632993161855452]
    directed_credit=[0.19727689623832703, 0.007476080551122161]
```
