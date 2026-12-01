# Degree floor vs legacy cap: result

Run 2026-12-01 on the RTX 3070 with the batched GPU engine, in three stages, each
designed in `PLAN.md` before it ran:

1. **Main study:** three arms, 21:21-21:46.
2. **Addendum 1:** the floor with the cap restored, 21:58-22:00.
3. **Addendum 2:** the two parts of the floor rule removed one at a time, 22:11-22:18.
4. **Addendum 3:** the new library default (protection off), 22:30-22:36.
5. **Addendum 4:** the out-degree cap of 50 as a default, checked on 8 new seeds
   (32-39).

The commands are in `run_all.sh`, the analysis in `analyze.py`, and every number
below is in `stats.json`.

## Answer

**The floor rule hurts learning only through the combination of its two parts.**
The floor fills every neuron to 50 outgoing synapses with weak, correlation-ranked
top-ups, and protected pruning then never removes them. Remove either part and
accuracy is back at legacy's level. Neither density nor grow-then-crash is the cause.

Protected pruning is now off by default. Uncapped, that default still trails
legacy slightly, by -0.038 [-0.108, +0.031], because uncapped growth still
grow-then-crashes in 6 of 32 networks. See addendum 3.

The out-degree cap (`max_out_degree=50`) is on by default in floor mode, as a
safety limit. On 8 seeds not used to choose it, it again prevented every
collapse, but "same accuracy as legacy" is **not** shown: -0.069
[-0.194, +0.050], short of the pre-set bound of -0.05. See addendum 4.

**The floor is therefore opt-in.** `legacy_cap` is the library default again, so
a plain `BrainNet()` grows exactly as before the floor was added.

The setup is the paper's growth setup: rowcount task, N = 150, lr 0.005,
600 trials, 32 paired seeds per arm.

1. **Floor vs legacy cap (main study).** Held-out accuracy falls from 0.634 to
   0.489, a paired difference of **-0.145 [-0.217, -0.075]**, p_Holm = 0.0012.
   Uncapped floor networks grow to about 96 outgoing synapses per neuron, and
   7 of 32 grow-then-crash.
2. **Capping the floor at 50 (addendum 1)** matches legacy's density and removes
   the crashes, but it does not help: 0.494, -0.141 against legacy
   (p_Holm = 0.0052).
3. **Removing one part of the rule (addendum 2)**, with the cap still at 50:
   - without top-ups: 0.634, **+0.141** against the capped floor
     (p_Holm = 0.0016);
   - without protected pruning: 0.647, **+0.153** (p_Holm = 0.0003);
   - without both: 0.636, which is legacy's level, **+0.002 [-0.045, +0.045]**
     against legacy.

So floor mode's growth code without the floor rule behaves like the legacy rule.

The legacy-cap arm does not differ from fixed structure: -0.042 [-0.097, +0.012],
p_Holm = 0.17. That is the same sign the paper reports.

## Addendum 3: the new default (protected pruning off)

After addendum 2, `floor_protects_pruning` became `False` by default. The new
default is the uncapped floor without protection, which no earlier arm had run;
FLOOR-CAP-NOPROTECT had the cap at 50. This arm is that default:

- **FLOOR-NOPROTECT: 0.597.**
- **Against legacy:** -0.038 [-0.108, +0.031], p_Holm = 0.33.
- **Against the old floor default:** +0.108 [+0.003, +0.214], p_Holm = 0.12.

**Dropping protection helps, but it does not make the uncapped floor as good as
legacy.** Without a cap, growth still runs away: the median peak is 14818 synapses,
and 6 of 32 networks grow-then-crash. Those 6 score 0.483 (-0.117 against legacy);
the 26 intact networks are within -0.019 of legacy. The crashes are an effect of
uncapped density, which protection does not cause and dropping it does not stop.
The only floor configuration that matched or beat legacy without collapses is the
capped one without protection: FLOOR-CAP-NOPROTECT, 0.647, 0/32 collapses.

Checks:

- **V7 (the floor holds at every sample) passed:** the minimum is exactly 7500.
- **Reproduction passed.** The protected GROWN-FLOOR-CAP arm, rerun with the now
  explicit `--floor-prune-protect`, gives all 32 records identical to the committed
  ones. The only difference is that `run_config` now names `floor_protects_pruning`;
  `wall_s` and the code hashes also differ, as they always do.

## Addendum 4: the cap as a default, on new seeds

`max_out_degree=50` is a **safety limit** against grow-then-crash, not a tuned
improvement. The value 50 was chosen post hoc, at N = 150, after seeing seeds 0-31.
On those seeds FLOOR-CAP-NOPROTECT scored 0.647 against legacy's 0.634. That
+0.013 is within seed noise, and it is optimistic because the same seeds chose
the cap. The claim to check was "same accuracy, no collapses", on seeds 32-39,
with the criteria set in `PLAN.md` before the run (`confirm_new_seeds.py`).

| arm (seeds 32-39) | held-out acc | per seed | peak / end synapses | collapses |
|---|---|---|---|---|
| LEGACY | 0.613 | 0.70 0.85 0.55 0.80 0.55 0.40 0.50 0.55 | 7712 / 7701 | 0/8 |
| NEW-DEFAULT (floor, cap 50, unprotected) | 0.544 | 0.70 0.50 0.60 0.50 0.35 0.60 0.50 0.60 | 7651 / 7621 | 0/8 |

NEW-DEFAULT - LEGACY: **-0.069 [-0.194, +0.050]**, exact sign-flip p = 0.41
(3 better, 2 tied, 3 worse).

- **C1, no collapses: passed** (0/8).
- **C2, mean difference >= -0.05: failed** (-0.069).

**By the pre-set rule, the capped default is not justified on accuracy.** The cap
does its safety job, since no network collapsed. But 8 seeds cannot tell "same
accuracy" from "somewhat worse". The CI runs from about -0.19 to +0.05, and two
seeds (33 and 35) drop from 0.85 and 0.80 to 0.50, which carry the mean. The
honest summary is: no collapses, and accuracy against legacy not established.

## How the two parts combine (post hoc, `posthoc_pruning.py`)

Top-ups add synapses at weight `prune_threshold` (0.005), ranked by correlation with
no threshold. Many of them stay weak. I reran seeds 0-7 of two arms with counters on
the pruning step; the per-seed accuracies reproduce the study's exactly.

- **With protection (GROWN-FLOOR-CAP).** At the end of training, 2-78% of each
  network's live synapses (median 36%) are below the prune threshold. Pruning would
  remove them, but the floor protects them. Across these 8 seeds, the networks
  carrying more of this dead weight learn worse (Spearman ρ = -0.73, p = 0.04,
  n = 8).
- **Without protection (FLOOR-CAP-NOPROTECT).** Almost no weak synapses survive
  (0-3 per network). Pruning removes them, and the next sweep's top-ups replace
  them with new candidates: about 41,000 top-ups per network over the session,
  against about 5,000 with protection.
- **Without top-ups (FLOOR-CAP-NOTOPUP).** Neurons reach 50 only through
  threshold growth, as under legacy, so no weak synapses are forced in for
  protection to keep.

A plausible mechanism, not tested here: with the cap at 50, protected near-zero
synapses fill a neuron's slots, so it cannot grow the correlated synapses it
would otherwise form. Without the cap, the same dead weight dilutes the network
instead.

## Validity checks

| check | result |
|---|---|
| V1: legacy plateau in the CPU v2 range | **passed** (7696; CPU v2 7370) |
| V2: the floor holds (>= 7500) | **passed** (minimum 7500) |
| V3: fixed structure never changes | **passed** |
| V4: capped floor <= 7500 | **failed as written**, see below |
| V5: top-ups really off | **passed**: the first sample is 5439 synapses without top-ups vs 7631 with them |
| V6: protection really off (some count < 7450) | **failed as written**, see below |

**V4 (cap).** The maximum was 7680. Nine neurons per network are built with more
than 50 outgoing synapses (162-178 extra in seeds 0-2). `max_out_degree` stops
growth but does not remove synapses that already exist, so those extras leave only
through pruning; seed 1, for example, goes 7660 → 7581. The bound should have been
7500 plus the built excess. The cap works.

**V6 (protection off).** No unprotected network recorded fewer than 7450 synapses,
because counts are sampled after a growth sweep and the top-ups have already
refilled every neuron to 50. By the plan's own rule, contrast 7 is therefore not
interpreted on the pre-specified evidence alone. The post-hoc counters above show
directly that protection binds heavily: it keeps up to 78% of synapses alive that
pruning would remove. Contrast 7's +0.153 is read with that support. The check I
pre-specified was a poor indicator of protection, not evidence that protection was
inactive.

## Arms

| arm | held-out acc | exemplars /18 | synapses: start / peak / end | median peak rate | mean w | collapses |
|---|---|---|---|---|---|---|
| FIXED | 0.677 ± 0.111 | 12.7 | 2627 / 2627 / 2627 | 3.9 Hz | 0.379 | 0/32 |
| GROWN-LEGACY | 0.634 ± 0.127 | 10.6 | 2627 / 7718 / 7696 | 5.6 Hz | 0.178 | 0/32 |
| GROWN-FLOOR | 0.489 ± 0.195 | 7.6 | 2627 / 12842 / 10590 | 5.2 Hz | 0.102 | 7/32 |
| GROWN-FLOOR-CAP | 0.494 ± 0.195 | 8.0 | 2627 / 7631 / 7520 | 4.2 Hz | 0.123 | 0/32 |
| FLOOR-CAP-NOTOPUP | 0.634 ± 0.109 | 10.7 | 2627 / 7633 / 7622 | 4.8 Hz | 0.168 | 0/32 |
| FLOOR-CAP-NOPROTECT | 0.647 ± 0.133 | 10.8 | 2627 / 7663 / 7623 | 5.7 Hz | 0.176 | 0/32 |
| FLOOR-CAP-NEITHER | 0.636 ± 0.119 | 10.9 | 2627 / 7633 / 7408 | 5.5 Hz | 0.184 | 1/32 |
| FLOOR-NOPROTECT (new default) | 0.597 ± 0.176 | 9.4 | 2627 / 14172 / 12297 | 6.2 Hz | 0.102 | 6/32 |

- Chance is 0.333.
- A collapse means the network ends below 60% of its own peak synapse count.
  The one collapse without the floor rule (FLOOR-CAP-NEITHER, seed 14, 7618 → 3317)
  is possible because nothing stops pruning there, as under legacy; that seed
  still scores 0.65.
- "Peak rate" is each session's peak population rate.

## Contrasts (paired sign-flip, Holm within each family)

Main family, set before any run:

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| GROWN-FLOOR - GROWN-LEGACY | -0.145 | [-0.217, -0.075] | 0.0006 | 0.0012 | -0.69 | 6 / 6 / 20 |
| GROWN-LEGACY - FIXED | -0.042 | [-0.097, +0.012] | 0.166 | 0.166 | -0.26 | 12 / 6 / 14 |
| GROWN-FLOOR - FIXED | -0.188 | [-0.263, -0.111] | 0.0001 | 0.0002 | -0.84 | 5 / 4 / 23 |

Addendum 1, the capped floor (set after the main result):

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| GROWN-FLOOR-CAP - GROWN-LEGACY | -0.141 | [-0.220, -0.059] | 0.0026 | 0.0052 | -0.60 | 7 / 0 / 25 |
| GROWN-FLOOR-CAP - GROWN-FLOOR | +0.005 | [-0.095, +0.106] | 0.95 | 0.95 | +0.02 | 15 / 1 / 16 |

Addendum 2, the ablations (set after addendum 1):

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| FLOOR-CAP-NOTOPUP - GROWN-FLOOR-CAP | +0.141 | [+0.069, +0.211] | 0.0008 | 0.0016 | +0.67 | 25 / 0 / 7 |
| FLOOR-CAP-NOPROTECT - GROWN-FLOOR-CAP | +0.153 | [+0.089, +0.217] | 0.0001 | 0.0003 | +0.81 | 24 / 3 / 5 |
| FLOOR-CAP-NEITHER - GROWN-LEGACY | +0.002 | [-0.045, +0.045] | 1.00 | 1.00 | +0.01 | 13 / 7 / 12 |

Addendum 3, the new default (set after addendum 2):

| contrast | mean diff | 95% CI | p | p_Holm | d_z | + / = / - |
|---|---|---|---|---|---|---|
| FLOOR-NOPROTECT - GROWN-LEGACY | -0.038 | [-0.108, +0.031] | 0.33 | 0.33 | -0.19 | 11 / 6 / 15 |
| FLOOR-NOPROTECT - GROWN-FLOOR | +0.108 | [+0.003, +0.214] | 0.060 | 0.12 | +0.35 | 18 / 1 / 13 |

## What the uncapped floor does to structure (descriptive, not pre-specified)

- **Density.** Without a cap, growth does not stop near 50 outgoing synapses per
  neuron. The median peak is 14431 synapses, about 96 per neuron, against legacy's
  7718. Mean weight falls to 0.102, from 0.178 under legacy.
- **Grow-then-crash.** Seven of 32 floor networks grow to roughly 12-15k synapses
  and are then pruned down to about half (end/peak 0.51-0.61). Pruning stops at the
  floor; the lowest end count is exactly 7500. Smaller crashes are common too:
  seed 0's count went 10364 → 12490 → 7841 across two 50-trial samples, and it is
  not counted as a collapse only because it regrew to 9281.
- **Collapsed seeds are the worst, but the capped arm shows the deficit does not
  need collapses.** The 7 collapsed seeds finish at 0.279; the 25 intact floor seeds
  are still -0.098 against legacy.
- **Firing rate is not the mechanism on average.** Median peak rates are similar
  across arms. A few uncapped floor seeds run away (maximum 348 Hz), which is why
  that arm's mean peak rate is 16.8 Hz.

## Limits

- **Not CPU-comparable.** GPU records are repeatable, but the noise comes from a
  different generator than the CPU runner's. The legacy and fixed arms land close
  to the published CPU values, but this study does not reproduce the paper's
  numbers.
- **One setup only:** one task, one N, one learning rate, one trial count.
- **Three addenda after seeing data.** Each addendum was designed after the previous
  result and has its own Holm family; there is no correction across the four
  families. The ablation effects are large, about +0.14 to +0.15 with p_Holm
  <= 0.002, so that correction would not change the reading.
- **Untested mechanism.** The cap-slot explanation in "How the two parts combine"
  is a hypothesis. Weak-synapse dead weight and accuracy are correlated across only
  8 seeds.
- **Timing.** Each arm takes about 2 minutes on the GPU when nothing else is
  running. The first floor and legacy arms took about 11 minutes because other
  work was running on the machine. A rerun of the legacy arm alone took 121 s and
  reproduced all 32 records exactly (`wall_s` aside).

## What this means for the library

**`degree_mode` defaults to `"legacy_cap"`, and the floor is opt-in.** This
was the user's choice after addendum 4: the floor's accuracy was not shown to
match `legacy_cap`, and new mechanisms default to off so that old results
reproduce exactly. A plain `BrainNet()` grows as before the floor was added, bit
for bit, and `tests/test_degree_floor.py` checks it against reference values
recorded from the pre-floor code.

Anyone who opts in with `degree_mode="floor"` gets the floor's own defaults,
each chosen by the user after the result that motivated it:

- **`floor_protects_pruning=False`, after addendum 2.** The floor is restored by
  top-ups at every sweep, and pruning removes what stays weak.
- **`max_out_degree=50`, after addendum 3, as a safety limit.** Without it, about
  1 in 5 networks grew then crashed. With it, none did, on old or new seeds.
  Equal accuracy to `legacy_cap` is not shown: on new seeds it was -0.069
  [-0.194, +0.050]. 50 is tied to N = 150; whether it should grow with N is
  untested.

## Files

- `PLAN.md`: the design and both addenda, each written before its run.
- `run_all.sh`: all seven arms (`ARMS=...` selects some).
- `log_run.txt`, `log_run_cap.txt`, `log_run_ablation.txt`, `log_run_default.txt`:
  the run logs.
- `analyze.py` and `analysis_output.txt`: the analysis and what it prints. It
  writes `stats.json`, `fig_endpoint.png`, `fig_curves.png` (main arms),
  `fig_ablation.png` (ablation arms) and `fig_default.png` (the new default).
- `posthoc_pruning.py` and `posthoc_pruning.json`: the post-hoc pruning counters.
- `confirm_new_seeds.py`, `confirm_new_seeds.json` and
  `confirm_new_seeds_output.txt`: addendum 4.
- `runs/<arm>/`: per-session records (`sessions/`), logs, `aggregate.json` and the
  runner's figures.
