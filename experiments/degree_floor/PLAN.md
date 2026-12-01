# Degree floor vs legacy cap: does the out-degree rule change learning?

Written 2026-12-01, before any full run.

## Question

The growth cone now has two out-degree rules (`core.NeuronParams.degree_mode`):

- `legacy_cap` (published): growth stops at `max_synapses_out` = 50 outgoing
  synapses per neuron; pruning has no floor.
- `floor` (new default): every neuron keeps at least `min_out_degree` = 50
  outgoing synapses; under-floor neurons are topped up first; there is no
  biological cap (the only limit is `max_synapses_per_neuron_safety`, which at
  N = 150 is above N - 1, so a neuron can reach 149).

Does switching the rule change what a grown network learns?

## Setup

The paper's growth arm (`sec:growth`, `docs/growth_v2_correction.md`), run on the
batched GPU engine (`--engine gpu`):

    --task rowcount --N 150 --lr 0.005 --trials 600 --plan LEARN:32

| arm | flags |
|---|---|
| GROWN-LEGACY | `--grow --degree-mode legacy_cap` |
| GROWN-FLOOR | `--grow --degree-mode floor` |
| FIXED | no `--grow` (structure frozen at the initial microcircuit) |

32 seeds per arm (0-31), paired by seed: the same seed builds the same initial
network and the same probe stream in every arm. GPU records are repeatable but
are not the CPU runner's numbers, so nothing here is compared with the paper's
values except as a sanity range.

## Endpoint

Held-out accuracy (`final_test['0.00']`: held-out exemplars, clean, plasticity
and structure frozen), as in `docs/analyze_structure.py`. Chance is 1/3.

## Pre-specified contrasts (Holm over three)

1. GROWN-FLOOR - GROWN-LEGACY  (primary: does the rule matter?)
2. GROWN-LEGACY - FIXED
3. GROWN-FLOOR - FIXED

Paired two-sided sign-flip permutation on the mean difference (200 000 random
sign patterns, seed 0, since n = 32 is too many for the exact test), 95%
percentile-bootstrap CI (20 000 resamples, seed 0), d_z. A contrast "differs" at
p_Holm < 0.05. A null result is reported as the CI, not as "no effect".

## Descriptives

Final and peak synapse counts, collapse count (final < 60% of the seed's own
peak), exemplars solved /18, peak population rate, mean weight, accuracy
trajectory over the test blocks.

## Validity checks (decided now)

- V1, the engine: GROWN-LEGACY synapse counts plateau near the CPU v2 runs
  (~7700) and do not exceed 50 outgoing per neuron on average (mean final
  count <= 50 x 150 + the inhibitory synapses the cap does not bind, i.e. a
  plateau in the same range as v2).
- V2, the floor holds: in GROWN-FLOOR, every recorded synapse count after the
  step-0 sweep is >= 50 x 150 = 7500.
- V3, FIXED does not move: its synapse trace is constant.

A failed check is reported and the contrasts that depend on it are not
interpreted.

## Addendum, 2026-12-01: floor with the cap restored (written before its run)

The first three arms showed GROWN-FLOOR < GROWN-LEGACY (see `summary.md`). Floor
networks grew to ~96 outgoing synapses per neuron and 7/32 crashed back toward
the floor, so "too dense" and "grow-then-prune instability" are confounded. One
more arm separates them:

| arm | flags |
|---|---|
| GROWN-FLOOR-CAP | `--grow --degree-mode floor --max-out-degree 50` |

Same setup and seeds 0-31. With floor = cap = 50, every neuron has exactly 50
outgoing synapses once topped up: the density of GROWN-LEGACY, but the floor
rule's top-ups (ranked by correlation, no threshold) and protected pruning.

Second family (Holm over two, kept apart from the first family because this arm
was added after seeing its results):

4. GROWN-FLOOR-CAP - GROWN-LEGACY  (does the floor rule hurt at matched density?)
5. GROWN-FLOOR-CAP - GROWN-FLOOR   (does capping density recover accuracy?)

Reading: if 5 is positive and 4 is near 0, the deficit was density. If 4 is
negative too, the floor rule itself (top-ups or protected pruning) hurts.

- V4, the cap and the floor both hold: every recorded synapse count of
  GROWN-FLOOR-CAP is <= 7500 and >= 7450 (a few neurons may be unable to reach
  the floor if their targets are at `max_synapses_in`).
