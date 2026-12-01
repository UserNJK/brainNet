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

## Addendum 2, 2026-12-01: which part of the floor rule hurts (written before its run)

GROWN-FLOOR-CAP matched legacy's density with no collapses and still trailed it
by 0.141. The floor rule has two parts: top-ups (every neuron filled to 50 from
the first sweep after step 0, correlation-ranked, no threshold, born at
`prune_threshold`) and protected pruning (never below 50). New `NeuronParams`
switches `floor_topups` and `floor_protects_pruning` remove each one. Three arms,
all `--grow --degree-mode floor --max-out-degree 50`, same setup and seeds 0-31:

| arm | extra flags | floor rule left |
|---|---|---|
| FLOOR-CAP-NOTOPUP | `--no-floor-topups` | protected pruning only |
| FLOOR-CAP-NOPROTECT | `--no-floor-prune-protect` | top-ups only |
| FLOOR-CAP-NEITHER | both | none (floor-mode growth code, legacy-like rule) |

Third family (Holm over three):

6. FLOOR-CAP-NOTOPUP - GROWN-FLOOR-CAP  (does removing top-ups recover accuracy?)
7. FLOOR-CAP-NOPROTECT - GROWN-FLOOR-CAP  (does removing protection recover it?)
8. FLOOR-CAP-NEITHER - GROWN-LEGACY  (with both parts off, is floor mode's
   growth code equivalent to legacy? A null is expected; reported as its CI.)

Reading: the part whose removal gives a positive contrast (6 or 7) is the one
that hurts. If both are positive, both contribute; if neither is, the cause is
elsewhere, and 8 says whether it is in the rest of the floor-mode growth code.

Validity, decided now:

- V5, top-ups are really off: FLOOR-CAP-NOTOPUP's mean synapse count at the
  first sample (trial 50) is below GROWN-FLOOR-CAP's by at least 500 (top-ups
  fill to ~7500 at once; threshold growth alone is gradual, as in legacy).
- V6, protection is really off: at least one FLOOR-CAP-NOPROTECT network records
  fewer than 7450 synapses after trial 50. If none does, protection never bound
  and contrast 7 is uninformative.

## Addendum 3, 2026-12-01: the new default (written before its run)

After addendum 2, `floor_protects_pruning` became `False` by default. The new
default is the uncapped floor without protection, a combination no arm has run
yet: FLOOR-CAP-NOPROTECT had the cap at 50. One arm checks it:

| arm | flags |
|---|---|
| FLOOR-NOPROTECT | `--grow --degree-mode floor --no-floor-prune-protect` |

Same setup and seeds 0-31. Fourth family (Holm over two):

9. FLOOR-NOPROTECT - GROWN-LEGACY  (is the new default as good as legacy? A
   null is the hoped-for result and is reported as its CI.)
10. FLOOR-NOPROTECT - GROWN-FLOOR  (does dropping protection recover the
    uncapped floor's deficit?)

- V7, the floor still holds at the samples: every recorded synapse count of
  FLOOR-NOPROTECT is >= 7400 (top-ups refill each sweep; pruning in the same
  sweep can take a few neurons below 50).
- Reproduction check, not a contrast: the protected arms are rerun with the now
  explicit `--floor-prune-protect` (GROWN-FLOOR-CAP, seeds 0-31) and must give
  records identical to the committed ones (`wall_s` and code hashes aside).

## Addendum 4, 2026-12-01: the capped default on new seeds (written before its run)

`max_out_degree` becomes 50 by default. This is a **safety limit** against the
grow-then-crash failure of uncapped growth, not a tuned improvement. The value 50
was chosen post hoc, after seeing seeds 0-31 at N = 150. The claim it has to support
is "same accuracy as legacy, no collapses", not "better": FLOOR-CAP-NOPROTECT's
0.647 against legacy's 0.634 is +0.013, within seed noise.

The check uses 8 seeds (32-39) that played no part in choosing 50. There are two
arms, paired by seed, with the same setup as before:

| arm | configuration |
|---|---|
| NEW-DEFAULT | floor, `max_out_degree=50`, `floor_protects_pruning=False`, top-ups on (the library default) |
| LEGACY | `legacy_cap` |

The default is justified if both hold:

- C1, no collapses: 0/8 NEW-DEFAULT networks end below 60% of their own peak
  synapse count.
- C2, about the same accuracy: the mean paired difference NEW-DEFAULT - LEGACY is
  >= -0.05.

The 95% bootstrap CI and the sign-flip p are reported. With n = 8 the CI will be
wide, so C2 is a bound on the mean, not an equivalence test.

`experiments/degree_floor/confirm_new_seeds.py` runs both arms (`pattern_gpu`,
the study's settings) and writes `confirm_new_seeds.json`.
