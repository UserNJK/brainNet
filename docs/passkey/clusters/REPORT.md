# Structured recurrence: can a ping read the facilitation trace?

Run 2026-10-15/16 on the GPU engine against `PLAN.md`, which was registered and committed before
any code or run (3efeba9). The code is in commit 4ca7fa5.

**Scripts and outputs:**
- `phase_a.py` → `phase_a.json`;
- `phase_b.py` → `phase_b.json`;
- `posthoc_cluster_code.py` → `posthoc_cluster_code.json` (**post hoc**);
- `make_figs.py` → `fig_clusters.png`.

Chance is 0.10 for the passkey and 1/C in the Phase A probe. The binomial SE is about 0.021 near
chance and about 0.032 at 0.30, with 200 test episodes; SEs are descriptive.

## Answer up front

**The mechanism works; the passkey does not use it.**

### Phase A: the mechanism test passes

- **The test:** stimulate one cluster's sensory group for 100 ms, stay silent, then ping.
- **What decodes the stimulated cluster:** clusters plus facilitation. In C = 8, J = 4 the ping
  decodes it at **0.855 after 1 s** and 0.535 after 2 s (chance 0.125).
- **The two controls stay at chance:**
  - the same clustered lobe without facilitation (FROZEN), 0.125;
  - facilitation without clusters (random wiring), 0.065 against a chance of 0.0625.
- **Nothing keeps firing on its own.** The silence rate is 1.00–1.32 times the baseline.
- **Four of the six clustered configurations meet the registered mechanism bar** on the test
  split, which Phase A used (the plan names no split). On validation, three do: C = 16, J = 8 reads
  0.300, below its bar of 0.3625. The rule selects C = 8, J = 4, the highest on both splits.

### Phase B: the passkey fails every registered bar (C = 8, J = 4)

| bar | clustered STP_RES | registered threshold | result |
|---|---|---|---|
| **H3** ping read, SILENCE (FROZEN < 0.20) | 0.125 (FROZEN 0.075) | ≥ 0.30 | **fail** |
| **H4** ping read, FILLER | 0.090 | ≥ 0.30 | **fail** |
| **H1** u-probe at end of chunk, SILENCE | 0.255 | ≥ 0.30 | **fail** |
| **gate** question read | 0.080–0.125 | ≥ 0.70 | **fail** |

For comparison, the randomly wired sparse lobe (`../sparse/`, k = 8) gave 0.105, 0.135, 0.285 and
0.060–0.105.

**Which branch of `PLAN.md` this is: "mechanism passes, H3 fails".** The mechanism works for
cluster-aligned items but not for the GPT-2 code, whose tokens each drive many clusters. The
registered next step is to align the input code with the clusters.

**A post hoc diagnostic supports that reading.**
- Under the k = 8 code, one GPT-2 token drives on average **5.3 of the 8 clusters**; a digit token
  drives 5.1.
- The digits' typical cluster sets overlap heavily: mean Jaccard 0.64, and the digits 1, 2 and 5
  drive the identical set {0, 2, 3, 4, 6}.
- Eleven tokens run from the digit to the end of the key sentence, each driving about five
  clusters. **A reading, not measured per cluster:** by the end, nearly every cluster has
  presumably been facilitated, so a uniform ping reactivates all of them alike.
- The group-level input still carries the key as graded current (0.905 from the digit token's
  summed input per group), but not as which clusters are on.

## Design (as registered)

**The clustered lobe.**
- The 240 excitatory reservoir neurons form C equal clusters.
- The 128 sensory neurons form C groups, each paired with one cluster.
- Each excitatory neuron draws its sensory input with probability 0.9 from its own group.
- Within each cluster, extra E→E synapses are added with probability 0.4 and weight J × `w_res_e`,
  under the usual scales and STP mask.
- The partitions come from a separate RNG, so the rest of the wiring is the same as the random
  lobe's.
- Everything else is as in `../sparse/`:
  - input code: k-winners, k = 8, `bias` 0.15, `sel_bias` 3, `gain` 3;
  - rate: FROZEN calibrated to 3 Hz; STP_RES shares its weight scale and is rate-matched by
    `rec_scale` (crossing scan; with no crossing, the closest scanned point);
  - timing: 100 ms per token, 1,000 episodes (600 / 200 / 200).

**Phase A configurations.** C ∈ {8, 16} × J ∈ {2, 4, 8}, plus a control with no clusters, whose
stimulus groups are those of C = 16.

**Phase A probe.** Each episode has a label c, balanced over the groups:
1. a 100 ms baseline at background;
2. group c driven at current 5.5 for 100 ms;
3. silence (zero input) for 0.5, 1 or 2 s;
4. a 50 ms uniform ping at amplitude 1.65.

c is decoded from the reservoir counts during the ping. The mechanism bar, applied at 1 s, has
three parts:
- STP_RES at least chance + 0.30;
- FROZEN at most chance + 0.10;
- STP_RES silence rate at most 2 times baseline (last 500 ms).

## Phase A: results

Ping decoding of the stimulated group (test) at 0.5 / 1 / 2 s of silence. "Bar" applies the
registered mechanism bar at 1 s.

| configuration | chance | STP_RES | FROZEN | STP_RES silence ÷ baseline (1 s) | bar |
|---|---|---|---|---|---|
| no clusters (control) | 0.062 | 0.065 / 0.065 / 0.085 | 0.055 / 0.040 / 0.090 | 1.00 | fails |
| C = 8, J = 2 | 0.125 | 0.765 / 0.670 / 0.320 | 0.135 / 0.145 / 0.115 | 1.03 | meets |
| **C = 8, J = 4** | 0.125 | **0.905 / 0.855 / 0.535** | 0.135 / 0.125 / 0.145 | 1.08 | **meets (selected)** |
| C = 8, J = 8 | 0.125 | 0.775 / 0.660 / 0.345 | 0.135 / 0.120 / 0.135 | 1.24 | meets |
| C = 16, J = 2 | 0.062 | 0.080 / 0.135 / 0.080 | 0.055 / 0.095 / 0.065 | 1.02 | fails |
| C = 16, J = 4 | 0.062 | 0.330 / 0.230 / 0.085 | 0.055 / 0.065 / 0.055 | 1.04 | fails |
| C = 16, J = 8 | 0.062 | 0.465 / 0.375 / 0.110 | 0.055 / 0.035 / 0.095 | 1.12 | meets |

**How to read Phase A:**
- **The u-probe at ping onset** reads the group at about 1.0 for every clustered STP_RES lobe at
  every delay. The no-cluster control reads 1.000 / 0.980 / 0.635 at 0.5 / 1 / 2 s. Presumably the
  stimulated group facilitates the axons it drives, which is a reading. The trace exists without
  clusters; the ping cannot read it.
- **Ping responses.** In the selected configuration at 1 s, the stimulated cluster fires
  2.17 spikes per neuron during the ping, against 1.53 for the other clusters. FROZEN gives 1.44
  against 1.45. In the no-cluster control, where the split is a seeded null partition, STP_RES gives
  0.77 against 0.77 and FROZEN 0.82 against 0.82.
- **No persistent activity.** No STP_RES configuration persists (ratios 1.00–1.32). A FROZEN
  lobe's 0.5 s window includes the stimulus-offset transient, which gives ratios up to 2.99.

## Phase B: results (C = 8, J = 4)

**Operating point.** FROZEN `weight_scale` 0.837 by bisection; STP_RES `rec_scale` 2.812 from one
crossing, bracketed, at 3.0 Hz. Whole-chunk write rates were 1.81 and 2.11 Hz in SILENCE and 2.43
and 2.90 Hz in FILLER.

| condition | lobe | take-up | u at chunk end | ping read (primary amplitude) | question read |
|---|---|---|---|---|---|
| SILENCE | FROZEN | 0.605 | 0.065 (u constant) | 0.075 (0.8) | 0.080 |
| SILENCE | STP_RES | 0.600 | 0.255 | 0.125 (0.8) | 0.125 |
| FILLER | FROZEN | 0.605 | 0.065 (u constant) | 0.095 (3.3) | 0.080 |
| FILLER | STP_RES | 0.600 | 0.130 | 0.090 (1.65) | 0.115 |

**Ping reads at all three amplitudes.** Every lobe and condition reads 0.065–0.130 on test.

**The STP_RES u-probe by token offset after the digit:**

| tokens after the digit | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | end of chunk |
|---|---|---|---|---|---|---|---|---|---|---|
| SILENCE | 0.385 | 0.470 | 0.420 | 0.395 | 0.340 | 0.635 | 0.620 | 0.557 | 0.533 | 0.255 |
| FILLER | 0.385 | 0.470 | 0.420 | 0.395 | 0.340 | 0.635 | 0.505 | 0.314 | 0.228 | 0.130 |

n_test is 200, except 194 at 12 tokens and 167 at 16. The random-wiring lobe at k = 8 read 0.43–0.86
over the same offsets.

**Hidden state.** The end-of-chunk variables other than u read 0.075–0.140 across both lobes and
conditions (0.075–0.115 for STP_RES in SILENCE). The combined probe reads 0.160 for STP_RES in
SILENCE.

**Post hoc observations:**
- The clustered lobe takes the key in less well than the random one: take-up 0.600–0.605 against
  0.755–0.800.
- Its facilitation trace is lower at every offset. **A reading, not tested:** concentrating each
  excitatory neuron's input on one group of 16 sensory neurons may narrow what reaches it.

## Post hoc: the cluster code of GPT-2 tokens (`posthoc_cluster_code.py`)

The gate's token vectors were rebuilt exactly, with the same text, layer, projection,
standardisation and split. Each selected sensory neuron was then mapped to its group.

| | C = 8 | C = 16 |
|---|---|---|
| clusters driven by a digit token (mean) | 5.1 | 5.7 |
| clusters driven by any token (mean) | 5.3 | 6.6 |
| mean Jaccard overlap of the digits' typical cluster sets | 0.64 | 0.55 |
| key from the digit token's input, per group (C features) | 0.905 | 0.975 |
| key from the digit token's input, per neuron (128 features) | 1.000 | 1.000 |

The digit is still in the graded group-level drive, but not in which clusters are active. Phase A
stimulated one cluster purely. A GPT-2 token under this code drives on average 5.3 of 8 clusters, or
6.6 of 16.

## Deviations and notes

- **Phase A baseline.** `PLAN.md` fixes a 100 ms baseline window but not its starting state; the
  code starts it from the lobe's template state.
  - The implementer measured the first 100 ms bin at about 1.2 times below steady state, in a
    separate run that was not stored. If so, the silence ÷ baseline ratios are slightly inflated.
  - In the stored no-cluster control, at 1 and 2 s of silence, the silence rate (0.284–0.291 Hz)
    matches the baseline (0.282–0.293 Hz). At 0.5 s the window includes the stimulus-offset
    transient (0.321–0.328 Hz).
  - All STP_RES ratios are at most 1.32.
- **C = 16 drive.** For C = 16 the own-group input probability is capped at 1 (8 sensory neurons
  per group), so excitatory neurons there receive about 9.3 sensory synapses instead of 12. The
  C = 16 and C = 8 configurations are therefore not drive-matched.
- **Overlapping synapses.** A within-cluster pair that the random wiring already connects keeps one
  synapse, the larger weight.
  - The drawn within-cluster density is 0.406–0.409 (`gate.json` → `wiring`).
  - Counting the random synapses, the realised density is estimated at about 0.42. This comes from
    the formula clu_p + (1 − clu_p) · k_res / n_res and is not recorded in the outputs.
- **Stimulus strength.** The Phase A stimulus drives one whole group, 16 sensory neurons at current
  5.5 (about 150 Hz for a lone neuron). A GPT-2 token under the k = 8 code drives 8 sensory neurons
  spread over about 5 groups. Per-token drive maxima were not measured.
- **The SILENCE condition** is an oracle diagnostic, as registered. Input is full until the digit's
  last appearance and zero afterwards, so it uses the key position.
- **Source tree.** The Phase A and B runs used the committed code (4ca7fa5).

## What it points to (`PLAN.md`'s branch, with a post hoc judgement of how)

The registered next step is to align the input code with the clusters, so that a token drives one
cluster, or a few, rather than most of them. There are three candidate ways, all untested:

- **Many more clusters with a sparser code**, for example C = 32–64 in a larger reservoir, with
  k = 2–4.
- **A winner-cluster code**, in which a token drives only the cluster that receives most of its
  selected input. Biologically this is close to sparse, concept-cell-like item coding.
- **A learned assignment** of tokens to clusters.

Each would need its own registered plan. Phase A also suggests what to expect: even a pure
one-cluster stimulus is read at 0.54 after 2 s, against 0.86 after 1 s. **A reading:** with
facilitation decaying over τ_F = 1.5 s, this mechanism alone would hold an item for a second or
two.
