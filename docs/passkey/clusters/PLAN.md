# Plan: structured recurrence. Can a ping read the facilitation trace?

Registered 2026-10-15, before any code or run. Results go in this directory. The report must
apply the bars below as written and label anything else post hoc.

## Why

With a sparse k-winners code and the reservoir near 3 Hz, the STP_RES facilitation state u holds
the passkey: 0.285–0.315 after about 2 s of silence, 0.41–0.86 within the key sentence. But a
uniform ping and the question read stay at chance (`../sparse/REPORT.md`).

The synaptic theory of working memory (Mongillo, Barak & Tsodyks 2008) reads facilitation out
because the facilitated synapses join a selective population to itself. A non-specific input then
preferentially reactivates the population whose internal synapses are facilitated. The lobe's
reservoir is randomly wired and has no such populations. This experiment gives it some.

## Manipulation: clustered reservoir (`clusters = C`; `C = 0` stays bit-identical)

- **Clusters.** The 240 excitatory reservoir neurons are split into C equal clusters, by a fixed
  random partition from the lobe seed. Inhibitory neurons stay unclustered.
- **Sensory groups.** The 128 sensory neurons are split into C equal groups, by a fixed random
  partition from the lobe seed, and each group is paired with one cluster.
- **Input.** Each excitatory reservoir neuron draws its expected sensory fan-in (12) with
  probability `in_sel` = 0.9 from its own cluster's sensory group, and otherwise from the whole
  sheet. Inhibitory neurons draw their sensory input as now.
- **Within-cluster recurrence.** Added to the existing random recurrent wiring: each excitatory
  neuron receives synapses from its own cluster's excitatory neurons with probability
  `clu_p` = 0.4 (no self-synapses). Their weight is `J × w_res_e`, under the same `weight_scale`
  and `rec_scale` and the same STP mask as every other reservoir synapse.
- **Everything else as in `../sparse/`.**
  - Input code: kWTA, k = 8, `bias` 0.15, `sel_bias` 3.0, `gain` 3.0.
  - FROZEN `weight_scale` calibrated to 3 Hz.
  - STP_RES shares FROZEN's `weight_scale`; its `rec_scale` comes from the crossing scan, taking
    the crossing closest to 5 on a log scale. With no crossing, take the scan point whose rate is
    closest to the target, and record it.
  - 100 ms per token, 1,000 episodes (600 / 200 / 200), GPT-2 layer 4, lobe seed 0, n_res 300,
    GPU engine.

## Phase A: mechanism test (synthetic, no text) and screen

**Configurations.** C ∈ {8, 16} × J ∈ {2, 4, 8}, plus a control with no clusters (C = 0; the
random reservoir of `../sparse/`, with sensory groups defined as for C = 16). Seven
configurations in all; each one is calibrated on the GPT-2 token stream exactly as the gate is.

**Cluster-memory probe.** Each episode has a label c, balanced over clusters:

1. sensory group c is driven at current 5.5 (about 150 Hz for a lone neuron) for 100 ms, with
   every other sensory neuron at background;
2. the input is then silent for Δ ∈ {0.5, 1, 2} s;
3. a 50 ms uniform ping is delivered at amplitude 1.65 (about 50 Hz for a lone neuron).

c is decoded from the reservoir counts during the ping by the gate's ridge probe (600 / 200 / 200
episodes; chance 1/C, or 1/16 for the control).

**Also recorded:**
- the u-probe at ping onset;
- the excitatory rate in the 100 ms before the stimulus (baseline) and during the silence
  (persistence);
- the per-cluster ping response.

**Mechanism bar (per configuration).** All three must hold:
- STP_RES ping decoding at Δ = 1 s ≥ chance + 0.30;
- FROZEN ping decoding at Δ = 1 s ≤ chance + 0.10;
- no persistent activity: the STP_RES excitatory rate over the last 500 ms of the 1 s silence is
  at most 2× its pre-stimulus baseline.

**Selection for Phase B.** Among the configurations that meet the mechanism bar, take the one with
the highest STP_RES ping decoding at Δ = 1 s, with ties to fewer clusters, then smaller J. If none
meets it, take the configuration with the highest STP_RES-minus-FROZEN ping decoding at Δ = 1 s
among those without persistent activity, and say that the mechanism bar failed. The no-cluster
control is never selected.

## Phase B: the passkey gate

The chosen configuration is run with FROZEN and STP_RES, in two conditions:
- **SILENCE:** `--drive-mode oracle --oracle-from last_digit --quiet 0`;
- **FILLER:** full drive.

Measures are those of `../sparse/`: take-up, the u-probe at token offsets and at the end of the
chunk, ping reads at amplitudes 0.8, 1.65 and 3.3 (primary chosen on validation), the question
read, and the hidden-state probe.

## Hypotheses and bars (200 test episodes; SE ≈ 0.021 near chance, ≈ 0.032 at 0.30)

- **H3 (primary):** in SILENCE, the STP_RES ping read is ≥ 0.30, and FROZEN's ping read is < 0.20.
- **H4:** in FILLER, the STP_RES ping read is ≥ 0.30.
- **H1 (replication):** in SILENCE, the STP_RES u-probe at the end of the chunk is ≥ 0.30.
- **Gate:** the question read is ≥ 0.70.

Binomial tails and SEs are descriptive. There are no other significance tests.

## What each outcome means

- **Phase A mechanism bar fails everywhere.** Clustered recurrence of this kind does not give an
  activity-silent, ping-readable memory in this network. The next step is weight storage
  (salience-gated STDP), or NMDA-based recurrence.
- **Mechanism passes, H3 fails.** The mechanism works for cluster-aligned items but not for the
  GPT-2 code, whose tokens each drive many clusters. The next step is aligning the input code
  with the clusters (sparser codes, or more clusters).
- **H3 passes, H4 fails.** The trace is readable after silence, but filler erases it. The next
  step is input gating or salience.
- **H3 and H4 pass.** Test distance (several chunks) and the GPT-2 memory-token pathway.
- **The gate also passes.** The lobe answers the passkey question at distance 0.
