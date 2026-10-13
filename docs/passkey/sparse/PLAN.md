# Plan: a sparse, selective input code — can facilitation hold the passkey?

Registered 2026-10-14, before any code or run. Results go in this directory; the
report must apply the bars below as written and label anything else post hoc.

## Why

With the dense ON/OFF code the lobe takes the key in (0.89–1.00 at ≥100 ms per
token) but loses it within 1–2 tokens, and nothing in its state holds it — not
even after ~2 s of silence following the digit's last appearance (end-of-chunk
facilitation-u probe 0.065 for STP_RES; `../gate_gpu_quiet/REPORT.md`). Input
neurons run near 250 Hz and the reservoir at 90–102 Hz, so facilitation is
plausibly saturated in every active synapse. The synaptic theory of working
memory (Mongillo, Barak & Tsodyks 2008) works in the opposite regime: low
background rate, a small item-selective population driven hard, facilitation
(U 0.2, τ_F 1.5 s, τ_D 0.2 s — BrainNet's defaults) carrying the item, read out
by a non-specific excitatory "ping".

## Manipulation: a k-winners input code (`code='kwta'`)

For a token with standardised channel vector x (K = 64), let v = [x, −x] over the
2K = 128 sensory neurons (ON then OFF). The k largest entries of v are selected
(ties to the lower index). A selected neuron gets current max(sel_bias + gain·vᵢ, 0);
every other sensory neuron gets the background current `bias`; a read's ping adds
to all of them, as now. `code='dense'` (default) must stay bit-identical.

Operating point:
- `bias` (background): a lone sensory neuron fires ≤ 2 Hz.
- `sel_bias`, `gain`: a selected neuron fires roughly 100–200 Hz at typical vᵢ.
- Both chosen from a measured f–I curve of a lone sensory neuron with the lobe's
  noise, stored as `fI_curve.json`.
- Reservoir: FROZEN's `weight_scale` calibrated so its mean reservoir write rate is
  **3 Hz** (`--target-hz`); STP_RES's `rec_scale` matched to FROZEN's rate as in
  the gate. Rate windows ≥ 600 ms, as before.

Fixed: GPT-2 small layer 4, 64 channels, one 64-token key chunk, 10 keys
(chance 0.10), 1,000 episodes (600 train / 200 validation / 200 test), 100 ms per
token (`--token-steps 200`), lobe seed 0, 300 reservoir neurons, GPU engine.

## Measures (ridge probes, fitted on train, regularisation on validation, scored on test)

- **input-code ceiling**: key from the kWTA input vector of the digit token alone
  (no simulation), and the same for the dense code, for reference.
- **take-up**: key from reservoir counts over the four tokens from the digit (existing).
- **u-probe(k)**: key from the reservoir axons' facilitation u at the end of token
  kpos + k, k ∈ {0, 1, 2, 3, 4, 6, 8, 12, 16}, plus end of chunk (existing hidden probe).
- **ping read**: key from reservoir counts during a non-interfering read in which
  every sensory neuron gets a uniform current P for 50 ms (no token content), at the
  end of the chunk. Three amplitudes, chosen from the f–I curve to drive a lone
  sensory neuron at ≈ 20, 50 and 100 Hz; all three reported; the primary amplitude
  is the one best on validation (reported on test).
- **question read**: the existing gate read (question tokens, ping 0).

## Phase A — screen (FROZEN only, plus the input-code ceiling)

k ∈ {4, 8, 16, 32}. Keep up to two k: those with input-code ceiling ≥ 0.90 and FROZEN
take-up ≥ 0.50, preferring the smaller (sparser) k. If fewer than two qualify, keep
those that do; if none, keep the two with the highest take-up and say that the sparse
code failed take-up. If take-up is below 0.30 for every k at 3 Hz, repeat Phase A
once at 6 Hz and use that.

## Phase B — main

For each kept k: lobes FROZEN and STP_RES; two conditions:
- **SILENCE** (diagnostic, uses the key position): gain 1 through the digit's last
  appearance, then 0 (`--drive-mode oracle --oracle-from last_digit --quiet 0`).
- **FILLER**: every token at full drive.

## Hypotheses and bars (200 test episodes; SE ≈ 0.021 near chance)

- **H1 (primary)**: in SILENCE, STP_RES's end-of-chunk u-probe ≥ 0.30.
- **H1b**: in SILENCE, STP_RES's ping read ≥ 0.30 while FROZEN's ping read < 0.20.
- **H2**: in FILLER, STP_RES's u-probe(k) ≥ 0.30 at k = 4 (survives four tokens).
- **Gate** (as before): question read ≥ 0.70.

H1 passes if it passes at any kept k; the report names which. Binomial tails are
descriptive; no other significance tests.

## What each outcome means

- **H1 fails** at every kept k: facilitation cannot hold the key in this network even
  without interference. Stop the STP route; next is storing the key in weights
  (salience-gated STDP).
- **H1 passes, H2 fails**: the trace exists but filler erases it; next is gating the
  input or a sparser code.
- **H1 and H2 pass**: test distance (several chunks) and the GPT-2 memory-token pathway.
