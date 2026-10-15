# A sparse, selective input code: can facilitation hold the passkey?

Run 2026-10-14 on the GPU engine, against `PLAN.md` and its addendum `PLAN_ADDENDUM.md`. Both
were registered and committed before any Phase A or Phase B run.

- **Tables:** `table.md` (`python make_table.py`, from every `gate.json` here).
- **Figure:** `fig_sparse.png` (`make_figs.py`).
- **Log:** `RUNLOG.md` records the operating point, Phase A and the Phase B commands. The Phase B
  outcome, the k = 4 calibration fallback and the post hoc rerun are recorded in its last entry
  and in this report.

Post hoc runs are in `posthoc/` and labelled as such. Chance is 0.10. Binomial SEs are given
descriptively, as the plan asks: about 0.021 near chance and about 0.032 at 0.30, with 200 test
episodes.

## Answer up front

**A weak but clear trace of the key now sits in the facilitation state. Neither readout gets it
out.**

- **The trace in facilitation.**
  - **Dense code:** the key probed from the reservoir's facilitation state u was at or near chance
    (0.065–0.14), even after silence (`../gate_gpu_quiet/REPORT.md`).
  - **Sparse code:** with a k-winners input code and the reservoir near 3 Hz, the u-probe reads
    0.41–0.61 within the key sentence and 0.80–0.86 just after the digit's second appearance.
  - **After the input goes quiet:** it is still 0.61–0.62 sixteen tokens after the digit, and
    0.285–0.315 at the end of the chunk. The end-of-chunk value averages over silences of 0.6–3.3 s
    (mean 1.95 s).
- **The readouts.** A uniform "ping" read and the question read both stay at chance (0.060–0.135).

| registered bar | k = 4 | k = 8 |
|---|---|---|
| **H1**: STP_RES u-probe at end of chunk, SILENCE, ≥ 0.30 | **0.315, pass** (see caveat) | 0.285, fail |
| **H1b**: STP_RES ping read ≥ 0.30 in SILENCE, FROZEN's < 0.20 | fail (0.120; FROZEN 0.090) | fail (0.105; FROZEN 0.100) |
| **H2**: STP_RES u-probe 4 tokens after the digit, FILLER, ≥ 0.30 | **0.405, pass** | **0.430, pass** |
| **gate**: question read ≥ 0.70 | fail (0.080–0.100) | fail (0.060–0.105) |

**Caveat on H1 at k = 4.**
- **The registered run was not rate-matched.** None of the nine `rec_scale` values in the
  calibration scan crossed FROZEN's 2.98 Hz. The lowest was 2.994 Hz at 3.36, so a crossing
  between grid points cannot be excluded. The code then fell back to the end of the range,
  `rec_scale` 0.25 at 3.32 Hz, where recurrent synapses barely matter. The addendum did not cover
  the no-crossing case.
- **Post hoc rerun.** Rerun at 3.36 (whole-chunk rate matched to FROZEN's), the H1 probe gives
  0.325 in SILENCE, and the trace is similar along its length (`posthoc/`).
  - This is one rerun, chosen after seeing the first, and its primary ping amplitude differs.
  - It suggests that the unmatched operating point does not drive the k = 4 value; it does not
    establish it.
- **Scale of the pass.** H1 passes by 0.015 at one of two code sizes and fails by 0.015 at the
  other. The k = 4 vs k = 8 difference is about one binomial SE.

**What the gate failure and the decision table mean.**
- **The registered table.** `PLAN.md`'s decision table maps "H1 and H2 pass" to "test distance and
  the GPT-2 memory-token pathway".
- **What it did not anticipate.** It did not say how a failed gate bears on that, and it did not
  anticipate a trace that exists in the synapses but that neither readout can read.
- **Our post hoc judgement** (not the registered table): the memory-token pathway reads reservoir
  spike counts, and those carry nothing at the question here. So the readout comes before distance
  (see "What it points to").

## Operating point (fixed by `PLAN_ADDENDUM.md` before Phase A)

**Input currents.** These come from the f–I curve of a lone sensory neuron (`fI_curve.json`;
rheobase about 0.75).
- **Background:** `bias` 0.15, so a lone neuron fires at about 1.2 Hz.
- **Selected neurons:** `sel_bias` 3.0 and `gain` 3.0. The addendum states that 93–98% of selected
  neurons fire at 100–200 Hz on GPT-2 token statistics. That figure was measured during
  implementation and is not stored in this directory.
- **Ping amplitudes:** 0.8, 1.65 and 3.3, which drive a lone neuron at about 20, 50 and 100 Hz.

**Rates.**
- **FROZEN:** `weight_scale` was calibrated so that its reservoir writes at 3 Hz in the first
  600 ms. It came out at 2.98–3.00 Hz, with 1.7–2.6 Hz averaged over the whole chunk.
- **STP_RES:** takes FROZEN's `weight_scale` (addendum item 2). Its `rec_scale` came from the scan
  (item 3):
  - **k = 8:** crossings at 2.91 and 8.47; 8.47 was taken, as the closer to 5 on a log scale.
  - **k = 4:** no crossing on the grid (see the caveat above).

**Fixed:** 100 ms per token, 1,000 episodes (600 / 200 / 200), GPT-2 layer 4, 64 channels, lobe
seed 0, 300 reservoir neurons.

## Phase A: screen (FROZEN only)

| k | input-code ceiling, test (validation) | FROZEN weight_scale | take-up | end of chunk | question read |
|---|---|---|---|---|---|
| 4 | 0.930 (0.845) | 1.739 | 0.725 | 0.125 | 0.100 |
| 8 | 1.000 (0.995) | 1.112 | 0.800 | 0.080 | 0.090 |
| 16 | 1.000 (0.995) | 0.674 | 0.635 | 0.075 | 0.065 |
| 32 | 0.980 (0.995) | 0.390 | 0.360 | 0.060 | 0.115 |

The dense code's input-code ceiling is 1.000.

**Selection, applied literally.** The rule is input-code ceiling ≥ 0.90 and take-up ≥ 0.50,
preferring the smaller k and keeping up to two.

- k = 4, 8 and 16 qualify; k = 32 fails take-up. **Kept: k = 4 and k = 8.** No fallback was
  needed, and the 6 Hz repeat was not triggered.
- **Phase A selects on test-scored probes**, because the plan has no separate screening split.
  k = 4 is the only k whose qualification depends on that: its input-code ceiling is 0.930 on
  test but 0.845 on validation, below the 0.90 bar.
- **The sparse code costs take-up at every k.** The best is 0.80, against the dense code's 0.89
  at the same 100 ms per token.

## Phase B

### Summary (from `table.md`)

| k | condition | lobe | take-up | u at end of chunk | ping read (primary amplitude) | question read |
|---|---|---|---|---|---|---|
| 4 | SILENCE | FROZEN | 0.725 | 0.065 (u constant) | 0.090 | 0.080 |
| 4 | SILENCE | STP_RES | 0.760 | **0.315** | 0.120 | 0.085 |
| 4 | FILLER | FROZEN | 0.725 | 0.065 (u constant) | 0.110 | 0.100 |
| 4 | FILLER | STP_RES | 0.760 | 0.140 | 0.095 | 0.095 |
| 8 | SILENCE | FROZEN | 0.800 | 0.065 (u constant) | 0.100 | 0.060 |
| 8 | SILENCE | STP_RES | 0.755 | **0.285** | 0.105 | 0.105 |
| 8 | FILLER | FROZEN | 0.800 | 0.065 (u constant) | 0.125 | 0.090 |
| 8 | FILLER | STP_RES | 0.755 | 0.140 | 0.135 | 0.100 |

FROZEN has no STP, so its u is constant: its u-probe is degenerate and sits at the tie-break level.

### The facilitation trace, token by token (STP_RES)

| tokens after the digit | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | end of chunk |
|---|---|---|---|---|---|---|---|---|---|---|
| k = 4, SILENCE | 0.410 | 0.545 | 0.550 | 0.450 | 0.405 | 0.825 | 0.800 | 0.747 | 0.605 | 0.315 |
| k = 4, FILLER | 0.410 | 0.545 | 0.550 | 0.450 | 0.405 | 0.795 | 0.680 | 0.371 | 0.228 | 0.140 |
| k = 8, SILENCE | 0.545 | 0.575 | 0.605 | 0.500 | 0.430 | 0.860 | 0.795 | 0.711 | 0.617 | 0.285 |
| k = 8, FILLER | 0.545 | 0.575 | 0.605 | 0.500 | 0.430 | 0.810 | 0.665 | 0.309 | 0.180 | 0.140 |

How to read the table:

- **n_test** is 200, except 194 at 12 tokens and 167 at 16, where kpos + k runs past the chunk.
- **Tokens 0–4** lie inside the key sentence, before the silence starts, so the two conditions are
  identical there.
- **The jump to 6.**
  - The key sentence presents the digit again at token 5 (`run_passkey.py`, key template).
  - The 2-token-window read-out of spike counts at offset 4 covers tokens 4–5 and reads 0.81–0.88:
    that is the re-presentation.
- **After the re-presentation:**
  - **SILENCE:** u decays slowly (τ_F = 1.5 s).
  - **FILLER:** u is still 0.67–0.68 at 8 tokens, then falls to 0.31–0.37 at 12 tokens and
    0.18–0.23 at 16.
- **End of chunk in SILENCE.** The read follows 6–33 silent tokens (mean 19.5, SD 8.0; 0.6–3.3 s),
  so the end-of-chunk value averages over that spread.

**H2's probe sits at token 4.** That is four intervening key-sentence tokens after the digit's
first appearance and before its second, so it measures retention through intervening input, not
re-presentation.

### Ping and question reads

- **Ping reads.** Every lobe is at chance at all three amplitudes and both k: 0.080–0.135 on test
  over the 24 registered cells. This is despite the ping evoking 0.14–4 spikes per reservoir
  neuron.
- **The primary amplitude** is selected on validation and differs between cells
  (`gate.json` → `ping.primary.selected_on: validation`).
- **Question reads** are at chance in every cell (0.060–0.105).
- **Hidden-state probes.** At the end of the chunk each single hidden variable other than u
  (depression x, adaptation, voltage, conductances) reads 0.055–0.140. The combined probe, which
  includes u, reads 0.155 for STP_RES in SILENCE at both k.

### Post hoc: k = 4 with STP_RES at `rec_scale` 3.36 (`posthoc/`)

| condition | take-up | u at end of chunk | u-probe at 4 / 8 / 12 / 16 tokens | ping read (primary) | question read |
|---|---|---|---|---|---|
| SILENCE | 0.725 | 0.325 | 0.440 / 0.780 / 0.701 / 0.551 | 0.065 (amp 0.8; 0.080 at 3.3) | 0.080 |
| FILLER | 0.725 | 0.145 | 0.440 / 0.625 / 0.340 / 0.192 | 0.080 (amp 1.65) | 0.090 |

- **Rates.** Whole-chunk write rates were 1.90 and 2.59 Hz, against FROZEN's 1.88 and 2.56 Hz.
- **Comparison with the registered k = 4 runs.** The u-probe values are close to the registered
  ones. The validation-selected ping amplitude differs (0.8 here, 3.3 in the registered SILENCE
  run).

## Compared with the dense code (`../gate_gpu_quiet/`, same 100 ms per token)

| | dense code (≈ 90–100 Hz reservoir) | sparse code (≈ 2–3 Hz) |
|---|---|---|
| take-up (FROZEN / STP_RES) | 0.890 / 0.915 | 0.725–0.800 / 0.755–0.760 |
| u at end of chunk, silence after the last digit (STP_RES) | 0.065 | 0.285–0.315 (0.325 post hoc) |
| u at end of chunk, full drive (STP_RES) | 0.105 | 0.140 |
| question read | 0.050–0.150 | 0.060–0.105 |

## Deviations and notes

- **k = 4 rate matching.** STP_RES at k = 4 is not rate-matched in the registered runs. There was
  no crossing on the scan grid, and the code fell back to the closer end. The addendum did not
  cover this. A post hoc rate-matched rerun is reported above.
- **Phase A selection.** k is selected on test-scored probes. k = 4 qualifies on test but not on
  validation.
- **Unlabelled inputs.** Input standardisation and the rate-matching batch use the unlabelled
  token inputs of all episodes, including test episodes, as every earlier gate run did; that
  keeps the dense reproduction identical (`config.unlabeled_inputs`). No label or test outcome
  enters any fit, and probes choose λ on validation (addendum item 5).
- **Source tree.** The runs used the then-uncommitted sparse-code source. Each `gate.json` records
  git SHA 5d22e15 with `git_dirty: true`. The same code was committed afterwards as fe46e88 with
  its tests.
- **Rate window.** The 3 Hz target is measured on the first 600 ms. Whole-chunk write rates are
  lower (1.7–2.7 Hz).

## Interpretation (observational; nothing here was manipulated)

**Saturation.** `PLAN.md` motivated the experiment by noting that dense, near-100 Hz coding
plausibly saturates facilitation. The data are consistent with that: with a sparse code, u carries
the key through about a second or more of silence; with the dense code it did not. But saturation
was never measured. The manipulation changed the input code, the input rate and the reservoir
rate together, so the data cannot isolate saturation as the cause.

**Synapses outlast activity.** Three tokens after the digit, the 2-token spike-count read-out is
down to 0.08–0.15, while u still reads 0.45–0.50.

**Why the readouts fail (a reading, not a test).** In the synaptic theory of working memory
(Mongillo, Barak & Tsodyks 2008), facilitation is read out because the facilitated synapses
connect a selective population to itself. A non-specific input then preferentially reactivates
that population. This reservoir is randomly wired and has no item-selective recurrent structure.
A facilitated synapse here strengthens an arbitrary set of targets. A uniform ping, or the
question, then drives the network in a way that does not depend on which synapses are
facilitated.

## What it points to (post hoc judgement)

- **Make the trace readable with structured recurrence.** Item-selective clusters would let a
  non-specific input reactivate the facilitated population, as the theory requires. Two ways to get
  them:
  - a few clusters wired more strongly inside than between, with a token's selected input neurons
    projecting into one cluster;
  - clusters learned by STDP from repeated exposure.
- **Or read u-dependent transmission directly**, with a readout population that receives only
  facilitating synapses from the reservoir.
- **Distance and the GPT-2 pathway come after a readable trace.** The spike counts they would read
  carry nothing at present.
