# A sparse, selective input code: can facilitation hold the passkey?

Run 2026-10-14 on the GPU engine, against `PLAN.md` and its addendum `PLAN_ADDENDUM.md`. Both
were registered and committed before any Phase A or Phase B run.

- **Tables:** `table.md` (`python make_table.py`, from every `gate.json` here).
- **Figure:** `fig_sparse.png` (`make_figs.py`).
- **Log:** `RUNLOG.md`, which records every decision.

Post hoc runs are in `posthoc/` and labelled as such. Chance is 0.10. The SE near chance is about
0.021 at 200 test episodes and about 0.032 at 0.30.

## Answer up front

**Facilitation now holds the key; nothing reads it out.**

- **The key is in the facilitation state.**
  - With the dense code, the key probed from the reservoir's facilitation state u was at chance
    everywhere, even after 2 s of silence (0.065; `../gate_gpu_quiet/REPORT.md`).
  - With a sparse k-winners code and the reservoir near 3 Hz, the key is read from u at 0.41–0.61
    within the key sentence and 0.80–0.86 just after the digit's second appearance.
  - In silence it decays slowly: 0.61–0.62 sixteen tokens after the digit, 0.29–0.32 at the end of
    the chunk.
- **But neither readout can get it out.** A uniform "ping" read and the question read both stay at
  chance (0.06–0.135).

| registered bar | k = 4 | k = 8 |
|---|---|---|
| **H1**: STP_RES u-probe at end of chunk, SILENCE, ≥ 0.30 | **0.315, pass** (see caveat) | 0.285, fail |
| **H1b**: STP_RES ping read ≥ 0.30 in SILENCE, FROZEN's < 0.20 | fail (0.120; FROZEN 0.090) | fail (0.105; FROZEN 0.100) |
| **H2**: STP_RES u-probe 4 tokens after the digit, FILLER, ≥ 0.30 | **0.405, pass** | **0.430, pass** |
| **gate**: question read ≥ 0.70 | fail (0.080–0.100) | fail (0.060–0.105) |

**Caveat on H1 at k = 4.**

- **No matched rate.** At k = 4 the rate scan found no `rec_scale` at which STP_RES matches
  FROZEN's 2.98 Hz. The code then fell back to the end of the range, `rec_scale` 0.25 at 3.32 Hz,
  where recurrent synapses barely matter. The addendum did not cover the no-crossing case.
- **Post hoc check.** A scanned interior point (`rec_scale` 3.36, 2.994 Hz) matches the rate
  almost exactly. Rerun there, the H1 probe gives **0.325** in SILENCE and the curve is the same
  within noise (`posthoc/`).
- **Reading.** H1's k = 4 pass therefore does not depend on the unmatched operating point. The
  split between k = 4 (pass) and k = 8 (fail by 0.015) is within one SE: at both k the trace sits
  about 9 SE above chance.

**What `PLAN.md`'s decision table says, and what it missed.**

- **The table.** H1 passes (k = 4) and H2 passes, so the next step it names is to "test distance
  and the GPT-2 memory-token pathway".
- **What it missed.** It did not anticipate a trace that exists in the synapses but cannot be read
  by activity.
- **Why that matters.** The memory-token pathway reads reservoir spike counts, and those carry
  nothing at the question here. So the next problem is the readout, not distance (see "What it
  points to").

## Operating point (fixed by `PLAN_ADDENDUM.md` before Phase A)

**Input currents**, from the f–I curve of a lone sensory neuron (`fI_curve.json`; rheobase about
0.75):

- **Background:** `bias` 0.15, so a lone neuron fires at about 1.2 Hz.
- **Selected neurons:** `sel_bias` 3.0 and `gain` 3.0, giving 100–200 Hz for 93–98% of selected
  neurons on GPT-2 token statistics.
- **Ping:** amplitudes 0.8, 1.65 and 3.3, which drive a lone neuron at about 20, 50 and 100 Hz.

**Rates and scales:**

- **FROZEN:** `weight_scale` was calibrated so that its reservoir writes at 3 Hz in the first
  600 ms. It came out at 2.98–3.00 Hz, with 2.0–2.6 Hz averaged over the whole chunk.
- **STP_RES:** takes FROZEN's `weight_scale` (addendum item 2). Its `rec_scale` came from the scan
  (item 3):
  - **k = 8:** crossings at 2.91 and 8.47; 8.47 was chosen as the closer to 5 on a log scale.
  - **k = 4:** no crossing; the scan's minimum is 2.994 Hz at 3.36, just above the 2.984 target.

**Fixed:** 100 ms per token, 1,000 episodes (600 / 200 / 200), GPT-2 layer 4, 64 channels, lobe
seed 0, 300 reservoir neurons.

## Phase A: screen (FROZEN only)

| k | input-code ceiling (kWTA; dense 1.000) | FROZEN weight_scale | take-up | end of chunk | question read |
|---|---|---|---|---|---|
| 4 | 0.930 | 1.739 | 0.725 | 0.125 | 0.100 |
| 8 | 1.000 | 1.112 | 0.800 | 0.080 | 0.090 |
| 16 | 1.000 | 0.674 | 0.635 | 0.075 | 0.065 |
| 32 | 0.980 | 0.390 | 0.360 | 0.060 | 0.115 |

**Selection, applied literally.** The rule is input-code ceiling ≥ 0.90 and take-up ≥ 0.50,
preferring the smaller k, keeping up to two.

- k = 4, 8 and 16 qualify; k = 32 fails take-up.
- **Kept: k = 4 and k = 8.** No fallback was needed. The 6 Hz repeat was not triggered.
- k = 4 clears the ceiling bar by 0.03, about 1.4 SE.
- Phase A selects on test-scored probes; the plan has no separate screening split.
- The sparse code costs take-up at every k: the best is 0.80, against the dense code's 0.89 at the
  same 100 ms per token.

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

- **Sample size.** n_test is 200, except 194 at 12 tokens and 167 at 16, where kpos + k runs past
  the chunk.
- **Tokens 0–4.** These lie inside the key sentence, before the silence starts, so they are
  identical in both conditions.
- **The jump at 6.** The key sentence presents the digit a second time. The 2-token-window read-out
  of spike counts recovers 0.81–0.88 there (re-presentation, not memory).
- **After that.** u decays slowly in silence (τ_F = 1.5 s). Filler overwrites it within about
  8 tokens.

**H2's probe sits at token 4.** That is four intervening key-sentence tokens after the first
appearance of the digit, before its second appearance, so it measures retention through
intervening input, not re-presentation.

### Ping and question reads

- **Ping reads.** At all three amplitudes and both k, every lobe is at chance (0.065–0.135 on
  test). This holds although the ping evokes 0.15–4 spikes per reservoir neuron.
- **Question reads.** At chance in every cell (0.060–0.105).
- **Hidden state.** Every other end-of-chunk variable (depression x, adaptation, voltage,
  conductances) is at chance as well. The key lives in u alone.

### Post hoc: k = 4 with STP_RES rate-matched (`posthoc/`, `rec_scale` fixed at 3.36)

| condition | take-up | u at end of chunk | u-probe at 4 / 8 / 12 / 16 tokens | ping read (primary) | question read |
|---|---|---|---|---|---|
| SILENCE | 0.725 | **0.325** | 0.440 / 0.780 / 0.701 / 0.551 | 0.065 | 0.080 |
| FILLER | 0.725 | 0.145 | 0.440 / 0.625 / 0.340 / 0.192 | 0.080 | 0.090 |

Whole-chunk write rates were 1.90 and 2.59 Hz, against FROZEN's 1.88 and 2.56 Hz, so the rates
match. The registered k = 4 runs and the rate-matched rerun agree within noise.

## Compared with the dense code (`../gate_gpu_quiet/`, same 100 ms per token)

| | dense code (≈ 90–100 Hz reservoir) | sparse code (≈ 2–3 Hz) |
|---|---|---|
| take-up (FROZEN / STP_RES) | 0.890 / 0.915 | 0.725–0.800 / 0.755–0.760 |
| u at end of chunk, silence after the last digit | 0.065 | 0.285–0.325 |
| u at end of chunk, full drive | 0.105 | 0.140 |
| question read | 0.050–0.150 | 0.060–0.105 |

## Deviations and notes

- **k = 4 rate matching.** STP_RES at k = 4 is not rate-matched in the registered runs (no
  crossing; the code's fallback was the closer end of the range). The addendum did not cover this
  case. A post hoc rate-matched rerun is reported above.
- **f–I grid.** It was extended with a fine grid (0–3 in steps of 0.05), as recorded in the
  addendum. Item 1 of the addendum fixed the currents before Phase A.
- **Probe fitting.** Probes choose λ on validation and refit on train + validation (addendum
  item 5). Phase A selects k on test-scored probes, because the plan has no separate screening
  split.
- **Rate window.** The 3 Hz target is measured on the first 600 ms. Whole-chunk write rates are
  lower (1.7–2.7 Hz).

## Interpretation (observational; nothing here was manipulated)

**Why the sparse code helps the trace.**

- The registered prediction was that dense, near-100 Hz coding saturates facilitation. The data
  fit it: with a sparse code, u carries the key for about a second of silence, and it did not with
  the dense code.
- Three tokens after the digit, the 2-token spike-count read-out is down to 0.08–0.15, while u
  still reads 0.45–0.50. The activity has moved on; the synapses have not.

**Why the readouts fail.**

- In the synaptic theory of working memory (Mongillo, Barak & Tsodyks 2008), facilitation is read
  out because the facilitated synapses connect a selective population to itself. A non-specific
  input then preferentially reactivates that population.
- This reservoir is randomly wired and has no item-selective recurrent structure. A facilitated
  synapse here strengthens an arbitrary set of targets, and a uniform ping or the question drives
  the network in a way that does not depend on which synapses are facilitated.
- This is a reading, not a test.

## What it points to

- **Make the trace readable: structured recurrence.** Item-selective clusters would let a
  non-specific input reactivate the facilitated population, as the theory requires. Two ways to
  get them:
  - a few clusters wired more strongly inside than between, with a token's selected input neurons
    projecting into one cluster;
  - clusters learned by STDP from repeated exposure.
- **Read u-dependent transmission directly.** Use a readout population that receives only
  facilitating synapses from the reservoir.
- **Distance tests and the GPT-2 pathway wait for a readable trace.** The spike counts they would
  read carry nothing at present.
