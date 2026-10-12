# Design B gate check: can a BrainNet lobe take in, and hold, GPT-2's passkey?

Run overnight 2026-10-02/03. Branch `research/passkey-lobe`. Code: `src/lobe.py`,
`src/lobe_gpu.py`, `src/run_passkey.py` (stage `gate`), tests `tests/test_lobe.py`,
`tests/test_lobe_gpu.py`. Data: `docs/passkey/gate_gpu*/t*ms/gate.json` (+ `gate_*.npz`).
Full table of every run: `docs/passkey/gate_table.md` (`python docs/passkey/make_gate_table.py`).
Figure: `fig_gate.png` (`python docs/passkey/gate_gpu/make_gate_figs.py`).

## Answer up front

**The gate fails for every lobe and every token duration tried.** The best read at the
question is 0.17 against a bar of 0.7 (chance 0.10).

But the failure is now located precisely:

1. **Taking the key in is solved.** Give each token enough time and the lobe registers the
   digit almost perfectly: 0.32 at 10 ms per token, 0.755 at 50, 0.89 at 100, 0.99 at 200,
   0.995 at 500 (frozen lobe; reservoir-only STP is the same within noise).
2. **Holding it is not.** One or two tokens after the digit the key is largely gone, and by
   the end of the chunk and at the question it is at chance. Forgetting follows the number of
   tokens that arrive after the digit, not the time that passes: each new token's input
   overwrites the previous state.
3. **There is no silent trace either.** Decoding the key from the reservoir's internal state
   at the end of the chunk — short-term facilitation `u`, depression `x`, adaptation current,
   membrane voltage, synaptic currents — is at chance for every lobe (100 ms per token).
4. **The same input in a non-spiking rate reservoir holds the key at the question at 0.99.**
   The information is there and an untrained analog reservoir keeps it. The failure is
   specific to this spiking lobe's operating regime, not to the write path.

![gate](fig_gate.png)

*(a) Key decodable while the digit is presented, against ms per token. (b) Key decodable at the
question. Dashed orange: the non-spiking rate reservoir fed the same token stream. (c) Key
decodable from 2-token windows starting k tokens after the digit; the grey band marks the
window that contains the digit's second appearance in "The pass key is 7. Remember it. 7 is
the pass key." Dotted line: chance (0.10).*

## What changed since the pilot

1. **A wiring bug, found and fixed (`4e14bd6`).** BrainNet's growth cone also sweeps at step 0
   (`step_i % seek_interval == 0` with `seek_interval = 10**9`). On step 0 the spike history
   holds one column, so every pair of neurons that fired on that first step looked perfectly
   correlated and was wired together: about 870 extra synapses per episode, many into the
   input sheet, which by design receives none. Lobes now set `seek_corr_threshold=2.0`, which
   no correlation can reach. The pilot and the first CPU gate check ran with the bug; at 10 ms
   per token it cut take-up at the digit from 0.32 to 0.135. `core.py` itself is unchanged: the
   same off-by-one also affects the pattern-recognition runs (less, because they start with
   unstimulated warm-up), and fixing it in core would change published numbers — your call.
2. **A batched GPU engine (`src/lobe_gpu.py`, `d8b7d40`).** It simulates many copies of one
   fixed-weight lobe as one tensor program, mirroring `core.NeuronPopulation.step` expression
   for expression. At batch size 1 on the CPU it reproduces the reference lobe spike for spike
   (`tests/test_lobe_gpu.py`). On this laptop's RTX 3070 it runs about 150–260 thousand
   episode-steps per second at batch 1,000, roughly 170× the 4-worker CPU pool. A 1,000-episode
   gate check now takes 0.3–14 minutes instead of hours. It supports FROZEN, STP and STP_RES;
   weight plasticity (STDP) raises an error.
3. **An opt-in STP mask (`d165326`).** `SynapseMatrix.stp_mask` (default `None` = every axon, so
   existing runs are unchanged) limits short-term plasticity to chosen axons. The new lobe
   variant **STP_RES** applies it to the reservoir's own axons only, so its input pathway is
   identical to the frozen lobe's.
4. **Direction-aware rate matching (`8b71f39`).** Variants are compared at the frozen lobe's
   firing rate. For STP_RES the rate *falls* as its recurrent weights grow (they are mostly
   inhibition), which the first calibration did not allow for; it now measures the direction
   and records whether the target was reached (it was, within 0.1 Hz, in every STP_RES run).
5. **Two new measurements (`5989ea1`, `8431d0e`):** a within-chunk forgetting curve and a
   hidden-state probe (options `--decay-offsets` and `--hidden-probe`).

## The gate

Each episode writes one 64-token key chunk into a fresh lobe **token by token**: each token's
GPT-2 layer-4 vector goes through a fixed random projection to 64 channels and drives 128
ON/OFF input neurons (near-threshold code: bias 18, gain 16) for the chosen duration. The lobe
is a 300-neuron Dale's-law E/I reservoir (428 neurons in all). Three measurements, each a ridge
probe of the key (10 keys, chance 0.10) from reservoir spike counts:

- **at the digit**: the 4 tokens starting at the digit;
- **end of chunk**: the chunk's last 4 tokens;
- **at the question**: a read of the 10-token question after the chunk. This is the gate, bar 0.7.

1,000 episodes per run (600 train / 200 validation / 200 test; the standard error near chance
is about 0.02). The digit sits between token 25 and 52, so 11 to 38 tokens follow it.

### Results (GPU engine, fixed lobe)

| lobe | ms per token | at the digit | end of chunk | at the question | rate (Hz) | weights |
|---|---|---|---|---|---|---|
| FROZEN | 10 | 0.320 | 0.105 | **0.170** | 98.8 | ×1 |
| FROZEN | 50 | 0.755 | 0.085 | 0.080 | 97.3 | ×1 |
| FROZEN | 100 | 0.890 | 0.120 | 0.065 | 97.2 | ×1 |
| FROZEN | 200 | 0.990 | 0.090 | 0.115 | 97.1 | ×1 |
| FROZEN | 500 | 0.995 | 0.120 | 0.070 | 97.1 | ×1 |
| STP (every axon) | 10 | 0.105 | 0.085 | 0.095 | 98.4 | all ×80.7 |
| STP (every axon) | 50 | 0.125 | 0.110 | 0.075 | 90.7 | all ×79.6 |
| STP (every axon) | 100 | 0.320 | 0.050 | 0.105 | 90.0 | all ×80.2 |
| STP (every axon) | 200 | 0.510 | 0.110 | 0.105 | 92.6 | all ×84.1 |
| STP (every axon) | 500 | 0.700 | 0.060 | 0.090 | 96.8 | all ×90.0 |
| STP_RES (reservoir axons) | 10 | 0.250 | 0.090 | 0.095 | 99.2 | recurrent ×15.1 |
| STP_RES (reservoir axons) | 50 | 0.750 | 0.075 | 0.095 | 101.2 | recurrent ×15.2 |
| STP_RES (reservoir axons) | 100 | 0.915 | 0.100 | 0.105 | 101.5 | recurrent ×15.2 |
| STP_RES (reservoir axons) | 200 | 0.975 | 0.095 | 0.075 | 100.7 | recurrent ×15.8 |
| STP_RES (reservoir axons) | 500 | 1.000 | 0.060 | 0.110 | 99.0 | recurrent ×17.0 |

Analog references from the same token stream (every run): the digit token's own vector 1.000,
the chunk mean 0.995, a non-spiking rate reservoir read at the question 0.99 (leak 0.1 per
token) and 1.00 (leak 0.03).

**STP on every axon was the wrong design.** Its input neurons fire at about 250 Hz, which
depresses their own synapses, and matching the frozen lobe's rate then needs every weight ×80.
It takes the key in worst (0.10–0.70 at the digit). Restricting STP to the reservoir (STP_RES)
removes that problem: it takes the key in as well as the frozen lobe.

### Forgetting within the chunk (`gate_gpu_decay`)

Key decodable from the 2 tokens starting k tokens after the digit. The column at k = 4 contains
the digit's *second* appearance, so it measures re-presentation, not memory.

| lobe, ms per token | k=0 | 1 | 2 | 3 | (4) | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| FROZEN, 50 | 0.895 | 0.350 | 0.155 | 0.130 | (0.740) | 0.285 | 0.145 | 0.081 | 0.119 |
| STP_RES, 50 | 0.885 | 0.330 | 0.120 | 0.090 | (0.775) | 0.225 | 0.170 | 0.059 | 0.125 |
| FROZEN, 100 | 0.960 | 0.570 | 0.235 | 0.165 | (0.980) | 0.390 | 0.120 | 0.102 | 0.113 |
| STP_RES, 100 | 0.975 | 0.545 | 0.235 | 0.150 | (0.950) | 0.370 | 0.165 | 0.140 | 0.094 |

(k = 12 and 16 use 186 and 160 test episodes; the window runs past the chunk in the rest.)

One token after the digit the key has fallen to between a third and a half of its peak
(0.895 → 0.350 at 50 ms per token; 0.960 → 0.570 at 100 ms), and within 2–3 tokens it is near
chance. The loss follows intervening tokens, not elapsed time:

- at the same elapsed time, fewer intervening tokens keep more: 100 ms after the digit the key
  is at 0.570 when one token has intervened (100 ms per token) but 0.155 when two have (50 ms);
- at the same number of tokens, more elapsed time does not lower it: one token later it is
  higher with the longer token (0.570 vs 0.350), although twice as much time has passed.

STP_RES tracks the frozen lobe within noise.

### Is the key hidden in the lobe's state? (`gate_gpu_hidden`)

Key decodable from each reservoir state variable at the end of the chunk (after the 10 ms gap):

| lobe, ms per token | STP u | STP x | adaptation | V | g_e | g_i | all |
|---|---|---|---|---|---|---|---|
| FROZEN, 100 | 0.065 | 0.115 | 0.115 | 0.105 | 0.110 | 0.120 | 0.090 |
| STP (every axon), 100 | 0.065 | 0.105 | 0.065 | 0.105 | 0.085 | 0.090 | 0.105 |
| STP_RES, 100 | 0.080 | 0.070 | 0.110 | 0.085 | 0.070 | 0.080 | 0.070 |
| FROZEN, 500 | 0.065 | 0.115 | 0.100 | 0.065 | 0.095 | 0.090 | 0.110 |
| STP (every axon), 500 | 0.135 | 0.105 | 0.110 | 0.135 | 0.070 | 0.090 | 0.105 |
| STP_RES, 500 | 0.085 | 0.060 | 0.105 | 0.070 | 0.095 | 0.110 | 0.085 |

All at chance (the highest, 0.135, is under two standard errors from 0.10). FROZEN has no STP,
so its u and x are constants; the probe covers reservoir neurons only.

## Why it fails, as far as the data show

- **Every token drives the network hard.** The near-threshold input code keeps the input neurons
  near 250 Hz and the reservoir near 100 Hz for every token. That is what makes take-up work
  (more spikes, more information), and also what erases the previous token: the reservoir is
  inhibition-dominated and randomly wired, so its state is set by the current input within tens
  of milliseconds.
- **Facilitation saturates.** At these rates every active synapse is facilitated, so short-term
  plasticity carries no record of *which* inputs were active a few tokens ago. Short-term
  plasticity is a working-memory mechanism in the literature (Mongillo, Barak & Tsodyks 2008)
  when activity between items is low; here it never is.
- **The analog reservoir differs in exactly this way:** it integrates each token with a small
  leak (0.1 per token), so older inputs fade slowly instead of being overwritten.

This is an interpretation of observational measurements on one lobe size, one wiring seed and
one operating point (about 90–100 Hz); it has not been tested by manipulation yet.

## CPU runs you asked to keep going

The CPU runs at 50, 100 and 200 ms per token started before the wiring fix, so they measure the
lobe *with* the step-0 bug; the 500 ms CPU run was queued behind them and loads the fixed code,
so it doubles as a CPU cross-check of the GPU numbers. Their state when this report was written:

| CPU run (started) | lobe | progress at 03:45 | expected finish |
|---|---|---|---|
| 50 ms per token (22:18) | with the step-0 bug | **done** (600 episodes): 0.417 at the digit, 0.100 end of chunk, 0.125 at the question | finished 03:45 |
| 100 ms (23:15) | with the step-0 bug | 160 of 400 | about 08:15 |
| 200 ms (23:15) | with the step-0 bug | 60 of 300 at last report | around midday |
| 500 ms (started 03:45, after the 50 ms run) | fixed | starting | many hours |

The earlier 10 ms CPU run (also with the bug) is in `docs/passkey/gate/`: frozen 0.135 / 0.090 /
0.070 and all-axon STP 0.100 / 0.130 / 0.115 (digit / end of chunk / question). With the bug,
take-up at the digit was lower than with the fix at both durations measured (10 ms: 0.135 vs
0.320; 50 ms: 0.417 vs 0.755); retention was absent either way. When the remaining runs finish,
`python docs/passkey/make_gate_table.py` adds them to `docs/passkey/gate_table.md`.

## Caveats

- One lobe wiring seed and one size (300 reservoir neurons); 200 test episodes per measurement.
- One operating point: rates matched to the frozen lobe's ~90–100 Hz. A sparse, low-rate regime
  was not tried; the take-up results suggest it would need longer presentations.
- The GPU engine draws its noise from its own generator, so GPU runs are statistically, not
  bitwise, comparable to CPU runs; bitwise parity is proven only at batch 1 on the CPU. A
  variant's noise seed also depends on its position in the variant list (STP_RES read 0.915 at
  the digit in its sweep and 0.900 in the hidden-state run).
- Features are spike counts summed over windows. A different readout could do better, but the
  hidden-state probe bounds what any readout of the end-of-chunk state could recover.

## Where this leaves design B, and options (no decision taken)

Taking the key in is no longer the problem; keeping it is. Three directions follow from the data:

1. **Quieter between salient tokens.** Lower the background drive (smaller bias, or input that
   adapts to steady text and responds to novelty) so ordinary tokens do not overwrite the state,
   then re-measure the forgetting curve. Cheapest to test: minutes on the GPU engine.
2. **Store the key in synapses, gated by salience.** STDP switched on by a novelty or
   acetylcholine signal at the key, so the key is written into weights and later filler is not.
   This needs per-episode weights in the GPU engine (about 0.7 GB for 1,000 episodes; feasible).
3. **Slow recurrent dynamics.** NMDA currents (100 ms) and clustered recurrent excitation for
   persistent activity. The engine would need NMDA added.

Design A (everything learned biologically) would face the same retention problem.

## Compute

GPU engine: 0.3 minutes (10 ms per token, frozen) to 14 minutes (500 ms, STP_RES with rate
matching) per 1,000-episode variant. The equivalent CPU runs take hours to days.
