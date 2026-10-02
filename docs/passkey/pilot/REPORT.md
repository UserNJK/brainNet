# Design B pilot: a BrainNet lobe as GPT-2's memory past its 1,024-token window

> **Correction (2026-10-03).** Every BrainNet-lobe number in this pilot was produced with a
> wiring bug, found later and fixed in commit `4e14bd6`: BrainNet's growth cone also sweeps at
> step 0 (`step_i % seek_interval == 0`), when the spike history holds one column, so every pair
> of neurons that fired on an episode's first step was wired together (up to ~870 extra synapses
> per episode, including into the input sheet, which by design receives none). The lobe rows
> below were not re-run; the follow-up gate check (`docs/passkey/gate_gpu/REPORT.md`) uses the
> fixed lobe. GPT-2, ORACLE, NOMEM, ESN and GRU numbers are unaffected.

Run 2026-10-02. Code: `src/lobe.py`, `src/run_passkey.py`, `tests/test_lobe.py`. Data:
`episodes.npz`, `features_*.npz`, `results.json`, `prepare.json`, `results_table.md`,
`passkey.png`. Diagnostics: `diagnostics/` (scripts and `results.txt`).

## Answer up front

**In this pilot the spiking lobe does not work as GPT-2's memory: every spiking variant is at
chance at every distance, including immediately after the key.** That is not yet a verdict on
spiking memory, because the key never reaches the lobe in a usable form. The input code and the
spike-count readout lose the passkey before memory is even tested (diagnostics below).

The rest of the setup does work. GPT-2 small alone is perfect while the text fits in its window
and at chance beyond it. A memory that holds the key carries it past the window: a perfect
memory (ORACLE) gives 0.81 at every distance, and a trained GRU memory gives 0.56 at 2,122
tokens. Untrained rate reservoirs hold the key briefly and lose it within 8–16 chunks.

## Setup

**Task.** Passkey retrieval with the standard prompt and filler (Mohtashami & Jaggi 2023,
"Landmark Attention"), filler varied from a pool of 1,500 chunks. Keys are `0`–`9`, all single
GPT-2 tokens, so chance is 0.10. 400 episodes split 240 train / 80 val / 80 test. Text is cut
into 64-token chunks; the question follows `d` distractor chunks after the key chunk,
`d` ∈ {0, 1, 2, 4, 8, 16, 32}, which is 74 to 2,122 tokens.

**Design B.** GPT-2 small is frozen. Each chunk is read by GPT-2 on its own and WRITTEN into the
memory as one vector: layer-4 hidden states, mean-pooled over the chunk, through a fixed random
projection to 64 numbers. Nothing upstream of the memory is trained (a spiking lobe passes no
gradient). At the question the memory is READ, and a trained low-rank linear map turns its
features into 4 "memory tokens" placed before the question. GPT-2 must then name the key.

**Memories compared** (all receive the same written vectors):

| memory | what it is |
|---|---|
| FROZEN / STP / STDP | BrainNet lobe: 128 ON/OFF input neurons + 300-neuron E/I reservoir (Dale's law, inhibition-dominated, fan-in wiring). FROZEN = no plasticity; STP = Tsodyks–Markram short-term facilitation (τ_facil 1.5 s); STDP = pair STDP + homeostasis + inhibitory STDP. All matched to a 20 Hz write-window rate by a global weight scale (FROZEN ×1.01, STP ×13.27, STDP ×1.07). |
| ESN (leak 0.1 / 0.3 / 1.0) | Rate (tanh) reservoir of the same size and input code. The leak per chunk sets its memory timescale, so three values are shown. |
| GRU | Gated recurrent memory trained end to end: the learned reference. |
| ORACLE | The key chunk's own written vector: perfect memory of what was written. |
| NOMEM | The question's vector only: chance. |

Each chunk occupies 30 ms of lobe time (20 ms stimulus + 10 ms silence), so `d` = 32 is about
1 s simulated. A read presents the question for 20 ms to a copy of the lobe (it never disturbs
the lobe) and returns the 300 reservoir spike counts.

**Two measurements** per memory and distance, on the 80 test episodes:
- **GPT-2 accuracy** through the trained memory tokens (does GPT-2 name the key?).
- **Probe accuracy**: a ridge classifier of the key from the memory's features (is the key still
  in the memory at all?).

**Readout recipe** (batch 32, lr 0.001, up to 300 epochs, early stopping on validation loss,
patience 30), chosen on ORACLE's validation split only from 7 settings
(`diagnostics/results.txt`); the test split was not used for any choice.

## Results

GPT-2 accuracy / probe accuracy, test episodes (n = 80; SE ≈ 0.034 near chance, ≈ 0.045 near 0.8).

| memory | d=0 (74 tok) | d=1 (138) | d=2 (202) | d=4 (330) | d=8 (586) | d=16 (1,098) | d=32 (2,122) |
|---|---|---|---|---|---|---|---|
| GPT-2 alone (whole text / last 1,024 tokens) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.09** | **0.09** |
| ORACLE | 0.81 / 0.99 | 0.81 / 0.99 | 0.81 / 0.99 | 0.81 / 0.99 | 0.81 / 0.99 | 0.81 / 0.99 | 0.81 / 0.99 |
| GRU (trained) | 0.68 | 0.65 | 0.61 | 0.61 | 0.59 | **0.60** | **0.56** |
| ESN leak 0.1 | 0.36 / 0.86 | 0.21 / 0.54 | 0.21 / 0.39 | 0.17 / 0.28 | 0.14 / 0.17 | 0.05 / 0.11 | 0.06 / 0.09 |
| ESN leak 0.3 | 0.28 / 0.86 | 0.16 / 0.45 | 0.16 / 0.30 | 0.06 / 0.12 | 0.10 / 0.05 | 0.06 / 0.11 | 0.09 / 0.09 |
| ESN leak 1.0 | 0.10 / 0.55 | 0.11 / 0.17 | 0.10 / 0.11 | 0.06 / 0.05 | 0.09 / 0.11 | 0.15 / 0.12 | 0.12 / 0.07 |
| BrainNet FROZEN | 0.07 / 0.09 | 0.05 / 0.11 | 0.11 / 0.09 | 0.07 / 0.12 | 0.15 / 0.10 | 0.09 / 0.09 | 0.12 / 0.06 |
| BrainNet STP | 0.09 / 0.11 | 0.10 / 0.12 | 0.09 / 0.14 | 0.12 / 0.11 | 0.09 / 0.14 | 0.11 / 0.07 | 0.05 / 0.15 |
| BrainNet STDP | 0.07 / 0.12 | 0.03 / 0.05 | 0.09 / 0.06 | 0.09 / 0.12 | 0.11 / 0.14 | 0.09 / 0.11 | 0.11 / 0.12 |
| NOMEM | 0.09 / 0.09 | 0.09 / 0.09 | 0.09 / 0.09 | 0.09 / 0.09 | 0.09 / 0.09 | 0.09 / 0.09 | 0.09 / 0.09 |

![passkey](passkey.png)

*Left: GPT-2 names the key through the memory tokens. Right: key decodable from the memory's
features. Dotted line: GPT-2's 1,024-token window. Grey line: chance (0.10).*

What the table supports:
1. **GPT-2 small alone** recalls the key perfectly while the text fits (≤ 586 tokens here) and is
   at chance (0.09) once the key falls out of its last 1,024 tokens.
2. **The memory pathway works past the window when the memory holds the key.** ORACLE gives
   0.81 at every distance. The trained GRU gives 0.60 at 1,098 tokens and 0.56 at 2,122 tokens.
3. **Untrained rate reservoirs remember briefly.** The probe shows the key at 0.86 right after it
   (leak 0.1 and 0.3) and back near chance by 8–16 chunks; slower leak forgets more slowly.
4. **The BrainNet lobes are at chance everywhere, including d = 0.** So this run does not
   measure their memory: the key is not decodable from them even immediately.

## Why the spiking lobe fails here (diagnostics)

All in `diagnostics/results.txt`. "During key" decodes the key from reservoir spike counts while
the key chunk is presented; "read at d = 0" decodes it from a read 10 ms after the chunk ends.

| check | episodes (train) | during key | read at d = 0 |
|---|---|---|---|
| pilot input code (20 ms windows), FROZEN | 2,000 (1,200) | 0.325 | 0.087 |
| better input code (bias 18, gain 16, 50 ms windows), FROZEN | 2,000 (1,200) | 0.583 | 0.100 |
| same, reservoir rate matched to ~20 Hz, FROZEN | 2,000 (1,200) | 0.203 | 0.113 |
| same, rate-matched, STP | 2,000 (1,200) | 0.265 | **0.158** |

Chance is 0.10; with 400 test episodes the SE near chance is about 0.015.

Four causes, in order:
1. **The input code throws most of the key away.** The pilot drove each ON/OFF input neuron with
   12 × max(z, 0), but a neuron needs about 15 units of current to fire, so any channel below
   about 1.25 standard deviations never spikes. The digit is a faint direction in the written
   vector (2 of 64 tokens in the chunk average): the analog vector gives 0.99, the input
   neurons' spike counts only 0.49–0.72.
2. **Too few spikes.** A 20 ms window gives about 0.5 spikes per reservoir neuron. Longer windows
   and a near-threshold bias help (0.33 → 0.58 during the key).
3. **Matching every variant to 20 Hz costs information.** Fewer spikes carry less (0.58 → 0.20).
   The fairness constraint and the information constraint pull against each other.
4. **A frozen spiking reservoir has no memory beyond its 5–20 ms time constants.** Ten
   milliseconds after the key it is back at chance even with the better code. Short-term
   facilitation (τ = 1.5 s) is the one mechanism that keeps a trace: 0.158, about four standard
   errors above chance. This is the "activity-silent" synaptic working memory proposed by
   Mongillo, Barak & Tsodyks (2008). It is small, and it was not visible in the main run (240
   training episodes, pilot input code).

## Caveats

- One lobe wiring seed and 80 test episodes per distance.
- STDP + STP was not run: it was stopped once the input-code problem was found.
- The GPT-2 readout is one map trained across all distances. For memories whose information sits
  only at short distances this underestimates them (ESN at d = 0: probe 0.86, GPT-2 0.28–0.36).
- The GRU stopped early (2.4 min of training) and may be underestimated.
- Lobe time per chunk (30 ms) is a modelling choice; retention measured in chunks depends on it.
- The rate-matched weight scale for STP (×13.27) also scales the weight bound and the
  plasticity steps, so relative dynamics match; `homeo_eta` is not scaled because synaptic
  scaling is multiplicative.
- The diagnostic scripts read episodes from session scratch paths; edit `OUT` to re-run them.
  `tune_vocab.py` used a vocabulary-mixture readout (0.26–0.35 on ORACLE validation, against 0.85
  for the linear map) that was removed from `run_passkey.py` afterwards.

## What it points to next

1. **Get the key into the lobe.** Write tokens one at a time instead of the chunk average, so the
   digit gets its own presentation; use the near-threshold input code, longer presentations, and
   several input neurons per channel. Then re-test STP and STDP retention. Roughly 4–8 hours of
   simulation per full run on this laptop.
2. **Gate what gets stored.** The GRU works because it learns which input to keep. The biological
   counterpart is a salience-gated write: plasticity switched on by novelty (BrainNet already
   models acetylcholine and dopamine gating), so the key chunk is stored in synapses and the
   filler is not.
3. **Design A** (everything after GPT-2 learned biologically), as planned.

## Costs on this laptop (i7-11370H, RTX 3070 8 GB)

- `prepare`: 30 s (GPU).
- `simulate`: 22–32 min per spiking variant (400 episodes, 4 workers); rate baselines seconds.
- `train`: 1.3–12.5 min per memory (GPU, bf16).
