# Chosen-fires test: plan (DRAFT)

Branch `chosen-fires`, cut from `epsilon-greedy` at `28991fd`. Nothing is pushed.

**Status: draft, waiting for your OK.** The only thing run so far is `premeasure.py` (§2). It is
read-only: it runs on copies with the learning rate at 0, and looks at no accuracy. The choices
I made are in §9, each with the alternative. `CRITERIA.md` is a draft too. It gets registered
in the commit after your OK, before the first run.

## 1. Question

In G5 (winner-gated, ε-greedy), exploration did reach the dead groups. Each one was chosen
29–40 times in the last 1000 trials. But the WTA had already silenced it: it fired 12.6
spikes, against the winner's 65.0. So it gained little eligibility, and its net drive barely
moved. The choice was a label, not an action.

**If the chosen group is made to fire after it is selected, does winner-gated learning work?**

## 2. What the measurement shows (`premeasure.py` → `premeasure.json`)

This uses each seed's trial-0 network (the G5 setup) and 25 trials of the training stream, so
200 trials in all. At each decision, the brain is copied and the 120-step settle is run under
each variant. The first 60 settle steps are the candidate window. The probed group is the
trial's lowest-count group, a stand-in for an explored loser.

**Trial timing** (read from the saved loop):
- dt = 0.5 ms;
- stimulus 60 steps, then response 60 steps, then the decision, then settle 120 steps;
- 240 steps (120 ms) per trial.

**Time constants:**
- τ_elig = 300 ms;
- τ_pre = 20 ms;
- τ_dopamine = 200 ms.

At trial 0, the winner's decode-window count is 28.7 and the lowest group's is 22.0.

| 60-step window (trial-0 nets) | probed-group spikes | rival spikes | reservoir spikes | eligibility gained, probed group | cos(gain, stimulus pattern) |
|---|---|---|---|---|---|
| plain settle (as G5) | 0.1 | 0.1 | 0.7 | 0.00 | — |
| sham: stimulus on, every motor group −24 | 0.0 | 0.0 | 31.0 | 0.00 | — |
| stimulus on, rivals −24, probed +0 | 56.3 | 0.0 | 49.5 | 1.51 | 0.76 |
| stimulus on, rivals −24, probed +1 | 73.0 | 0.0 | 58.4 | 2.12 | 0.77 |
| **stimulus on, rivals −24, probed +2** | **87.8** | **0.0** | **66.0** | **2.74** | **0.78** |
| stimulus on, rivals −24, probed +4 | 112.0 | 0.0 | 79.4 | 3.99 | 0.78 |
| stimulus off, rivals −24, probed +2 | 35.1 | 0.0 | 4.7 | 0.41 | 0.71 |
| stimulus off, rivals −24, probed +4 | 73.1 | 0.0 | 19.7 | 1.20 | 0.67 |

"Eligibility gained" means on R→M synapses from excitatory reservoir neurons onto the probed
group, net of decay. "Stimulus pattern" is the reservoir's spike vector during the trial's
stimulus window. The cosine is undefined where the gain is about 0. Probing the winner instead
of the lowest group gives almost the same rows (`premeasure.json`).

**Target rate.** A trained natural winner fires a median of 62.0 spikes in the 95-step decode
window (G5 replay, greedy trials 5000–5999, pooled). Over a 60-step window that is **39.2**.

What this says:
1. **Silencing is easy.** −8 already silences every motor group, the same as −24.
2. **Releasing a loser from its rivals is enough at trial 0.** With the stimulus on and the
   rivals silenced, the lowest group fires 56.3 spikes with no extra drive. That is 1.4× the
   target. I can't measure this on trained dead groups, because G5's end states were not
   saved, and the dead groups have the weakest input.
3. **+2 works without help.** With the stimulus off, +2 alone makes a group fire 35.1 spikes,
   close to the target. With the stimulus on at trial 0 it gives 87.8, which is 2.2× the target.
4. **Motor groups feed the reservoir back.** Each seed has 634–683 motor → reservoir synapses.
   In the window, the reservoir fires 31.0 spikes with the motor groups silent, and 66.0 when
   the probed group is driven at +2. So about half of its window activity comes from the
   chosen group. Part of the new eligibility therefore tags neurons the group itself excites,
   not only stimulus neurons. A natural winner's decode-window eligibility has the same
   property.
5. **The stimulus matters.** At +2 it gives about 6.7× the eligibility (2.74 against 0.41),
   and slightly better alignment with the stimulus (0.78 against 0.71).

## 3. What is reused, unchanged

| what | from |
|---|---|
| Trained nets and trial-0 `W` (seeds 0–7) | `output_stage/nets/T2_s*.pt`, read-only |
| Setup: R→M reset to trial-0, the rest frozen, clean modulator, EMA 0.5 | `gating_exploration.setup` → `output_stage.setup_condition(..., 'O1')` |
| Masking (`MaskedConsolidation`, `_plastic_mask`), gate on the chosen group's columns | `output_stage`, `gating_exploration` |
| ε-greedy sampler: ε = 0.1, two draws per trial from `default_rng([seed, 4242])` | `epsilon_greedy.EpsLoop.sample`, unchanged |
| Training loop: stream `default_rng(seed)`, 6000 trials, blocks every 200 and at the end | `gating_exploration.train_explore`, unchanged |
| Shuffled labels: `default_rng([seed, 999]).permutation(6000)` | `gating_exploration.permuted_targets` (G4's and G6's) |
| Noise seeding: 2000 + seed after loading. Endpoint: D's 180 held-out trials, seed 777 + seed | as before |
| References G5, G6 / O1r, O3r, G1 / G3, E0 / O_start | `epsilon_greedy/runs`, `credit_gating/runs`, `gating_exploration/runs`, `output_stage/runs` |

Nothing in `src/` or in any earlier experiment folder is modified. These are untouched:
- the core rule (STDP tagging → eligibility → `W += lr·M·elig·dt`) and its defaults;
- the input encoder;
- the global EMA baseline.

The window re-presents the same stimulus vector that `present()` builds: the trial's pixels at
`stim_amp`. It adds currents only to motor neurons, through `brain.step(I)`. Probes, blocks and
the endpoint use the unchanged `present()`, so there is no window at test.

## 4. Conditions (T2 only, seeds 0–7, paired)

| | window on window trials (first 60 settle steps) | reward scored against |
|---|---|---|
| **G7** | stimulus on; chosen group +2; the other two −24 | the true class |
| **G8** (sham) | stimulus on; all three groups −24 | the true class |
| **G9** | as G7 | G4's permuted label sequence |

All three are G5 otherwise: winner-gated, with the same ε-greedy action. A **window trial** is
one where the chosen group's decode-window count is below the top count. In G5 that was
364–436 of 6000 trials (6.1–7.3%), and 63–74 of the last 1000. These are the explored losers.
Ties and greedy trials are not window trials, and they run exactly as in G5.

**References, not rerun:** G5, G6, O1r, O3r, G1, G3, E0, O_start.

## 5. Mechanism

### 5.1 One training trial (`FireLoop(EpsLoop)`; only `trial()` is new)

| steps | G5 | G7, window trial | G8, window trial |
|---|---|---|---|
| 0–119 | `present()`: stimulus 60, response 60, WTA from step 25 | same | same |
| decision | action ε-greedy → gate on its columns → reward, EMA, dopamine | same | same |
| 120–179 | plain settle | stimulus; chosen +2; rivals −24 | stimulus; all −24 |
| 180–239 | plain settle | plain settle | plain settle |

The rest of the trial is unchanged:
- **Trial length.** Every trial is still 240 steps, so the torch noise draws stay aligned with
  G5.
- **Dopamine timing.** Dopamine is set at the decision (G5's timing). The window's
  eligibility is therefore consolidated by that trial's own dopamine while it is being built,
  and through the next presentation, while the gate holds.
- **Non-window trials.** `trial()` keeps `ExploreLoop.trial`'s body. The only change is the
  settle loop on window trials. Non-window trials make the same calls as G5.

### 5.2 Logged per run

Everything G5 logs:
- gate stats;
- `train_log` (det, act, target, tie, explore);
- the curve;
- the endpoint;
- times.

Plus, per training trial:
- the window flag;
- window spikes per motor group;
- reservoir window spikes;
- the summed eligibility onto the chosen group from excitatory reservoir neurons, at the
  decision and at the end of the window.

All of it is read-only. There are no runtime diagnostics this time: only the per-trial wall
time and the batch times.

## 6. Checks before the main run (`test_chosen_fires.py`)

1. **Window off ≡ G5.** With the window disabled, `FireLoop` reproduces G5's det, act and final
   `W` bit for bit over 300 trials.
2. **Predicate.** The window opens iff `counts[action] < max(counts)`. Ties, all-silent trials
   and greedy trials do not open it.
3. **Window currents.**
   - The stimulus equals `present()`'s vector.
   - The chosen group gets +2 and the rivals get −24.
   - On a test trial, rival spikes are 0 and chosen spikes are > 0.
4. **Sham.** Motor spikes in the window are 0.
5. **Step count.** Every trial makes 240 `brain.step` calls, with or without a window.
6. **Draws.** Exactly two exploration draws per trial: the `xrng` state matches G5's.
7. **Masking.** Only R→M ∩ the chosen columns change while the gate holds.
8. **G9's targets** equal G4's and G6's.
9. **Logging is inert.** The final `W` is the same with and without logging.

## 7. Criteria

See `CRITERIA.md`, a draft until your OK. In short:
- **Integrity.** Masking. A manipulation check: in G7 the chosen group fires ≥ 19.6 spikes per
  window, in ≥ 7 of 8 seeds; in G8 it is ≤ 1 motor spike. Validity: G9 against chance.
- **Rescues.** G7 − O1r and G7 − G9 both > 2·SD in ≥ 7 of 8.
- **The firing is what helps.** G7 − G8 > 2·SD in ≥ 7 of 8.
- **Closes the gap.** |G7 − O3r| ≤ 0.05.
- **No collapse.** In ≥ 7 of 8 seeds, every group is the deterministic winner on ≥ 10% of the
  last 1000 trials.

## 8. Order, compute, outputs

1. Commit the registered `CRITERIA.md`.
2. Write `chosen_fires.py`, `run.py` and the tests. Run the tests and commit.
3. Main run:
   - 24 jobs on the CPU with 8 workers, interleaved by seed (s0: G7, G8, G9; s1: …), with
     sleep blocked.
   - About 3 h: the trials are the same length as G5's, whose batches took 3258–3423 s.
   - Runtime is logged.
4. Run `fit.py` → `results.csv`, `curves.csv`, `stats.json`.
5. Run `make_figs.py`:
   - `fig_endpoint.png`: G7, G8, G9 | G5, O1r, G1, O3r;
   - `fig_curves.png`: G7, G8, G9, with G5, O1r, O3r and G1 dashed.
6. Write `summary.md`: the answer first, mean ± SD, per-seed tables, the verdicts, then
   surprises and bugs. All of its tables are printed by a script.

Commit as I go. No push.

## 9. Choices for you to confirm

Each item gives my pick, then the alternative.

1. **The window opens only on window trials, not on every trial.**
   - This changes only the ~6–7% of trials the replay found broken.
   - On every trial, it would also make greedy winners fire more. That raises the eligibility
     per trial, in effect a bigger step size, and G7 − G8 would mix the two effects.
2. **The drive is +2, not +0.**
   - +0 (release only) has no free parameter, and it fired 1.4× the target at trial 0. But
     trained dead groups have the weakest input, so it may fail the manipulation check and
     waste the run.
   - +2 brings a group near the target with no stimulus at all (35.1 against 39.2). The cost
     is overshoot where the input is strong: 87.8 at trial 0.
   - Running both costs one more batch (~1 h).
3. **The stimulus is on in the window.**
   - It gives about 6.7× the eligibility and slightly better stimulus alignment.
   - The stimulus is also naturally still there while the action runs.
   - G8 controls for the extra exposure.
4. **The rivals are silenced (−24); the WTA is not left running.** With the WTA running, the
   deterministic winner keeps winning and suppresses the chosen group, which is the defect
   being tested.
5. **The window is 60 steps**, the stimulus duration, and is carved out of the 120 settle
   steps. This keeps every trial 240 steps long and the noise aligned with G5.
6. **Dopamine stays at the decision.** Moving it after the window ("reward after the action
   has run") would change a second thing at once.
7. **The sham G8 is included.** Without it, G7 − G5 mixes the firing with the re-exposure.
   Dropping it saves ~1 h.
8. **No ungated E2.** The window already restricts new eligibility to the chosen group, so
   whether the consolidation gate still matters is a later question. Adding it costs ~1 h.
9. **The manipulation threshold is 19.6**, half the target rate. A dead group's natural
   firing in G5 was 12.6 spikes per 95 steps, about 8.0 per 60.
10. **Everything else is G5's:** seeds, nets, stream, ε and its draws, endpoint, and the
    references. G9 reuses G4's permutation.
