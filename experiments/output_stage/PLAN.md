# Output-stage credit test: plan

**Approved 2026-11-25 with the recommended choices:**
- **(1a) O2.** A stimulus-specific baseline: one EMA of reward per training exemplar, α 0.05,
  each starting at 0.5. O5 is O2 with the shuffled reward.
- **(2i) Pixel → motor.** Reset to trial-0 values and frozen; only R→M learns.
- **(3) Compute.** Full budget: 6000 trials, blocks every 200, T1 included.
- **(4) Networks.** Regenerate and verify bit for bit.

**Two implementation notes, fixed before any run:**
- **O5's shuffled reward target** is drawn from its own RNG
  (`np.random.default_rng([seed, 999])`), so O5's stimulus sequence is identical to the
  other conditions'. (`run_session`'s SHUFFLED draws it from the training RNG.)
- **Endpoint references.** These are recorded at the fixed noise seed: the regenerated trained
  network (D′), and each condition's starting network (O_start: trained, with R→M and
  pixel → motor reset), in place of the plain trial-0 network.

Original draft follows. Nothing had been run when it was written. Branch `output-stage-test`, cut from `readout-test`
@ `99266f5`.

**Question.** On row-count (T2), the frozen trained network is linearly readable (B = 0.995),
but the rule's own motor decision reaches only D = 0.639. Is the failure in how a single scalar
reward assigns credit to the **reservoir → motor** weights? And does a reward baseline fix it?

## 0. Three findings from reading the code that change the design (decisions in §8)

1. **The trained networks were not saved.** The readout test stored per-trial spike counts
   (`features/*.npz`) and session summaries, not weights.
   - Training is deterministic: D_paper reproduced the published per-seed values exactly.
   - So I would regenerate the 8 trained networks per task with the same code and seeds.
   - I would then check them against the saved features: re-recording D's test trials must
     reproduce `T_test_X` and `T_test_decision` **bit for bit**, or I stop.
   - This time `W`, the trial-0 `W` and the mask are saved.
2. **The paper's rule already has a global reward baseline.** `PatternLoop.trial`
   (`src/pattern_battery.py:1004-1007`) sets:
   - `rpe = outcome − expected`;
   - `expected += 0.05 · rpe`, an EMA with a time constant of about 20 trials, starting at 0.5;
   - `dopamine = max(0, 1 + 2·rpe)`.

   `apply_neuromodulation` then uses `M = (dopamine − 1)`, so **M = 2·(reward − expected
   reward)**, floored at −1. O2 as written ("reward − EMA expected reward, one global baseline")
   is therefore O1. §8 decision 1 asks what O2 should be.
3. **Motor neurons get most of their drive from pixels, not from the reservoir.**
   - **Pixel → motor:** all-to-all (p = 1.0) at about 0.8. That is 540 synapses on T2 and 80 on
     T1.
   - **Reservoir → motor:** fan-in 12 at about 0.10 for excitatory presynaptic neurons and 0.8
     for inhibitory ones. That is 763 synapses on T2 (141 with an inhibitory presynaptic
     neuron) and 500 on T1 (93 inhibitory).
   - **The paper's rule trained both pathways.** If pixel → motor stays at its *trained* values,
     every condition starts with the rule's learned pixel solution already in place, and
     reservoir → motor learning only adds to it. §8 decision 2.

## 1. What is reused

| Need | Source |
|---|---|
| Networks, tasks, split, session protocol | `experiments/readout/readout.py`: `taskdef`, `SESSION_KW`, `TRIALS`, `run_net`, `capture_trial0` |
| D's held-out test trials | `readout.presentation_plan` + `record_net`: the same exemplars, reps, fixed order and split (T2: 18 held-out × 10; T1: the test half of 60 per pattern) |
| Frozen, non-interfering probing | `pb.isolated` + `PatternLoop.probe_detail` |
| Learning-curve blocks | `pb.balanced_block`: the paper's balanced block (T2 held-out; T1 its 4 clean patterns) |
| Three-factor rule, WTA, RPE dopamine | `PatternLoop.trial` and `core.SynapseMatrix.apply_stdp` / `apply_neuromodulation`, unchanged |
| O4 ceiling | `experiments/readout/results.csv`, condition B (B_res is also shown) |
| O5 shuffling | the repo's SHUFFLED scheme: reward scored against a uniformly random class (`run_session`, `rt = rng.integers(...)`) |

No file in `src/` is edited. Everything new goes in `experiments/output_stage/`.

## 2. Setup per (task, seed)

1. **Regenerate the trained network** with `readout.run_net(task, seed, 6000)`, capturing the
   trial-0 `W` and mask.
   - Verify that it matches the saved readout-test features bit for bit (§0.1).
   - Save `W_trained`, `W_trial0` and the mask to `nets/<task>_s<seed>.npz`.
2. **Build each condition** from a deep copy of that trained loop:
   - **The output set:** `R→M` is every existing synapse from a reservoir neuron (excitatory
     and inhibitory) onto a motor neuron.
   - **Reset:** `W[R→M] := W_trial0[R→M]`.
   - **Pixel → motor:** per decision 2.
   - **Plasticity off:** iSTDP off (`eta_istdp` 0), homeostasis off, growth cone off
     (`seek_interval` and `prune_interval` at 1e9). The mask is fixed.
   - **STDP tagging stays on** (`A_plus` and `A_minus` unchanged). In reward-learning mode STDP
     only writes the eligibility trace; it never edits `W` directly
     (`core.py:405-415`).
   - **Consolidation is masked to `R→M`.** A wrapper around this network's
     `synapses.apply_neuromodulation` keeps `W` outside `R→M` at its value before the call. It
     is instance-level, so core is untouched.
   - **Clean starting state:** the eligibility trace is zeroed, dopamine is set to 1, cortisol to
     0, and `expected` to 0.5.
3. **Training.** 6000 trials per condition with the identical stimulus sequence: class and
   exemplar drawn from `np.random.default_rng(seed)`, exactly as `run_session` draws them. The
   trial protocol is unchanged (`SESSION_LOOP_KW`).
4. **Endpoint.** Record D's held-out test trials (§1) on the final network, frozen and isolated,
   with the torch RNG seeded to `777 + seed` inside the copy. Every condition then sees the same
   noise draws.
   - Score: the motor WTA decision, with a silent trial counted as wrong.
   - **Recorded once more at this fixed seed, for reference:** the regenerated trained network
     (D′) and its trial-0 network.
5. **Learning curve.** `pb.balanced_block` at trials 0, 200, …, 6000, the paper's cadence:
   T2 held-out × 4 reps, T1 clean patterns × 4.

## 3. Conditions (8 paired seeds, 0–7)

| | Plastic synapses | Modulator / teacher |
|---|---|---|
| **O1** | R→M only | the paper's rule exactly: `M = 2·(r − r̄)`, where r̄ is the EMA (α 0.05, starting at 0.5) and dopamine is floored at 0. `neuromod_lr` 0.005, `tau_elig` 300 ms |
| **O2** | R→M only | per decision 1 |
| **O3** | R→M only; reward consolidation off (`neuromod_lr` 0) | a local supervised perceptron, defined below |
| **O4** | none | readout test B (and B_res), copied from `experiments/readout/results.csv` |
| **O5** | R→M only | O2 with the reward scored against a random class each trial (the repo's SHUFFLED) |

**O3, the local perceptron.** It uses only presynaptic activity, the identity of the winning
postsynaptic group, and the teacher signal.
- **Activities.** After each trial's presentation, take each reservoir neuron's stimulus-window
  spike count x_i (from the existing `stim_spike_tap`) and the motor WTA choice ĉ.
- **When the choice is wrong** (ĉ ≠ c, or silent):
  - for every R→M synapse i → j with j in the target group c: Δw = +η·s_i·x_i;
  - for j in the chosen group ĉ (when not silent): Δw = −η·s_i·x_i;
  - here s_i = +1 for an excitatory presynaptic neuron and −1 for an inhibitory one. W holds
    magnitudes, so lowering an inhibitory weight raises drive;
  - weights are clamped to [w_min, w_max] = [0, 2].
- **When the choice is right:** no change.
- **η** is chosen before the main run from {1e-4, 3e-4, 1e-3, 3e-3}. The pilot uses seed 100
  (not one of 0–7), T2, and 1500 trials, and keeps the η with the best training-exemplar
  balanced-block accuracy at the end. The pilot's results are logged in `RUNLOG.md` and
  frozen before the main run.

**Scoring.** Every condition is scored by the same WTA decision on the same held-out trials (§2.4).

**T1** is reported twice:
- all 4 patterns;
- the 3 driven patterns (01, 10, 11).

## 4. Tasks

- **Primary: T2 row-count.** The paper's split, unchanged.
- **Secondary: T1 XOR.** Same treatment. The 00 pattern gives no input, so the WTA decision
  there is mostly silent under every condition. The driven-only score is the informative one.
- **Encoder:** unchanged.

## 5. Criteria

These go into `CRITERIA.md`, which is committed before any run, including the pilot. They use the
same rules for "> 2 × SD" as the readout test. For d_s = X_s − Y_s over 8 seeds:

- **"X − Y > 2 × SD, ≥ 7 of 8":** mean(d) > 2·SD(d) **and** d_s > 0 in ≥ 7 of 8 seeds.
- **Output-stage credit is the bottleneck (T2):** O3 − O1 passes that bar.
- **The baseline fixes it (T2):** O2 − O1 passes that bar **and** |mean(O2) − mean(O3)| ≤ 0.05.
- **"O3 near O1":** |mean(O3 − O1)| ≤ 2·SD(O3 − O1). Then the problem is the spiking motor WTA
  mechanism, not the reward signal.
- **Validity:** O5 mean within chance ± 0.05, and no seed above chance + 0.15.
- **Regeneration integrity:** a bit-exact match to the saved readout features in every seed. If
  that fails, stop and report.
- **Anything else:** "no pre-registered verdict", described as it is.

## 6. Compute

- **Device.** CPU vs CUDA timing first (100 T2 trials with the masked O1 loop). The faster one
  is used. The readout test measured CPU at 364 ms/trial and CUDA at 1070 ms/trial.
- **Cost estimate.** It assumes the readout test's throughput: about 1.5–2 h per batch of
  8 six-thousand-trial sessions on 8 workers.
  - Regenerating T1 + T2: 16 sessions, about 3.5 h.
  - O1, O2, O3 and O5 on T2: 32 sessions, about 7 h.
  - The same on T1: 32 sessions, about 6 h.
  - The O3 pilot: about 0.5 h.
  - **Total: about 17 h of wall time.** T2 is done first and reported on its own, so the
    primary answer arrives after about 9–10 h.
- **Logging.** Runtime per stage goes to `runtime.csv`, as before.

## 7. Outputs

- `results.csv` with columns `task, condition, seed, accuracy`, plus `subset` (all / driven, for
  T1), `silent` and `chance`.
- `curves.csv` with columns `task, condition, seed, trial, heldout_acc`.
- `summary.md`, containing:
  - mean ± SD per task × condition;
  - per-seed tables;
  - the verdict per `CRITERIA.md`;
  - surprises and bugs.
- `fig_endpoint.png`: per-seed points, the mean, and chance, for each task (and T1 driven-only).
- `fig_curves.png`: held-out accuracy over trials for O1, O2, O3 and O5, with mean ± SD bands,
  thin per-seed lines, and chance.
- Code: `output_stage.py` (masking hook, O2/O3/O5 trial variants, condition builder), `run.py`,
  `fit.py`, `make_figs.py`, `test_output_stage.py`. The tests check that:
  - masked consolidation leaves non-R→M weights bit-identical;
  - O1 with an all-true mask reproduces `PatternLoop.trial`;
  - the O3 update signs are right;
  - regeneration matches bit for bit.

## 8. Decisions I need from you

1. **What should O2 be, given that O1 already subtracts a global EMA baseline?** Options:
   - **(a)** O2 = **stimulus-specific baseline**: a separate EMA of reward per training exemplar
     (or per class), with the same α of 0.05. This is the natural "better baseline" the paper
     lacks, but it is no longer one global baseline.
   - **(b)** Flip the contrast. O1 = the rule with **no** baseline (`expected` fixed at 0.5,
     which equals the paper's initial value), and O2 = the paper's rule. This tests whether the
     existing baseline does anything.
   - **(c)** O2 = the paper's baseline plus **per-trial credit isolation**: the existing
     `isolate_credit=True` clears eligibility and dopamine at each trial's start. The repo's own
     comment (`pattern_battery.py:913-919`, not re-measured here) says only about 1/3 of each
     reward lands on its own trial's eligibility, and dopamine (τ 200 ms) carries into the next
     presentation.
   - **(d)** Something else you name.

   My recommendation is (a). It keeps your question ("does a better expectation fix the scalar
   reward?") answerable.
2. **What happens to pixel → motor?**
   - **(i)** Reset it to its trial-0 values and freeze it, so it is symmetric up to ±30%
     heterogeneity. Only R→M learns. This isolates the reservoir → motor stage you named and
     matches B_res (0.997).
   - **(ii)** Keep it at its trained values, frozen, as your spec says literally. Then every
     condition starts from the rule's learned pixel solution.
   - **(iii)** Reset and train both pathways. That is "all synapses onto motor neurons".

   My recommendation is (i).
3. **Compute: about 17 h in total.** If that's too long, options: T1 at 3000 trials, or
   learning-curve blocks every 500 trials instead of 200 (blocks add roughly 25% to run time
   at 200).
4. **Regenerating the networks.** Is regenerate-and-verify (§0.1) acceptable as "start from the
   trained networks saved by the readout test"?
