# Frozen-network readout test: plan

Draft, 2026-11-24. Nothing has been run. Branch `readout-test`, cut from
`research/passkey-lobe` @ `ccc1faa`. `main` does not contain `src/pattern_battery.py`,
so the branch has to start here.

**Question.** On the tasks the rule fails, is the limit the learning rule or the
network's representation?

## 1. What already exists and will be reused

| Need | Where it lives | How it is used here |
|---|---|---|
| Network | `pattern_battery.build_pattern_net`: pixel sheet → reservoir → competing motor groups, explicit fan-in wiring, Dale's law inside the reservoir | Called through `run_session` with no changes |
| Three-factor rule | `NeuronParams(enable_reward_learning=True)`: STDP writes an eligibility trace, and `PatternLoop.trial` sets RPE dopamine that consolidates it at `neuromod_lr` | Unchanged |
| Growth cone | `build_pattern_net(grow=...)` sets `seek_interval` and `prune_interval`. The paper's row-count run used `grow=False` | Off in training, as in the paper. Off at test, because `probe_detail` forces it off |
| Freezing | `PatternLoop.probe_detail` zeroes `neuromod_lr`, `A_plus`, `A_minus`, `eta_istdp`, homeostasis, seek and prune, holds dopamine at baseline, and clears eligibility afterwards. `isolated()` runs this on a deep copy with the RNG state restored | All recording runs through `isolated(loop, ...)` + `probe_detail`, so recording cannot change the network |
| Spike encoder | `PatternLoop.present`: a white pixel gets a constant current `stim_amp` (24) on its sensory neuron for `stim_steps` = 60 steps (30 ms at dt 0.5 ms). A black pixel gets nothing. Trial-to-trial variability comes only from membrane noise (`noise_std` 1.5, √dt) | Unchanged |
| Stimulus-window spike counts | `PatternLoop.stim_spike_tap`: a read-only `[N]` tensor that `present` adds to on every stimulus step | Reset to zero before each presentation and read afterwards, which gives per-neuron counts per trial |
| Row-count task | `task_def('rowcount')` → `make_rowcount_sets(split_seed=0)`: 36 training and 18 held-out exemplars, the same split for every seed. Net overrides `SMALL_SHEET_NET` | Unchanged |
| Paper protocol | `docs/rowcount_long/sessions/LEARN_s*.json` → `run_config`: N 150, lr 0.005, `tau_elig` 300, `group_size` 20, 6000 trials, `block_mode` balanced, `block_reps` 4, `block_every` 200, `homeostasis` True, `grow` False, seeds 0–7. About 37 min per session on CPU | Reproduced exactly for T2 |
| Shuffled-reward control | `run_session('SHUFFLED')` | Not re-run here: condition E is a different control (shuffled readout labels). The paper's SHUFFLED value (0.32) is quoted only for context |
| Custom tasks | `run_session(taskdef=TaskDef(...))`, which `agents.py` already uses | T0 and T1 are defined as `TaskDef`s in `experiments/readout/`, so `src/` needs no change |
| Trained network | `run_session(..., keep_model=True)` returns the `brain` and `loop` | B and D are read from it |

No core learning code is edited. Everything new goes in `experiments/readout/`.

## 2. Tasks

- **T0, sanity.** 1 pixel, 2 classes: black (class 0) and white (class 1). One exemplar per
  class.
- **T1, XOR.** 2 pixels, 4 patterns. Class 0 is {00, 11} and class 1 is {01, 10}. This task is
  not linearly separable. The held-out split is over **trials**, meaning independent noise
  realisations of the same 4 patterns, because only 4 distinct patterns exist. The report will
  say that this tests robustness to noise, not generalisation to new patterns.
- **T2, row-count.** The paper's task with the paper's split, unchanged.

## 3. Per seed (seeds 0–7, the same seeds in every condition)

1. **Untrained network (C).** `run_session('LEARN', n_trials=0, keep_model=True)` builds the
   network and runs the 300-step warm-up, then stops. Because `BrainNet(seed=...)` seeds torch
   and numpy, this should be the LEARN network at trial 0. I will check that by comparing its
   `W` with a fresh build of the same seed before relying on it.
2. **Trained network (B, D).** `run_session('LEARN', <paper protocol>, keep_model=True)`. The
   session JSON is saved, and its final balanced block is the paper-style D (D_paper).
3. **Recording.** Done on an isolated, frozen copy of each network. Every recording
   presentation is clean:
   - **T0 and T1:** each pattern × 60 reps. That is 120 trials for T0 and 240 for T1. The
     trials are split 50/50 into train and test, stratified by pattern. The split is drawn from
     a fixed RNG and is the same for every seed and condition.
   - **T2:** the 36 training exemplars × 10 reps make the readout training set (360 trials).
     The 18 held-out exemplars × 10 reps make the test set (180 trials).
   - **Every trial records:** pixel-neuron counts, the counts of every non-input neuron, and the
     network's own decision (argmax of the motor-group counts after `decode_from`). A silent
     trial counts as wrong, as in the paper.
4. **Readouts.** `LogisticRegression` (L2, lbfgs, multinomial) on standardised counts. C comes
   from {1e-3 … 1e3}, 13 log-spaced values, chosen by 5-fold inner CV on the training split
   only:
   - T0 and T1 use stratified folds.
   - T2 uses folds grouped by exemplar, so model selection mimics generalisation to unseen
     exemplars, as the outer test does.

| Condition | Features | Network | Labels used to fit |
|---|---|---|---|
| A | raw clean pixels (0/1) | none | true |
| A_spk (reported, not a verdict input) | pixel-neuron spike counts | the trained net | true |
| B | non-input neurons: reservoir + motor | trained, frozen | true |
| C | non-input neurons | untrained, frozen | true |
| D | the network's own decision on the same test trials as B | trained, frozen | (none) |
| E | as B | trained, frozen | training labels shuffled once per seed (fixed RNG), test scored on true labels |

- **Pixel neurons are excluded from B, C and E.** Their counts are a near-linear copy of the
  input, so including them would make B ≥ A on any linearly separable task by construction, and
  the test would then say nothing about the reservoir.
- **Secondary readouts, outside the verdict.** B and C on reservoir neurons only (no motor
  neurons), and D_paper.
- **Logged per stage:** wall time of every stage (build, train, record, fit) per seed and task,
  into `runtime.csv`.

## 4. Compute

- I'll time T0 first at N = 100 (the smallest network the `Layout` minimum of 50 reservoir
  neurons allows, give or take) and at N = 150, on CPU and on CUDA.
  - The paper ran on CPU. At this network size the GPU may be slower per step, because each
    step is a few small kernels.
  - Whichever device is faster is used for the rest of the runs, and the choice is recorded.
- **All tasks then run at N = 150**, the paper's size. That keeps T2 identical to the paper and
  T0 and T1 comparable to it.
- **T2 cost estimate.** 8 × 37 min ≈ 5 h serial, or about 1.3 h on 4 CPU workers.
- **T1 cost estimate.** About the same as T2 if it gets the same 6000-trial budget (see
  decision 3).

## 5. Outputs

- `results.csv` with columns `task, condition, seed, accuracy`. Extra columns are allowed:
  `chance, n_train, n_test, C_chosen`.
- `runtime.csv`.
- `summary.md`, containing:
  - mean ± SD (ddof = 1) per task × condition;
  - the per-seed B − D table;
  - the verdict per `CRITERIA.md`;
  - surprises and bugs.
- `fig_readout.png`: one panel per task, a dot-and-bar per condition, the 8 per-seed points with
  pairing lines, and chance drawn as a dashed line.
- Session JSONs under `sessions/`, plus raw feature arrays in `features/*.npz` so every fit can
  be redone.
- Code: `tasks.py` (T0 and T1 `TaskDef`s), `record.py` (frozen recording), `run.py` (driver,
  resumable per seed and task), `fit.py` (readouts → `results.csv`), `make_fig.py`,
  `test_readout.py` (unit checks below).

**Unit checks before any real run.**
- Recording leaves `W` and the RNG untouched.
- The untrained build matches the trial-0 LEARN network.
- On synthetic data, the logistic-regression pipeline gives about 0.5 on XOR pixels and about
  1.0 on row-count pixels.

## 6. Order of work

1. Install `scikit-learn` into `D:\Projects\itsAlive\env`. It is not installed, and neither is
   scipy, which sklearn pulls in.
2. Write and commit `CRITERIA.md` (wording in section 7, after your edits) **before any
   network run.**
3. Write the code and unit checks, then commit.
4. T0, all conditions, 8 seeds, with timing. If A, B, C or E fails, I stop and report.
5. T1, then T2. Commit after each.
6. `fit.py`, the figure and `summary.md`. Commit. No push.

## 7. Decisions I need from you before I write CRITERIA.md

1. **Black input and silent trials.** Under the repo's encoder a black pixel gives no drive. So
   on T0 "black", and on the XOR "00" pattern, the motor groups see only spontaneous activity,
   and the native decode (D) often returns no spike, which counts as wrong.
   - D on T0 can therefore sit well below 1.0 for a structural reason, not a bug.
   - **Proposal:** the T0 stop rule applies to A, B, C (≥ 0.95) and E (at chance). D on T0 is
     reported with its silent-trial count and does not trigger a stop.
2. **The XOR operating point.** With the default `p_pix_res` of 0.10, about 1 of 109 reservoir
   neurons receives both pixels. Whether XOR is readable then depends on that wiring choice.
   - **Proposal:** use the repo's operating point for nonlinear tasks, `POSINV_NET`
     (`p_pix_res` 0.5, `w_ff` 0.4) plus `SMALL_SHEET_NET`, for T0 and T1, and state this in the
     report.
   - The alternative is the row-count settings, for strict comparability with T2.
3. **Training length.**
   - T2: 6000 trials, as the paper.
   - T0: 600 trials.
   - T1: 6000 trials, so a failure on XOR cannot be blamed on a shorter budget.
4. **How I would make the criteria testable.** Per task, with d_s = B_s − D_s over 8 seeds:
   - **RULE is the limit** if mean(d) > 2 × SD(d) **and** d_s > 0 in ≥ 7 of 8 seeds. I read
     your "> 2 × seed std, in at least 7 of 8 seeds" this way. If you meant "d_s > 2 × SD(B) per
     seed", tell me.
   - **"B ≈ D"** means |mean(d)| ≤ 2 × SD(d).
   - **"Near chance"** means the mean is within chance ± 0.10. That is 0.5 ± 0.1 for XOR.
   - **REPRESENTATION is the limit** if, on XOR, B ≈ D, both are near chance, and A is near
     chance.
   - **"C ≈ B"** is defined like B ≈ D, on C_s − B_s.
   - **E is valid** if its mean is within chance ± 0.05 and no seed is above chance + 0.15.
     Otherwise there is leakage, and B is not interpreted until that is resolved.
   - **Anything else**, such as B well above chance but not clearing the RULE bar, is
     reported as "no pre-registered verdict" and described, not forced into a category.
5. **Repo name.** You wrote `github.com/UserNJK/brainNet`, but this checkout's remote is
   `UserNJK/ohToBeAlive` (package `bioneuron` 1.8.0, as you described). I assume it is the same
   repo, renamed.
