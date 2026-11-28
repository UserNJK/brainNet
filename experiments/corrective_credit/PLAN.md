# Corrective-credit test: plan

Branch `corrective-credit`, cut from `chosen-fires` at `6853715`. Nothing is pushed.

**Status: approved by the user as drafted (2026-11-29), with no changes.** `CRITERIA.md` was
registered in the commit after the approval, before any code ran. Nothing was run before the
approval. **Amendment 1 (end of this file) was approved before any training run**, after
pre-run check 6 found that the registered window carried over into the next decision.

## 1. Question

The chosen-fires replay found that the gated three-factor rule fails because of **who gets the
credit**, not because the chosen group is silent:
- an explored dead group is rewarded on only about 37% of its choices;
- each update mostly moves its drive on all three classes at once;
- so the rewarded and unrewarded updates cancel (net +0.51 in G7, −0.23 in G8 over 1000
  trials), while the gap on its own class opened in the first 2000 trials.

The local perceptron (O3r, 0.848) differs exactly there. On every error it raises the
**correct** group's synapses from the neurons the stimulus activated, and lowers the wrongly
chosen group's.

**Question: if the gated three-factor rule is given the perceptron's credit assignment,
does it learn the task?** On every error, after the decision:
- the correct group is made to fire on the re-presented stimulus;
- its synapses are gated in;
- it receives a reward-level dopamine signal.

Everything else stays the rule's own: STDP tagging, eligibility, dopamine kinetics and the
gate. Only who is credited changes. Nothing writes weights directly.

What each outcome would mean:
- **C1 ≈ O3r.** The rule's mechanics are enough; only the credit signal was missing. The open
  question becomes where a brain could get that signal (corrective feedback, attention-gated
  feedback as in AGREL).
- **G1 < C1 < O3r.** Correct credit helps, but the rule's eligibility is a second limit. It is
  built from post-WTA activity that includes the winner's own feedback.
- **C1 ≈ C2 (sham).** Making the correct group fire is not needed: gating it in with a reward
  signal is enough, using whatever eligibility it already has.
- **C1 ≈ G1.** Even correctly aimed credit does not help, so the obstacle is the rule's
  mechanics, not the credit signal.

## 2. Why this design (from the chosen-fires replay; nothing new was measured)

- **The drive is already known.** A driven non-winner fires 86–97 spikes per 60-step window at
  +2 with the stimulus on (G7, every seed). On error trials the correct group is a non-winner,
  the same situation, so +2 and −24 are reused unchanged.
- **The order is forced by the dopamine.** Dopamine is one global signal. The wrongly chosen
  group needs a negative signal and the correct group a positive one, so they cannot be
  credited at the same time. The wrongly chosen group goes first (§5.1).
- **The cost of going first is known.** In the G7 and G8 replays, the first 60 settle steps
  carried 32% of a live group's per-error depression (0.320 and 0.324). The rest came later in
  the settle and during the next trial's presentation, while the gate still held. Here the
  wrongly chosen group keeps the first 30 steps only, so it is depressed less than in G1. The
  sham C2 has the same cut, so C1 − C2 is not affected by it. C1 − G1 is.
- **No pre-measurement is proposed.** If you want one before the run, the candidate is the
  carry-over in §6 check 6, measured on the trial-0 networks.

## 3. What is reused, unchanged

- The trained T2 networks and the start state: R→M and P→M reset to trial 0, everything else
  frozen (`output_stage.setup_condition`). Only R→M learns.
- G1's action and gate: the deterministic WTA winner, ties to the lowest group (`np.argmax`),
  with the gate on R→M ∩ the winner's columns.
  - Built on `gating_exploration.ExploreLoop` with τ = 0. Check 1 confirms it reproduces G1
    (`credit_gating.GatedLoop`) bit for bit.
- The stimulus stream, seeds (`2000 + seed`), test blocks every 200 trials, the endpoint
  (180 held-out trials) and the 6000 training trials.
- The window mechanics of `chosen_fires.FireLoop`: the stimulus present() builds, +2 to the
  driven group and −24 to the others, 60 steps.
- G4/G6's permuted label sequence for the shuffled control.
- Nothing in `src/` changes, and nothing in any earlier experiment folder changes.

## 4. Conditions (T2 only, seeds 0–7, paired)

| | after a correct decision | after an error (action ≠ reward target) |
|---|---|---|
| **C1 corrective window** | G1's 120 plain settle steps | the error phase, then the **corrective window**: the correct group fires, gated in, with the teacher dopamine (§5.1) |
| **C2 sham** | as C1 | as C1, but in the window all three groups get −24, so the correct group does not fire. The gate switch and teacher dopamine still happen |
| **C3 shuffled labels** | as C1 | as C1, with both the reward and the corrected group taken from G4/G6's permuted label sequence |

References, reused (not rerun):
- G1 (gated, deterministic; 0.528) and O1r (the paper rule; 0.403), from `credit_gating/runs`;
- O3r (the local perceptron; 0.848), from `credit_gating/runs`;
- G7 and G8 (chosen fires and its sham), from `chosen_fires/runs`;
- O_start, from `output_stage/runs`.

## 5. Mechanism

### 5.1 One training trial (`CorrectLoop(ExploreLoop)`; only `trial()` is new)

Every trial is 240 steps, as before, so the torch noise stream stays aligned with G1.

1. **Presentation**, 120 steps: present(), unchanged. Decision: action = the WTA winner.
2. The gate moves to the action's columns. Reward is scored against the reward target; the
   EMA updates; dopamine = max(0, 1 + 2·rpe). All as G1.
3. **Correct trial:** 120 plain settle steps (G1's calls).
4. **Error trial:**
   - **a. error phase, 30 plain steps.** The wrongly chosen group's gate holds, under the
     error's dopamine.
   - **b. corrective window, 60 steps.**
     - The gate moves to the reward target's columns.
     - Dopamine is set to the **teacher value** 1 + 2·(1 − EMA), the value a rewarded outcome
       would give now. The EMA is not updated: it tracks the learner's own outcomes.
     - The stimulus is re-presented. The target group gets +2 and the others −24 (C2: all −24).
   - **c. 30 plain steps.** These let motor activity die down before the next presentation.
     The target's gate holds until the next decision, as every gate does.

### 5.2 Logged per run

Learned from the last test, the weight change is logged in the main run itself:
- per trial: winner, action, target, reward target, whether a window opened, each group's
  window spikes, and reservoir window spikes;
- eligibility onto the corrected group at the window start and end;
- dopamine at the decision and at the window start;
- per group, the drive change (Σ ΔW from excitatory minus inhibitory presynaptic neurons) in
  four phases: error phase, window, trailing steps, next presentation;
- the endpoint record, block curves, the masking check, and runtime per job.

## 6. Checks before the main run (`test_corrective_credit.py`)

1. **Base equals G1.** With windows off, CorrectLoop reproduces `credit_gating`'s G1 bit for
   bit over 150 trials: winner, action and final W.
2. **Predicate.** A window opens if and only if action ≠ reward target.
3. **Currents and timing.**
   - The window's stimulus equals present()'s.
   - Target +2, others −24 (C1); all −24 (C2).
   - In C1 the target fires and its rivals do not. In C2 no motor group fires.
   - Every trial is 240 steps, with or without a window.
4. **Gate and dopamine.**
   - During the error phase, only the action's R→M columns change.
   - From the window start to the next decision, only the target's R→M columns change.
   - Dopamine at the window start equals 1 + 2·(1 − EMA), and the EMA is unchanged by it.
5. **C3.** The reward targets equal G6's permuted sequence, and the window drives the permuted
   target.
6. **Carry-over (reported, not a pass/fail).** On the trial-0 networks, compare paired copies
   with and without a corrective window on the previous trial:
   - motor spikes in the first 25 steps of the next presentation;
   - how often the next decision goes to the previous target.
7. **Masking.** After training, ΔW outside R→M is exactly 0.
8. **Logging.** Logging leaves the final W unchanged, and the four phases add up to the change
   between consecutive decisions.

Then a 40-trial smoke run of all three conditions. Its outputs are deleted before the main run.

## 7. Criteria (summary; the full text is `CRITERIA.md`)

- **Integrity:**
  - masking;
  - manipulation, over the error trials among trials 5000–5999: in C1 the corrected group
    fires ≥ 19.6 spikes per window in ≥ 7/8 seeds, and in C2 the motor groups fire ≤ 1 per
    window in every seed. A seed with fewer than 20 such error trials is judged on its last 20;
    C1 may make few errors late in training if it learns;
  - validity: C3 within 0.05 of chance, with no seed above 0.483.
- **Corrective credit rescues the gated rule:** C1 − G1 > 2·SD in ≥ 7/8 **and**
  C1 − C3 > 2·SD in ≥ 7/8.
- **The firing is what helps:** C1 − C2 > 2·SD in ≥ 7/8.
- **Closes the gap:** "rescues" holds **and** |C1 − O3r| ≤ 0.05.
- **No collapse (C1):** every group wins ≥ 10% of trials 5000–5999 in ≥ 7/8 seeds.

## 8. Order, compute, outputs

1. On your OK, commit the registered `CRITERIA.md` (with any edits you make).
2. Write `corrective_credit.py`, `run.py` and the tests. Run the tests and the smoke run, and
   commit.
3. Write `fit.py`, `make_figs.py` and `tables.py`, and commit them before any result exists.
4. Main run:
   - 24 jobs on the CPU with 8 workers, interleaved by seed (s0: C1, C2, C3; s1: …), with
     sleep blocked.
   - About 2 h 50 min: the trials are G7's length, and that run took 10 167 s.
   - Runtime is logged.
5. Fit, make the figures, and write `summary.md`: the answer first, mean ± SD, per-seed
   tables and the verdicts. Then a post hoc section using the logged drive changes, in the
   same terms as the chosen-fires replay. All tables are printed by a script.

Commit as I go, on the local branch `corrective-credit`. No push.

## 9. Choices (approved as drafted)

1. **Base: G1 (deterministic), not G5 (ε-greedy).** Exploration added nothing in two tests,
   and the corrective window replaces it as the way a losing group gets trained.
2. **Windows on error trials only**, as the perceptron updates only on errors. The
   alternative is every trial, which would also potentiate the winner on correct trials.
3. **Teacher dopamine = 1 + 2·(1 − EMA), with the EMA not updated.** It shrinks as the network
   improves. The alternative is a fixed value, such as 2.0 (the value at EMA = 0.5).
4. **Split: 30 error steps → 60 window steps → 30 plain steps.** The wrongly chosen group's
   depression shrinks (§2). The alternatives:
   - 60 → 60 → 0: more depression, but a risk of carry-over into the next decision;
   - 0 → 60 → 60: no depression at all on errors.
5. **Drive +2, rivals −24, stimulus on:** unchanged from G7.
6. **The gate stays on the corrected group until the next decision,** as every gate does.
7. **Sham C2 keeps the gate switch and the teacher dopamine,** so that C1 − C2 isolates the
   firing.
8. **Shuffled C3 permutes both the reward and the corrected group.** Only the label
   information is removed.
9. **No pre-measurement** (§2). Check 6 reports the carry-over instead.
10. **Everything else as G1:** 6000 trials, blocks every 200, seeds 0–7, T2 only.

## Amendment 1 (approved by the user 2026-11-29, before any training run)

**What check 6 found.** On the trial-0 networks, after the registered window, the next trial's
decision went to the previous target in 226 of 226 paired cases. After G1's plain settle it
went there 28.8% of the time. A run as registered would have spent C1's training decisions
after every error on the previous trial's answer, not on the stimulus.

**Why.** The neuron model has no floor on hyperpolarization. The −24 "silencing" current
drives a motor neuron's membrane to about −446 mV. With τ_m = 20 ms it takes about 240 steps
(120 ms) to return to rest, and the next presentation begins 30 steps after the window ends.
The rivals are still crippled, so the previous target wins.
- The chosen-fires run had the same effect, smaller, with 60 plain steps after its window.
  After a G7 window the next decision went to the driven group 42.9% of the time, against
  21.1% after a G8 sham window. A caveat is now in `chosen_fires/summary.md`.

**Measured fixes** (`carryover_variants.py` → `carryover_variants.json`; read-only, trial-0
networks, 8 seeds, 226 paired error trials). "Bias" is P(next decision = previous target)
minus the same for a plain settle with the same number of steps.

| window | target spikes | rival spikes | bias | early motor spikes next trial (plain) |
|---|---|---|---|---|
| registered: rivals −24, 30 / 60 / 30 | about 90 | 0 | **+0.712** | 18.5 (58.5) |
| rivals −8 | 89.1 | 0.0 | −0.212 | 26.0 (58.5) |
| rivals −2 | 88.6 | 33.3 | −0.088 | 54.0 (58.5) |
| present()'s WTA inhibition | 79.0 | 66.2 | −0.093 | 54.0 (58.5) |
| no suppression | 86.9 | 109.6 | −0.053 | 50.4 (58.5) |
| rivals −8, + 120 rest steps | 89.1 | 0.0 | −0.146 | 56.8 (59.0) |
| **rivals −8, + 240 rest steps** | **89.1** | **0.0** | **−0.071** | **58.9 (59.6)** |
| sham of that (all −8), + 240 rest steps | 0.0 | 0.0 | −0.013 | 59.5 (59.6) |

- Gentler suppression removes the hyperpolarization trap. But a group that has just fired
  about 90 spikes is then adapted (τ_w = 120 ms), so it is *less* likely to win the next trial.
  Rest steps let both effects fade.
- −8 is the gentlest current that keeps the rivals at 0 spikes. Rival firing would add the
  rivals' feedback into the reservoir to the target's eligibility.

**Proposed changes:**
1. **The rivals get −8, not −24, in C1 and C3.** In C2 all three groups get −8.
2. **240 plain rest steps after the 30 trailing steps, on error trials only.**
   - The target's gate and the decaying teacher dopamine hold through them, as every gate
     holds until the next decision.
   - Error trials become 480 steps; correct trials stay G1's 240.
3. **Consequences:**
   - The torch noise stream no longer stays aligned with G1 after the first error. It could not
     matter much: the first window already makes C1's weights differ from G1's.
   - Runtime grows with the error rate. My estimate is about 4–4½ h instead of 2 h 50 min.
   - A small residual bias remains in C1: on the trial-0 networks the target wins the next
     trial 21.7% of the time, against 28.8%. It is logged and reported as the carry-over
     quantity `CRITERIA.md` already lists.
4. **Nothing else changes:** the conditions, the drive +2, the 30 / 60 / 30 split, the teacher
   dopamine, the verdicts, thresholds and references.
5. **Edits to `CRITERIA.md`** (the conditions paragraph only):
   - "−24.0" → "−8.0" for the window;
   - the 240 rest steps added to C1's description;
   - an "Amended 2026-11-29 before any training run" note.

   The pre-run checks are updated to these values and rerun before the main run.
