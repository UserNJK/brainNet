# Supervised-pair test: plan

Branch `supervised-pair`, cut from `corrective-credit` at `1afd76d`. Nothing is pushed.

**Status: DRAFT (2026-11-30), awaiting your OK.** `CRITERIA.md` is a draft too. It gets
registered (committed unchanged, or with your edits) before any main-seed run. §9 lists the
choices for you to accept or change.
- The only runs so far are two **pilots on the held-out pilot seed 100** (§3), not on any main
  seed. The output-stage test used seed 100 the same way to set O3's η.

## 1. Question

The corrective-credit run asked whether the gated three-factor rule learns if credit is aimed
at the correct group. It could not answer. Its teacher dopamine was a net-positive reward on
top of the rule's balanced one, and it drove every R→M weight to w_max within about 500–2000
trials (`corrective_credit/summary.md`).

**Same question, with credit that adds no net reward.** This copies the local perceptron's
(O3r, 0.848) credit structure, built from the rule's own parts:
- Learning happens only on errors.
- The wrongly chosen group is depressed.
- The correct group is made to fire on the stimulus and is potentiated.
- The two get equal and opposite dopamine (1 ∓ m) for equal durations.
- On correct trials and between events the gate is closed, so nothing consolidates.

What each outcome would mean:
- **S1 ≈ O3r.** With perceptron-style credit, the rule's own mechanics are enough: STDP
  tagging, eligibility, dopamine kinetics and the gate. What the paper rule lacks is the credit
  signal.
- **G1 < S1 < O3r.** Correct credit helps, but the rule's eligibility is a second limit. It is
  tagged by post-WTA activity, while O3 uses the stimulus-window activity directly.
- **S1 ≈ S2 (sham).** Making the correct group fire is not what helps. Depressing the wrong
  group, and potentiating whatever eligibility the correct group has, does the work.
- **S1 ≈ G1.** Even balanced, correctly aimed credit does not help.

## 2. Why this design

- **Balance by construction.** The corrective-credit run showed that this rule's eligibility
  is mostly positive. Any extra net-positive dopamine therefore potentiates everything to the
  bound.
  - Here each error delivers 1 − m to the wrong group and 1 + m to the correct group, for the
    same number of steps.
  - Correct trials deliver nothing, so there is no unbalanced reward left to absorb, and no EMA
    is needed.
- **Why not keep G1's reward events and add a balanced pair?** G1's own events are balanced
  only against each other: the positive reward on correct trials is offset by the negative
  reward on errors. Replacing or shortening the error event leaves the correct trials'
  positive reward unbalanced.
- **The window and its recovery are the corrective-credit test's.** The target gets +2 with the
  stimulus on and the rivals get −8. At least 270 steps follow the window before the next
  presentation. That combination was measured to keep the rivals silent and the next-trial
  carry-over small (`corrective_credit/PLAN.md`, Amendment 1).

## 3. The pilots (seed 100; `pilot.py` → `pilot/*.json`)

T2, seed 100, 1500 training trials, blocks every 250, the endpoint on the usual 180 held-out
trials. The reference is G1 on the same seed. The output-stage O3 pilot on this seed, with the
same 1500 trials, went from 0.433 to 0.717.

| run | endpoint (start 0.433) | held-out blocks, trials 250 → 1500 | error rate per 250 trials | R→M at w_max, E / I | R→M at w_min, E / I | mean E weight (start 0.100) | drive change per error, wrong / correct group |
|---|---|---|---|---|---|---|---|
| G1 | 0.533 | 0.444 0.583 0.486 0.542 0.542 0.556 | — | 0 / 0 | 0 / 0 | 0.502 | — |
| S1, short phases (60 + 60), m = 1 | 0.517 | 0.542 0.569 0.569 0.625 0.583 0.542 | 0.55 0.53 0.49 0.43 0.40 0.46 | 0 / 0 | 0 / 0 | 0.144 | −0.388 / +0.416 |
| S1, short phases, m = 0.5 | 0.544 | 0.431 0.514 0.569 0.528 0.528 0.583 | 0.55 0.55 0.50 0.48 0.49 0.52 | 0 / 0 | 0 / 0 | 0.120 | −0.193 / +0.204 |
| S2 sham, short phases, m = 1 | 0.478 | 0.639 0.472 0.556 0.486 0.583 0.431 | 0.56 0.54 0.52 0.55 0.52 0.53 | 0 / 0 | 0.012 / 0 | 0.057 | −0.299 / +0.280 |
| **S1, long phases (240 + 240), m = 1** | **0.583** | 0.556 0.611 0.569 0.625 0.625 0.556 | **0.53 0.50 0.41 0.37 0.38 0.33** | 0.014 / 0.052 | 0.023 / 0 | 0.464 | −1.186 / +1.475 |
| S2 sham, long phases, m = 1 | 0.550 | 0.472 0.528 0.542 0.542 0.639 0.458 | 0.60 0.62 0.55 0.52 0.45 0.42 | 0 / 0 | 0.260 / 0.230 | 0.190 | −0.527 / +0.634 |

- **No saturation.** At most 5.2% of R→M entries reached w_max (S1 long, inhibitory
  presynaptic). The corrective-credit design had all of them there by trial 2000.
- **The pair is nearly balanced.** Per error, the correct group gains slightly more than the
  wrong group loses (S1 long: +1.475 against −1.186).
- **Short phases learn slowly.** The weights move about a tenth as much as G1's, because each
  phase holds the gate for 60 steps, while G1's gate holds 240 steps from one decision to the
  next.
- **Long phases match G1's hold time.** On this one seed, S1 long has the lowest error rate
  (0.33 in the last 250 trials) and the best endpoint (0.583, against G1's 0.533). One seed
  with 72-trial blocks is noisy. The pilot chose the design; it says nothing about the answer.
- **The sham drifts down.** In S2 long, 23–26% of entries ended at w_min. Without the window
  firing, the correct group has little eligibility to potentiate, so depression dominates.

## 4. What is reused, unchanged

- The trained T2 networks and the start state: R→M and P→M reset to trial 0, everything else
  frozen (`output_stage.setup_condition`). Only R→M learns.
- G1's action: the deterministic WTA winner, ties to the lowest group.
- The window mechanics of the corrective-credit test (`CorrectLoop.window_input`): the stimulus
  present() builds, target +2, rivals −8.
- The stimulus stream, seeds (`2000 + seed`), test blocks every 200 trials, the endpoint
  (180 held-out trials) and the 6000 training trials.
- G4/G6's permuted label sequence for the shuffled control.
- Nothing in `src/` or in any earlier experiment folder changes. The code is
  `supervised_pair.py`, which subclasses `corrective_credit.CorrectLoop`.

## 5. Conditions and mechanism

| | correct trial (action = reward target) | error trial |
|---|---|---|
| **S1 supervised pair** | gate closed, dopamine 1.0; G1's 120 settle steps. Nothing consolidates | W phase, then T phase, then rest (below) |
| **S2 sham** | as S1 | as S1, but in the window all three groups get −8, so the target does not fire |
| **S3 shuffled labels** | as S1 | as S1, with the error test and the corrected group both from G4/G6's permuted label sequence |

**An error trial** is 690 steps; a correct trial is 240.
1. **Presentation**, 120 steps: present(), unchanged. Action = the WTA winner. The gate is
   closed.
2. **W phase**, 240 plain steps.
   - The gate moves to R→M ∩ the wrong action's columns, and dopamine is set to 1 − m = 0.
   - The eligibility the wrong group built in the presentation is consolidated with the
     negative sign.
3. **T phase**, 240 steps.
   - The gate moves to R→M ∩ the reward target's columns, and dopamine is set to 1 + m = 2.
   - First a 60-step window: the stimulus is re-presented, the target gets +2 and the rivals
     −8 (S2: all −8).
   - Then 180 plain steps with the target still gated in.
4. **Rest**, 90 plain steps. The gate is closed and dopamine reset to 1.0. With the 180 held
   steps, 270 steps follow the window, the recovery measured before.
5. The gate stays closed through the next presentation.

In both phases the dopamine decays toward 1 with the rule's own τ (200 ms), so the two phases
are mirror images in time.

**Logged per run.** The corrective-credit set, adapted:
- per trial: winner, action, target, reward target, error, window spikes per group, and
  reservoir window spikes;
- eligibility onto the wrong group at the W start, and onto the target at the window start
  and end;
- drive change per group in four phases (W, T, rest, next presentation);
- R→M bound fractions at the end (entries at w_max and at w_min, E and I separately);
- the endpoint, block curves, the masking check, and runtime.

## 6. Checks before the main run (`test_supervised_pair.py`)

1. **No learning without errors.** With m = 0, W never changes. On correct trials, and from
   the end of the T phase to the next error's W phase, W never changes.
2. **Predicate.** The W/T/rest sequence runs if and only if action ≠ reward target.
3. **Currents and timing.**
   - The window's stimulus equals present()'s. Target +2, rivals −8 (S2: all −8).
   - In S1 the target fires and the rivals do not. In S2 no motor group fires.
   - Correct trials are 240 steps; error trials 690.
4. **Gate and dopamine.**
   - In the W phase only the action's R→M columns change; in the T phase only the target's.
   - Dopamine is 1 − m at the W start and 1 + m at the T start.
5. **S3.** The reward targets equal G6's permuted sequence, and the window drives the permuted
   target.
6. **Carry-over (reported).** On the trial-0 networks, paired copies with and without an error
   sequence on the previous trial: how often the next decision goes to the previous target.
7. **Masking.** After training, ΔW outside R→M is exactly 0.
8. **Logging.** Logging leaves the final W unchanged, and the four phases add up to the total
   change.

Then a 40-trial smoke run of all three conditions. Its outputs are deleted before the main run.

## 7. Criteria (summary; the full text is `CRITERIA.md`)

- **Integrity:**
  - masking;
  - manipulation: in S1 the target fires ≥ 19.6 spikes per window in ≥ 7/8 seeds, and in S2
    the motor groups fire ≤ 1 per window in every seed;
  - validity: S3 within 0.05 of chance, with no seed above 0.483;
  - **new, no saturation:** in every S1 run, at most 25% of R→M entries from E and at most
    25% from I sit at w_max at the end. Otherwise the verdicts are not interpreted.
- **The supervised pair rescues the gated rule:** S1 − G1 > 2·SD in ≥ 7/8 **and**
  S1 − S3 > 2·SD in ≥ 7/8.
- **The firing is what helps:** S1 − S2 > 2·SD in ≥ 7/8.
- **Closes the gap:** "rescues" holds **and** |S1 − O3r| ≤ 0.05.
- **No collapse (S1):** every group wins ≥ 10% of trials 5000–5999 in ≥ 7/8 seeds.

## 8. Order, compute, outputs

1. On your OK, commit the registered `CRITERIA.md` (with any edits you make).
2. Write `run.py` and the tests. Run the tests and the smoke run, and commit.
3. Write `fit.py`, `make_figs.py` and `tables.py`, and commit them before any result exists.
4. Main run:
   - 24 jobs on the CPU with 8 workers, interleaved by seed (s0: S1, S2, S3; s1: …), with
     sleep blocked.
   - The pilot jobs took 1091–1178 s for 1500 trials. Scaled to 6000 trials in batches of 8,
     I estimate **4–5 h**.
5. Fit, make the figures, and write `summary.md`: the answer first, the verdicts, the
   saturation fractions, and the phase-by-phase drive changes. All tables are printed by a
   script.

Commit as I go, on the local branch `supervised-pair`. No push.

## 9. Choices for you to accept or change

1. **Learning only on errors**, as the perceptron does, with no reward on correct trials.
   - The alternative is to keep G1's reward events as well. They would no longer be balanced
     (§2).
2. **m = 1**, so dopamine is 0 in the W phase and 2 in the T phase: the paper's values for a
   decision at EMA 0.5.
   - m = 0.5 learned more slowly in the pilot.
   - m cannot exceed 1 without clipping the W phase at 0, which would break the balance.
3. **Long phases (240 + 240)**, matching G1's gate hold from one decision to the next. The
   short version (60 + 60) learned about a tenth as fast in the pilot.
4. **The window inside the T phase:** 60 steps at the start, then 180 held steps. Target +2,
   rivals −8, unchanged from the corrective-credit test.
5. **90 rest steps with the gate closed**, giving 270 steps between the window's end and the
   next presentation.
6. **The gate is closed on correct trials and through the next presentation.** Nothing outside
   the two phases consolidates.
7. **Sham S2:** the window with all groups at −8. The W phase, the T phase's gate and its
   dopamine are unchanged.
8. **Shuffled S3** permutes both the error test and the corrected group.
9. **New integrity check: no saturation (≤ 25% at w_max).** In the pilots the most was 5.2%,
   and the chosen-fires runs ended at 6–8%.
10. **Everything else as before:** 6000 trials, blocks every 200, seeds 0–7, T2 only.
    The references are G1, O1r, O3r (credit gating), C1 (corrective credit) and O_start.
