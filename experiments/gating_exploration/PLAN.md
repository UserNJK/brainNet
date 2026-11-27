# Gating + exploration test: plan

Branch `gating-exploration`, cut from `credit-gating-test` at `583c9da`. **Approved by the user
on 2026-11-27 ("OK, proceed"), with no answers to §10, so my defaults stand:** "no collapse" is a
separate verdict, the pilot metric is the held-out endpoint, and the τ grid is {0.5, 2, 8, 32}
with no count probe first. Nothing is pushed.

## 1. Question

Does winner-gated learning on reservoir → motor (R→M) work when the training action is
**sampled** (softmax exploration), so that losing motor groups are still chosen and updated?

In the credit-gating test, G1 (gated, deterministic WTA) reached 0.528 ± 0.094 on T2. In 6 of 8
seeds one motor group almost stopped winning: only the winner is ever updated, so a group that
has been depressed can never recover. AGREL (Roelfsema & van Ooyen 2005) avoids this with
stochastic action selection, and this test adds that.

## 2. What is reused, unchanged

| what | from |
|---|---|
| Trained nets and trial-0 `W` (seeds 0–7, and seed 100 for the pilot) | `output_stage/nets/T2_s*.pt`, read-only |
| Setup: R→M reset to trial-0, everything else at trained values and frozen, clean modulator, EMA 0.5 | `output_stage.setup_condition(..., 'O1')` (via `credit_gating.setup`) |
| Masking hook (`MaskedConsolidation`, `_plastic_mask`) and the R→M mask | `output_stage` |
| Noise seeding: torch / numpy / `random` = 2000 + seed after loading | `credit_gating/run.py` |
| Stimulus stream `default_rng(seed)`, 6000 trials, blocks every 200 | `output_stage.train_condition` (mirrored, §4.3) |
| Endpoint: D's 180 held-out T2 trials, deterministic WTA, noise seed 777 + seed | `output_stage.record_endpoint`, `score` |
| Masking check, statistics, figure style | `credit_gating/credit_gating.changed`, `fit.py`, `make_figs.py` |
| References O1r, O3r and G1 (T2, seeds 0–7), and their curves | `credit_gating/runs/T2_*.json` |
| O_start per seed | `output_stage/runs/T2_O1_s*.json` `start_score` (equal to every credit-gating run's own start record) |

Nothing in `src/`, `output_stage/` or `credit_gating/` is modified. The core rule (STDP tagging →
eligibility → `W += lr·M·elig·dt`), its defaults, the encoder and the global EMA baseline
(dopamine = max(0, 1 + 2·(reward − EMA)), α = 0.05) are untouched.

## 3. Conditions (T2 only, seeds 0–7, paired)

| | gate | training action | reward scored against |
|---|---|---|---|
| **G3** | R→M ∩ columns of the **sampled** group | softmax sample, temperature τ | true class |
| **E0** | all of R→M (ungated, as O1r) | softmax sample, temperature τ | true class |
| **G4** | as G3 | as G3 | a **permuted** label sequence (§4.4) |

References, not rerun: O1r, O3r, G1, O_start.

## 4. Mechanism

### 4.1 Training trial (new subclass `ExploreLoop(PatternLoop)`, in `gating_exploration/`)

`trial()` is overridden. It is PatternLoop.trial's body with one change: the action is
sampled.

1. `choice_det, counts = present(mask)`. This is the unchanged base `present()`, so the
   decision window, WTA dynamics and `np.argmax` decode are exactly as before.
2. **Action.** p_k ∝ exp(counts_k / τ), computed with the max subtracted. If all groups are
   silent, the action is uniform over the 3 groups.
3. **Reward:** `rewarded = (action == reward_target)`. The EMA, rpe and dopamine are then
   computed exactly as in PatternLoop.trial.
4. **Gate:**
   - G3 and G4: `_plastic_mask` = R→M ∩ the action group's columns.
   - E0: all of R→M.

   The gate is set right after the action is chosen and before the settle window, and it holds
   until the next decision. That is the same timing as G1 (credit-gating PLAN §7.1): trial t's
   dopamine acts through the settle window and trial t+1's presentation.
5. The settle window is unchanged.

**Probes, blocks and the endpoint are untouched.** `present()` is not overridden, and
`probe_detail` calls `present()`, so every test decision is the same deterministic WTA as in all
earlier tests. The action sampling lives only in `trial()`.

### 4.2 Logged per training trial

- The deterministic WTA winner (`choice_det`; −1 if silent).
- The sampled action.
- Whether all groups were silent.

From these, per run:
- per-group counts of actions and of deterministic winners, over all 6000 trials and over the
  last 1000 (trials 5000–5999);
- the silent count;
- the exploration rate: the fraction of trials where the action ≠ `choice_det`.

The deterministic winner is recorded only; it is not acted on.

### 4.3 Training loop

`train_explore()` mirrors `output_stage.train_condition` line for line:
- the same `default_rng(seed)` draws in the same order (class, exemplar, corruption);
- blocks every 200 trials and at the end (`balanced_block` draws no randomness);
- `train_acc_by_500`.

It adds two things: a precomputed reward-target array (for G4), and the logging in §4.2. It is
my own copy, because `train_condition` has no permuted-label stream and I won't modify it.

**Exploration RNG.** Actions are sampled from a separate generator, `default_rng([seed, 4242])`,
which is the same for G3, E0 and G4 of a seed. It never touches the torch or numpy global
streams, so the network noise is seeded exactly as in O1r and G1.

### 4.4 G4's label sequence

Before the run, the stimulus stream's class sequence c_0 … c_5999 is regenerated: the same
`default_rng(seed)` draws, discarded afterwards. It is permuted once with
`default_rng([seed, 999]).permutation(6000)`, so reward_target_t = c_perm(t).
- The class frequencies are exactly those of the real stream.
- The stimulus each trial shows is unchanged.
- Training "correct" is still scored against the true class.

## 5. τ pilot (before any main run, after `CRITERIA.md` is committed)

- **Seed 100** (`T2_s100.pt` already exists; it is the output-stage pilot net), G3 only, 1500
  training trials, no intermediate blocks (as the output-stage η pilot).
- **Metric:** the same 180-trial held-out endpoint as the main run (`record_endpoint`, noise seed
  777 + 100).
- **Grid:** τ ∈ {0.5, 2, 8, 32} spikes, 4 runs in parallel.
  - **Basis.** O_start's motor counts were never recorded. The scale comes from what *is*
    recorded on T2 (`readout/features/T2_s0..7.npz`, 180 test trials × 8 seeds), which I
    computed now:

    | network | per-group count, median | top-2 gap, median | gap p10–p90 | exact ties |
    |---|---|---|---|---|
    | untrained | 28 | 2 | 0–6 | 155 / 1440 |
    | trained | 16 | 10 | 2–23 | 51 / 1440 |

  - At τ = 0.5, a 2-spike gap gives the leader e^4 ≈ 55× the odds, which is near-deterministic.
    At τ = 32, a 10-spike gap gives e^0.31 ≈ 1.4×, which is near-uniform.
- **Choice:** the τ with the highest pilot accuracy.
  - **Ties** go to the larger τ (more exploration, the point of the test).
  - **If the best τ is at an edge,** the grid is extended once by one more ×4 step in that
    direction (0.125 or 128), that single run is added, and the best of the 5 is taken. I'll
    say so in the summary.
- **Pilot table:** τ, held-out accuracy, exploration rate, silent count, and the per-group
  deterministic-winner share over the last 500 pilot trials.
- τ is then frozen for G3, E0 and G4.

## 6. Checks before the main run (unit tests, `test_gating_exploration.py`)

1. **The greedy limit is the old rule, bit for bit.** With τ = 0 (the action is argmax with
   `np.argmax` ties, as in `present`), G3 reproduces G1 and E0 reproduces O1r over 15 T2 trials
   (`torch.equal` on W).
2. **One G3 trial changes only the sampled group's columns,** including a trial where the
   sample ≠ the deterministic winner (seeded to force it).
3. **The sampler is correct:** for fixed counts, empirical frequencies match the softmax, and an
   all-silent trial gives uniform actions.
4. **G4's stream:** the same stimuli as G3 (identical class/exemplar sequence), and the reward
   targets are a permutation with identical class counts.
5. **The training loop matches:** `train_explore` at τ = 0 reproduces `train_condition`'s G1
   curve over 40 trials with blocks every 20.
6. **Masking:** after 30 trials, max |ΔW| outside R→M is 0 and R→M changed.

## 7. Criteria (go into `CRITERIA.md`, committed before the pilot)

Your criteria, verbatim in substance. "X − Y > 2 × SD in ≥ 7 of 8" means **mean(d) > 2·SD(d) and
d_s > 0 in ≥ 7 of 8 seeds**, with SD = sample SD (ddof = 1) of the per-seed difference, the same
reading as `credit_gating/CRITERIA.md`.

- **Integrity — masking:** max |ΔW| outside R→M is exactly 0, and R→M changed, in every run.
- **Validity (G4):**
  - The condition: mean_s(G4_s − O_start_s) within ± 0.05, and no seed with G4_s − O_start_s >
    +0.15.
  - If it fails, G3 is not interpreted (as G1 was in the credit-gating test).
- **Exploration rescues gating:** G3 − O1r > 2·SD in ≥ 7/8 **and** G3 − G4 > 2·SD in ≥ 7/8.
- **Closes the gap:** in addition, |mean(G3) − mean(O3r)| ≤ 0.05.
- **Gating matters beyond exploration:** G3 − E0 > 2·SD in ≥ 7/8.
- **No collapse:** in ≥ 7 of 8 seeds, every motor group is the deterministic-WTA winner on ≥ 10%
  of the last 1000 training trials.
  - The denominator is all 1000 trials; a silent trial has no winner.
  - It is applied to G3 and reported for E0 and G4.
- **Reported, not used for any verdict:** curves, the exploration rate, action counts, silent
  counts, E0 − O1r, G3 − G1, and each condition − O_start.

## 8. Order, compute, outputs

- **CPU, 8 workers,** single-threaded resumable jobs. Order:
  1. tests;
  2. commit `CRITERIA.md`;
  3. pilot (4 jobs, plus 1 if extended);
  4. freeze τ (committed in `RUNLOG.md`);
  5. main: 24 jobs, job order G3, E0, G4.
- **Estimate**, from the credit-gating T2 times (3227–3322 s training per run, 8 at a time):
  - main run: 3 batches of about 56 min, so about 3 h;
  - pilot: about 15–20 min (the output-stage pilot's 4 × 1500 trials took 705 s, plus endpoints).

  My last estimate was an hour off, so treat these as rough.
- **Runtime** per condition and stage goes to `runtime.csv` and the summary.
- **Outputs:**
  - `results.csv`: condition, seed, accuracy, O_start, silent, plus per-group deterministic-win
    and action counts (all 6000 and last 1000), and the exploration rate. Reference rows for
    O1r, O3r, G1, O_start.
  - `curves.csv` and `stats.json`.
  - `summary.md`: answer up front, mean ± SD and per-seed tables, verdicts per `CRITERIA.md`, the
    pilot table, surprises and bugs, runtime.
  - `fig_endpoint.png`: G3, E0, G4, then O1r, O3r, G1. Per-seed points, each joined by a thin
    line to that seed's O_start (hollow marker), plus the mean ± SD bar and chance.
  - `fig_curves.png`: G3, E0, G4, with O1r, O3r and G1 as references.
- **Commits:** `PLAN.md` once you OK it; then `CRITERIA.md`, the code and tests, the pilot with
  frozen τ, and the results. **Nothing is pushed.**

## 9. Decisions I made (please check)

1. **Softmax input = raw spike counts in the decode window** (`counts` from `present`, i.e. from
   `decode_from` onward), τ in spikes. [It is what the WTA itself reads.]
2. **τ grid {0.5, 2, 8, 32}**, set from the untrained and trained nets' recorded counts (§5),
   not from O_start's, which were never recorded. The extension rule is one extra ×4 step.
   Ties go to the larger τ.
3. **The pilot metric is the 180-trial held-out endpoint,** not the end-of-run balanced block (the
   output-stage pilot used the block). [It is the main run's metric.] One seed is noisy: a 0.05
   difference is 9 trials.
4. **Silent trials now get an update.** The uniformly sampled group is the action, so reward,
   EMA, dopamine and the gate all apply. [Your spec. In credit_gating, silent trials got no
   update.] T2 had no silent trials in any earlier run, so I expect this to be rare.
5. **The EMA updates on every trial, from the sampled action's reward.**
6. **Training "correct"** (`train_acc_by_500`) = the action == the true class. The deterministic
   winner's correctness is logged too.
7. **G4 uses a permutation of the run's own class sequence** with `default_rng([seed, 999])`
   (§4.4). It is not open-loop on G3's realised rewards: it is a fixed label permutation, as you
   specified.
8. **The exploration RNG is separate:** `default_rng([seed, 4242])`, shared by G3, E0 and G4 of
   a seed. The noise RNG stays 2000 + seed.
9. **The gate timing is G1's** (§4.1, step 4).
10. **"No collapse"** is judged on G3 as its own verdict, not as a precondition for "rescues".
    Deterministic-winner ties go to the lowest group, as `np.argmax` does in `present()`. That
    rule already biases ties toward group 0 in every earlier test (about 10% of untrained-net
    trials are exact ties). I keep it so the recorded winner is the test decision, and report
    the tie count.
11. **G4 invalid ⇒ G3 not interpreted,** for all G3 verdicts, by analogy with credit_gating.
    "No collapse" is still reported.
12. **O_start** per seed is the output-stage O1 `start_score`, which equals the start recorded by
    every credit-gating T2 run.
13. **References O1r, O3r and G1 are not rerun.** They came from the same nets, stream and noise
    seeding, so the pairing holds.
14. **I'll write `train_explore`** rather than reuse `train_condition` (§4.3). Test 5 checks that
    they match.

## 10. Questions for you

1. **"No collapse":** is it (a) a separate verdict, as I wrote, or (b) a precondition for
   "exploration rescues gating"?
2. **The pilot metric:** is the held-out endpoint (my choice) fine, or do you want the
   end-of-run balanced block that the η pilot used?
3. **The τ grid:** is a grid set from the untrained/trained count scale fine? The alternative is
   a quick frozen probe of seed 100's starting network to measure O_start's counts first.
   That takes about 1 min, does no learning and gives no accuracy; it would run after your OK
   and before `CRITERIA.md`.
