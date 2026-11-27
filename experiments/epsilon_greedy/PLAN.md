# Epsilon-greedy test: plan

Branch `epsilon-greedy`, cut from `gating-exploration` at `4dc15a5` (that commit is the post hoc
G4 section, Step 0). Nothing is pushed.

**Approval status: not approved before the run.** Your brief asked me to wait for your OK on
this plan. In the same message you said you were going to bed and not to ask you to be active.
I followed the second instruction: I wrote this plan, committed `CRITERIA.md` before any run,
and went ahead. Every decision I took myself is in §8. If you disagree with one, the results
can be re-read or re-run; nothing is pushed.

## 1. Question

Does winner-gated learning on reservoir → motor (R→M) work when every motor group is
guaranteed to be explored (ε-greedy, the AGREL form)?

Softmax exploration at τ = 2 spikes (G3) did not help. A group that falls far behind in spike
count gets a sampling probability of about 0. In 6 of 8 seeds the dead group was sampled 0
times in the last 1000 trials. ε-greedy samples every group on at least ε/3 ≈ 3.3% of trials,
however far behind it is.

## 2. What is reused, unchanged

| what | from |
|---|---|
| Trained nets and trial-0 `W` (seeds 0–7) | `output_stage/nets/T2_s*.pt`, read-only |
| Setup: R→M reset to trial-0 values; everything else at its trained value and frozen; clean modulator; EMA starts at 0.5 | `gating_exploration.setup` → `output_stage.setup_condition(..., 'O1')` |
| Masking hook (`MaskedConsolidation`, `_plastic_mask`) and the R→M mask | `output_stage` |
| `ExploreLoop.trial`: present, pick the action, gate on it, reward, EMA, dopamine, settle | `gating_exploration`, unchanged; only `sample()` is replaced |
| Training loop (stimulus stream `default_rng(seed)`, 6000 trials, blocks every 200 and at the end) | `gating_exploration.train_explore`, unchanged |
| Shuffled label sequence: `default_rng([seed, 999]).permutation(6000)` of the run's own class sequence | `gating_exploration.permuted_targets` (G4's, reused for G6) |
| Noise seeding: torch / numpy / `random` = 2000 + seed after loading | as in both earlier tests |
| Endpoint: D's 180 held-out T2 trials, deterministic WTA, noise seed 777 + seed | `output_stage.record_endpoint`, `score` |
| References O1r, O3r, G1 | `credit_gating/runs/T2_*.json` |
| References G3, E0 | `gating_exploration/runs/T2_*.json` |
| O_start per seed | `output_stage/runs/T2_O1_s*.json` `start_score` |

Nothing in `src/`, `output_stage/`, `credit_gating/` or `gating_exploration/` is modified. The
core rule (STDP tagging → eligibility → `W += lr·M·elig·dt`), its defaults, the input encoder
and the paper's global EMA baseline (dopamine = max(0, 1 + 2·(reward − EMA)), α = 0.05) are
untouched.

## 3. Conditions (T2 only, seeds 0–7, paired)

| | gate | training action | reward scored against |
|---|---|---|---|
| **G5** | R→M ∩ the columns of the **chosen** group | ε-greedy, ε = 0.1 | the true class |
| **E1** | all of R→M (ungated, as O1r) | ε-greedy, ε = 0.1 | the true class |
| **G6** | as G5 | as G5 | the permuted label sequence (G4's) |

References, not rerun: O1r, O3r, G1, G3, E0, O_start.

## 4. Mechanism

### 4.1 The sampler (the only new mechanism)

`EpsLoop(ExploreLoop)` overrides `sample(counts)` only. Each training trial makes **exactly two
draws** from the exploration generator `default_rng([seed, 4242])`: u and r, both U[0, 1).

- **If u < ε (explore):** the action is group ⌊3r⌋, uniform over all three groups, including the
  WTA winner.
- **Otherwise (greedy):** the action is the WTA winner, the argmax of the decode-window spike
  counts (the same counts `present()` uses).
  - Ties are broken uniformly among the tied top groups, using r.
  - A silent trial (all counts 0) is a tie of all three groups, so its action is uniform over
    all three.

Because every trial uses exactly two draws, G5, E1 and G6 of a seed explore on **the same
trials** and pick the same random group on them. The conditions differ only in the gate and the
reward targets.

The **recorded deterministic winner** stays `present()`'s decision: `np.argmax`, ties to the
lowest group, −1 if silent. That is the test decision, and it is what G3's no-collapse numbers
used. It is recorded, not acted on.

### 4.2 Everything else in a training trial: `ExploreLoop.trial`, unchanged

The chosen action is scored: `rewarded = (action == reward_target)`. Then the EMA, rpe and
dopamine are computed as in `PatternLoop.trial`. The gate (G5, G6: the action group's columns of
R→M; E1: all of R→M) is set right after the action is chosen. It holds through the settle
window and the next presentation, which is G1's and G3's timing. Probes, blocks and the endpoint
call the unchanged `present()`, so **testing is the same deterministic WTA as in every earlier
test.**

### 4.3 Logged per run

- Per training trial: the deterministic winner, the action, the target, the tie flag and the
  explore flag (u < ε).
- Per-group counts of deterministic winners and of actions, over all 6000 trials and over the
  last 1000 (trials 5000–5999).
- The silent count, the tie count and the explore count, plus the off-winner rate (action ≠
  deterministic winner).

### 4.4 Runtime diagnostics (read-only)

Last time G4 trained about 50% slower than G3 and E0 (5045–5104 s against 3308–3388 s), and the
cause was not found. Two things change here so this run can answer that.

1. **The job order is interleaved by seed:** s0 G5, s0 E1, s0 G6, s1 G5, and so on. Each batch
   of 8 then mixes conditions, so machine load in one time window cannot pose as a condition
   effect. Last time each condition ran in its own batch, and G4's was the last.
2. **Instrumentation** that touches no state the dynamics read:
   - the wall time of every training trial;
   - the network spike count of every training trial;
   - cumulative wall time per core method during training trials. The methods are
     `BrainNet.step`, `NeuronPopulation.step`, the synapse class's `apply_stdp` and
     `apply_neuromodulation`, `ThoughtDetector.detect`, `OscillationAnalyzer.analyze` and
     `CriticalityAnalyzer.analyze`. They are wrapped at **class** level, because deep copies
     made for probes would carry instance-level wrappers bound to the original network.
   - the count of subnormal floats in every float tensor of the synapses and the population,
     every 500 trials. Subnormal arithmetic is a known cause of slow CPU float code.

   A unit test checks that W, the decisions and the curves are bit-identical with and without
   the instrumentation.

   **One candidate is already known from reading the code.** `ThoughtDetector.detect` runs
   every 25 steps. It builds a co-firing graph and walks it with a pure-Python BFS. Its cost
   grows with the number of co-firing neurons, so it depends on activity.

## 5. Checks before the main run (`test_epsilon_greedy.py`)

1. **ε = 0 is the old greedy rule, bit for bit.** On a 15-trial T2 stream with no ties (the
   test asserts there are none), G5 at ε = 0 reproduces G1, and E1 reproduces O1r (`torch.equal`
   on W).
2. **The sampler is correct.**
   - Counts [30, 26, 20] give frequencies [0.933, 0.033, 0.033].
   - Ties [5, 5, 1] give [0.483, 0.483, 0.033].
   - All silent gives uniform.
   - Each call advances the generator by exactly two draws, whatever the counts.
3. **One G5 trial on an explored, non-winning action changes only that group's columns of R→M,**
   and an E1 trial may change all of R→M and nothing else.
4. **G6's stream:** the same stimuli as G5, and reward targets identical to G4's.
5. **Masking:** after 30 trials, max |ΔW| outside R→M is 0 and R→M changed (G5, E1).
6. **The instrumentation is inert:** 20 trials with blocks every 10, with and without it, give
   identical W, decisions and curves.

## 6. Criteria (in `CRITERIA.md`, committed before any run)

Your criteria, in substance. "X − Y > 2 × SD in ≥ 7 of 8" means **mean(d) > 2·SD(d) and d_s > 0
in ≥ 7 of 8 seeds**, with SD = the sample SD (ddof = 1) of the per-seed difference. That is the
same reading as both earlier `CRITERIA.md` files.

- **Integrity, masking:** in every run, max |ΔW| outside R→M is exactly 0, and R→M changed.
- **Validity, relative to chance (1/3):** |mean(G6) − 1/3| ≤ 0.05, and no seed with G6_s >
  1/3 + 0.15 = 0.483. If it fails, the G5 verdicts are not interpreted; "no collapse" is still
  reported.
- **Exploration rescues gating:** G5 − O1r > 2·SD in ≥ 7/8, **and** G5 − G6 > 2·SD in ≥ 7/8.
- **Closes the gap:** "rescues" holds, **and** |mean(G5) − mean(O3r)| ≤ 0.05.
- **Gating matters beyond exploration:** G5 − E1 > 2·SD in ≥ 7/8.
- **No collapse (G5; a separate verdict):** in ≥ 7 of 8 seeds, every motor group is the
  deterministic-WTA winner on ≥ 100 of the last 1000 training trials. Reported for E1 and G6.

## 7. Order, compute, outputs

- **CPU, 8 workers,** single-threaded, resumable jobs. Order:
  1. tests;
  2. commit `CRITERIA.md` and the code;
  3. the main run: 24 jobs, interleaved by seed (§4.4).
- **Estimate.** Last time a run trained in 3308–3388 s, 8 at a time. That makes 3 batches of
  about 57 min, so about 3 h. It is longer if G6 is slow.
- **Outputs:**
  - `results.csv`: condition, seed, accuracy, O_start, and per-group deterministic-winner and
    action counts (all 6000 and the last 1000), plus explore, off-winner, tie and silent counts.
    Reference rows for O1r, O3r, G1, G3, E0.
  - `curves.csv`, `stats.json` and `runtime.csv`, plus the per-run diagnostics in
    `runs/*.json`.
  - `summary.md`: the answer up front, mean ± SD and per-seed tables, verdicts per
    `CRITERIA.md`, the runtime check, surprises and bugs.
  - `fig_endpoint.png`: G5, E1 and G6, then O1r, G1, G3, E0 and O3r. Per-seed points, each
    joined to its O_start, the mean ± SD and chance.
  - `fig_curves.png`: G5, E1 and G6, with O1r, O3r, G1 and G3 as references.

## 8. Decisions I made myself (please check)

1. **Exploration picks uniformly over all three groups, including the winner.** That is the
   standard ε-greedy, and your wording ("pick a motor group uniformly at random"). The action
   therefore differs from the WTA winner on about ε·2/3 ≈ 6.7% of trials, not 10%.
2. **"Tied: pick uniformly" means uniformly among the tied top groups** in the greedy branch. A
   silent trial is a 3-way tie, so it is uniform over all three, which matches your silent rule.
   (The alternative reading is uniform over all three groups on any tie.)
3. **The deterministic winner used for "no collapse" keeps `np.argmax` ties (lowest group).**
   It is the test decision, and G3's numbers used it. Training ties are now broken at random, so
   the recorded winner and the greedy action can differ on tie trials; the tie count is
   reported.
4. **Two draws per trial from `default_rng([seed, 4242])`,** the same generator seed as G3's
   softmax. The three conditions of a seed then explore on identical trials (§4.1).
5. **G6 reuses G4's permutation** (`default_rng([seed, 999])`), so G6 and G4 have identical
   reward targets.
6. **Silent trials get an update,** as in G3 (your silent rule makes the uniform pick the
   action). T2 had 0 silent training trials in all 24 G3/E0/G4 runs.
7. **The EMA updates on every trial,** from the chosen action's reward. Training "correct" means
   action == true class; the deterministic winner's correctness is logged too.
8. **Gate timing is G1's and G3's** (§4.2). E1's gate is all of R→M from trial 0.
9. **A failed validity check blocks all three G5 verdicts,** including "gating beyond
   exploration", as in both earlier tests. "No collapse" is still reported.
10. **"No collapse" is a separate verdict on G5,** not a precondition for "rescues". The
    denominator is 1000, and a silent trial has no winner.
11. **"Closes the gap" compares means;** the validity limits are |mean − 1/3| ≤ 0.05 and
    G6_s ≤ 1/3 + 0.15. A seed exactly at 0.4833 passes.
12. **No pilot.** ε = 0.1 is fixed, per your brief.
13. **The job order is interleaved by seed,** to separate condition from machine-load time
    windows (§4.4).
14. **The runtime instrumentation** (§4.4) is added to every run, after the test shows it is
    inert.
15. **The figures:** the curves show what you listed (G5, E1, G6 + O1r, O3r, G1, G3). The
    endpoint figure shows all references, E0 included.
16. **The validity rule bounds only the high side per seed,** as you wrote it. A G6 seed far
    below chance would not fail it. I will report any such seed, as I did for G4.
