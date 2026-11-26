# Credit-gating test: plan

**Status.** Written 2026-11-27, before any run. You asked to see this plan before any code, then
said you were going to bed and that I should take the decisions. So this plan was **not reviewed
by you**. The decisions I took are in §7, each with its reason. `CRITERIA.md` is committed before
any run.

Branch `credit-gating-test`, cut from `output-stage-test` @ `6557a3c`.

## 0. Questions

On T2 row-count, with only reservoir → motor (R→M) learning, the paper's rule reaches
O1 = 0.410 ± 0.054, a local perceptron O3 = 0.853 ± 0.071, and the paper's rule on all pathways
D′ = 0.652 ± 0.052.

- **Q1.** Is the paper's learning mostly in the direct pixel → motor (P→M) pathway? The
  output-stage summary inferred this from D′ − O1 = +0.242, but never tested it.
- **Q2.** Does **winner-gated eligibility** let a scalar reward train R→M? On each trial the reward
  modulator consolidates only synapses onto the motor group that won the winner-take-all (WTA);
  eligibility on the losing groups is not converted. This is a local three-factor rule plus
  action feedback, in the spirit of AGREL (Roelfsema & van Ooyen 2005).

## 1. What is reused (nothing in `src/` is edited)

| Need | Source |
|---|---|
| Trained networks, trial-0 `W` | `experiments/output_stage/nets/{T1,T2}_s{0..7}.pt` (bit-exact regenerations of the readout test's networks), read-only |
| Reset, freezing, masked consolidation | `output_stage.setup_condition`, `MaskedConsolidation`, `pathway_masks` |
| Stimulus stream, shuffled-reward RNG, blocks | `output_stage.train_condition` (`default_rng(seed)`; shuffled target from `default_rng([seed, 999])`; `pb.balanced_block` every 200 trials) |
| Endpoint and scoring | `output_stage.record_endpoint` (D's held-out test trials, noise seeded to 777 + seed), `score` |
| Perceptron | `output_stage.PerceptronLoop`, η = 3e-3 (the frozen pilot choice) |
| Noise-RNG fix | the job seeds torch, numpy and `random` to 2000 + seed right after loading the network, as `output_stage/run.py:job_cond` does since `2f36e05` |
| References | D′ from `output_stage/runs/{task}_regen_s*.json`; O_start, old O1 and old O3 from `output_stage/runs/{task}_{O1,O3}_s*.json` |

## 2. Setup per (task, seed, condition)

As in the output-stage test:
1. Load the saved trained network and seed the global RNGs to 2000 + seed.
2. `setup_condition`: R→M **and** P→M reset to their trial-0 values; iSTDP, homeostasis and the
   growth cone off; mask fixed; eligibility zeroed, dopamine 1, cortisol 0, expectation 0.5.
   Every other synapse (pixel → reservoir, recurrent reservoir, …) stays at its **trained**
   value, frozen. STDP tagging stays on; it only writes the eligibility trace.
3. Then the condition picks which pathway is plastic (§3).
4. 6000 training trials, the paper's trial protocol, identical stimulus sequence across
   conditions; balanced blocks at 0, 200, …, 6000; endpoint on D's held-out test trials.

**Pairing.** All five conditions of a seed start from the same network, see the same stimuli and
draw the same noise stream from 2000 + seed (blocks and endpoints run on isolated copies with the
RNG restored). They differ only in the plasticity rule and in which synapses it can change.

**Reading of "everything else is frozen at trial-0 values".** I read it as: the motor pathway
that does not learn (R→M in P1, P→M in the others) sits at its trial-0 values, as in the
output-stage test; the rest of the network keeps its trained values. Any other reading would make
O1r and O3r different from O1 and O3, so they could not serve as reruns, and the rerun check would
be confounded.

## 3. Conditions (seeds 0–7, paired)

| | plastic | rule |
|---|---|---|
| **P1** | P→M only (R→M frozen at trial-0) | the paper's rule, unchanged (`PatternLoop.trial`, global EMA, M = 2·(r − r̄)) |
| **O1r** | R→M only | the paper's rule: a rerun of O1 with the noise-RNG fix |
| **O3r** | R→M only, `neuromod_lr` 0 | the local perceptron, η = 3e-3: a rerun of O3 with the fix |
| **G1** | R→M only, gated | the paper's rule with winner-gated consolidation (§4) |
| **G2** | as G1 | G1 with the reward scored against a random class each trial (as O5) |

Reused, not rerun: D′ and O_start.

## 4. G1: winner-gated consolidation

The paper's consolidation runs every simulation step: ΔW = lr · M · elig · dt, where
M = dopamine − 1. Dopamine is set at the decision, M = 2·(reward − EMA), and then decays
(τ 200 ms) until the next decision overwrites it. So trial t's reward acts during trial t's
settle window **and** during trial t+1's presentation.

**The gate.** A per-postsynaptic-group switch g on R→M:
- At trial t's WTA decision, g := 1 on columns of the winning motor group, 0 elsewhere.
- **Silent trial** (no winner): g := 0 everywhere, so trial t's reward changes no weight.
- g holds until trial t+1's decision. So the gate and the dopamine switch at the same instant,
  and each trial's reward consolidates only synapses onto that trial's winner.
- Before trial 0's decision, g = 0 (no winner yet).

**What is unchanged.** STDP still writes eligibility on every synapse, and eligibility keeps
decaying on every synapse; the gate only selects which synapses the modulator converts. The
dopamine value, the EMA baseline (also updated on silent trials, as in O1), the learning rate,
the WTA and the trial timing are exactly O1's.

**Implementation.** In `experiments/credit_gating/credit_gating.py`, a `PatternLoop` subclass
overrides `present()`: it calls the original and then sets the consolidation mask
`_plastic_mask := R→M ∩ winner columns` (the existing `MaskedConsolidation` hook). `trial()`
is inherited unchanged. Probes and blocks run on deep copies, so their presentations cannot move
the training network's gate.

## 5. Checks before the run (`test_credit_gating.py`)

1. G1 with the gate forced to all of R→M is bit-identical to O1 over 15 trials (so the subclass
   changes nothing but the gate).
2. After one G1 trial, every weight change lies in R→M ∩ the winner's columns.
3. A silent gate changes no weight over a settle window with dopamine ≠ 1.
4. P1 masking: after 40 trials, max |ΔW| outside P→M is 0 and P→M changed.
5. The output-stage tests still pass.

## 6. Order, compute and outputs

- **CPU, 8 workers** (single-threaded jobs), resumable per job.
- **T2 first:** 40 jobs, about 5 batches of 1.6–1.8 h, so about 8–9 h. **Then T1:** 40 jobs,
  about 4 h. Job order within a task: G1, P1, O1r, G2, O3r.
- **Runtime per condition** goes to `runtime.csv` and the summary.
- **Outputs:**
  - `results.csv` (task, condition, seed, accuracy, plus subset, silent, chance);
  - `curves.csv`;
  - `stats.json`;
  - `summary.md`: answer up front, mean ± SD and per-seed tables, verdicts per `CRITERIA.md`, the
    RNG rerun comparison, surprises and bugs;
  - `fig_endpoint.png`: per-seed points, mean, chance; D′ and O_start as references;
  - `fig_curves.png`: P1, O1r, O3r, G1, G2.
- **Commits** after registration, after the code, after T2 and after T1. **Nothing is pushed.**

## 7. Decisions taken without you (reason in brackets)

1. **G1's gate covers the settle window and the next presentation** (§4). [That is where the
   paper's rule delivers trial t's dopamine. Gating only the settle window would leave the next
   presentation's consolidation either ungated or blocked. Ungated, it would re-admit the
   un-gated credit; blocked, it would silently drop about half of each reward.]
2. **G2 shuffles the reward the way O5 did**: scored against a uniformly random class from
   `default_rng([seed, 999])`. [This is validated, and it keeps the stimulus stream identical. A
   permutation of G1's realised reward sequence would need G1 to finish first, and it is not
   closed-loop.]
3. **On silent trials** the EMA and dopamine update as in O1, and only the weight change is
   suppressed. [The gate is then the only difference from O1.] T2 had no silent trials in any
   output-stage run, so this matters only on T1 (mostly the 00 pattern).
4. **The rest of the network stays at trained values** (§2). [Pairing with O1 and O3.]
5. **O3r keeps η = 3e-3** with no new pilot. [Your spec; and it is a rerun.]
6. **T1 O1r and O3r are rerun, not reused**, although T1 O1 and O3 already had the RNG fix. [Your
   spec. They double as a reproducibility check: on T1 they should match the old runs bit for
   bit. That is reported descriptively.]
7. **The fix commit.** You cited `6557a3c`. The seeding fix itself is `2f36e05`; `6557a3c` is the
   tip of `output-stage-test` that contains it. The branch is cut from that tip.
