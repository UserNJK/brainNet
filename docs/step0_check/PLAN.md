# Plan: did the step-0 growth-cone sweep touch the tested 600-trial studies?

Registered 2026-10-14, before any measurement. Measurement only; `src/` is not edited.

## The bug

`BrainNet.step` sweeps the growth cone whenever `step_i % seek_interval == 0`,
which includes step 0 even when `seek_interval = 10**9`. With one column of spike
history, every pair of neurons that fired on that step looks perfectly correlated
and is wired together. The lobe now sets `seek_corr_threshold = 2.0`; the pattern
studies were not changed. In the 6000-trial row-count run the synapse count was
constant in all 32 sessions.

## Scope

The three tested 600-trial studies in `docs/bioneuron_pattern_arxiv.tex`:
orientation-4 reward controls (`docs/pattern_study8.json`), row-count reward
controls (`docs/rowcount_study.json`), and the structural-plasticity study
(its result files, e.g. `docs/rowcount_grown_v2.json`, `docs/rowcount_random*.json`;
identify them from the paper and `docs/make_paper_summary.py`). Every condition,
every seed, configuration read from each file's metadata.

## Method

Run against a pristine copy of `src/` at HEAD (e.g. `git archive`), never the working tree.

1. For every session: rebuild the network and loop exactly as `run_session` does and
   record the synapse count after build, after the first `brain.step` (step 0),
   after the first trial, and the number of neurons that spike at step 0. Compare
   with any synapse counts recorded in the result file.
2. Counterfactual, one seed per condition: in a scratch copy, patch the core so the
   sweep is skipped at step 0. Run the original and the patched copy for the first
   50 trials from the same seed and compare synapse counts, choices and spike counts.

## Bars

- **No effect** on a fixed-structure condition: zero synapses added at step 0 in
  every seed, *and* the first 50 trials are bit-identical between the original
  and patched core.
- **Grown arms**: report the synapses added at step 0 and whether the 50-trial
  trajectories diverge. A difference there is expected to be small next to
  ~5000 synapses of growth, but it is measured, not assumed.
- Anything else means the affected numbers in the paper must be re-run; the report
  lists which ones.
