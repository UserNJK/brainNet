# RUNLOG: step-0 growth-cone sweep check (registered plan: PLAN.md)

Written as the work proceeds. Times are local (2026-10-14).

## Setup
- HEAD = c5698ca83c333dadb87fb5bb4c70bd024e490301, branch research/passkey-lobe, src/ and tests/ clean at start.
- Scratch: C:/Users/NJK/AppData/Local/Temp/claude/D--Projects-itsAlive/3fd9be83-1a51-4cfb-8115-27ba32674ff9/scratchpad/step0/
  - pristine/src  = `git archive HEAD src` (unpatched)
  - patched/src   = pristine + patch A (`self.step_i > 0 and` on the sweep condition; the natural fix, PLAN step 2)
  - patchedB/src  = pristine + patch B (post hoc: skip the wiring at step 0 but still advance GrowthCone.step_count, so the prune cadence is unchanged)
  - out/          = per-session traces written by `check_step0.py worker`
- Python D:/Projects/itsAlive/env/python.exe (3.10.14), torch single thread per worker, <= 2 workers.

## Findings from reading the code (before any measurement)
- BrainNet.step (src/core.py:1400) sweeps when `step_i % seek_interval == 0`; step 0 always qualifies.
- GrowthCone.sweep draws no random numbers: the correlation is a matmul of the spike history, and
  `synapses.add_synapse(pre, post, weight=w_init)` is given an explicit weight (the `torch.empty(1).uniform_`
  branch of add_synapse is only taken when weight is None). To be settled by measurement (RNG hash around every sweep).
- The sweep ALSO prunes: `prune_every = max(1, prune_interval // seek_interval)`. For the fixed-structure arms
  (both intervals 10**9) that is 1, so the step-0 sweep also calls `synapses.prune()` (removes W < 0.005).
  For the grown arms (50, 200) prune_every = 4, so the step-0 sweep (step_count 1) does not prune, but it does
  advance `GrowthCone.step_count`, so the prune cadence of grown arms is shifted by one sweep if the sweep is skipped.
  This is a second route by which step 0 could matter that neither the paper nor PLAN.md mentions.
- First brain.step of a session is the first iteration of `loop.warmup()` (I_ext = None -> zeros, dt = 5e-4),
  i.e. an unstimulated step with V = V_rest + N(0, 2 mV) plus noise (std 1.5 * sqrt(dt_ms)).
- `mask0`/`n_synapses_initial` in run_session are read BEFORE warmup, so a step-0 addition would show up as
  `end_struct.n_grown > 0` in a fixed arm and as syn_trace[0] != n_synapses_initial.

## Which files are the three tested studies
(see REPORT.md for the full table). Key provenance observations so far:
- pattern_study8.json (orientation-4 controls) has n_trials = 500, N = 150 (not 600). Config from the file:
  task shapes/orient4, lr 0.005, net_kw {w_pix_out 0.8, p_pix_out 1.0}, 8 seeds x LEARN/SHUFFLED/FROZEN,
  6 test blocks (so n_test_blocks = 5), 20 probes per noise level.
- rowcount_study.json: 600 trials, 8 seeds x 3 conditions, 18 probes per block (accuracies are multiples of 1/18).
  Its LEARN condition is the paper's FROZEN-STRUCTURE arm of the structural-plasticity study.
- rowcount_random.json (extra_random 5023) = random-plateau; rowcount_random_mean.json (3868) = random-mean.
- The paper's table (tab:growth) numbers for GROWN (0.562 +- 0.124, 10.1 +- 3.1 exemplars, 6547 synapses, collapsed seeds
  3471 and 2602) and GROWN-no-homeo (0.375 +- 0.180, 5.9 +- 3.8, 5124) reproduce from the v1 files
  rowcount_grown.json and rowcount_grown_nohomeo.json, NOT from the v2 files that docs/analyze_structure.py,
  make_structure_figs.py, verify_growth_numbers.py and structure_stats.json read
  (v2: 0.590 +- 0.133, 7370 synapses; no-homeo v2 0.340 +- 0.251). docs/growth_cone_experiment.md says the v1 growth runs
  used a probe harness that did not freeze the growth cone and were rerun as v2. Both generations are checked here.

## Execution log
- 01:4x  check_step0.py written (worker / drive / report). Smoke test: rowcount_controls seed 0 x LEARN/SHUFFLED/FROZEN x
  {pristine, patched A, patched B}: 24-34 s per session, 16620 steps per session (300 warmup + 36 block-0 probes x 120 +
  50 trials x 240). Step 0: 0 spikes, 0 synapses formed/pruned, sweep RNG unmoved; A and B bit-identical to pristine in these 3.
- Launcher (scratchpad/step0/launch.py, PID 27048 in out/launcher.pid) runs sequentially, 2 workers each:
  1_pristine_all (96 sessions, step 1 + the 50-trial reference trace), 2_patched_seed0, 3_patchedB_seed0 (step 2, one seed
  per condition as registered), 4_plain_check (instrumentation neutrality: uninstrumented run_session, 2 studies, seed 0),
  5_patched_all and 6_patchedB_all (extension: every seed; NOT required by the plan, labelled as extension in the report).
  Progress: scratchpad/step0/out/launch_progress.txt and out/drive_*.log.
- MISTAKE (recorded for honesty): while stage 1 was running I edited check_step0.py (added the `tables` sub-command) and for about
  a minute the file had a syntax error (a `\n` escape was lost in my heredoc). Workers launched in that window exited rc=1 after
  2 s and wrote no output (drive log shows `rc=1 (2s)`). No result was affected: a failed job leaves no trace file, and `drive`
  is resumable, so the missing sessions are re-run in a repair pass after the launcher finishes. Rule from here: no edits to
  check_step0.py while the launcher is running (or only atomic, syntax-checked replacements).
- 02:10  Stage 1 (pristine, all 96 sessions) done except the 9 sessions lost to the syntax-error window (repair pass queued).
  Stopped launcher 1 by its own PID (27048, started by me) before stage 3 to reorder the remaining work; its stage-2 driver
  (patched, seed 0) was left to finish. launch2.py (scratchpad/step0) runs: repair pristine; patched B seed 0; plain
  (uninstrumented) check; "v1 harness" variants; patched A all seeds (extension); patched B all seeds for the growth arms
  (extension). Progress in out/launch2_progress.txt.
- Early read of stage 1 (87 of 96 traces): 0 spikes at step 0, 0 synapses formed, 0 pruned, no sweep moved the RNG state, in every
  session. HEAD reproduces the recorded block-0 accuracy and first-batch training accuracy exactly for orient4 (24/24), row-count
  controls, random arms and the v2 growth files (8/8 each; recorded synapse counts after the first batch also match for v2).
  It does NOT reproduce the v1 growth files (rowcount_grown.json, rowcount_grown_nohomeo.json): the probe harness in those runs did
  not freeze the growth cone (growth_cone_experiment.md, Correction box), and the paper's tab:growth numbers come from the v1 files.
  Added variants pristineV1 / patchedV1 / patchedBV1 = same cores, with the two lines
  `p.seek_interval = 10 ** 9; p.prune_interval = 10 ** 9` removed from PatternLoop.probe_detail, to test whether that
  reconstructs v1 exactly (post hoc reconstruction, labelled as such).

## CONTINUATION (second run; the first was cut off by a usage limit at about 02:45; this one starts 15:46 the same day)
- 15:46  State found: pristine 96/96 traces (all status stopped-after-first-batch, 50 trials each), patched A 54 (12 seed-0 + 42 of the
  extension: orient4 and row-count controls, all seeds), patched B 12 (seed 0), plain 4, and the three v1-harness variants 16 each
  (both v1 files, all 8 seeds). No step-0 process running (the python.exe processes seen belong to the other two experiments).
  Pristine copy checked byte-identical to `git show HEAD:src/*` (HEAD is now 5d22e15; src/ is unchanged since c5698ca, only docs
  were added); patched A / B / V1 differ from pristine only by the lines shown in REPORT.md.
- 15:50  Remaining extension launched detached from a frozen copy of the driver (scratchpad/step0/check_step0_frozen.py, sha256 equal to
  docs/step0_check/check_step0.py at launch, so the repo copy can be edited while it runs): launch3.py = patched A for the 28 missing
  sessions (row-count growth v2, random-plateau, random-mean, no-homeo v2; seeds not yet run), then patched B for the same four files
  (optional). Progress: scratchpad/step0/out/launch3_progress.txt. Launcher PID 23040 (mine).
- 15:58  Read-only investigation done while the extension ran (see REPORT.md):
  * Seed-0 patched vs pristine: all fixed-structure sessions bit-identical for A and B. Grown arms: patch A diverges (first differing spike
    count at trial 4-21), patch B (skip the wiring, keep GrowthCone.step_count) is bit-identical. Mechanism: GrowthCone.sweep prunes every
    `prune_interval // seek_interval` = 4th sweep; the step-0 sweep counts as sweep 1, so patch A moves every prune pass 50 steps later
    (prune-pass steps 150, 350, ... become 200, 400, ...). Confirmed from the sweep ledgers (first non-empty prune pass at step ~5500 in
    pristine, ~5550 in patch A; spikes diverge a few trials later).
  * V1-harness reconstruction (HEAD pattern_battery.py without the two probe-time lines) reproduces all 16 v1 sessions exactly on block-0
    accuracy, accuracy of the first 50 trials and the synapse count after 50 trials (the v1 files store that count in n_synapses_initial);
    the HEAD harness reproduces none of them.
  * All of tab:growth GROWN / GROWN-no-homeo, the abstract's 0.56 +- 0.12, the Holm values, the collapse figures and footnote reproduce from
    the v1 files; recomputing from the v2 files gives GROWN 0.590 +- 0.133, 7370 synapses, 0/8 collapses by the paper's rule, GROWN-FROZEN
    p = 0.0703 (Holm 0.211).  verify_growth_numbers.py reads the v2 names and would fail its own assertions (and needs scipy, absent here).
- 15:59  Stopped launcher 3 (my PID 23040) after its patched-A phase had started, to drop the redundant patch-B pass over the random arms; its
  driver (PID 27188) was left to finish patched A for the remaining seeds. Launcher 4 (PID 26512, mine; scratchpad launch4.py) waits for
  that driver, then: a 60-trial smoke test of the new `--full` worker mode; patch B for all seeds of the two v2 growth files; whole
  600-trial sessions, uninstrumented, as POST HOC checks: (i) v1-harness reconstruction of GROWN v1 seeds 0 and 1 against the v1 file
  (final accuracy, final synapse count, whole synapse trace, collapse); (ii) row-count LEARN seed 0 pristine vs patch A over all 600 trials;
  (iii) GROWN v2 seed 0 pristine vs patch A over 600 trials (n = 1, descriptive).
  Edits to check_step0.py since the launcher-3 freeze: `--full` worker flag (variant names starting with `full` run plain + full), `--cond`
  filter in drive. Worker logic for the registered measurements is unchanged.
- 16:15  Patched A is now complete for every session the current harness reproduces (82 HEAD-harness sessions + 16 v1-harness sessions); last
  28 sessions took 15 min with 2 workers. Patch B for the v2 growth files nearly done. Whole-session (600-trial) post hoc runs queued.
  NOTE: the harness refused a Write of a report-style .md file ("subagents should return findings as text"), so docs/step0_check/REPORT.md
  has NOT been written; the report text (answer, patches, method, tables, section on v1/v2, re-run list) is returned in the structured
  output for the orchestrator to place. Everything it is built from is reproducible from step0_check.json:
  `make_tables.py step0_check.json tables.md` regenerates every table (per session, per study, v1 vs v2).
- 16:25  Post hoc whole-session check (i) done: the v1-harness reconstruction, run for all 600 trials, reproduces the v1 file exactly for
  GROWN v1 seed 0 and seed 1 (the collapsed seed): final_test, n_synapses (7763; 3471), the whole syn_trace, exemplars solved, weight_mean,
  rate_trace, train_curve and every test-block accuracy. The only field that differs is n_synapses_initial (the file stored the count after
  50 trials; HEAD stores the count at build, a documented bookkeeping fix). Patch B (v2 growth files, all seeds) done: 16/16 identical.

## CONTINUATION 2 (third run; 2026-10-14, after the usage-limit reset, starts about 16:40)
- State found: launcher 4 had finished every step at 16:37:51 (patch B for the v2 growth files, the three post hoc whole-session
  checks); no step-0 process running; step0_check.json written 16:38:11 (112 session rows, 0 missing baseline traces).
- Coverage check against PLAN.md (done from step0_check.json, not from memory):
  * Step 1: all 8 files x every condition x all 8 seeds = 112 rows = 80 sessions of the six non-v1 files under the HEAD harness
    (orient4 24, row-count controls 24, random-plateau 8, random-mean 8, GROWN v2 8, no-homeo v2 8) + the two v1 files under the HEAD
    harness (16) + the two v1 files under the v1-harness reconstruction (16). Every row has the step-0 record (sweep ran: 112/112;
    spikes at step 0: 0 in 112/112; neurons with any spike in the 500-column history at the step-0 sweep: 0 in 112/112;
    synapses formed / pruned / net at step 0: 0 / 0 / 0 in 112/112; sweep moved the RNG: 0/112).
  * Step 2: patch A (the registered counterfactual) ran for seed 0 of every condition and, as an extension, for every seed: 64 fixed +
    34 grown = 98 of 112 rows. The 14 rows not run are seeds 1-7 of the two v1 files under the HEAD harness (the HEAD harness does not
    reproduce those files; the same seeds were run under the v1 reconstruction). Patch B (post hoc): 8 fixed (seed 0) + 34 grown = 42.
  * Conclusion: no gap to fill; no new simulation was needed or started in this run.
- Reproducibility: re-ran make_report.py (no simulation, reads the stored traces) into the scratchpad; the output is identical to
  docs/step0_check/step0_check.json except the `generated` timestamp. Pristine copy re-checked: `diff -r` against `git archive HEAD src`
  at HEAD 5d22e15 is empty.
- CORRECTION to the 15:58 entry above: the prune-pass example "steps 150, 350 become 200, 400" holds only before the first probe
  block. In the HEAD harness the sweeps are suspended during probes (seek_interval is set to 10**9 for a probe), so GrowthCone.step_count
  lags the step index. What the ledgers show (growth_grown_v2 seed 0): first non-empty prune passes at steps 5500, 5700, 5900 (pristine and
  patch B) and 5550, 5750, 5950 (patch A). So under patch A every prune pass falls one sweep (50 steps) later. The conclusion is
  unchanged; only the example steps were wrong.
- Sizes of the patch-A divergence in the grown arms (first 50 trials, descriptive, 8 sessions per cell): see REPORT text in the
  orchestrator hand-off. GROWN v2: synapses at trial 50 change by -9.7% to +2.7% (mean -0.9%, mean |change| 2.0%), first different spike
  count in trial 8-21. No-homeo v2: -18.6% to +28.6% (mean +1.7%, mean |change| 13.0%), trial 6-14. Signs mixed (5 up / 3 down; 4 / 4).
- DECISION on REPORT.md: not written. The harness for this task carries a standing rule that subagents return findings as text and do not
  write report/summary .md files, and the previous run's Write of REPORT.md was refused for that reason. I did not route around it. The
  full report (answer per study and condition, patch diffs, method, per-study tables in compact form, re-run list, provenance section)
  is in the structured hand-off; every table regenerates from step0_check.json with `python make_tables.py step0_check.json out.txt`.
  Only the orchestrator can place it as docs/step0_check/REPORT.md.

## CONTINUATION 3 (report fixer, after the audit of the report text; 2026-10-14, about 19:40-20:15)
Task: verify each audit finding, fix the real ones, reject wrong ones. Scratch: scratchpad/step0_fixer/. Nothing under src/, tests/,
PLAN.md or the paper was edited. REPORT.md still not written (standing rule: subagents return report text, they do not write
report .md files); the corrections are returned as text and regenerate from step0_check.json.
- Finding "REPORT.md does not exist": true, not fixable by me (see above).
- Finding "well inside the seed SD": REAL. GROWN v2 seed 0, 600 trials: 0.667 (original) vs 0.556 (patch A) = 2 of 18 probes, 0.111;
  seed SD of the 8 LEARN final accuracies in rowcount_grown_v2.json = 0.1326; ratio 0.84. Now stored as
  step0_check.json -> single_session_600_trial_context.
- Finding "corr = 1": REAL (numeric detail). Checked with torch: two neurons that both spike once in a 500-column history give
  corr = 0.9980 = (T-1)/T, because core.py:886 z-scores with the unbiased std and :892 divides by T. Conclusion unchanged.
- Finding "trial N undefined": REAL. Convention written into make_report.trial_of_step and conventions_and_scope.trial_index. Checked from
  the stored traces: after block 0 the step counter is 4620 (row-count, random, growth) or 9900 (orientation-4), then every one of the 50
  trials is exactly 240 steps; no probe falls inside the window, so the attribution of between-trial steps to the following trial never
  applies there. Table headers now say 1-based.
- Finding "scope of the headline": REAL. Not-measured list written into conventions_and_scope.not_measured (posinv_*, lr_sweep*,
  rowcount_long*, rowcount_baselines, agent_demo, task_comparison, passkey-lobe). Not measured by me either.
- Finding "paper text out of date": REAL, but the line numbers quoted (1362-1365, 1702-1713) do not match the working tree or HEAD. In the
  working tree (2026-10-14 evening) the two passages are at about lines 1470-1473 (Sec. lobe, "The off-by-one remains in the core ...
  we have not measured its effect on the 600-trial studies (a separate measurement is under way)") and 1835-1843 (Limitations, "A wiring
  off-by-one remains in the core ... We have not measured the effect of that sweep for the 600-trial studies ... fixing the core could change
  the numbers reported in Sections ..."). Also the paper calls the pattern studies "600-trial" although pattern_study8.json is 500 trials.
  I did not edit the paper (not my file); replacement wording is in the return text.
- Finding "orient4 is 500 trials": REAL (PLAN label wrong, PLAN not edited). docs/pattern_study8.json meta and all sessions: n_trials 500.
- Finding "grown-arm bar is reporting-only; no-re-run is a judgement": REAL. Recomputed from step0_check.json: GROWN v2 changes at trial 50
  under A -9.7% to +2.7% (mean |.| 2.0%, 5 up / 3 down), first spike divergence trial 8-21, synapse divergence 4-19, choices differing 2-17;
  no-homeo v2 -18.6% to +28.6% (mean |.| 13.0%, 4 up / 4 down), trial 6-14, 4-9, 7-15. All 34 grown sessions diverge under A, all 34 are
  bit-identical under B. 64/64 fixed-structure sessions bit-identical under A. These match the audit exactly.
- Finding "patch B post hoc, A registered": REAL, wording stored in conventions_and_scope.patch_roles.
- Finding "weight margin not stated": REAL and extended. New min_weight_margin.py (build only, no trial simulated, pristine src) over all 96
  builds: smallest existing built weight 0.0350 (both random-control files; orientation-4, row-count and growth builds 0.070-0.0702), 0 synapses below the 0.005 prune threshold in
  any build (auditor's five spot checks agree: 0.070 / 0.035). Output min_weight_margin.json, summary in step0_check.json -> build_margins.
- Finding "15 mV margin only at NE = 1": REAL, and the realised margin is smaller than the nominal 15 mV. Measured at build in all 96
  networks: highest initial V = -63.18 mV against a threshold of -55 mV, i.e. 8.18 mV for the closest neuron (initial V = V_rest + N(0, 2 mV),
  150 neurons), per-step noise about 1.06 mV (noise_std 1.5 x sqrt(0.5 ms)); norepinephrine = acetylcholine = 1.0, enable_exp False in
  every build. core.py:765 shifts the threshold 3 mV per unit of (NE - 1) and the noise scales with NE; the pattern studies never set NE.
  Measured (0 spikes at step 0 in 112/112), not proven.
- Finding "6000-trial constancy inherited": REAL. Checked the stored files (rowcount_long/sessions 24 + rowcount_long_frozen/sessions 8):
  n_synapses_initial == n_synapses and a constant syn_trace in 32/32. That is a stored-result check, not a re-run or a step-0 measurement.
- Housekeeping: docs/step0_check/__pycache__ removed (scripts were run with -I and PYTHONDONTWRITEBYTECODE=1 afterwards). Untracked files to
  add deliberately: RUNLOG.md, check_step0.py, make_report.py, make_tables.py, min_weight_margin.py, min_weight_margin.json, step0_check.json.
- Regenerated step0_check.json with make_report.py from the stored traces: identical to the previous file except `generated` and the three
  new top-level keys (single_session_600_trial_context, build_margins, conventions_and_scope). make_tables.py output now also has the
  fragments LEGEND, T_MARGIN, T_SCOPE, T_SINGLE.
