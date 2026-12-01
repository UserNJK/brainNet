# Experiments: reproducing the papers

The `bioneuron` package (in `../src/bioneuron/`) is the library. Everything here is
the study code that produced the papers' results. It imports `bioneuron` as an
installed package and is not shipped on PyPI.

## Setup

From the repository root, in a fresh Python 3.10 virtual environment:

```bash
pip install -r experiments/requirements-paper.txt   # the exact versions of the paper runs
pip install -e .                                    # or: pip install bioneuron==1.8.0
```

Run every command below **from the repository root**. The study runners and analysis
scripts keep the paths they had when the papers were written:

- The **analysis and figure scripts** live next to their data in `docs/`. They read the
  stored results and rewrite their outputs in place, so after running one,
  `git diff docs/` shows any difference from the published numbers.
- The **study runners** (`experiments/run_*.py`) write into `docs/` by default too. To
  re-run a study without overwriting the stored results, pass `--out` (a JSON path) or
  `--out-dir` (a directory) pointing somewhere else, written `<scratch>` below.
  With `--out` (and no `--out-dir`), `run_pattern_study.py` also redraws its figures into
  `docs/pattern_figs/`; add `--fig-prefix rerun_` so they do not replace the stored ones.
  `run_agent_demo.py` has no such option and always writes `docs/agent_demo.json`.
- Commands marked *recorded* are copied from the `argv` stored in the result file.
  The others are rebuilt from the settings stored in the result file's `meta` (task,
  N, rate, trials, seeds, conditions, network overrides), with every other option at
  the runner's default.

The pattern-recognition runs are CPU-only and pin one torch thread per worker; a full
study takes hours. The passkey runs need CUDA (`--engine gpu`) and download GPT-2 on
first use.

**Checked on 2026-11-29** (packaging branch, wheel installed, the versions in
`requirements-paper.txt`, CUDA available):

- Every "draw it from the stored results" command below was run except
  `docs/recog/screen.py assemble` and `docs/passkey/clusters/posthoc_cluster_code.py`.
  The outputs match the stored files (text files up to line endings), with four
  known differences:
  - the `pfig*.png` figures were drawn with Matplotlib 3.7.5, so the PNG metadata
    differs; the pixels are identical, except one anti-aliasing level in 0.6% of
    `pfig4`'s pixels;
  - `make_rowcount_baselines.py` fills in the linear bounds when scipy is installed;
  - `analyze_controls.py` now also writes two association-baseline fields that the
    stored `control_stats.json` and `rowcount_stats.json` predate (every stored number
    matches);
  - `make_gate_table.py` lists every gate run present, including runs added after the
    stored table was written.
- `figures/make_figures.py` was run in full and reproduces `figures/fig1`–`fig7`
  byte for byte. `measure_fi.py` reproduces `fI_curve.json` apart from its wall time.
- Short versions (a few trials, output to scratch) of `run_pattern_study.py` (legacy and
  balanced blocks), `run_lr_sweep.py` (plain and `--isolate`), `run_agent_demo.py`,
  `run_passkey.py gate --engine gpu` and `reproduce.py --quick` all start and finish.

| File here | What it is |
|---|---|
| `run_pattern_study.py` | multi-seed study runner (seeds x conditions, resumable with `--out-dir`); `--engine gpu --batch B` runs B sessions at a time as one batched GPU simulation (`bioneuron.pattern_gpu`), `--grow` included; `--degree-mode floor` selects the out-degree floor. The GPU engine is repeatable, but it is not the CPU runner's numbers (different noise generator), and every published number above comes from the CPU runner |
| `bench_pattern_gpu.py` | throughput of the CPU runner (N workers) vs the batched GPU engine (batch sizes) |
| `run_lr_sweep.py` | consolidation-rate and credit-isolation sweeps |
| `run_agent_demo.py` | the two-agent demonstration |
| `run_desire_study.py` | desire battery study (Desire Study report) |
| `agents.py` | agent layer: task specification, preflight, calibration |
| `lobe.py`, `lobe_gpu.py`, `run_passkey.py` | spiking memory lobe for a frozen GPT-2, and the passkey task |
| `demo.ipynb` | walkthrough notebook |
| `readout/`, `output_stage/`, `credit_gating/`, `gating_exploration/`, `epsilon_greedy/`, `chosen_fires/`, `flybrain/` | later (November 2026) studies, each with its own `PLAN.md` / `CRITERIA.md` and tests (`pytest experiments/<study>`) |

---

## Paper: *BrainNet: Biophysically Detailed Spiking Neurons and a Calibrated Account of Local Learning*

Source `docs/bioneuron_pattern_arxiv.tex`; figures in `docs/pattern_figs/`.

| Table / figure | Draw it from the stored results | Re-run the study behind it |
|---|---|---|
| Table I, orientation-4 templates | `python -c "from bioneuron import pattern_battery as pb; print(pb.task_def('shapes').exemplars)"` | (a task definition; nothing to run) |
| Table II and Fig. 1 (`pfig6_tasks`), tasks and baselines; Fig. 4 (`pfig7_posinv`), position-invariant task | `python docs/make_posinv_figs.py` (also writes `docs/task_comparison.json`) | position-invariant arms: `python experiments/run_pattern_study.py --task posinv --N 200 --lr 0.005 --trials 600 --plan LEARN:3,SHUFFLED:1,FROZEN:1 --posinv-net '{"p_pix_res":0.5,"w_ff":0.4}' --arm full --out <scratch>/posinv_full.json`, and the same with `--posinv-net '{"p_pix_out":0.0,"p_pix_res":0.5,"w_ff":0.4,"w_res_out":1.0}' --k-res-out 30 --arm reservoir-only --out <scratch>/posinv_resonly.json` |
| Fig. 2 (`pfig2_gain`), readout gain and inhibition regimes | `python docs/make_pattern_figs.py` | (reads `docs/pattern_pilot.json`) |
| Table III, orientation-4 controls | `python docs/analyze_controls.py --json pattern_study8.json` (writes `docs/control_stats.json`) | `python experiments/run_pattern_study.py --task shapes --N 150 --lr 0.005 --trials 500 --seeds 8 --out <scratch>/pattern_study8.json` |
| Table IV, row-count | `python docs/analyze_controls.py --json rowcount_study.json` (writes `docs/control_stats.json`; the stored copy is `docs/rowcount_stats.json`), then `python docs/make_rowcount_baselines.py` | `python experiments/run_pattern_study.py --task rowcount --N 150 --lr 0.005 --trials 600 --seeds 8 --out <scratch>/rowcount_study.json` |
| Table V and Fig. 3 (`longrun_trajectory`), 6000-trial row-count | `python docs/rowcount_long/make_report_figs.py` (writes `docs/rowcount_long/figs/report_trajectory.png`; `docs/pattern_figs/longrun_trajectory.png` is a copy) | *recorded:* `python experiments/run_pattern_study.py --task rowcount --N 150 --lr 0.005 --trials 6000 --plan LEARN:8,SHUFFLED:8,HOMEO:8 --block-mode balanced --block-every 200 --block-reps 4 --exemplar-reps 10 --workers 4 --out-dir <scratch>/rowcount_long --resume`; FROZEN arm: the same with `--trials 600 --plan FROZEN:8 --out-dir <scratch>/rowcount_long_frozen` |
| Table VI, recognition-task screen | `python docs/recog/screen.py assemble`, then `python docs/recog/screen_tables.py` | `python docs/recog/screen.py criteria`, then `python docs/recog/screen.py run --workers 4` |
| Table VII and Fig. 5 (`fig_recog_hv4`), hv4 study | `python docs/recog/analyze.py`, then `python docs/recog/make_figs.py` (writes `docs/recog/fig_recog.png`; `docs/pattern_figs/fig_recog_hv4.png` is a copy) | *recorded:* `python experiments/run_pattern_study.py --task hv4 --N 200 --lr 0.005 --trials 600 --block-mode balanced --block-every 120 --block-reps 10 --exemplar-reps 20 --posinv-net '{"p_pix_res":0.5,"w_ff":0.6}' --arm full --plan LEARN:8,SHUFFLED:8,FROZEN:8 --workers 4 --out-dir <scratch>/recog_study --resume` |
| Table VIII and Fig. 6 (`pfig8_isolation`), credit isolation | `python docs/make_isolation_fig.py` | `python experiments/run_lr_sweep.py --task shapes --N 150 --trials 500 --seeds 2 --out <scratch>/lr_sweep_shapes.json`; isolated: add `--isolate --lrs 0.08,0.02,0.005` (`lr_sweep_shapes_isolated.json`); magnitude-matched: `--isolate --lrs 0.13` (`lr_sweep_shapes_iso013.json`) |
| Table IX and Fig. 7 (`figS1_synapses`), structural plasticity | `python docs/analyze_structure.py` (writes `docs/structure_stats.json`), `python docs/make_structure_figs.py`, and `python docs/verify_growth_numbers.py` to check the numbers quoted in the text | each arm: `python experiments/run_pattern_study.py --task rowcount --N 150 --lr 0.005 --trials 600 --plan LEARN:8` plus `--grow --arm grown-v2` / `--grow --no-homeo --arm grown-nohomeo-v2` / `--extra-random 5023 --arm random-plateau` / `--extra-random 3868 --arm random-mean`, each with its own `--out <scratch>/<name>.json`; the FROZEN and LEARN references are `docs/rowcount_study.json` |
| Table X, the two agents | (stored in `docs/agent_demo.json`) | `python experiments/run_agent_demo.py` (overwrites `docs/agent_demo.json`) |
| Table XI, experiment inventory | `python docs/make_paper_summary.py` (writes `docs/paper_summary.json`; covers the earlier studies only, see the paper) | (the rows above) |
| Consolidation-rate sweep (`docs/lr_sweep.json`) | `python docs/make_lr_figs.py` | `python experiments/run_lr_sweep.py --out <scratch>/lr_sweep.json` (random task, N=200) |
| Step-0 check (Section XV) | `python docs/step0_check/make_tables.py docs/step0_check/step0_check.json` | `docs/step0_check/check_step0.py` takes `--src` = a pristine copy of the source it checks (`git archive <commit> src`); it imports that copy, not the installed package, on purpose |

---

## Paper: *A Spiking Memory Lobe for a Frozen Transformer*

Source `docs/bioneuron_lobe_arxiv.tex`; results in `docs/passkey/`. The exact command of
every gate run is in the `provenance.argv` field of its `gate.json`. A typical one
(*recorded*, `docs/passkey/gate_gpu/t100ms`):

```bash
python experiments/run_passkey.py gate --engine gpu --episodes 1000 --variants FROZEN,STP --token-steps 200 --n-res 300 --out <scratch>/t100ms
```

| Table / figure | Draw it from the stored results | Runs behind it |
|---|---|---|
| Gate table and Fig. `fig_lobe_gate` | `python docs/passkey/make_gate_table.py`; `python docs/passkey/gate_gpu/make_gate_figs.py` (writes `fig_gate.png`) | `docs/passkey/gate_gpu*/t*ms/gate.json` |
| Quieter-input table | `python docs/passkey/gate_gpu_quiet/make_table.py` | `docs/passkey/gate_gpu_quiet/*/gate.json` |
| Sparse-code table and Fig. `fig_lobe_sparse` | `python docs/passkey/sparse/make_table.py`; `python docs/passkey/sparse/make_figs.py` (writes `docs/passkey/sparse/fig_sparse.png`; `docs/pattern_figs/fig_lobe_sparse.png` is a copy); f-I curve: `python docs/passkey/sparse/measure_fi.py` | `docs/passkey/sparse/*/gate.json`, `docs/passkey/sparse/posthoc/*/gate.json` |
| Clustered-lobe table and Fig. `fig_lobe_clusters` | `python docs/passkey/clusters/phase_a.py`; `python docs/passkey/clusters/phase_b.py`; `python docs/passkey/clusters/make_figs.py` (writes `docs/passkey/clusters/fig_clusters.png`; `docs/pattern_figs/fig_lobe_clusters.png` is a copy); post hoc: `python docs/passkey/clusters/posthoc_cluster_code.py` | `docs/passkey/clusters/*/gate.json` |

---

## Paper: *Building BrainNet: Exploring Local Learning in a Brain-Inspired Spiking Neural Network*

Source `docs/bioneuron_arxiv.tex`; figures in `figures/`.

| Figures | Command |
|---|---|
| all figures (`figures/fig1_architecture.png` ... `fig7_conditioning.png`) and the numbers quoted with them | `python figures/make_figures.py` |
| validation metrics (CV_ISI, Fano factor, branching ratio, gamma peak) | `python reproduce.py` (`--quick` for a short smoke run, `--gpu` to use CUDA) |
