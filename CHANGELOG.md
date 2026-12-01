# Changelog

All notable changes to `bioneuron` are listed here. Versions follow
[semantic versioning](https://semver.org/).

## Unreleased

### Behaviour change (the next release needs a new version, not a patch)

- **A plain `BrainNet()` no longer grows the way 1.8.0 did.** Its growth cone
  now uses `degree_mode="floor"` with `max_out_degree=50`; 1.8.0 used the
  `legacy_cap` rule. To reproduce 1.8.0 exactly, pass
  `NeuronParams(degree_mode="legacy_cap")`; `tests/test_degree_floor.py`
  checks that rule bit for bit against 1.8.0 reference values. The paper code
  paths already pin `legacy_cap`, and their golden hashes are unchanged.

### Added

- `degree_mode="floor"` (new default): `min_out_degree` (50) is a floor on each
  neuron's outgoing synapses. Every growth sweep tops under-floor neurons back
  up to it first; pruning still removes weak synapses, so a neuron can dip
  below the floor until the next sweep (`floor_protects_pruning=True` stops
  pruning at the floor). `max_out_degree` (default 50) caps out-degree as a
  safety limit against runaway growth; `None` removes it. The value was chosen
  post hoc at N = 150 and is untested at other sizes. On 8 new seeds the capped
  default had no collapses, but its accuracy against `legacy_cap` was -0.069
  [-0.194, +0.050], short of the pre-set bound of -0.05.
  `max_synapses_per_neuron_safety` (1000) is a GPU-memory guard and logs a
  warning when it binds.
- `pattern_gpu`, the batched GPU engine: many `pattern_battery` sessions run
  as one simulation, about 33x the throughput of 8 CPU workers at 64 sessions
  per batch (full 1500-trial sessions). Its CPU mode reproduces `run_session`
  bit for bit. It supports structural plasticity (`grow=True`) in both
  `degree_mode`s: the sweep runs batched between steps on a repacked edge
  list, and CPU mode reproduces grown sessions bit for bit too. GPU runs are
  repeatable but not CPU-identical. `run_pattern_study.py --engine gpu`
  accepts `--grow`.
- `run_session(degree_mode=...)` and `run_pattern_study.py --degree-mode`
  choose the out-degree rule for grown sessions; `legacy_cap` stays the
  default.
- `run_session(max_out_degree=...)` and `run_pattern_study.py --max-out-degree`
  set the floor rule's out-degree cap (`none` for no cap).
- `NeuronParams.floor_topups` (default on) and `floor_protects_pruning`
  (default off) switch the floor rule's two parts. `run_session` and
  `run_pattern_study.py` (`--no-floor-topups`, `--[no-]floor-prune-protect`)
  pass them through.
- `experiments/degree_floor/`: a grown-network study of the two rules on the
  paper's growth setup. The floor rule lowers held-out accuracy against
  `legacy_cap` (-0.145, p_Holm 0.001), and restoring the cap at 50 does not
  recover it. The harm needs both parts of the rule: top-ups add weak synapses
  and protected pruning keeps them. Removing either part brings accuracy back to
  the `legacy_cap` level, so protected pruning is off by default. Uncapped, the
  new default scores -0.038 [-0.108, +0.031] against `legacy_cap`, and 6 of 32
  networks still grow-then-crash; with `max_out_degree=50` it scores 0.647
  with no collapses.
- `degree_mode="legacy_cap"` keeps the published rule (`max_synapses_out` caps
  growth, pruning has no floor). Every paper code path pins it, and parameters
  pickled before this release load as `legacy_cap`.

### Changed

- `ThoughtDetector.detect` searches the co-firing graph's edge list instead of
  an N×N Python list. The assemblies it returns are identical; at N=5000 on
  the GPU a simulation step is 4.5× faster (87 → 19 ms).
- `pattern_battery` defaults to CUDA when it is available, like the other
  modules. The paper runners already pass `device=cpu` explicitly.
- `awareness_battery` records spikes on the device and copies them to the
  host once per run instead of once per step. The recorded spikes are identical.
- README: a "GPU and devices" section with measured CPU-vs-GPU step times and
  when to use each.
- Structure is frozen in floor mode whenever `seek_interval >= 10**9`. This
  includes the step-0 sweep, which `legacy_cap` keeps unchanged.

## 1.8.0

First PyPI release; src layout; experiments moved out of the package.

### Changed

- The library now lives in `src/bioneuron/` (src layout) and uses
  package-relative imports only. Simulation code is unchanged: the golden-hash
  checks in `tests/test_long_run_harness.py` still match.
- Study code moved out of the package into `experiments/`: the agent layer
  (`agents.py`), the GPT-2 memory-lobe / passkey code (`lobe.py`, `lobe_gpu.py`,
  `run_passkey.py`), the study runners (`run_pattern_study.py`, `run_lr_sweep.py`,
  `run_agent_demo.py`, `run_desire_study.py`) and `demo.ipynb`.
  `experiments/README.md` lists the command for each paper table and figure.
- Build backend is hatchling. The version is defined once, in
  `bioneuron/__init__.py`.
- Requires Python 3.10 or newer, `torch>=2.4` and `numpy>=1.24`.
- The `viz` and `transformer` extras are gone: the package itself never uses
  matplotlib or transformers. Paper dependencies are pinned in
  `experiments/requirements-paper.txt`.

### Fixed

- `import bioneuron.awareness_battery` works from an installed package (it used
  a flat `from core import ...` that only worked from inside `src/`).

### Added

- `py.typed` marker.
- Fast tests for imports, seed determinism, each plasticity rule (STDP,
  inhibitory STDP, short-term plasticity, homeostasis, three-factor reward) and
  the routing baseline. Long tests are marked `slow` and skipped by default.
- GitHub Actions: CI on Python 3.10–3.12 with CPU-only torch, and a release
  workflow that publishes to PyPI with trusted publishing.
- `CITATION.cff` and this changelog.
