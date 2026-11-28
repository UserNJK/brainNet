# Changelog

All notable changes to `bioneuron` are listed here. Versions follow
[semantic versioning](https://semver.org/).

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
