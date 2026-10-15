# RUNLOG: sparse (k-winners) input code, passkey lobe

Runner log, appended as the work goes. A successor can resume from the last entry. Registered
documents: `PLAN.md` and `PLAN_ADDENDUM.md` (neither edited). Python
`D:/Projects/itsAlive/env/python.exe`, `PYTHONIOENCODING=utf-8`, run from
`D:/Projects/itsAlive/ohToBeAlive`, GPU engine, one run at a time.

## 0. State found at start (2026-10-14 20:14 IST)

Predecessor runs: none. `docs/passkey/sparse/` held only `PLAN.md`, `PLAN_ADDENDUM.md`,
`measure_fi.py` and `fI_curve.json`; no `screen_k*`, `silence_k*` or `filler_k*` directory existed.
So nothing was kept from earlier measurements; Phase A starts from the first run.

Code under test (uncommitted working tree on `research/passkey-lobe`, HEAD 5d22e158):
sha256 prefixes `src/lobe.py` 92abfce3, `src/lobe_gpu.py` f6772074, `src/run_passkey.py` ea6a4b3f,
`tests/test_lobe_sparse.py` 250081a1, `fI_curve.json` 9955b105. Fixer 2's final report: tests
test_bioneuron 15/15, test_dale 6/6, test_lobe 14/14, test_lobe_gpu 8/8, test_passkey_drive 6/6,
test_lobe_sparse 28/28; dense-code reproduction exact (FROZEN 0.890 / 0.120 / 0.065, npz arrays
identical to `docs/passkey/gate_gpu/t100ms`). I did not edit `src/` or `tests/`.

## 1. Operating point (written before Phase A)

Registered in `PLAN_ADDENDUM.md` item 1; numbers from `fI_curve.json` (`measure_fi.py`: a lone
sensory neuron with the lobe's NeuronParams, noise std 1.5 x sqrt(dt), dt 0.5 ms, constant current,
2 s, seeds 0-4; leak rheobase (V_thresh - V_rest)/tau_m = 0.75).

| quantity | value | f-I rate (2 s mean) | rate in the first 50 ms from rest |
|---|---|---|---|
| background `bias` (unselected neurons) | 0.15 | 1.2 Hz | 0.3 Hz (200 seeds) |
| `sel_bias` | 3.0 | 89.9 Hz at current 3.0 (a selected neuron with v = 0) | 98-100 Hz |
| `gain` | 3.0 | selected neurons: 93-98% at 100-200 Hz for k in {4, 8, 16, 32} on GPT-2 token statistics (PLAN_ADDENDUM item 1) | |
| ping amplitude 1 | 0.8 | 19.5 Hz (nominal 20) | 20.4 Hz |
| ping amplitude 2 | 1.65 | 50.1 Hz (nominal 50) | 54.0 Hz |
| ping amplitude 3 | 3.3 | about 100 Hz (nominal 100; 105.1 Hz at the 3.5 grid point) | 108.1 Hz |

The fine grid (0 to 3 in steps of 0.05) was added after the coarse registered grid (0.5 steps) was
seen, and the operating point was read off it; PLAN_ADDENDUM item 1 registers that choice. Post hoc
in the sense of ordering, registered before any gate run. A 50 ms ping sees a higher onset rate than the
2 s mean (last column), so the realised ping rates differ a little from the 20/50/100 Hz labels.

Reservoir: FROZEN `weight_scale` calibrated to a 3 Hz mean reservoir write rate (`--target-hz 3`,
600 ms calibration windows); STP_RES takes FROZEN's `weight_scale` (`--inherit-weight-scale`,
PLAN_ADDENDUM item 2) and its `rec_scale` is matched to FROZEN's rate with `--calib-scan`
(item 3: interior crossing closest to 1/U = 5 on a log scale). Fixed: GPT-2 small layer 4, 64
channels, one 64-token chunk, 10 keys, 1000 episodes (600/200/200), 200 steps per token (100 ms),
lobe seed 0, 300 reservoir neurons, GPU engine.

Smoke results quoted by the fixer (100 episodes; code-runs-only, not used for any decision):
FROZEN weight_scale 1.1046 at 3.008 Hz; STP_RES inherited 1.1046, rec_scale 7.410 chosen from
crossings 2.865 and 7.410. `write_rate_hz` in gate.json is the mean over the whole 64-token chunk
and is not the 3 Hz calibration target (the calibration window is the first 600 ms).

## 2. Runs

(appended below)

### Phase A (20:15 to 20:23 IST), FROZEN only, 3 Hz target, `screen_k<k>/`

Command per k (run one at a time through `scratchpad/sparse-runner/run_seq.py`, about 2 min each):
`python src/run_passkey.py gate --out docs/passkey/sparse/screen_k<k> --engine gpu --variants FROZEN
--episodes 1000 --token-steps 200 --code kwta --k-active <k> --bias 0.15 --sel-bias 3.0 --gain 3.0
--target-hz 3 --input-ceiling`. All four exited rc=0. The CLI resolved `--calib-scan` and
`--inherit-weight-scale` to ON for the kwta code (printed at the top of each log); neither matters
for FROZEN here, since its weight scale is bracketed by the ends of [0.25, 256] and is bisected.

| k | input-code ceiling (kWTA) | (dense, ref.) | FROZEN weight_scale | calibration-window rate (Hz) | whole-chunk write rate (Hz) | take-up | end of chunk | question read |
|---|---|---|---|---|---|---|---|---|
| 4 | 0.930 | 1.000 | 1.7385 | 2.984 | 2.56 | 0.725 | 0.125 | 0.100 |
| 8 | 1.000 | 1.000 | 1.1121 | 2.991 | 2.35 | 0.800 | 0.080 | 0.090 |
| 16 | 1.000 | 1.000 | 0.6739 | 2.996 | 2.17 | 0.635 | 0.075 | 0.065 |
| 32 | 0.980 | 1.000 | 0.3895 | 3.003 | 2.00 | 0.360 | 0.060 | 0.115 |

Selection, PLAN.md rule applied literally (input-code ceiling >= 0.90 AND FROZEN take-up >= 0.50;
prefer the smaller k; up to two):
- k = 4: ceiling 0.930 >= 0.90, take-up 0.725 >= 0.50, qualifies.
- k = 8: 1.000 and 0.800, qualifies.
- k = 16: 1.000 and 0.635, qualifies (not kept: the two smaller k already fill the two places).
- k = 32: ceiling 0.980 but take-up 0.360 < 0.50, does not qualify.
- Take-up is not below 0.30 for any k, so the 6 Hz repeat is not triggered (3 Hz is used).
- **Kept: k = 4 and k = 8.** No fallback was used. k = 4's ceiling (0.930) clears 0.90 by 0.03,
  about 1.4 SE at 200 test episodes (SE near 0.9 is about 0.018); the rule is applied as written.
Note for the report: Phase A selects k on test-scored probes (PLAN.md has no separate screening
split; PLAN_ADDENDUM item 5). FROZEN take-up never reaches the dense code's 0.89: the sparse code
costs take-up at every k, and the kWTA ceiling itself is 0.93 at k = 4.

### Phase B (launched 20:25 IST), `silence_k4`, `filler_k4`, `silence_k8`, `filler_k8`

Sequential driver `scratchpad/sparse-runner/run_seq.py jobsB.json` (PID 2748; stdout in
`scratchpad/sparse-runner/driverB.out`). Each run: `gate --engine gpu --variants FROZEN,STP_RES
--episodes 1000 --token-steps 200 --code kwta --k-active <k> --bias 0.15 --sel-bias 3.0 --gain 3.0
--target-hz 3 --inherit-weight-scale --calib-scan --u-offsets 0,1,2,3,4,6,8,12,16 --decay-offsets
0,1,2,3,4,6,8,12,16 --hidden-probe --ping-amps 0.8,1.65,3.3 --ping-ms 50 --input-ceiling`;
SILENCE adds `--drive-mode oracle --oracle-from last_digit --quiet 0`. Logs `docs/passkey/sparse/<run>.log`.

## Phase B outcome, calibration fallback and post hoc rerun (orchestrator, 2026-10-15)

- All four Phase B runs completed (silence_k4, filler_k4, silence_k8, filler_k8); numbers in table.md.
- k = 4 STP_RES calibration: none of the nine scan points crossed FROZEN's 2.984 Hz (minimum 2.994 Hz at
  rec_scale 3.36), so the code used its no-crossing fallback, the closer end of the range: rec_scale 0.25 at
  3.318 Hz. PLAN_ADDENDUM item 3 does not cover the no-crossing case. k = 8: crossings at 2.909 and 8.470,
  8.470 chosen (closer to 5 on a log scale).
- POST HOC, after seeing the registered k = 4 runs: reran k = 4 with --fixed-scale STP_RES=3.36 (whole-chunk
  rate then matched to FROZEN's) in both conditions, outputs in posthoc/. H1 probe 0.325 (SILENCE).
- REPORT.md written by the orchestrator (the runner agent was cut off by a usage limit before writing it);
  an independent audit's corrections applied the same day.
