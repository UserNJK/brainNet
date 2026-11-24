# Frozen-network readout test: summary

**Status.** Run 2026-11-24/25 on branch `readout-test`.
- The design is in `PLAN.md` (approved as drafted).
- The criteria are in `CRITERIA.md`, committed before any run.
- `CRITERIA_AMENDMENT.md` (condition E) was made after the T0 results and before T1 or T2 were run.

**Sources.** Every number below comes from `results.csv` and `stats.json` (written by `fit.py`),
from `runtime.csv`, or from `diag_per_pattern_T1.txt`. The figure is `fig_readout.png`.

**Conventions.**
- Anything not in `CRITERIA.md` is labelled **post hoc**.
- ± is the sample SD across 8 seeds (ddof = 1).

## Answer up front

On both tasks the rule fails to learn, the frozen network's spike counts contain the class
information, and a linear readout recovers it. By the registered criteria the **learning rule,
not the representation, is the limit**, on both XOR (T1) and row-count (T2).

**XOR (T1)**
- A linear readout of the pixels is at chance (A = 0.500).
- A readout of the trained network reaches B = 0.786 ± 0.155.
- The rule's own output is D = 0.412 ± 0.046.
- B − D = +0.374 ± 0.150, with B above D in 8 of 8 seeds.
- The untrained network is already as readable: C = 0.836 ± 0.031, so C ≈ B. Learning added
  nothing a readout can use.

**Row-count (T2)**
- The trained network's readout is near perfect on the held-out exemplars: B = 0.995 ± 0.014.
- The rule's own output is D = 0.639 ± 0.043.
- B − D = +0.356 ± 0.043, 8 of 8 seeds.
- Here learning *did* improve the representation: C = 0.796 ± 0.035, and C − B = −0.199 ± 0.038.
  The rule's plateau therefore sits well below what the network it trained represents.

**Two qualifications** (details below):
1. **The XOR margin partly depends on the silent "00" pattern.** On the three patterns that
   drive the network, B − D shrinks to +0.281 ± 0.148 (post hoc), just under the registered
   2 × SD bar.
2. **D is the trained motor-group winner-take-all decode.** So "the rule" here means the
   three-factor rule *together with* the readout it trains. This test cannot separate those
   two.

## Results (mean ± SD over seeds 0–7; chance 0.5 / 0.5 / 0.333)

| condition | T0 sanity | T1 XOR | T2 row-count |
|---|---|---|---|
| **A** pixels (logistic regression) | 1.000 ± 0.000 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| **B** trained network, frozen | 1.000 ± 0.000 | 0.786 ± 0.155 | 0.995 ± 0.014 |
| **C** untrained network, frozen | 1.000 ± 0.000 | 0.836 ± 0.031 | 0.796 ± 0.035 |
| **D** rule's own decision, same test trials as B | 0.479 ± 0.064 | 0.412 ± 0.046 | 0.639 ± 0.043 |
| **E** B with shuffled training labels (mean of 100 shuffles) | 0.492 ± 0.039 | 0.500 ± 0.003 | 0.333 ± 0.010 |
| *secondary, outside the criteria* | | | |
| A_spk: pixel-neuron spike counts | 1.000 ± 0.000 | 0.500 ± 0.000 | 1.000 ± 0.000 |
| B_res: trained, reservoir neurons only | 1.000 ± 0.000 | 0.784 ± 0.150 | 0.997 ± 0.010 |
| C_res: untrained, reservoir only | 0.998 ± 0.006 | 0.744 ± 0.036 | 0.474 ± 0.031 |
| D_untrained: untrained network's own decision | 0.269 ± 0.092 | 0.390 ± 0.038 | 0.351 ± 0.083 |
| D_paper: final balanced block, as the paper scores it | 0.500 ± 0.067 | 0.336 ± 0.133 | 0.658 ± 0.057 |
| E_single: the original single shuffle | 0.621 ± 0.332 | 0.528 ± 0.058 | 0.338 ± 0.063 |
| silent D test trials per seed | 23–27 of 60 | 20–28 of 120 | 0 of 180 |

Test-set sizes:
- **T0 and T1:** half of 60 presentations per pattern (30 per pattern), an independent noise
  realisation each time.
- **T2:** the paper's 18 held-out exemplars × 10.

![readout](fig_readout.png)

## Verdict per `CRITERIA.md`

**Integrity**
- **T0 sanity:** passes under the amended E. As originally registered it **failed** on E; see
  "Surprises".
- **E valid:** passes on all three tasks. No seed is above chance + 0.15, and every mean is
  within ± 0.05 of chance.
- **Untrained network equals the trial-0 network:** passes in 24 of 24 networks (identical `W`
  and mask).

**Verdicts**

| task | B − D (mean ± SD) | seeds B > D | RULE bar (mean > 2·SD, ≥ 7/8) | REPRESENTATION bar | C − B | C ≈ B | verdict |
|---|---|---|---|---|---|---|---|
| T0 | +0.521 ± 0.064 | 8/8 | met | n/a | 0.000 ± 0.000 | yes | RULE, mechanically. **Not meaningful**: D on T0 is set by silent black trials (see below) |
| **T1** | **+0.374 ± 0.150** | **8/8** | **met** (0.374 > 0.301) | not met (B is not near chance) | +0.050 ± 0.163 | **yes** | **RULE is the limit**; learning did not change the representation in a way the readout can use |
| **T2** | **+0.356 ± 0.043** | **8/8** | **met** | n/a (not XOR) | −0.199 ± 0.038 | **no** | **RULE is the limit**; learning improved the representation (B > C in 8 of 8 seeds), and the rule's own output still lags it |

**Per seed**

| seed | T1 B | T1 C | T1 D | T1 B−D | T2 B | T2 C | T2 D | T2 B−D |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.783 | 0.850 | 0.358 | +0.425 | 0.961 | 0.794 | 0.622 | +0.339 |
| 1 | 0.658 | 0.775 | 0.350 | +0.308 | 1.000 | 0.828 | 0.617 | +0.383 |
| 2 | 0.950 | 0.817 | 0.492 | +0.458 | 1.000 | 0.828 | 0.656 | +0.344 |
| 3 | 0.858 | 0.825 | 0.433 | +0.425 | 1.000 | 0.750 | 0.639 | +0.361 |
| 4 | 0.933 | 0.858 | 0.392 | +0.542 | 1.000 | 0.772 | 0.633 | +0.367 |
| 5 | 0.925 | 0.833 | 0.417 | +0.508 | 1.000 | 0.844 | 0.706 | +0.294 |
| 6 | 0.633 | 0.867 | 0.417 | +0.217 | 1.000 | 0.794 | 0.678 | +0.322 |
| 7 | 0.550 | 0.867 | 0.442 | +0.108 | 1.000 | 0.756 | 0.561 | +0.439 |

## Post hoc observations (not registered; descriptive)

### 1. The XOR margin with the silent pattern removed (`diag_per_pattern.py`)

**The problem.** Under the repo's encoder the "00" pattern gives the network no input. Its
native decision is silent on 67–83% of 00 test trials, which counts as wrong. A readout, by
contrast, can learn "near-silence → class 0".

**Restricted to the three patterns that drive the network** (01, 10, 11):
- B = 0.774 ± 0.164 and D = 0.493 ± 0.053.
- B − D = +0.281 ± 0.148.
- B is above D in 7 of 8 seeds (seed 7 is tied at 0.500).
- That is just under the 2 × SD bar (0.296).

**What this means.**
- The rule's output on driven XOR patterns is at chance.
- The readout is well above chance in 7 of 8 seeds.
- Part of the registered margin, about 0.09 of 0.37, comes from the 00 pattern.

### 2. The untrained network already computes XOR

- **The baseline.** A linear readout of pixels can classify at most 3 of the 4 XOR patterns
  (`linear_bound`).
- **C gets all 4 patterns right in all 8 seeds.** In every seed each pattern's test accuracy is
  ≥ 0.57.
- **So without any learning,** the reservoir and motor population carries a nonlinear feature
  of the two pixels, presumably neurons that respond to the conjunction.
- **Training made the XOR representation less reliable, not more.** B ranges 0.55–0.95 against
  C's 0.78–0.87. B is below C in 4 of 8 seeds, and B misses at least one pattern (≤ 0.5) in
  seeds 1, 6 and 7.
- **On T2 training improved what the reservoir carries.** The reservoir-only readout goes from
  C_res 0.474 to B_res 0.997. A_spk = 1.0 shows that the pixel information is linearly
  sufficient, so the trained reservoir relays it much more faithfully than the untrained one.

### 3. Reproduction check

- **The trained T2 networks reproduce the paper exactly.** D_paper per seed is 0.639, 0.597,
  0.611, 0.667, 0.750, 0.722, 0.681, 0.597 (mean 0.658 ± 0.057). That is the published
  trial-6000 column of `docs/rowcount_long/REPORT.md` §3.2 in every seed, so these are the
  paper's networks.
- **D (0.639) and D_paper (0.658) differ only in the probe set.** D uses 10 reps per held-out
  exemplar in random order. D_paper uses 4 reps, class-interleaved.

## Surprises and bugs

1. **The T0 stop: condition E as registered could not work on few-input tasks.**
   - **What happened.** With a single label shuffle per seed, T0's E was 0.621 ± 0.332, with
     seeds at 0.00 and 1.00, and failed the sanity bar. Work stopped (`T0_STOP.md`).
   - **Cause.** With two distinct inputs, one permutation decides each input cluster's label all
     at once. It is not leakage.
   - **Fix.** At your instruction, E was amended to the mean of 100 shuffles
     (`CRITERIA_AMENDMENT.md`). The amendment was made after the T0 results and before T1 and T2
     were run.
   - **Effect.** Under the amended E, T0 passes. `E_single` is still reported.
2. **Black input means no input.**
   - **Where it bites.** On T0 black and XOR 00 the native decision is mostly silent. This
     depresses D for reasons that belong to the encoder, not to the rule. It was anticipated in
     PLAN decision 1.
   - **T0.** The mechanical "RULE" verdict there carries no information.
   - **T1.** See post hoc observation 1.
3. **Presentation order.**
   - **The issue.** Probes run back to back, so residual activity carries over. The repo's
     class-interleaved order would make the previous XOR pattern a deterministic function of the
     current class (00, 01, 11, 10, repeat).
   - **Fix.** Recording uses a fixed random order instead, the same for every seed and
     condition. This was decided in code before any run.
   - **Check.** The unit test confirms that consecutive classes agree about 50% of the time.
4. **Pixel neurons are excluded from B, C and E** (PLAN §3). With them included, B on T2 would
   equal A by construction.
   - B_res (reservoir only) is within 0.003 of B on every task, so including the motor
     neurons does not drive the result.
5. **Different operating points (PLAN decision 2).** T0 and T1 use the repo's nonlinear-task
   wiring (`p_pix_res` 0.5, `w_ff` 0.4); T2 uses the paper's (`p_pix_res` 0.10). T1 and T2 are
   therefore not the same network. Each is compared only against itself across conditions.
6. **XOR's held-out split is over trials, not patterns.** Only 4 patterns exist, so T1 tests
   robustness to spike noise on seen patterns, not generalisation to unseen ones. T2 is a true
   held-out-exemplar test.
7. **Environment side effect.** Installing scikit-learn also installed scipy. With scipy present,
   `pattern_battery.linear_bound` now returns real values instead of −1. Nothing in this test
   uses it.

## Runtime (CPU, 8 worker processes, N = 150)

**Device.** At N = 150 the CPU (364 ms/trial) beat CUDA (1070 ms/trial) in the timing run, so
everything ran on CPU.

**Per seed** (mean wall time; the 8 seeds ran in parallel):

| stage | T0 (600 trials) | T1 (6000) | T2 (6000) |
|---|---|---|---|
| build untrained + warm-up + blocks | 14 s | 27 s | 134 s |
| record untrained | 51 s | 105 s | 288 s |
| train | 576 s | 5480 s | 7167 s |
| record trained | 47 s | 88 s | 229 s |

- **The T2 training wall time is inflated.** It overlapped with the T1 readout fitting.
- **Readout fitting** (all 8 seeds) is dominated by E's 100 shuffles: 195 s (T0), 198 s (T1) and
  716 s (T2) with 8 parallel CV jobs. Every other condition took ≤ 17 s.

## Files

**Design and registration**
- `PLAN.md`
- `CRITERIA.md`
- `CRITERIA_AMENDMENT.md`
- `T0_STOP.md`

**Code**
- `readout.py`: tasks, frozen recording, readouts.
- `run.py`: training and recording driver.
- `fit.py`: produces `results.csv` and `stats.json`.
- `make_fig.py`
- `test_readout.py`: 5 unit checks, all passing.
- `diag_t0_E.py` and `diag_per_pattern.py`: the post hoc diagnostics.

**Data**
- `results.csv`: per task, condition and seed.
- `stats.json`: means, criteria evaluation, integrity checks.
- `runtime.csv`
- `sessions/*.json`: the full trained-session records.
- `features/*.npz`: raw per-trial spike counts. Git-ignored, so present locally only; they can
  be regenerated with `run.py`.
- Logs: `run_T1_T2.log`, `fit_all.log`.
