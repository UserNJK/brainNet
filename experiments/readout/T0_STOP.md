# T0 sanity check: stopped

Run on 2026-11-24 with 8 seeds, 600 training trials, N 150, CPU and 8 workers. The numbers come
from `fit.py T0`, which writes `results.csv` and `stats.json`. The diagnostic below comes from
`diag_t0_E.py` and is **post hoc**. T1 and T2 have **not** been run.

## What `CRITERIA.md` says, applied as written

The T0 sanity check fails on condition E, and the criteria say to stop and report.

| condition | mean ± SD (8 seeds) | per seed | T0 bar | passes |
|---|---|---|---|---|
| A, pixels | 1.000 ± 0.000 | all 1.00 | mean ≥ 0.95, no seed < 0.90 | yes |
| B, trained readout | 1.000 ± 0.000 | all 1.00 | same | yes |
| C, untrained readout | 1.000 ± 0.000 | all 1.00 | same | yes |
| **E, shuffled labels** | **0.621 ± 0.332** | 0.00 1.00 0.65 0.65 0.70 0.95 0.28 0.73 | mean within 0.5 ± 0.05 | **no** |
| D, native decision | 0.479 ± 0.064 | 0.48 0.37 0.57 0.52 0.48 0.47 0.42 0.53 | reported only | — |

The integrity checks pass:
- in all 8 seeds the untrained network equals the trial-0 network (identical `W` and mask);
- nothing changed the untrained network during recording.

## Why E fails (post hoc; nothing here was pre-registered)

**It is not leakage. A single label shuffle on a task with two distinct inputs is effectively a
coin flip.**

- **Every seed fits a single cluster rule.**
  - The 60 training trials fall into two tight clusters, black and white.
  - After one permutation, the readout can only learn "black → whichever label the
    shuffle gave the black trials most often".
  - Each test cluster is therefore scored almost all right or almost all wrong.
- **The two extreme seeds show this directly.**
  - Seed 0: the shuffle gave the black trials 18 class-1 and 12 class-0 labels (the white trials
    the reverse). E = 0.00.
  - Seed 1: the mirror image. E = 1.00.
  - Seeds with a 15/15 tie land between those extremes.
- **Averaged over 25 permutations per seed, E is near chance.**
  - Seeds 0–6: 0.475–0.527.
  - Seed 7: 0.676 (SD 0.30, so SE ≈ 0.06).
  - Pooled over all 200 fits: 0.517.
- **The same problem will recur on T1.** XOR has only 4 distinct patterns, so E on a single
  shuffle per seed will again be all-or-nothing per pattern. T2 has 36 training exemplars, so it
  should be much less affected.

## D on T0 (anticipated in PLAN decision 1)

- **Black trials.** Silent on 23–27 of the 30 black test trials per seed, so black accuracy is
  0.00–0.20.
- **White trials.** Correct 0.63–1.00.
- **Untrained network, for reference.** D_untrained is 0.269 ± 0.092. Its white trials go to the
  wrong group in most seeds.
- **What this means.** D on T0 reflects the encoder giving a black pixel no input. It does not
  reflect the rule. As registered, D does not trigger the stop.
- **The mechanical verdict on T0 is meaningless here.** It returns "RULE": B − D = +0.521 ± 0.064,
  8 of 8 seeds. That only restates the same silent-trial fact, and it is in any case not
  interpretable while E fails.

## What I need from you

The criteria cannot be changed after results are seen. Whether and how to amend E is your
decision. Any amendment would be recorded as a dated, post-T0 amendment, and T1 and T2 would
not be run until it is committed. The options are in the chat.
