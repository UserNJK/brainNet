# Plan: a task between row-count and position-invariant

Registered 2026-10-14, before any code or run. The report must apply the rules below
as written and label anything else post hoc.

## Why

Row-count rules out private-pixel routing but a fixed per-pixel association vote
solves it (1.000), so what the rule learned there is association. The
position-invariant task (horizontal vs vertical 3-pixel lines on a 3×3 sheet) needs
a nonlinearity, and the rule does not learn it; the frozen reservoir separates its
classes only thinly (nearest-class-mean 0.687 against exactly 0.507 for any linear
map of the pixels; exemplar SNR < 1). A recognition claim needs a task whose
per-pixel association baseline is at chance while a readout of pixel pairs solves
it, and where the reservoir's representation is clearly usable.

## Candidates (screened; nothing trained)

- **C0 `posinv`** (reference, existing): 3×3, horizontal vs vertical lines of 3.
- **C1 `hv4`**: 4×4, horizontal vs vertical lines of 4 (4 exemplars per class;
  6 within-line pixel pairs per stimulus, against 3 in C0).
- **C2 `adjpair3`**: 3×3 torus, two active pixels adjacent horizontally (class 0) or
  vertically (class 1), with wraparound; 9 exemplars per class.
- **C3 `adjpair4`**: the same on a 4×4 torus; 16 per class.
- One further candidate may be added if it is justified in the report.

Each candidate is screened in both input architectures already used for the
position-invariant task (direct pixel→motor plus reservoir, and reservoir-only) and on
a small grid of pixel→reservoir input (`p_pix_res`, `w_ff`) around `POSINV_NET`.

## Screening criteria (all must hold)

1. Routing baseline ≤ chance + 0.05.
2. Graded per-pixel association vote and naive Bayes ≤ chance + 0.05 (clean).
3. Not linearly separable: the linear bound (`linear_bound`) solves fewer than all exemplars.
4. Pairwise-product readout (`nonlinear_ceiling`) ≥ 0.99 clean.

Among (task, architecture, input) configurations that meet 1–4, choose the one with
the highest frozen-reservoir nearest-class-mean accuracy (50 presentations per
exemplar, as in `docs/posinv_feasibility.json`); tie-break on exemplar SNR. Also
report an offline linear readout of the reservoir counts and how many exemplars it solves.

**Feasibility bar**: NCM ≥ 0.75 and exemplar SNR ≥ 1. The study runs on the chosen
configuration either way; if it misses the bar the report says the representation,
not the learning rule, is the first suspect.

## Study

Eight paired seeds; LEARN, SHUFFLED, FROZEN; η = 0.005; 600 trials (as the
position-invariant study); training and test on the clean exemplars (a held-out
split cannot be generalised to by a pair-conjunction learner, so none is used);
balanced test blocks if the harness offers them.

- **Endpoint**: clean accuracy in the final test block.
- **Secondary**: the mean of the last two blocks, and exemplars solved out of the total.
- **Tests**: LEARN − SHUFFLED and LEARN − FROZEN, exact sign-flip over eight seeds,
  Holm over the two.

## Bars

- **Learned**: both contrasts positive with p_Holm < 0.05.
- **Beyond a linear readout of pixels**: LEARN's mean endpoint accuracy exceeds the
  task's linear bound (fraction of exemplars a linear pixel readout can classify) and
  LEARN solves more exemplars than that bound in at least 7 of 8 seeds.

Only both together support a recognition (feature-combination) claim. "Learned" alone
on a task meeting criteria 1–4 is still evidence of nonlinear computation only if the
linear bar holds too; otherwise it is reported as partial learning below the linear bound.
