# Chosen-fires test: summary

**Status (2026-11-28).** Complete. T2, seeds 0–7, ε = 0.1, window drive +2.
24 runs, 15:22–18:11 (wall time 10 167 s). Post hoc replay of G7 and G8, 20:40–22:37.

**Registration.**
- You approved `PLAN.md` as drafted. Its §9 lists the ten design choices.
- The criteria are in `CRITERIA.md`, committed (`627e2f5`) before any training run.
- The analysis scripts (`fit.py`, `make_figs.py`, `tables.py`) were committed (`46ed39d`)
  before any result existed.

**Sources.** Every number comes from these files:
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `window.csv`;
- `tables.py`, which prints the tables from `stats.json` and `runs/*.json`;
- the post hoc `posthoc.py` → `posthoc.json` (written after the results; not registered);
- the post hoc replay `posthoc_replay.py` → `posthoc/replay_*` and its analysis
  `posthoc_mechanism.py` → `posthoc/mechanism.json`, `posthoc/mechanism_out.md` (not
  registered).

**Conventions.** Anything not in `CRITERIA.md` is labelled **post hoc**. ± is the sample SD
over seeds 0–7 (ddof = 1). For a contrast it is the SD of the per-seed difference.

## Answer up front

**Making the chosen group fire does not rescue winner-gated learning.**

- **The manipulation worked.** On window trials the chosen group fired 86–97 spikes per window
  in every seed, and its rivals fired 0. In the sham, no motor group fired at all.
- **The control is valid,** so every verdict is interpreted. mean(G9) = 0.329; the highest
  seed is 0.356 (limit 0.483).
- **The firing changed nothing on average.** G7 (chosen group fires) scores
  **0.524 ± 0.141**. G8 (the same window with no firing) scores **0.517 ± 0.103**.
  G7 − G8 = +0.007 ± 0.108, positive in only 3 of 8 seeds.
- G7 is also no better than G5, the ε-greedy test it extends (0.506; G7 − G5 = +0.019 ± 0.109).
- None of the four verdicts is met.

| verdict (registered) | result |
|---|---|
| Firing rescues gating | **not met.** G7 − O1r = +0.122 ± 0.130 (7/8 seeds positive; 2·SD = 0.260). G7 − G9 = +0.195 ± 0.147 (7/8; 2·SD = 0.293). Both have the sign count but neither clears 2·SD |
| The firing is what helps | **not met.** G7 − G8 = +0.007 ± 0.108 (3/8; 2·SD = 0.216) |
| Closes the gap to O3r | **not met.** "Rescues" fails, and \|G7 − O3r\| = 0.324 |
| No collapse (G7) | **not met.** 2 of 8 seeds (G8: 1 of 8; G9: 3 of 8) |

**Dead groups stay dead even when they fire** (descriptive; post hoc counts).
- In the last 1000 training trials, 8 groups across 6 of 8 G7 seeds won fewer than 100
  deterministic decisions. G8 and G5 both have 8 such groups, across 7 of 8 seeds.
- On those dead groups' window trials in G7, the group fired 84–94 spikes per window. That is
  more than twice a trained winner's rate (39.2). Yet four of the eight won 0 times in the last
  1000 trials, and the other four won 1, 1, 1 and 35 times.
- A group that died and later came back (≥ 10% of the wins in a later 1000-trial block)
  happened 2 times in G7, 1 time in G8 and 1 time in G5.

The last test found that an explored dead group barely fires, so the three-factor rule barely
tags its synapses. That cause is now removed. It fires hard and its eligibility rises, but
learning does not improve. **So silence was not the only reason dead groups stay dead.**

**Why (post hoc replay of all 16 G7 and G8 runs, identical to the main runs trial for
trial).** The firing makes each explored choice move a dead group's weights about 3× more
than the sham does. But the dead group is rewarded on only about 37% of those choices, and
each update mostly moves its drive on all three classes together. So the rewarded and
unrewarded choices cancel: the net change over the last 1000 trials is about zero (+0.51 in
G7, −0.23 in G8). The part that would help it win its own class is smaller and also nets to
about zero.
- Meanwhile the gap it would have to close opened early. The dead groups started nearly level
  with their rivals on their own class, and most of the gap opened within about 2000 trials.
  The gap sits in the learned R→M weights.
- So the obstacle is the credit signal, not silence. See *POST HOC: what the firing does to
  the weights*.

## Integrity

| check | result |
|---|---|
| Masking: max \|ΔW\| outside R→M | **0.0** in all 24 runs. R→M changed in every run (smallest max \|ΔW\| on R→M: 0.448) |
| Start network = output-stage O_start | yes, every seed |
| Silent trials | 0 in training, 0 at the endpoint |
| Manipulation, G7 (chosen ≥ 19.6 in ≥ 7/8) | **pass, 8/8.** 86.4–96.6 spikes per window |
| Manipulation, G8 (motor ≤ 1 in every seed) | **pass.** 0.0 in every seed |
| Validity, G9 | **pass.** mean 0.329 (−0.004 from chance); max 0.356 (seed 7). Seeds below chance: 0, 1, 4, 5 |

Manipulation per seed (window trials among training trials 5000–5999):

| seed | G7 window trials | G7 chosen-group spikes / window | G7 rival spikes | G8 window trials | G8 motor spikes / window |
|---|---|---|---|---|---|
| 0 | 66 | 90.7 | 0.0 | 64 | 0.0 |
| 1 | 68 | 90.4 | 0.0 | 71 | 0.0 |
| 2 | 72 | 92.1 | 0.0 | 67 | 0.0 |
| 3 | 62 | 92.4 | 0.0 | 63 | 0.0 |
| 4 | 64 | 94.1 | 0.0 | 75 | 0.0 |
| 5 | 63 | 96.6 | 0.0 | 60 | 0.0 |
| 6 | 75 | 92.2 | 0.0 | 73 | 0.0 |
| 7 | 68 | 86.4 | 0.0 | 69 | 0.0 |

The chosen group fired about 2.3× the target rate (39.2). That was expected: the
pre-measurement gave 87.8 for +2 at trial 0 (`PLAN.md` §2), and the threshold was only a floor.

## Endpoint accuracy (180 held-out trials, deterministic WTA; chance 0.333)

![endpoint](fig_endpoint.png)

| condition | mean ± SD | min | max |
|---|---|---|---|
| **G7** chosen group fires | **0.524 ± 0.141** | 0.333 | 0.783 |
| **G8** sham window | **0.517 ± 0.103** | 0.333 | 0.672 |
| **G9** G7, shuffled labels | **0.329 ± 0.018** | 0.300 | 0.356 |
| G5 gated + ε-greedy (ref.) | 0.506 ± 0.110 | 0.333 | 0.700 |
| G6 G5, shuffled labels (ref.) | 0.328 ± 0.070 | 0.239 | 0.422 |
| G1 gated, deterministic (ref.) | 0.528 ± 0.094 | 0.333 | 0.650 |
| G3 gated + softmax (ref.) | 0.529 ± 0.109 | 0.333 | 0.694 |
| E0 ungated + softmax (ref.) | 0.396 ± 0.048 | 0.333 | 0.478 |
| O1r paper rule (ref.) | 0.403 ± 0.053 | 0.333 | 0.517 |
| O3r local perceptron (ref.) | 0.848 ± 0.073 | 0.711 | 0.933 |
| O_start starting network | 0.382 ± 0.097 | 0.239 | 0.522 |

Per seed:

| seed | O_start | G7 | G8 | G9 | G5 | O1r | G1 | O3r | G7 − O1r | G7 − G9 | G7 − G8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.333 | 0.411 | 0.539 | 0.300 | 0.550 | 0.394 | 0.544 | 0.828 | +0.017 | +0.111 | −0.128 |
| 1 | 0.506 | 0.539 | 0.494 | 0.317 | 0.478 | 0.422 | 0.511 | 0.789 | +0.117 | +0.222 | +0.044 |
| 2 | 0.339 | 0.439 | 0.506 | 0.339 | 0.500 | 0.372 | 0.522 | 0.894 | +0.067 | +0.100 | −0.067 |
| 3 | 0.311 | 0.572 | 0.600 | 0.339 | 0.567 | 0.394 | 0.594 | 0.917 | +0.178 | +0.233 | −0.028 |
| 4 | 0.389 | 0.783 | 0.672 | 0.328 | 0.700 | 0.400 | 0.650 | 0.867 | +0.383 | +0.456 | +0.111 |
| 5 | 0.522 | 0.633 | 0.433 | 0.317 | 0.406 | 0.517 | 0.578 | 0.933 | +0.117 | +0.317 | +0.200 |
| 6 | 0.417 | 0.483 | 0.561 | 0.339 | 0.511 | 0.333 | 0.494 | 0.844 | +0.150 | +0.144 | −0.078 |
| 7 | 0.239 | 0.333 | 0.333 | 0.356 | 0.333 | 0.389 | 0.333 | 0.711 | −0.056 | −0.022 | +0.000 |

- **The firing moves single seeds both ways.** G7 − G8 runs from −0.128 (seed 0) to +0.200
  (seed 5). That is why G7's SD (0.141) is larger than G8's (0.103).
- **Seed 4** gives the best gated score so far (0.783).
- **Seed 7** is stuck in every gated condition. g2 wins 998–1000 of the last 1000 decisions in
  G7, G8 and G5, and all three end at 0.333.
- **The sham is a faithful baseline.** G8 − G5 = +0.012 ± 0.025. Re-presenting the stimulus
  with the motor layer silenced leaves learning almost exactly as in G5.

![curves](fig_curves.png)

The learning curves of G7, G8, G5 and G1 overlap from about trial 800 to the end.

## Verdicts (as registered)

| contrast | mean ± SD | 2·SD | seeds > 0 | passes |
|---|---|---|---|---|
| G7 − O1r | +0.122 ± 0.130 | 0.260 | 7/8 | no |
| G7 − G9 | +0.195 ± 0.147 | 0.293 | 7/8 | no |
| G7 − G8 | +0.007 ± 0.108 | 0.216 | 3/8 | no |

- **Firing rescues gating: not met.** Both contrasts are positive in 7 of 8 seeds, but neither
  mean exceeds 2·SD.
- **The firing is what helps: not met.**
- **Closes the gap: not met.** The gap to O3r is 0.324.
- **No collapse (G7): not met.** In 2 of 8 seeds every group wins ≥ 10% of the last 1000
  decisions (G8: 1/8, G9: 3/8; references G5 1/8, G6 4/8, G3 2/8, E0 2/8).

## Who wins, and what happens to the dead groups

Deterministic winner counts (g0 / g1 / g2), last 1000 training trials:

| seed | G7 det | G7 action | G8 det | G9 det | G5 det (ref.) |
|---|---|---|---|---|---|
| 0 | 0 / 965 / 35 | 34 / 902 / 64 | 0 / 739 / 261 | 613 / 286 / 101 | 0 / 771 / 229 |
| 1 | 552 / 448 / 0 | 496 / 473 / 31 | 0 / 609 / 391 | 11 / 75 / 914 | 0 / 654 / 346 |
| 2 | 828 / 172 / 0 | 768 / 192 / 40 | 779 / 221 / 0 | 26 / 839 / 135 | 711 / 289 / 0 |
| 3 | 484 / 1 / 515 | 455 / 36 / 509 | 510 / 0 / 490 | 783 / 28 / 189 | 501 / 0 / 499 |
| 4 | 439 / 316 / 245 | 408 / 316 / 276 | 462 / 301 / 237 | 633 / 230 / 137 | 486 / 307 / 207 |
| 5 | 332 / 335 / 333 | 317 / 339 / 344 | 600 / 0 / 400 | 375 / 49 / 576 | 581 / 0 / 419 |
| 6 | 0 / 533 / 467 | 39 / 490 / 471 | 0 / 547 / 453 | 126 / 720 / 154 | 191 / 809 / 0 |
| 7 | 1 / 1 / 998 | 33 / 37 / 930 | 0 / 0 / 1000 | 77 / 74 / 849 | 0 / 0 / 1000 |

Groups with fewer than 100 deterministic wins in the last 1000 trials, G7 and G8:

| condition | seed | group | det wins, last 1000 | window trials on it, last 1000 | its spikes / window | rewarded of those | last det win (trial) |
|---|---|---|---|---|---|---|---|
| G7 | 0 | g0 | 0 | 34 | 87.4 | 7 | 828 |
| G7 | 0 | g2 | 35 | 31 | 93.9 | 6 | 5987 |
| G7 | 1 | g2 | 0 | 31 | 86.9 | 10 | 3603 |
| G7 | 2 | g2 | 0 | 40 | 89.5 | 14 | 1847 |
| G7 | 3 | g1 | 1 | 35 | 86.0 | 18 | 5597 |
| G7 | 6 | g0 | 0 | 39 | 84.3 | 17 | 1456 |
| G7 | 7 | g0 | 1 | 32 | 87.8 | 13 | 5722 |
| G7 | 7 | g1 | 1 | 36 | 85.1 | 14 | 5343 |
| G8 | 0 | g0 | 0 | 34 | 0.0 | 7 | 368 |
| G8 | 1 | g0 | 0 | 29 | 0.0 | 11 | 4437 |
| G8 | 2 | g2 | 0 | 40 | 0.0 | 14 | 1242 |
| G8 | 3 | g1 | 0 | 35 | 0.0 | 18 | 1451 |
| G8 | 5 | g1 | 0 | 36 | 0.0 | 12 | 2841 |
| G8 | 6 | g0 | 0 | 39 | 0.0 | 17 | 1456 |
| G8 | 7 | g0 | 0 | 33 | 0.0 | 13 | 2812 |
| G8 | 7 | g1 | 0 | 36 | 0.0 | 14 | 786 |

(G9's dead groups are in `tables.py`'s output; they are not interpreted, because G9's reward
does not follow the input.)

- **Each dead group is explored about as often as in G5,** 31–40 window trials per 1000, and
  in G7 it fires on every one of them.
- **When explored, a dead group is right about a third of the time** (post hoc, pooled over
  the last 1000 trials). In G7 it was rewarded on 99 of 278 window trials (0.356); in G8 on
  106 of 282 (0.376). That is about how often its class comes up.
- **G7's dead groups did win a little later in training.** Their last deterministic wins fall
  at trials 828–5987; G8's fall at 368–4437. Four of G7's eight still won 1–35 times in the
  last 1000 trials. None of G8's did.
- **Seed 5 is the one clear difference** (post hoc, 1000-trial blocks, `posthoc.json`). In G8
  and G5, g1 died in the third block (41 and 20 wins) and never came back. In G7, g1 never
  dropped below 253 wins in any block, and seed 5 ended balanced (332 / 335 / 333) at 0.633.
  So in this seed the firing kept a group alive, rather than reviving a dead one.
- **Revivals are rare in every condition.** A group dead in one block and alive in a later
  block: G7 2 times, G8 1, G5 1, G9 6.

## Window bookkeeping

Means over seeds:

| condition | window trials, of 6000 [min, max] | chosen spikes / window, last 1000 | reservoir spikes / window, last 1000 | eligibility onto chosen, decision → window end (window trials, last 1000) | same, non-window trials |
|---|---|---|---|---|---|
| G7 | 399 [370, 430] | 91.8 | 68.1 | 7.53 → 10.50 | 13.09 → 11.86 |
| G8 | 401 [366, 430] | 0.0 | 32.5 | 6.43 → 5.82 | 12.68 → 11.49 |
| G9 | 392 [352, 425] | 89.3 | 66.8 | 3.75 → 6.24 | 5.20 → 4.71 |

- **The firing raises the eligibility onto the chosen group.** In G7 it rises 7.53 → 10.50 over
  the window. In the sham it decays 6.43 → 5.82. So by the end of the window the chosen group
  carries 1.8× the sham's eligibility.
- **It still carries less than a winner does.** A winner's eligibility on an ordinary trial is
  13.09 at the decision. The window brings an explored group to 10.50.
- The reservoir fires about twice as much in G7's window as in the sham's (68.1 against 32.5).
  This is the motor → reservoir feedback the plan expected (`PLAN.md` §2).

Exploration bookkeeping:
- G7: 572–642 explore trials of 6000; off-winner rate 0.085 [0.069, 0.092]; ties 227 [21, 348].
- G8: 572–642 explore trials; off-winner rate 0.087 [0.069, 0.103]; ties 256 [29, 388].
- G9: 572–642 explore trials; off-winner rate 0.095 [0.080, 0.108]; ties 374 [271, 535].

The explore trials are identical across conditions by construction: the same two draws per
trial from the same generator.

## Post hoc contrasts (reported, not verdicts)

| contrast | mean ± SD | d > 0 | d < 0 |
|---|---|---|---|
| G7 − G5 | +0.019 ± 0.109 | 4/8 | 3/8 |
| G8 − G5 | +0.012 ± 0.025 | 5/8 | 2/8 |
| G7 − G1 | −0.004 ± 0.082 | 3/8 | 4/8 |
| G7 − G3 | −0.005 ± 0.075 | 4/8 | 3/8 |
| G9 − G6 | +0.001 ± 0.069 | 4/8 | 3/8 |
| O3r − G7 | +0.324 ± 0.116 | 8/8 | 0/8 |
| G7 − O_start | +0.142 ± 0.122 | 8/8 | 0/8 |
| G8 − O_start | +0.135 ± 0.134 | 6/8 | 2/8 |
| G9 − O_start | −0.053 ± 0.108 | 2/8 | 5/8 |
| G5 − O_start | +0.124 ± 0.144 | 6/8 | 2/8 |
| G1 − O_start | +0.147 ± 0.102 | 8/8 | 0/8 |
| O1r − O_start | +0.021 ± 0.080 | 5/8 | 3/8 |

Four tests now land in the same place. Gating with no exploration (G1), softmax (G3),
ε-greedy (G5) and ε-greedy with forced firing (G7) all end at 0.506–0.529. That is 0.32–0.34
below the local perceptron (0.848).

## POST HOC: what the firing does to the weights (replay; not registered)

**Method.** `posthoc_replay.py` re-ran G7 and G8 for all 8 seeds, with no test blocks.
- **The replay is identical to the main runs.** In all 16 runs it matches on every one of the
  6000 trials: winners, actions, targets, windows, window spikes, reservoir spikes, and the
  eligibility at the decision and at the window end. The rebuilt dopamine matches the
  recorded value on every trial.
- The gate held exactly: the weights onto ungated groups never changed (max |ΔW| = 0).
- Per trial it recorded each group's R→M weight change in three phases, because the gate set
  at a decision holds until the next decision:
  - **A**, the window (or G5's plain steps);
  - **B**, the rest of the settle;
  - **C**, the next trial's presentation.
- It also recorded the eligibility, per-neuron spike counts, weight snapshots, and the full
  weight change of every R→M synapse for trials 5000–5999.

`posthoc_mechanism.py` reads the replay (`posthoc/mechanism.json`; the printed tables are in
`posthoc/mechanism_out.md`). Its conventions match the last test's replay:
- "Drive" is Σ ΔW from excitatory presynaptic neurons minus Σ ΔW from inhibitory ones.
- "Dead" means fewer than 100 deterministic wins in trials 5000–5999.
- Everything below is pooled over trials 5000–5999.

### 1. Firing makes each update about 3× larger, but the updates still cancel

Pooled over the seeds that have a dead group (means of per-group values):

| | G7 dead | G8 dead | G5 dead (last test) | G7 live | G8 live |
|---|---|---|---|---|---|
| groups | 8 | 8 | 8 | 10 | 13 |
| chosen, of 1000 | 39 | 35 | 35 | 569 | 517 |
| rewarded fraction when chosen | 0.369 | 0.375 | 0.365 | 0.457 | 0.475 |
| window spikes when chosen | 80.7 | 0.0 | — | 3.3 | 0.0 |
| eligibility (E), decision → window end | 3.57 → 6.21 | 1.85 → 1.67 | 1.95 at the decision | 14.13 → 12.96 | 13.28 → 12.04 |
| drive change per rewarded choice | **+2.433** | +0.713 | +0.802 | +4.841 | +4.354 |
| drive change per unrewarded choice | **−1.232** | −0.417 | −0.442 | −4.175 | −4.031 |
| net drive change over the 1000 trials | **+0.51** | −0.23 | +0.16 | −6.67 | −2.24 |

- **The firing does what it was meant to.** Against the sham, it makes a dead group's update
  3.4× larger per rewarded choice and 3.0× larger per unrewarded one. A rewarded choice now
  moves the group about half as much as it moves a live group (0.50).
- **The updates still cancel.** An explored dead group is rewarded on only about 37% of its
  choices, and each unrewarded choice pulls its drive back. Over 1000 trials the net change is
  +0.51 in G7 and −0.23 in G8: about zero in both.
- G7's dead groups include seed 0's g2, which is half alive. It was chosen 64 times and fires
  53.7 decode spikes when chosen, so it pulls G7's dead-group means up. The per-group table is
  in `posthoc/mechanism_out.md`.

### 2. Most of each update lands after the window

A G7 dead group's drive change per rewarded choice, by phase:

| phase | change | share |
|---|---|---|
| A, the window | +0.645 | 26% |
| B, the rest of the settle | +0.693 | 28% |
| C, the next trial's presentation | +1.096 | 45% |

The window creates eligibility, which decays over 300 ms. That eligibility keeps turning into
weight change while the dopamine decays (200 ms) and the gate still holds, through the next
trial's presentation.

### 3. The dead groups fell behind early, in the learned weights

**How "drive on a class" is measured.** A linear proxy: group g's drive on class c is
P_g(c) = Σ_i sign_i · r_c,i · Σ_{j∈g} W_ij, summed over every presynaptic neuron (reservoir and
pixels). r_c is the mean spike count of each neuron over the class-c trials among trials
5000–5999. Two choices of when to count the spikes:
- **Decode window** (steps 25–119): what the motor layer receives while it decides. It includes
  the winner's feedback into the reservoir. The proxy picks the actual winner on 0.858 (G7) and
  0.822 (G8) of the trials.
- **Pre-WTA** (steps 0–24): stimulus-driven activity only. The proxy picks the actual winner
  on 0.75 (G7) and 0.735 (G8) of the trials.

The three classes' patterns overlap heavily. The mean cosine between class patterns is 0.94 in
the decode window and 0.81 before the WTA.

**The gap.** A dead group's drive on its own class, minus its strongest rival's drive on that
class, as a fraction of the rival's drive (pooled; patterns fixed to trials 5000–5999):

| trial | G7, decode window | G7, pre-WTA | G8, decode window | G8, pre-WTA |
|---|---|---|---|---|
| 0 | −2.1% | −1.6% | −2.2% | −2.1% |
| 1000 | −25.8% | −3.8% | −28.3% | −5.0% |
| 2000 | −42.7% | −7.4% | −43.8% | −8.1% |
| 5000 | −49.2% | −9.5% | −56.4% | −11.2% |
| 6000 | −48.8% | −9.3% | −56.1% | −11.0% |

- **At the start, the dead groups were nearly level** with their rivals on their own class:
  about 2% behind, pooled.
- **Most of the gap opened early.** By trial 2000 it had reached 65–77% of its final size,
  under both measures.
- **The rival grew; the dead group did not.** In the decode window (G7), the rival's drive on
  the dead group's class rose from 256 to 595. The dead group's own drive went from 251 to 305.
  G8: rival 259 → 599, own 253 → 263.
- **The gap is in the learned R→M weights, not in the frozen pixel inputs.** At the end the
  decode-window gap splits into −1.7 from pixel → motor and −288.9 from R→M (G7); −0.9 and
  −334.7 (G8).
- **The two measures disagree on size.** In the decode window the gap is about five times
  larger, relative to the rival, than before the WTA.
  - A plausible reason (not tested): once the winner fires, its feedback into the reservoir
    (634–683 motor → reservoir synapses per seed) recruits neurons whose learned weights
    favour it.

### 4. The class-specific part of each update is small and nets to zero

Each weight change onto a group was split into two parts:
- a **common part**, which moves the group's drive on all three classes together;
- a **class-specific part**: its drive on its own class minus the mean on the other two.

Only the class-specific part helps a dead group win its class without also winning the
others.

| | class-specific / common, per choice (decode / pre-WTA) | net class-specific change, 1000 trials (decode / pre-WTA) | gap at trial 6000 (decode / pre-WTA, proxy units) |
|---|---|---|---|
| G7 dead | 0.10 / 0.37 | +0.25 / +0.13 | −291 / −21 |
| G8 dead | 0.13 / 0.45 | −0.27 / −0.06 | −336 / −24 |
| G7 live | 0.12 / 0.44 | | |
| G8 live | 0.12 / 0.37 | | |

- **Under both measures, the class-specific part is the smaller one.** That holds for dead
  and live groups alike.
- **For a dead group it nets to about zero** over 1000 trials. The gap it would have to close
  is 160–1240 times larger (G7: 1155× in the decode window, 161× before the WTA; G8: 1242× and
  387×).
- **Firing makes the update bigger, not more class-specific.** G7's ratio is no higher than
  G8's.

### Reading (post hoc; the mechanism is an inference from these numbers)

1. **The window fixed what it was designed to fix.** The explored dead group now fires, its
   synapses are tagged, and each choice moves its weights about 3× more than in the sham.
2. **But exploration picks the dead group whatever the stimulus.** It is right about 37% of
   the time. Each update mostly moves its drive on every class at once, so the unrewarded
   choices undo the rewarded ones. The class-specific part, which is what it needs, is smaller
   and nets to about zero.
3. **The gap was set early, and by the rivals.** The dead groups started nearly level and fell
   most of the way behind within about 2000 trials, while its rival's drive on its class kept growing.
   - One reading (not tested): the updates are largely common-mode, so a group rewarded on its
     own class also gains drive on the other classes.
4. **So the obstacle is the credit signal, not silence.** A scalar reward on a randomly
   explored choice gives a dead group updates that are sign-balanced and mostly
   class-unspecific.
   - The local perceptron (O3r, 0.848) differs in exactly this respect. On every error it
     raises the correct group's synapses from the neurons the stimulus activated, whether or
     not that group fired or was chosen. It also lowers the wrongly chosen group's.

**Not tested here:** whether a gentler window would differ. Only +2 with the stimulus on was
run. The pre-measurement put "+2, stimulus off" near the target rate (35.1 spikes at
trial 0); it was not trained.

**Replay runtime:** 16 jobs on 8 workers, 7007 s wall time (20:40–22:37). Each job took
3186–3741 s. The main runs' training took 3226–3447 s, test blocks included.

## Runtime

| condition | training time, mean [min, max] | time inside a training trial |
|---|---|---|
| G7 | 3311 s [3231, 3447] | 426.9 ms |
| G8 | 3303 s [3226, 3424] | 425.7 ms |
| G9 | 3279 s [3217, 3423] | 422.5 ms |

- G5 from the last test trained in 3342 s on average, so the window costs nothing measurable.
- G8 / G7 training time = 0.998 per seed [0.990, 1.002]. G9 / G7 = 0.991 [0.945, 1.002].
- The training time also includes the held-out blocks every 200 trials. The per-trial time
  comes from the per-trial log.
- The three batches of eight jobs finished at 3492–3529 s, 6802–6861 s and 10 114–10 163 s
  after the start. The wall time was 10 167 s (from the log; the jobs themselves span 10 159 s). No job failed or
  restarted.

## Surprises, caveats and bugs

- **No bugs found.**
  - All eight pre-run checks passed (`test_chosen_fires.py`).
  - Every integrity check passed.
  - The window opened on 352–430 trials per run, against 572–642 explore trials. That fits the
    predicate: a window opens only when exploration picks a non-winner, and a uniform pick
    lands on a non-winner about two times in three.
- **The overshoot was planned.** The chosen group fired at 2.3× the target rate. A weaker
  drive was considered and not run (`PLAN.md` §9).
- **Seed 5 is the only seed where the firing changed which groups survive.** One seed is an
  anecdote, not a pattern. It is reported because it is the largest per-seed gain (+0.200
  over G8).
- **Caveat found later (2026-11-29, post hoc): the window carries over into the next
  decision.** The corrective-credit test's pre-run check exposed this, and
  `posthoc_carryover.py` measured it here.
  - After a G7 window, the next trial's deterministic decision went to the driven group 42.9%
    of the time (per seed 12.5–65.0%). After a G8 sham window it went there 21.1% of the time.
    Those groups win 23.1% and 22.9% of all trials.
  - G9: 81.8%, against a base rate of 27.0%.
  - So G7's firing also biased the next decision toward the driven group, with that trial's
    stimulus and gate. This does not change the verdicts: G7 still did not beat its sham.
    But part of what G7 did to the weights came through these carried-over next trials, not
    the window alone.

## Files

- `PLAN.md`, `CRITERIA.md`: design and registered criteria.
- `chosen_fires.py`, `run.py`, `run_main.py`, `test_chosen_fires.py`: the code and checks.
- `premeasure.py`, `premeasure.json`: the read-only pre-measurement.
- `runs/T2_{G7,G8,G9}_s{0..7}.json`: per-run results with full training logs.
- `fit.py` → `stats.json`, `results.csv`, `curves.csv`, `window.csv`.
- `make_figs.py` → `fig_endpoint.png`, `fig_curves.png`.
- `tables.py`: prints every table above.
- `posthoc.py` → `posthoc.json`: block-wise dead-group counts (post hoc).
- `posthoc_carryover.py` → `posthoc_carryover.json`: next-decision carry-over (post hoc).
- `posthoc_replay.py`, `run_posthoc.py` → `posthoc/replay_{G7,G8}_s{0..7}.json` (committed)
  and `.npz` (32 MB, not committed; the replay regenerates them exactly), `log_posthoc.txt`.
- `posthoc_mechanism.py` → `posthoc/mechanism.json`, `posthoc/mechanism_out.md`: the weight
  mechanism (post hoc).
- `log_main.txt`, `runtime.csv`: run log and per-stage timings.
