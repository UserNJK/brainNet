# DRAFT plan: a sparse BrainNet lobe learns Pong with dopamine, cortisol and sleep

Status: **draft for discussion. Not registered, not built.**

- Biological claims marked **[verify]** are from memory and must be checked against the literature
  (run `/deep-research` with the brief at the end) before this becomes `PLAN.md`.
- Parameters marked **(tune)** are fixed in a pilot before registration, never after.

## 1. The question

Can a sparse spiking lobe with local three-factor plasticity learn to return the ball in a simple Pong
game? Does a biologically grounded two-hormone system help:
- dopamine for wins;
- a stress signal for losses, with saturating, mutually opposing levels;
- a sleep phase that resets both?

"Help" means compared with dopamine alone, with no sleep, and against non-spiking baselines.

## 2. Getting the biology right: what each signal can and cannot be

### Dopamine (fast and slow)

**Phasic dopamine** encodes a reward-prediction error (Schultz, Dayan & Montague 1997):
- a burst of about 100–500 ms after a better-than-expected outcome;
- a dip after a worse one;
- dips have a smaller dynamic range than bursts (Bayer & Glimcher 2005) **[verify]**.

**Responses adapt to the range of rewards on offer** (Tobler, Fiorillo & Schultz 2005, *Science*), a
divisive, saturating code. This gives your "logarithmic, not linear" requirement a real basis
**[verify]**.

**Tonic dopamine** changes over minutes and tracks the average reward rate (Niv, Daw, Joel & Dayan
2007) **[verify]**.

**Learning with a delayed reward** needs an eligibility trace: a synapse is tagged when it helps cause
a spike, and the later dopamine converts the tag into a weight change.
- Izhikevich 2007, *Cerebral Cortex*: the "distal reward problem".
- Yagishita et al. 2014, *Science*: dopamine is effective about 0.3–2 s after spine activation
  **[verify]**.
- Frémaux & Gerstner 2016 (review).

A Pong point ends seconds after the decisive paddle move, so this trace is essential.

### Cortisol: biologically slow, and not a per-point signal

**Its response is slow.** The HPA-axis cortisol response peaks about 20–40 min after a stressor and has
a half-life of about 60–90 min (Dickerson & Kemeny 2004 meta-analysis) **[verify]**.

**It acts on two timescales:**
- fast non-genomic effects through membrane receptors, within minutes (Karst et al. 2005, *PNAS*);
- slow genomic effects through glucocorticoid receptors, over hours (Joëls; de Kloet) **[verify]**.

**Its effect on plasticity is an inverted U.** Moderate levels help consolidation, especially of
emotional memories with noradrenaline (Roozendaal & McGaugh). High levels impair hippocampal LTP
(Diamond et al. 1992) and shift behaviour from flexible to habitual control (Schwabe & Wolf)
**[verify]**.

**The real point-by-point "punishment" signals are fast:**
- dopamine dips;
- the lateral habenula (Matsumoto & Hikosaka 2007);
- serotonin (opponent to dopamine; Daw, Kakade & Dayan 2002);
- noradrenaline for surprise and arousal **[verify]**.

**Stress and dopamine interact.** Acute stress and glucocorticoids raise mesolimbic dopamine (Piazza &
Le Moal 1996); chronic stress blunts reward sensitivity **[verify]**.

**Consequence for the design (proposed).** Do not let cortisol jump on every lost point.

- **A fast per-point signal drives learning:** a phasic dopamine burst on a win and a dip on a loss.
  This keeps the reward environment intact: the sign of the learning signal always follows the
  outcome.
- **"Cortisol" is a slow stress level that integrates recent losses** over many points, and
  **"dopamine level" is tonic dopamine**, integrating recent wins.
- **These two slow levels carry your saturating, opposing dynamics.** They change *how* the network
  learns, not *what* is rewarded.
- **Game time is compressed** relative to real cortisol kinetics, so the paper states its time
  constants in points and says plainly that "cortisol" is a model of a slow stress signal, not of
  real HPA kinetics.

### Sleep

**Synaptic homeostasis hypothesis** (Tononi & Cirelli 2003, 2014): waking net potentiation, sleep
downscaling **[verify]**.

**Replay.** Hippocampal sequences replay during sleep (Wilson & McNaughton 1994; Ji & Wilson 2007).

**Cortisol across the night** is lowest in early slow-wave sleep and rises toward waking, with an
awakening response about 30 min after waking (Born & Fehm; Born & Wagner) **[verify]**.

**Dopamine** is lower in slow-wave sleep, with bursts in REM (Dahan et al. 2007) **[verify]**.

**Models.** Sleep-like replay in spiking networks reduces forgetting (González et al. 2020, *eLife*;
Tadros et al. 2022, *Nature Communications*) **[verify]**.

## 3. The hormone dynamics, formally (your rule, made precise)

Tonic levels D (dopamine) and C (cortisol) lie in (0, M], with a resting baseline B. At each point
outcome (win: w = 1, loss: w = 0):

**Saturating (logarithmic) drive.** The headroom term h(X) = ln(1 + λ(M − X)/M) / ln(1 + λ) is 1 at
X = 0, 0 at the ceiling M, and concave, so increments shrink as a level rises.

**Win:**
- D ← D + a · h(D)
- C ← C − b · C/(C + K) · (1 + ρ · D/M)

**Loss:**
- C ← C + a · h(C)
- D ← D − b · D/(D + K) · (1 + ρ · C/M)

**Opponency.** The ρ term makes the counter-hormone push back harder the higher the other one is ("the
more the dopamine, the stronger the cortisol counters"). The D/(D+K) and C/(C+K) factors stop levels
going negative.

**Awake decay.** Between points, D and C relax toward B with time constants τ_D and τ_C (in points;
τ_C > τ_D, because cortisol is slower).

**Calibration (tune):** a, b, λ, ρ and K are set so that:
- your example holds: D = C = 3 and a win gives D ≈ 3.5, C ≈ 2.5;
- with D near M and C low, a win raises D only slightly.

**What the levels do (each effect can be switched off for an ablation):**
- **Plasticity gain:** the learning rate is multiplied by an inverted-U function of C, with a peak at
  moderate C **[verify shape]**.
- **Phasic scaling:** the phasic dopamine burst is divided by (1 + D/K_D). This is adaptive coding:
  wins matter less when tonic dopamine is high **[verify]**.
- **Optional flexibility cost:** high C raises the decision temperature or noise. This models stress
  impairing flexible control, and is a candidate rather than a commitment.

## 4. Sleep phase

After every game of 21 points (tune):

1. **Input off.** The input goes silent, or carries low background noise.
2. **Hormone reset.** D and C relax to baseline with a fast sleep time constant. Optionally, C dips
   below baseline in early sleep and rises toward waking, mirroring the real night profile.
3. **Synaptic downscaling.** Plastic weights are scaled multiplicatively toward a target total (the
   synaptic homeostasis hypothesis), using BrainNet's existing homeostatic scaling.
4. **Optional replay.** Noise-driven spontaneous activity with STDP on and no reward. This is a
   separate ablation arm, because replay without reward can also erase learning.

## 5. The game and the interface

**The game.**
- A deterministic 2-D Pong simulator: court, ball, the agent's paddle, and a scripted opponent that
  tracks the ball with a capped speed and noise (tune, so that a perfect tracker wins about 50–60%).
- A point ends when a paddle misses.
- Game steps run every 10–20 ms of neural time (tune).

**The input (sparse, as in our lobe).** Population codes for ball x, ball y, the sign of the ball's
velocity and the paddle's y. Each is a bank of place-cell-like sensory neurons, and only a few are
active at once.

**The output.** Up, stay and down motor groups with delayed winner-take-all, as in the pattern battery.
The winning group moves the paddle.

**The network.** The sparse lobe reservoir (Dale's law, about 3 Hz) feeds the motor groups.
Reservoir→motor synapses are plastic through dopamine-gated STDP with eligibility traces. The growth
cone is limited: a synapse budget and a slow sweep. It is switched on or off as an ablation, given
our null growth result.

## 6. Conditions (8 paired seeds each; arms share network seeds)

| arm | phasic DA (win/loss) | tonic D and C dynamics | sleep | growth |
|---|---|---|---|---|
| FULL | yes | yes | yes | limited |
| DA-ONLY | yes | D only, no C | yes | limited |
| NO-SLEEP | yes | yes | no | limited |
| LINEAR | yes | linear, non-opposing increments | yes | limited |
| NO-GROWTH | yes | yes | yes | off |
| SHUFFLED | rewards shuffled across points | yes | yes | limited |
| FROZEN | no plasticity | — | — | — |

**Non-spiking baselines** run on the same state inputs and the same opponent:
- random paddle;
- **a no-learning ball tracker:** probably near the ceiling, and the most important reference
  (the lesson from row-count);
- a linear softmax policy trained by REINFORCE;
- a small PPO or DQN agent, for sample efficiency.

## 7. Measures and draft hypotheses

**Primary measure:** hit rate (the fraction of incoming balls returned) in a frozen evaluation block
after training. **Secondary measures:**
- points won against the opponent;
- rally length;
- learning curves;
- hit rate on a held-out ball speed;
- retention across a sleep phase;
- hormone traces.

**Draft hypotheses (to be fixed numerically before registration):**
- **H1, learning:** FULL beats SHUFFLED and FROZEN (exact sign-flip test, Holm correction).
- **H2, the stress signal adds something:** FULL beats DA-ONLY, in final hit rate or in learning
  speed.
- **H3, sleep:** FULL beats NO-SLEEP in retention after a sleep, and in final hit rate.
- **H4, saturating opponency:** FULL beats LINEAR, in stability (fewer runaway levels) or
  performance.
- **Growth (descriptive):** FULL vs NO-GROWTH.

**Context bar:** every result is reported beside the ball-tracker and REINFORCE baselines. "Learns
Pong" means beating FROZEN and SHUFFLED. It does not mean matching a tracker.

## 8. Engineering needed before any run

- **The Pong simulator,** with tests (engineering:testing-strategy): physics, scoring and determinism.
- **Compute: decided 2026-10-17, option 1.**
  - **The engine.** The existing CPU BrainNet already has tested reward-modulated STDP, eligibility
    traces, homeostasis and the growth cone, so it runs as is.
  - **The machine.** Every registered session runs on one many-core Google Cloud instance, one
    single-threaded session per core.
  - **No GPU work.** The GPU engine is not extended, so there is no new plasticity code to validate.
- **The hormone module,** with unit tests of the rule and your worked example.
- **The sleep phase:** reset, downscaling and optional replay.
- **A pilot** (not registered) to tune the opponent, the timing and the hormone constants. Its
  results are not used in any claim.

## 9. Cloud execution (option 1)

- **Instance.** `t2d-standard-60` (Tau T2D, AMD EPYC: 60 vCPUs = 60 physical cores, no SMT;
  240 GB), as a spot VM. Region `us-central1`, unless `asia-south1` offers T2D spot.
  - The 56 registered sessions (7 arms × 8 seeds) run one per core, single-threaded.
  - On SMT families a vCPU is half a core; prefer T2D, or set threads per core to 1.
- **Quota.** Before run day the user requests about 64 T2D vCPUs, and the matching spot quota, in
  the chosen region. New projects often start at 24.
- **Setup (scripted by Claude, run by the user).**
  - Ubuntu 22.04 LTS on a 50 GB balanced persistent disk.
  - Python with CPU PyTorch and NumPy, pinned to the local environment's versions.
  - The repository at the registered commit.
  - A driver that launches every session with `--out-dir` and `--resume`, so a spot preemption only
    costs the sessions in flight.
  - A results-pull step.
- **Cost cap (tune after the pilot).** The pilot measures time per session locally. The registered
  plan states the expected wall time and a budget cap. Rough expectation: a few hours, about $10–30
  on spot.
- **Same hardware for every arm.** CPU floating-point order can differ between machine types, so all
  registered arms run on the same instance type in one batch. Local pilot numbers are never pooled
  with cloud numbers.
- **Provenance.** Each session record and the report carry the instance type, the CPU platform
  (`lscpu`), the image, the Python, PyTorch and NumPy versions, and the git commit.
- **Access and billing.** Claude cannot create the instance, enter credentials or authorise billing.
  The user creates the project and the VM; Claude supplies the scripts and the checklist.

## 10. Credibility checklist (learning from DishBrain's critiques)

- A registered plan, committed before the main runs. Bars are applied literally, and anything else is
  labelled post hoc.
- Strong controls (SHUFFLED, FROZEN, ablations) and the trivial-tracker baseline reported beside every
  claim.
- No anthropomorphic language: no "stress", "feels" or "sentience" claims beyond the stated model.
- Effect sizes, all seeds and full curves; not best runs.
- An independent audit of every report.

## Brief for `/deep-research` (paste after the command)

> Ground a spiking-network experiment (dopamine-modulated STDP agent learning Pong, with a slow
> "cortisol" stress signal, saturating mutually opposing dopamine/cortisol levels, and a sleep phase
> that resets them). With primary sources and DOIs, report:
> (1) dopamine RPE, phasic/tonic timescales, adaptive/saturating coding (Schultz; Tobler 2005; Niv
> 2007), eligibility-trace three-factor rules and their time windows (Izhikevich 2007; Yagishita 2014;
> Frémaux & Gerstner 2016);
> (2) cortisol kinetics (rise, peak, half-life; Dickerson & Kemeny 2004), fast non-genomic vs genomic
> effects (Karst 2005; Joëls), effects on plasticity (inverted-U, Diamond 1992; Roozendaal & McGaugh;
> Schwabe & Wolf), whether cortisol can respond trial-by-trial, and which fast signals carry
> punishment (dopamine dips, lateral habenula, serotonin, noradrenaline);
> (3) stress–dopamine interactions (Piazza & Le Moal; acute vs chronic);
> (4) sleep: synaptic homeostasis (Tononi & Cirelli), replay, cortisol and dopamine across the sleep
> cycle, and sleep in spiking models (González 2020; Tadros 2022);
> (5) DishBrain (Kagan 2022) and its critiques, and spiking RL on Pong/Atari (Frémaux 2013; e-prop,
> Bellec 2020): controls and baselines used.
> End with recommendations for a biologically defensible model and the controls reviewers will expect.
