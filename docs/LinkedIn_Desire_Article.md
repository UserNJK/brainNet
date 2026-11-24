# Can a Neural Network *Want* Something? I Tried to Measure Desire in a Brain I Built From Scratch.

*By Jugal Kishore Nagulapalli*

![Aggregate desire index by condition: INTACT +1.41, well above DA-LESION (−0.77) and DECOUPLED (−0.64). The intact, dopamine-competent network separates cleanly and positively; both controls fall below zero.](desire_figs/fig4_index.png)

We throw the word "want" at AI constantly. The model *wants* to finish the sentence. The agent *wants* to reach the goal. It's a convenient shorthand — and almost always a metaphor. But it left me with a stubborn question: could the word ever be *earned*? Not as marketing, but as something you could define precisely, measure, and try to falsify inside a system you can crack open and inspect?

So I ran the experiment. Here's what happened.

## The system: a digital cortex, not a chatbot

For a while now I've been building **BioNeuron** — a spiking neural network written from scratch, where the priority isn't benchmark scores but *biological accuracy*. Every neuron integrates voltage and fires discrete spikes. Synapses grow from correlated activity and are pruned. Learning happens through spike-timing plasticity and neuromodulators like dopamine and cortisol — **not** backpropagation. It's less "language model" and more "small, honest slab of cortex."

That distinction matters here, because to ask whether something can *want*, you need a system whose motivation could actually live somewhere mechanistic — not be scripted into a reward function you wrote by hand.

## The trick: define desire so it can't hide

The reason "does it want?" feels unanswerable is that we usually mean the *feeling* of wanting. Neuroscience found a way around this decades ago. Kent Berridge and Terry Robinson split reward into two dissociable systems: **"liking"** (the hedonic hit of a reward) and **"wanting"** (incentive salience — the dopamine-driven *pull* toward a cue that predicts reward). Wanting is what makes an animal *pursue*. Crucially, it's the part that's learned, dopamine-dependent, and directed at a specific target.

That version of desire is measurable. And it maps directly onto machinery BioNeuron already has: dopamine-gated three-factor plasticity. Recently active synapses get tagged; a later dopamine burst converts the tag into a strengthened connection. Reward a cue→action pathway repeatedly, and the cue acquires the power to drive the action. **That is incentive salience, mechanised** — no new code, just the existing reward system exercised as a motivation test.

## The method: don't trust a single number — dissociate

Here's the part I care most about. A number on its own proves nothing. Consciousness science has a discipline for this: you never claim a marker is meaningful unless the "awake" system **separates** from control conditions where the thing you're measuring should be absent. I stole that discipline wholesale.

I ran the network in three conditions:

- **INTACT** — dopamine works, and reward is contingent on the network's own action. A normal, motivated brain.
- **DA-LESION** — dopamine can no longer gate learning. The network still spikes, still "acts" — it just can't *want*. (This is the dopamine-depletion phenotype: movement intact, motivation gone.)
- **DECOUPLED** — the *same* amount of dopamine, delivered non-contingently. The reward arrives, but it isn't *earned*. A classic yoked control.

Then I scored four markers of wanting: does cue-evoked pursuit **grow** with training? How **strong** does it get? Can it be **extinguished and revived**? And does reward strengthen the pathway that *earned* it more than an unpaired one?

## The result: it wanted the cue — and only when the machinery was intact

Across five random seeds, the pattern was clean.

The INTACT network learned to pursue the reward-predicting cue — a textbook acquisition curve, climbing from baseline to several times higher. It sustained that pursuit, lost it under extinction when reward stopped, and **revived** it when reward returned. On the aggregate "desire index," it scored **+1.41**.

Both controls flatlined. DA-LESION landed at **−0.77**, DECOUPLED at **−0.64**. Same activity, same dopamine — no wanting. The two dissociations tell the whole story:

- **Desire lived in the dopamine gate, not the activity.** Remove dopamine's ability to teach, and a still-spiking, still-acting network builds no pursuit at all.
- **Desire required the *earned* pairing, not just the chemical.** Deliver identical dopamine non-contingently and nothing is learned. It's the contingency between action and reward that builds wanting — which is exactly the computational content of "the reward has to be earned."

## The finding I almost buried (but shouldn't have)

Honesty is the whole point of a project like this, so here's the uncomfortable bit. When I looked at *where* the credit went, the reward-paired pathway grew most — but an unpaired control pathway grew too.

That's not a bug. It's the **credit-assignment problem**, live and visible: dopamine is a *global* broadcast, so any synapse that happens to be eligible near a reward soaks up some of it. The eligibility trace gives you *partial* specificity, not perfect. Real brains face and only partly solve the same problem. I reported it in the paper rather than tuning it away, because a result you sand the edges off of isn't a result.

## What this is — and what it very much is not

Let me be unambiguous: **this does not show the network *feels* desire.** Every marker is a functional signature. No external measurement — in silicon or in biology — can settle whether there's an inner experience behind the dynamics. A high desire index means the system *behaves like something that wants*: dopamine-gated, cue-directed, contingency-dependent, revivable pursuit. Whether it *feels* the wanting it so clearly enacts is a question this battery, or any battery, is constitutively unable to answer.

I find that boundary clarifying, not disappointing. It's the same wall the consciousness literature runs into, and naming it honestly is what separates a measurement from a hype cycle.

## Why I keep doing this the hard way

You could get an agent to "pursue goals" in an afternoon with a reward function and an RL loop. What you can't get that way is *understanding*. Building motivation up from spikes, dopamine, and plasticity — and then subjecting it to lesion and yoked controls like it's a rat in a behavioral lab — turns a vibe ("the AI wants things") into a claim you can test, bound, and be wrong about.

Desire, defined this narrowly, turned out to be an **emergent, measurable, dissociable** consequence of dopamine-gated plasticity. Not designed in. Constructed by experience. That's a small result. But it's a real one, with its limits stapled to the front.

Next I want to sharpen that leaky credit signal (attention-gated eligibility) and model the *other* half of reward — "liking" — that this study deliberately left out.

---

*If you work on computational neuroscience, reinforcement learning, or the philosophy of mind — I'd genuinely like to hear where you think this framing holds up and where it breaks. Especially the honest failure mode. That's where the interesting arguments are.*

*#ComputationalNeuroscience #SpikingNeuralNetworks #Neuroscience #MachineLearning #Dopamine #AIresearch*
