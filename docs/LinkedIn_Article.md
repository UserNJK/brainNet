# I built a brain-inspired neural network that learns without backpropagation — here is what it does, and what it doesn't

Most neural networks are matrices of numbers tuned by backpropagation. I wanted to build something closer to how a cortex actually works, and to be honest about where the resemblance stops. The result is **BrainNet**, an open-source spiking neural network in which every neuron follows biophysical rules and learning comes from local activity rather than a global error signal.

The question that started it was narrow: **how much of a network's behaviour can you recover without a global error signal?** Backpropagation works extremely well, but it requires every weight to be told how it contributed to a loss computed somewhere else in the graph. No mechanism like that is known in the brain. A synapse changes based on what happens at that synapse, plus a few chemicals broadcast to whole populations. That gap is what I wanted to poke at.

I have written up the full design — every mechanism, the equation it implements, the paper it follows, and the measured result — in a technical report and a preprint. This is the short version.

## What it is

![Architecture](../figures/fig1_architecture.png)
*Spikes propagate through neurons and synapses into a structured network. Local plasticity rules watch that activity and write back to the synapses. A chemical layer gates learning. The read-out layer only measures — it never interferes.*

Each neuron has a membrane voltage that integrates its inputs and fires a discrete spike when it crosses a threshold. On top of that sit the parts that matter in real cortex: fast and slow (NMDA) excitation, inhibition, electrical gap junctions, two-compartment dendrites, and distinct cell types — regular-spiking pyramidal cells and fast-spiking interneurons.

Nothing is trained by gradient descent. There is no loss function and no optimiser anywhere in the system.

## How it learns

![STDP window](../figures/fig2_stdp_window.png)
*The measured learning rule. If the input neuron fires shortly before the output neuron, the connection strengthens (+0.0095). Reverse the order and it weakens (−0.0114).*

That is the whole rule: the **order** of two spikes decides whether a connection grows or shrinks. Only quantities available at that synapse appear in it — which is the entire point.

This plot is also a confession. An early version of my code had this window upside-down, which made the network learn anti-Hebbian — the exact opposite of intended. I found it with a two-neuron test, not by reading the code. It is now a permanent regression test.

Four other local rules run alongside it: inhibitory plasticity that balances excitation, short-term depression and facilitation, homeostatic scaling, and a reward rule described below.

## What it actually does — measured, not claimed

**It is spontaneously active and rewires itself.**

![Baseline](../figures/fig3_baseline.png)
*No external input at all. Left to itself the network fires sparsely and irregularly, and the growth cone keeps forming new synapses between neurons that happen to fire together.*

The wiring is not fixed in advance. It starts sparse and random, and connections are grown from correlated activity and pruned when unused. Structure is an output of the dynamics, not an input to them.

**Reward and punishment land on the right synapses.**

![Reward and cortisol](../figures/fig5_reward.png)
*The same stimulated pathway under two chemicals. Dopamine drives it from 0.054 to 0.291; cortisol collapses it to zero. Pathways that were not active do not move at all.*

A single global chemical signal cannot say *which* synapse deserves credit. It does not have to: recent activity leaves a decaying "eligibility" tag on the synapses that were involved, and the chemical only decides whether those tagged synapses go up or down. Dopamine says keep it, cortisol says undo it.

**A structured cortex produces gamma rhythms.**

![Gamma](../figures/fig4_gamma.png)
*Left: the population rhythm sits in the gamma band. Right: fast-spiking interneurons run at 161 Hz while pyramidal cells run at 54 Hz — the real signature of this cell type.*

This one only works because of the cell types. The rhythm comes from excitatory cells driving fast interneurons, which inhibit them straight back. Take out the fast-spiking class and the oscillation disappears. A uniform network cannot do it.

**A dendrite makes a neuron detect things a point neuron cannot.**

![Dendrite](../figures/fig6_dendrite.png)
*Two groups of weak inputs. Each alone produces 4 spikes; together they produce 10, not the 8 you would predict by adding them. The same input into a point neuron produces nothing at all.*

This is my favourite result. Real neurons are not single points — their dendrites are separate processing stages that fire their own local spikes. Give a neuron an active dendrite and it becomes sensitive to *clustered* input that a conventional unit is completely blind to.

**It learns a task from feedback it generates itself.**

![Conditioning](../figures/fig7_conditioning.png)
*No external teacher. The network is rewarded whenever its own output crosses a threshold calibrated from its own initial behaviour. The response rate climbs from about half of trials to every trial.*

## The honest part

This area attracts overclaiming, so I want to be careful.

BrainNet includes a battery that estimates operational *markers* of awareness — the same signatures (global ignition, perturbational complexity, information integration) clinicians use to separate conscious from unconscious brain states. A connected network shows them; a disconnected one does not. That is evidence of consciousness-*like dynamics*. It is not evidence that anything is felt. No measurement settles that, and I do not claim it does.

It is also slow, small, and preliminary. At 3,000 neurons it runs at under one percent of real time even on a GPU — and the bottleneck is my software, not the hardware. Most of the results above are single runs at one seed. Multi-seed statistics are the next thing on the list.

## Why bother

Two reasons. First, a model built from biological parts is interpretable by construction: if it oscillates, I can point at the interneuron class; if a pathway strengthens, I can point at the eligibility trace and the chemical that gated it. That is a different thing from interpreting a trained weight matrix after the fact.

Second, it is a testbed for questions you cannot pose to a transformer. Remove the fast-spiking cells and gamma vanishes. Remove the dendrite and the neuron goes blind to clustered input. Those are controlled ablations that are hard to do in a living brain.

## What I would like

This is an exploration at an early stage, and I am publishing it in that state on purpose, because useful criticism arrives earlier that way.

I would especially value views on three things: whether the local rules as implemented are faithful enough to their sources to support what I am concluding; whether correlation-based rewiring is defensible or should be replaced with a spatially embedded version; and which experiment would most sharply falsify any of this.

Disagreements, related papers, and collaboration are all welcome.

*BrainNet / `bioneuron` v1.8 · MIT-licensed · preliminary; experiments ongoing.*

---

<!--
PUBLISHING NOTE (not part of the article):
LinkedIn does not render markdown image links. Upload each PNG in the article
editor at the point marked, in this order:

  1. fig1_architecture.png   - after "What it is"
  2. fig2_stdp_window.png    - after "How it learns"
  3. fig3_baseline.png       - "spontaneously active and rewires itself"
  4. fig5_reward.png         - "reward and punishment land on the right synapses"
  5. fig4_gamma.png          - "structured cortex produces gamma rhythms"
  6. fig6_dendrite.png       - "a dendrite makes a neuron detect..."
  7. fig7_conditioning.png   - "learns a task from feedback it generates itself"

Paste each italic caption into LinkedIn's caption field beneath its image.
Files are in ohToBeAlive/figures/.
-->
