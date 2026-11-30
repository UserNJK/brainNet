"""Generate the figure set for the BioNeuron/BrainNet paper.

Every figure is produced from the current code so that figures and reported
numbers agree. Prints the key measured values so the manuscript can be kept in
sync. Output: PNG files in this directory.
"""
import os, sys, time

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from bioneuron.core import (BrainNet, NeuronParams, NeuromodulatorState, SynapseMatrix)

CPU = torch.device('cpu')
OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'figure.dpi': 160,
                     'savefig.bbox': 'tight', 'axes.grid': False})
EXC, INH, ACC = '#2f6fb2', '#c8434f', '#444444'
RESULTS = {}


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path); plt.close(fig)
    print('saved', name)


# ----------------------------------------------------------------- Fig 1
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis('off')

    def box(x, y, w, h, label, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    lw=1.1, edgecolor=color, facecolor=color + '18'))
        ax.text(x + w / 2, y + h - 0.26, label, ha='center', va='top',
                fontsize=9, fontweight='bold', color='#111111')
        ax.text(x + w / 2, y + 0.18, sub, ha='center', va='bottom',
                fontsize=7.0, color='#444444')

    def arrow(p, q, style='-|>', color=ACC, ls='-'):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11,
                                     lw=1.0, color=color, linestyle=ls,
                                     shrinkA=2, shrinkB=2))

    box(0.2, 3.7, 2.5, 1.5, 'Neuron', 'LIF / AdEx, adaptation\ndendrite, RS / FS / LTS', EXC)
    box(3.2, 3.7, 2.5, 1.5, 'Synapse', 'AMPA / NMDA / GABA\ndelays, gap junctions', EXC)
    box(6.2, 3.7, 3.5, 1.5, 'Structure', 'E/I microcircuit, columns\ngrowth cone + pruning', EXC)
    box(0.2, 1.8, 5.5, 1.5, 'Local plasticity',
        'STDP  |  inhibitory STDP  |  short-term plasticity\nhomeostatic scaling  |  eligibility traces', INH)
    box(6.2, 1.8, 3.5, 1.5, 'Neurochemistry',
        'dopamine / cortisol / ACh\nserotonin, NA, + others', INH)
    box(0.2, 0.15, 9.5, 1.2, 'Read-out and analysis',
        'oscillations (delta-gamma)   |   criticality (branching ratio)\n'
        'spike statistics (CV, Fano)   |   cell assemblies', ACC)

    arrow((2.7, 4.45), (3.2, 4.45)); arrow((5.7, 4.45), (6.2, 4.45))
    arrow((2.9, 3.7), (2.9, 3.3)); arrow((7.9, 3.7), (7.9, 3.3))
    arrow((5.7, 2.55), (6.2, 2.55), style='<|-|>', color=INH)
    arrow((2.9, 1.8), (2.9, 1.35)); arrow((7.9, 1.8), (7.9, 1.35))
    # feedback: plasticity edits synapses
    arrow((4.4, 3.3), (4.4, 3.7), color=INH, ls='--')
    ax.text(4.55, 3.5, 'weight updates', fontsize=6.6, color=INH, va='center')
    ax.text(5.0, 5.95, 'spikes propagate', ha='center', fontsize=7.2, color=ACC)
    save(fig, 'fig1_architecture.png')


# ----------------------------------------------------------------- Fig 2
def fig_stdp():
    """Classic STDP window: sweep the pre/post interval, measure the weight change."""
    p, mod = NeuronParams(degree_mode='legacy_cap'), NeuromodulatorState()
    dt = 1e-3                      # 1 ms per step
    dts, dws = [], []
    for lag in range(1, 41):       # 1..40 ms
        for sign in (+1, -1):      # +1: pre before post (LTP), -1: post before pre
            s = SynapseMatrix(2, p, CPU); s.add_synapse(0, 1, 0.5)
            first = [1., 0.] if sign > 0 else [0., 1.]
            second = [0., 1.] if sign > 0 else [1., 0.]
            s.apply_stdp(torch.tensor(first), dt, mod)
            for _ in range(lag - 1):
                s.apply_stdp(torch.zeros(2), dt, mod)
            s.apply_stdp(torch.tensor(second), dt, mod)
            dts.append(sign * lag); dws.append(s.W[0, 1].item() - 0.5)
    order = np.argsort(dts); x = np.array(dts)[order]; y = np.array(dws)[order]

    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    pos, neg = x > 0, x < 0
    ax.plot(x[pos], y[pos], 'o-', ms=2.6, lw=1.2, color=EXC, label='pre before post (LTP)')
    ax.plot(x[neg], y[neg], 'o-', ms=2.6, lw=1.2, color=INH, label='post before pre (LTD)')
    ax.axhline(0, color='#888888', lw=0.7); ax.axvline(0, color='#888888', lw=0.7)
    ax.set_xlabel('spike interval  t_post - t_pre  (ms)')
    ax.set_ylabel('weight change')
    ax.set_title('STDP window (measured)')
    ax.legend(frameon=False, fontsize=7)
    RESULTS['stdp_ltp_1ms'] = float(y[x == 1][0]); RESULTS['stdp_ltd_1ms'] = float(y[x == -1][0])
    save(fig, 'fig2_stdp_window.png')


# ----------------------------------------------------------------- Fig 3
def fig_baseline():
    p = NeuronParams(degree_mode='legacy_cap', noise_std=2.0, noise_sqrt_dt=True, seek_interval=30,
                     seek_corr_threshold=0.30)
    b = BrainNet(N=300, params=p, device=CPU, seed=42)
    T = 3000
    raster, syn = [], []
    for _ in range(T):
        sp, st = b.step(dt=1e-4)
        raster.append(sp.cpu().numpy()); syn.append(st['n_synapses'])
    R = np.array(raster)
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.6), sharex=True,
                             gridspec_kw={'height_ratios': [2.0, 1.0]})
    t, n = np.where(R)
    # markers must stay legible: spontaneous activity is deliberately sparse
    axes[0].scatter(t, n, s=3.2, c='#1a1a1a', alpha=0.9, linewidths=0)
    axes[0].set_ylabel('neuron'); axes[0].set_title('Spontaneous activity (N = 300)')
    axes[1].plot(syn, lw=1.2, color=EXC)
    axes[1].set_ylabel('# synapses'); axes[1].set_xlabel('step (0.1 ms)')
    axes[1].set_title('Synapses formed by the growth cone', fontsize=9)
    RESULTS['baseline_spikes'] = int(R.sum())
    RESULTS['baseline_syn'] = (syn[0], syn[-1])
    save(fig, 'fig3_baseline.png')


# ----------------------------------------------------------------- Fig 4
def fig_gamma():
    from bioneuron.cortex import build_cortex, excitatory_indices, fast_spiking_indices
    b = build_cortex(N=800, columns=1, device=CPU, seed=1)
    exc = excitatory_indices(b); fs = fast_spiking_indices(b)
    I = torch.zeros(800); I[exc] = 3.5
    for _ in range(4000):
        b.step(I, dt=1e-4)
    osc = b.oscillation_state(); fr = b.population.firing_rate
    fs_hz = float(fr[fs].mean()) / 1e-4; rs_hz = float(fr[exc].mean()) / 1e-4
    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    vals = [osc['band_power'][k] for k in bands]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    cols = ['#b0b0b0'] * 5; cols[int(np.argmax(vals))] = INH
    axes[0].bar(bands, vals, color=cols)
    axes[0].set_ylabel('relative power')
    axes[0].set_ylim(0, max(vals) * 1.18)
    axes[0].set_title('Population rhythm (peak %.0f Hz)' % osc['peak_freq_hz'])
    axes[1].bar(['FS interneuron', 'RS pyramidal'], [fs_hz, rs_hz], color=[INH, EXC])
    axes[1].set_ylabel('firing rate (Hz)'); axes[1].set_title('Cell-type firing rate')
    axes[1].set_ylim(0, max(fs_hz, rs_hz) * 1.18)   # headroom so labels are not clipped
    for i, v in enumerate([fs_hz, rs_hz]):
        axes[1].text(i, v, '%.0f' % v, ha='center', va='bottom', fontsize=8)
    fig.subplots_adjust(wspace=0.34)                # stop the panels colliding
    fig.tight_layout()
    RESULTS['gamma'] = dict(dominant=osc['dominant_band'], peak=osc['peak_freq_hz'],
                            power=osc['band_power']['gamma'], fs=fs_hz, rs=rs_hz)
    save(fig, 'fig4_gamma.png')


# ----------------------------------------------------------------- Fig 5
def fig_reward():
    A = list(range(30))
    def run(signal):
        p = NeuronParams(degree_mode='legacy_cap', enable_reward_learning=True, noise_std=2.0, noise_sqrt_dt=True,
                         seek_interval=10**9, prune_interval=10**9, neuromod_lr=0.03)
        b = BrainNet(N=120, params=p, device=CPU, seed=0)
        def gm():
            W, M = b.synapses.W, b.synapses.mask
            sub = M[A][:, A]
            return float(W[A][:, A][sub].mean()) if bool(sub.any()) else 0.0
        traj = [gm()]
        for _ in range(8):
            for _ in range(80):
                I = torch.zeros(120); I[A] = 5.0; b.step(I, dt=1e-4)
            b.reward(2.0) if signal == 'reward' else b.punish(1.5)
            for _ in range(120): b.step(dt=1e-4)
            traj.append(gm())
        return traj
    rew, pun = run('reward'), run('punish')
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    ax.plot(rew, 'o-', ms=3, lw=1.3, color=EXC, label='reward (dopamine)')
    ax.plot(pun, 'o-', ms=3, lw=1.3, color=INH, label='punishment (cortisol)')
    ax.set_xlabel('trial'); ax.set_ylabel('mean weight, stimulated pathway')
    ax.set_title('Three-factor learning'); ax.legend(frameon=False, fontsize=7.5)
    RESULTS['reward'] = (rew[0], rew[-1]); RESULTS['punish'] = (pun[0], pun[-1])
    save(fig, 'fig5_reward.png')


# ----------------------------------------------------------------- Fig 6
def fig_dendrite():
    K = 20
    def response(active, dendrite):
        p = NeuronParams(degree_mode='legacy_cap', enable_dendrite=dendrite, enable_nmda=dendrite,
                         noise_std=0.15, noise_sqrt_dt=True, seek_interval=10**9,
                         prune_interval=10**9, A_plus=0.0, A_minus=0.0,
                         V_d_thresh=-50.0, dend_plateau=2.5, g_couple=0.7,
                         tau_dend_spike=40.0, tau_d=20.0)
        b = BrainNet(N=K + 1, params=p, device=CPU, seed=0)
        b.population.set_cell_params(is_inhibitory=torch.zeros(K + 1, dtype=torch.bool))
        b.synapses.clear()
        b.synapses.add_synapses_bulk(torch.arange(1, K + 1),
                                     torch.zeros(K, dtype=torch.long), torch.full((K,), 0.055))
        I = torch.zeros(K + 1); I[active] = 6.0
        return sum(int(b.step(I, dt=1e-4)[0][0].item()) for _ in range(600))
    A, B = list(range(1, 9)), list(range(9, 17))
    d = [response(A, True), response(B, True), response(A + B, True)]
    pt = [response(A, False), response(B, False), response(A + B, False)]
    lin_d, lin_p = d[0] + d[1], pt[0] + pt[1]

    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    x = np.arange(3); w = 0.36
    ax.bar(x - w/2, d, w, color=INH, label='active dendrite')
    ax.bar(x + w/2, pt, w, color='#9aa4b1', label='point neuron')
    ax.plot([2 - w/2], [lin_d], marker='_', ms=16, mew=2, color='#222222')
    # headroom + separated legend/annotation so the two never overlap
    ax.set_ylim(0, max(max(d), max(pt), lin_d) * 1.42)
    ax.annotate('linear sum = %d' % lin_d, xy=(2 - w/2, lin_d),
                xytext=(0.92, lin_d + 2.6), fontsize=7.2, ha='center',
                arrowprops=dict(arrowstyle='->', lw=0.8, color='#222222'))
    ax.set_xticks(x); ax.set_xticklabels(['input A', 'input B', 'A + B'])
    ax.set_ylabel('somatic spikes'); ax.set_title('Dendritic summation')
    ax.legend(frameon=False, fontsize=7.5, loc='upper left')
    RESULTS['dendrite'] = dict(A=d[0], B=d[1], AB=d[2], linear=lin_d, point_AB=pt[2])
    save(fig, 'fig6_dendrite.png')


# ----------------------------------------------------------------- Fig 7
def fig_conditioning():
    from bioneuron.closed_loop import demo_conditioning, accuracy_curve
    early, late, log = demo_conditioning(n_trials=150, N=120, seed=0,
                                         device=CPU, verbose=False)
    curve = accuracy_curve([{'correct': x} for x in log], window=20)
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    ax.plot(curve, lw=1.5, color=EXC)
    ax.axhline(0.5, color='#999999', lw=0.8, ls='--')
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('trial'); ax.set_ylabel('response rate (20-trial window)')
    ax.set_title('Operant conditioning (self-generated reward)')
    RESULTS['conditioning'] = (early, late)
    save(fig, 'fig7_conditioning.png')


if __name__ == '__main__':
    t0 = time.time()
    fig_architecture(); fig_stdp(); fig_dendrite()
    fig_baseline(); fig_reward(); fig_gamma(); fig_conditioning()
    print('\n==== MEASURED VALUES (keep manuscript in sync) ====')
    for k, v in RESULTS.items():
        print(' ', k, '=', v)
    print('elapsed %.0f s' % (time.time() - t0))
