#!/usr/bin/env python
"""
reproduce.py — regenerate BioNeuron figures and validation metrics from fixed seeds.

Usage:
    python reproduce.py            # paper-scale figures -> figures/
    python reproduce.py --quick    # fast smoke run (small N, few steps)
    python reproduce.py --gpu      # use CUDA if available (faster, less deterministic)
    python reproduce.py --only gamma

Each figure is generated independently; a failure in one is reported and skipped so
the rest still run. Prints a manifest and a validation-metrics table (CV_ISI, Fano,
branching ratio, gamma peak) at the end — the seed for the paper's validation section.
"""
from __future__ import annotations
import argparse, os, sys, time

import numpy as np
import matplotlib
matplotlib.use('Agg')            # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import torch

# Import the library from a source checkout (src/) or an installed `bioneuron`.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'src'))
try:
    from core import BrainNet, NeuronParams, SpikeStatistics
    from cortex import build_cortex, excitatory_indices, fast_spiking_indices
except ImportError:
    from bioneuron.core import BrainNet, NeuronParams, SpikeStatistics
    from bioneuron.cortex import build_cortex, excitatory_indices, fast_spiking_indices

FIG_DIR = os.path.join(HERE, 'figures')


def _seed(s=0):
    torch.manual_seed(s); np.random.seed(s)


def fig_baseline(device, quick):
    """Spontaneous dynamics: spike raster + synapse growth + assemblies over time."""
    _seed(0)
    N = 120 if quick else 300
    T = 1500 if quick else 3000
    # noise_sqrt_dt=True is the current convention for spontaneous activity
    # (see cortex.py and the test suite); without it the √dt scaling collapses to
    # dt and the network stays silent.
    p = NeuronParams(noise_std=2.0, noise_sqrt_dt=True, seek_interval=30,
                     seek_corr_threshold=0.30, prune_threshold=0.004, max_synapses_out=60)
    b = BrainNet(N=N, params=p, device=device, seed=42)

    raster, times, syn, tho = [], [], [], []
    for t in range(T):
        spikes, state = b.step(dt=1e-4)
        raster.append(spikes.cpu().numpy())
        if t % 10 == 0:
            times.append(t); syn.append(state['n_synapses']); tho.append(state['n_thoughts'])
    raster = np.array(raster)

    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    ti, ni = np.where(raster)
    ax[0].scatter(ti, ni, s=0.4, c='k', alpha=0.6)
    ax[0].set(title=f'Baseline spontaneous activity (N={N})', xlabel='step', ylabel='neuron')
    ax[1].plot(times, syn, c='royalblue')
    ax[1].set(title='Synapse count (growth cone)', xlabel='step', ylabel='# synapses')
    ax[2].plot(times, tho, c='darkorange')
    ax[2].set(title='Cell assemblies ("thoughts")', xlabel='step', ylabel='# assemblies')
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_baseline.png'); fig.savefig(out, dpi=130); plt.close(fig)

    # Stats over the full run ([N, T]), not the 500-step ring buffer — a short
    # window can't reach the >=3 spikes/neuron an ISI-CV estimate needs at ~Hz rates.
    s = SpikeStatistics.compute(raster.T, 1e-4)
    return out, {'cv_isi': s['cv_isi'], 'fano': s['fano_factor'],
                 'mean_rate_hz': s['mean_rate_hz'], 'synapses': b.synapses.num_synapses()}


def fig_gamma(device, quick):
    """Structured cortex: FS interneurons out-fire RS cells + gamma oscillation (PING)."""
    _seed(1)
    N = 200 if quick else 800
    T = 1500 if quick else 4000
    b = build_cortex(N=N, columns=1, device=device, seed=1)
    exc = excitatory_indices(b); fs = fast_spiking_indices(b)
    I = torch.zeros(b.N, device=device); I[exc] = 3.0
    for _ in range(T):
        b.step(I, dt=1e-4)

    osc = b.oscillation.analyze()
    fr = b.population.firing_rate
    fs_hz = float(fr[fs].mean()) / 1e-4 if fs else 0.0
    rs_hz = float(fr[exc].mean()) / 1e-4 if exc else 0.0

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    bands = list(osc['band_power']); vals = [osc['band_power'][k] for k in bands]
    ax[0].bar(bands, vals,
              color=['#d1495b' if k == osc['dominant_band'] else '#999' for k in bands])
    ax[0].set(title=f"Oscillation spectrum (peak {osc['peak_freq_hz']:.0f} Hz)",
              ylabel='relative power')
    ax[1].bar(['FS interneuron', 'RS pyramidal'], [fs_hz, rs_hz],
              color=['#d1495b', '#3a6ea5'])
    ax[1].set(title='Cell-type firing rate', ylabel='Hz')
    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_gamma.png'); fig.savefig(out, dpi=130); plt.close(fig)

    crit = b.criticality.analyze()
    return out, {'dominant_band': osc['dominant_band'], 'peak_freq_hz': osc['peak_freq_hz'],
                 'fs_hz': fs_hz, 'rs_hz': rs_hz, 'branching_ratio': crit['branching_ratio']}


FIGURES = [('baseline', fig_baseline), ('gamma', fig_gamma)]


def main():
    ap = argparse.ArgumentParser(description='Regenerate BioNeuron figures and metrics.')
    ap.add_argument('--quick', action='store_true', help='fast smoke run (small N, few steps)')
    ap.add_argument('--gpu', action='store_true', help='use CUDA if available')
    ap.add_argument('--only', help='comma-separated figure names to run (default: all)')
    args = ap.parse_args()

    device = torch.device('cuda' if (args.gpu and torch.cuda.is_available()) else 'cpu')
    os.makedirs(FIG_DIR, exist_ok=True)
    want = set(args.only.split(',')) if args.only else {n for n, _ in FIGURES}

    print(f"reproduce.py | device={device} | quick={args.quick} | out={FIG_DIR}\n")
    manifest, metrics = [], {}
    for name, fn in FIGURES:
        if name not in want:
            continue
        t0 = time.time()
        try:
            out, m = fn(device, args.quick)
            manifest.append(out); metrics[name] = m
            print(f"[ok]   {name:10s} -> {os.path.relpath(out, HERE)}  ({time.time() - t0:.1f}s)")
        except Exception as e:                       # keep going; report and skip
            print(f"[FAIL] {name:10s}: {type(e).__name__}: {e}")

    print("\n-- validation metrics --")
    for name, m in metrics.items():
        row = ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in m.items())
        print(f"  {name}: {row}")
    print(f"\n{len(manifest)} figure(s) written to {FIG_DIR}")
    return 0 if manifest else 1


if __name__ == '__main__':
    raise SystemExit(main())
