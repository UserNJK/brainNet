"""
measure_fi.py -- the f-I curve of a lone sensory neuron of the passkey lobe.

Registered in PLAN.md ("Operating point"): the background current `bias` and the
selected-neuron current (`sel_bias`, `gain`) of the k-winners input code, and the
ping amplitudes, are read off this curve.

What is measured. A lone neuron with exactly the lobe's NeuronParams (taken from
lobe.build_lobe, so any change to the lobe's parameters is picked up), the lobe's
membrane noise (noise_std 1.5, sqrt(dt) scaling) and time step (0.5 ms), no
synapses at all (a sensory neuron receives none in the lobe either), driven by a
constant input current for 2 s. Mean firing rate per current, 5 seeds. It is run
as a BrainNet whose synapses have been cleared, one neuron per current: with no
coupling the neurons are independent, each with its own noise.

    python docs/passkey/sparse/measure_fi.py            # -> fI_curve.json next to this file

Grids:
  main (registered)   0 to 30 in steps of 0.5
  fine (supplementary, POST HOC: added after the main grid had been seen to put
        the rheobase at ~0.75, so the whole 0 -> 2 Hz -> 20 Hz range lies below
        the first main grid point beyond 0.5)   0 to 3 in steps of 0.05
The operating point (bias 0.15, ping amplitudes 0.8 / 1.65 / 3.3) was read off the
fine grid, so it is post hoc with respect to the registered grid; it is fixed in
PLAN_ADDENDUM.md item 1, before any Phase A or Phase B run. Both grids are saved
unchanged in fI_curve.json (main_grid, fine_grid, merged).

`ping_check` (also supplementary): the ping amplitudes are read off the 2 s mean
curve, but a ping lasts 50 ms and a neuron starting from rest has not adapted yet,
so its rate over the ping can differ from its 2 s mean (the first_50ms column shows
how much). ping_check measures the lone-neuron rate over the first 50 ms directly at
the three ping amplitudes (and at the background bias), over many seeds, so the report
can state the rate a ping actually delivers instead of the 20 / 50 / 100 Hz labels.

Per current: `rate_hz` is the mean over the 2 s and the 5 seeds (the registered
measurement). The same runs also give the rate in the first 50 ms and 100 ms (a
token is 100 ms, a ping 50 ms, so the onset rate before spike-frequency
adaptation builds up is what a token or ping actually delivers) and in the last
second (the adapted steady state). Those are extra columns, not a different
curve.
"""
import os, sys, io, json, time, argparse, contextlib, dataclasses
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'experiments'))   # lobe.py

import numpy as np
import torch

torch.set_num_threads(1)
from lobe import LobeConfig, build_lobe          # noqa: E402
from bioneuron.core import BrainNet              # noqa: E402

TARGETS_HZ = (20, 50, 100, 150, 200)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def lobe_neuron_params():
    """The NeuronParams every neuron of a default lobe uses (weight_scale and
    rec_scale only touch weights, which a lone neuron does not have)."""
    cfg = LobeConfig()
    with _quiet():
        return cfg, build_lobe(cfg).params


def measure(currents, params, dt, seeds, duration_s):
    """Rates [n_seeds, n_currents, 4] (Hz): full run, first 50 ms, first 100 ms,
    last second. One BrainNet per seed, one lone neuron per current."""
    cur = torch.tensor(np.asarray(currents, np.float32))
    steps = int(round(duration_s / dt))
    n50, n100 = int(round(0.05 / dt)), int(round(0.1 / dt))
    last = int(round(1.0 / dt))
    out = np.zeros((len(seeds), len(currents), 4))
    for si, seed in enumerate(seeds):
        with _quiet():
            brain = BrainNet(N=len(currents), params=params, device=torch.device('cpu'), seed=seed)
        brain.synapses.clear()                         # no synapses: the neurons are independent
        assert brain.synapses.num_synapses() == 0
        c_all = torch.zeros(len(currents))
        c_50, c_100, c_last = c_all.clone(), c_all.clone(), c_all.clone()
        for t in range(steps):
            s, _ = brain.step(cur, dt=dt)
            sf = s.float()
            c_all += sf
            if t < n50:
                c_50 += sf
            if t < n100:
                c_100 += sf
            if t >= steps - last:
                c_last += sf
        out[si, :, 0] = c_all.numpy() / duration_s
        out[si, :, 1] = c_50.numpy() / 0.05
        out[si, :, 2] = c_100.numpy() / 0.1
        out[si, :, 3] = c_last.numpy() / min(last * dt, duration_s)
    return out


def summarise(currents, R):
    return dict(currents=[float(c) for c in currents],
                rate_hz=[float(x) for x in R[:, :, 0].mean(0)],
                rate_hz_sd_over_seeds=[float(x) for x in R[:, :, 0].std(0, ddof=1)],
                rate_hz_by_seed=[[float(x) for x in row] for row in R[:, :, 0]],
                rate_first_50ms_hz=[float(x) for x in R[:, :, 1].mean(0)],
                rate_first_100ms_hz=[float(x) for x in R[:, :, 2].mean(0)],
                rate_last_1s_hz=[float(x) for x in R[:, :, 3].mean(0)])


def current_for_rate(currents, rates, target):
    """Current at which the (monotonised) mean rate first reaches `target`, by
    linear interpolation; None if the curve never gets there."""
    c, r = np.asarray(currents, float), np.maximum.accumulate(np.asarray(rates, float))
    if r[-1] < target:
        return None
    i = int(np.argmax(r >= target))
    if i == 0:
        return float(c[0])
    return float(c[i - 1] + (target - r[i - 1]) / max(r[i] - r[i - 1], 1e-12) * (c[i] - c[i - 1]))


def targets_table(currents, S):
    """Currents for <= 2 Hz and for each target rate, from the 2 s mean curve and
    (for what a 50-100 ms token or ping delivers) from the first-100-ms curve."""
    c = np.asarray(currents)
    r2 = np.asarray(S['rate_hz'])
    ok = np.where(r2 <= 2.0)[0]
    # the largest current that is still <= 2 Hz on the contiguous low-current stretch
    stretch = 0
    while stretch + 1 < len(c) and r2[stretch + 1] <= 2.0:
        stretch += 1
    t = dict(
        max_current_at_or_below_2hz=dict(
            current=float(c[stretch]), rate_hz=float(r2[stretch]),
            first_100ms_rate_hz=float(S['rate_first_100ms_hz'][stretch]),
            note="largest grid current with every smaller current also <= 2 Hz (2 s mean)"),
        current_at_2hz=current_for_rate(c, r2, 2.0))
    for hz in TARGETS_HZ:
        t[f'current_at_{hz}hz_2s_mean'] = current_for_rate(c, r2, hz)
        t[f'current_at_{hz}hz_first_100ms'] = current_for_rate(c, S['rate_first_100ms_hz'], hz)
        t[f'current_at_{hz}hz_first_50ms'] = current_for_rate(c, S['rate_first_50ms_hz'], hz)
    return t


def merge(main, fine):
    """One sorted grid from the main and fine measurements (the fine grid wins at
    the points the two share, being the same measurement at a finer resolution)."""
    pts = {}
    for S in (main, fine):
        for i, c in enumerate(S['currents']):
            pts[round(c, 6)] = {k: S[k][i] for k in
                                ('rate_hz', 'rate_first_50ms_hz', 'rate_first_100ms_hz', 'rate_last_1s_hz')}
    cs = sorted(pts)
    return dict(currents=cs, **{k: [pts[c][k] for c in cs] for k in
                                ('rate_hz', 'rate_first_50ms_hz', 'rate_first_100ms_hz', 'rate_last_1s_hz')})


PING_AMPS = (0.8, 1.65, 3.3)          # PLAN_ADDENDUM item 1: nominally 20, 50, 100 Hz
BACKGROUND_BIAS = 0.15                # PLAN_ADDENDUM item 1: the unselected neurons' current


def ping_check(params, dt, n_seeds, ms=50.0):
    """Rate (Hz) of a lone neuron over the first `ms` of a constant current, at each ping
    amplitude and at the background bias: mean and sd over n_seeds independent
    neurons (each seed its own BrainNet and noise), starting from rest."""
    amps = (BACKGROUND_BIAS,) + PING_AMPS
    R = measure(amps, params, dt, list(range(1000, 1000 + n_seeds)), ms / 1000.0)[:, :, 0]
    return dict(duration_ms=ms, n_seeds=n_seeds, currents=[float(c) for c in amps],
                nominal_hz=[None, 20, 50, 100],
                rate_hz=[float(x) for x in R.mean(0)],
                rate_hz_sd_over_seeds=[float(x) for x in R.std(0, ddof=1)],
                note="rate over the first 50 ms from rest, i.e. what a 50 ms ping delivers to a lone "
                     "neuron; compare nominal_hz, which is the 2 s mean rate at the same current "
                     "(merged.rate_hz). Seeds 1000+ (independent of the grid's seeds 0-4).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', default=os.path.join(HERE, 'fI_curve.json'))
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--duration', type=float, default=2.0, help='seconds per current')
    ap.add_argument('--ping-seeds', type=int, default=200, help='seeds of the 50 ms ping_check')
    a = ap.parse_args()
    cfg, params = lobe_neuron_params()
    seeds = list(range(a.seeds))
    t0 = time.time()
    cur_main = np.round(np.arange(0.0, 30.0 + 1e-9, 0.5), 6)
    cur_fine = np.round(np.arange(0.0, 3.0 + 1e-9, 0.05), 6)
    main_S = summarise(cur_main, measure(cur_main, params, cfg.dt, seeds, a.duration))
    print(f"main grid done ({time.time() - t0:.0f}s)", flush=True)
    fine_S = summarise(cur_fine, measure(cur_fine, params, cfg.dt, seeds, a.duration))
    print(f"fine grid done ({time.time() - t0:.0f}s)", flush=True)
    both = merge(main_S, fine_S)
    ping = ping_check(params, cfg.dt, a.ping_seeds)
    print("ping_check (lone neuron, first 50 ms, from rest): " +
          ', '.join(f"I={c:g}: {r:.1f} Hz" for c, r in zip(ping['currents'], ping['rate_hz'])), flush=True)
    res = dict(
        description="f-I curve of a lone sensory neuron of the passkey lobe (no synapses, lobe NeuronParams, "
                    "noise and dt); constant current, mean rate over the run and seeds",
        units="current in the lobe's input-current units (mV/ms; leak rheobase (V_thresh-V_rest)/tau_m = 0.75); rate in Hz",
        noise_std=cfg.noise_std, noise_sqrt_dt=bool(params.noise_sqrt_dt), dt_s=cfg.dt,
        duration_s=a.duration, seeds=seeds,
        neuron_params={k: v for k, v in dataclasses.asdict(params).items()
                       if k in ('V_rest', 'V_thresh', 'V_reset', 'tau_m', 'C_m', 't_ref', 'enable_adaptation',
                                'a_adapt', 'b_adapt', 'tau_w', 'noise_std', 'noise_sqrt_dt')},
        main_grid=main_S, fine_grid=fine_S, merged=both,
        targets=targets_table(both['currents'], both),
        ping_check=ping,
        wall_s=time.time() - t0)
    tmp = a.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, a.out)
    t = res['targets']
    print("max current with rate <= 2 Hz:", t['max_current_at_or_below_2hz'])
    print("current at 2 Hz:", t['current_at_2hz'])
    for hz in TARGETS_HZ:
        print(f"{hz:4d} Hz: 2 s mean {t[f'current_at_{hz}hz_2s_mean']}  "
              f"first 100 ms {t[f'current_at_{hz}hz_first_100ms']}  first 50 ms {t[f'current_at_{hz}hz_first_50ms']}")
    print(f"wrote {a.out}")


if __name__ == '__main__':
    main()
