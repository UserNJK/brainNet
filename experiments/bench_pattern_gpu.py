"""
bench_pattern_gpu.py — the current CPU runner vs the batched GPU engine.

CPU: `workers` concurrent processes, torch pinned to 1 thread each, every one
running pattern_battery.run_session exactly as run_pattern_study._job does.
GPU: bioneuron.pattern_gpu.run_sessions_batched at each batch size, end to end
(building the networks, the session threads, test blocks and records included).

Both run the same short session (default: the study's task and N, 60 trials,
2 legacy blocks, 4 probes per noise level) and are measured in simulation
steps, which cost the same whether they belong to a trial or a probe; the
projection to a full default session (1500 trials, 10 blocks, 20 probes,
exemplar_reps 10) uses that session's step count, computed below.

    python bench_pattern_gpu.py                       # 8 CPU workers, B = 8, 32, 64
    python bench_pattern_gpu.py --batches 8,32,64,128,256 --out bench.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'src')))


def session_steps(n_trials, n_blocks, probes, n_noise, n_exemplars, reps,
                  warmup=300, trial=240, present=120, block_every=None):
    """Steps of one legacy-mode run_session (warmup, trials, blocks, final block,
    exemplar sweep): each probe is one presentation."""
    if block_every is not None:
        n_b = len(range(0, n_trials, block_every))
    else:
        import numpy as np
        n_b = len(set(np.linspace(0, n_trials, n_blocks + 1)[:-1].astype(int)))
    per_block = (n_noise + 1) * probes                  # noise levels + novel probes
    return (warmup + n_trials * trial + (n_b + 1) * per_block * present
            + n_exemplars * reps * present)


def _cpu_job(args):
    seed, kw = args
    import contextlib, io
    import torch
    torch.set_num_threads(1)
    from bioneuron import pattern_battery as pb, core
    n = [0]
    orig = core.BrainNet.step

    def counted(self, *a, **k):
        n[0] += 1
        return orig(self, *a, **k)
    core.BrainNet.step = counted
    td = pb.task_def(kw.pop('task'))
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        pb.run_session('LEARN', seed=seed, device=torch.device('cpu'), taskdef=td,
                       verbose=False, **kw)
    return n[0], time.perf_counter() - t0


def bench_cpu(workers, kw):
    ctx = mp.get_context('spawn')
    t0 = time.perf_counter()
    with ctx.Pool(workers) as pool:
        res = pool.map(_cpu_job, [(s, dict(kw)) for s in range(workers)])
    wall = time.perf_counter() - t0
    steps = sum(n for n, _ in res)
    per = [w / n for n, w in res]
    return dict(engine='cpu', workers=workers, sessions=workers, wall_s=wall,
                steps_total=steps, steps_per_session=res[0][0],
                net_steps_per_s=steps / wall,
                ms_per_step_in_worker=1e3 * sum(per) / len(per))


def bench_gpu(B, kw):
    import contextlib, io
    import torch
    from bioneuron import pattern_battery as pb, pattern_gpu as pg
    td = pb.task_def(kw['task'])
    k = {x: v for x, v in kw.items() if x != 'task'}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        recs, eng = pg.run_sessions_batched([('LEARN', s) for s in range(B)], device='cuda',
                                            taskdef=td, verbose=False, return_engine=True, **k)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return dict(engine='gpu', batch=B, sessions=B, wall_s=wall,
                steps_per_session=eng.n_steps, steps_total=eng.n_steps * B,
                net_steps_per_s=eng.n_steps * B / wall,
                ms_per_batched_step=1e3 * wall / eng.n_steps,
                gpu_peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20,
                cuda_graphs=len(eng.graphs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batches', default='8,32,64')
    ap.add_argument('--task', default='random')
    ap.add_argument('--N', type=int, default=200)
    ap.add_argument('--trials', type=int, default=60)
    ap.add_argument('--blocks', type=int, default=2)
    ap.add_argument('--probes', type=int, default=4)
    ap.add_argument('--exemplar-reps', type=int, default=2)
    ap.add_argument('--skip-cpu', action='store_true')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    kw = dict(task=a.task, N=a.N, n_trials=a.trials, n_test_blocks=a.blocks,
              probes_per_noise=a.probes, exemplar_reps=a.exemplar_reps)
    from bioneuron import pattern_battery as pb
    td = pb.task_def(a.task)
    n_ex = sum(len(E) for E in (td.holdout or td.exemplars))
    full = session_steps(1500, 10, 20, len(td.noise_levels), n_ex, 10)
    short = session_steps(a.trials, a.blocks, a.probes, len(td.noise_levels), n_ex,
                          a.exemplar_reps)
    print(f"task {a.task}, N {a.N}: benchmark session {short} steps; a full default "
          f"session (1500 trials) is {full} steps", flush=True)
    rows = []
    if not a.skip_cpu:
        r = bench_cpu(a.workers, kw)
        rows.append(r)
        print(f"CPU {a.workers} workers: {r['wall_s']:.1f} s wall, "
              f"{r['ms_per_step_in_worker']:.2f} ms/step in each worker", flush=True)
    for B in [int(x) for x in a.batches.split(',') if x]:
        r = bench_gpu(B, kw)
        rows.append(r)
        print(f"GPU B={B}: {r['wall_s']:.1f} s wall, {r['ms_per_batched_step']:.3f} ms per "
              f"batched step, peak {r['gpu_peak_mib']:.0f} MiB", flush=True)
    assert all(r['steps_per_session'] == short for r in rows), \
        [(r['engine'], r['steps_per_session']) for r in rows]
    print(f"\n{'engine':14s} {'net-steps/s':>12s} {'us/net-step':>12s} "
          f"{'sessions/h*':>12s} {'trials/h*':>12s} {'vs CPU':>7s}")
    base = rows[0]['net_steps_per_s'] if not a.skip_cpu else None
    for r in rows:
        r['full_sessions_per_hour'] = r['net_steps_per_s'] * 3600 / full
        r['full_trials_per_hour'] = r['full_sessions_per_hour'] * 1500
        r['speedup_vs_cpu'] = r['net_steps_per_s'] / base if base else None
        name = f"cpu x{r['workers']}" if r['engine'] == 'cpu' else f"gpu B={r['batch']}"
        print(f"{name:14s} {r['net_steps_per_s']:12.0f} {1e6 / r['net_steps_per_s']:12.1f} "
              f"{r['full_sessions_per_hour']:12.1f} {r['full_trials_per_hour']:12.0f} "
              f"{(r['speedup_vs_cpu'] or float('nan')):7.1f}")
    print("* projected for full default 1500-trial sessions from the measured step rate")
    if a.out:
        import torch, platform
        meta = dict(kw=kw, full_session_steps=full, bench_session_steps=short,
                    cpu=platform.processor(), cpu_count=os.cpu_count(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    torch=torch.__version__)
        with open(a.out, 'w') as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
        print(f"wrote {a.out}")


if __name__ == '__main__':
    main()
