"""
run_pattern_study.py — multi-seed pattern-recognition study + publication figures.

Runs `pattern_battery` across seeds x conditions in parallel worker processes and
writes docs/pattern_study.json (aggregated) and docs/pattern_figs/*.png.

    python run_pattern_study.py                 # full study
    python run_pattern_study.py --trials 600 --seeds 2 --workers 6
    python run_pattern_study.py --figures-only  # re-draw from existing JSON

Each worker pins torch to a single thread: the per-step cost here is dominated by
small dense [N,N] plasticity ops, where torch's intra-op threading mostly adds
synchronisation overhead, and oversubscribing 6 processes x 8 threads on 8 cores
is far worse than 6 x 1.

Long runs (opt-in; without --out-dir everything is exactly as before):

    python run_pattern_study.py --task rowcount --N 150 --lr 0.005 \\
        --trials 6000 --trials-by-cond FROZEN=600 --plan LEARN:8,SHUFFLED:8,HOMEO:8,FROZEN:8 \\
        --block-mode balanced --block-every 120 --workers 4 --out-dir <DIR>
    ... the same line plus --resume              # after a crash or Ctrl-C

  <DIR>/sessions/<COND>_s<seed>.json   each session, written atomically when it ends
  <DIR>/sessions/<COND>_s<seed>.error.txt   traceback of a session that failed
  <DIR>/partial/<COND>_s<seed>.json    trajectory so far, after every block/batch
  <DIR>/logs/<COND>_s<seed>.log        one flushed line per block and per batch
  <DIR>/aggregate.json, <DIR>/figs/    built from every file in sessions/

Sessions are started seed-major (seed 0 in every condition, then seed 1, ...)
so a run stopped early still leaves complete paired seeds. Every session runs in
its own process: if one is killed from outside (out of memory, a native crash,
someone ending one python.exe) only that session is affected, and it is restarted
from trial 0 up to --crash-retries times. Ctrl-C stops the workers, aggregates
what has finished and exits with code 130; --resume picks up from there.

Batched GPU engine (opt-in; the default --engine cpu is everything above):

    python run_pattern_study.py --engine gpu --batch 64 ...   # any line above

runs --batch sessions at a time as ONE simulation on the GPU
(bioneuron.pattern_gpu), each still the unmodified run_session. Records gain an
`engine` key. They are repeatable bit for bit and independent of which sessions
share a batch, but they are NOT the CPU runner's numbers: the noise comes from a
per-session CUDA generator. --grow works in both --degree-mode settings; the
injection hooks are not supported;
with --out-dir a failure fails its whole batch, and there is no crash-retry.
"""
from __future__ import annotations
import os, sys, json, time, argparse
import collections, contextlib, datetime, glob, hashlib, io, multiprocessing, platform
import subprocess, tempfile, traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import connection as mp_connection

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.abspath(os.path.join(HERE, '..', 'docs'))
FIGS = os.path.join(DOCS, 'pattern_figs')
JSON_PATH = os.path.join(DOCS, 'pattern_study.json')

# Okabe-Ito, the palette already standard in this repo (run_desire_study.py).
# Validated for this 3-slot categorical use: lightness band, chroma floor,
# adjacent-pair CVD separation and normal-vision floor all pass; the amber slot
# sits below 3:1 against the surface, so every series is also direct-labelled.
# HOMEO (opt-in) takes the Okabe-Ito reddish purple, also direct-labelled.
COND_COLOR = {'LEARN': '#0072B2', 'SHUFFLED': '#E69F00', 'FROZEN': '#009E73',
              'HOMEO': '#CC79A7'}
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'
CEILING = '#6b6b6b'


def _style(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(MUTED); ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


# ── worker ────────────────────────────────────────────────────────
def _job(spec):
    """Run one (condition, seed) session in this worker process."""
    cond, seed, kw = spec
    import torch
    torch.set_num_threads(1)
    from bioneuron import pattern_battery as pb
    t0 = time.time()
    r = pb.run_session(cond, seed=seed, device=torch.device('cpu'),
                       verbose=False, **kw)
    r['wall_s'] = time.time() - t0
    ft = r['final_test']
    print(f"  done {cond:9s} seed {seed} in {r['wall_s']/60:.1f} min "
          + ' '.join(f'nu{k}={v:.2f}' for k, v in ft.items())
          + f" | sel {r['sel_initial']:+.2f}->{r['sel_final']:+.2f}", flush=True)
    return r


def run(plan, workers, **kw):
    """plan: list of (condition, seed). Longest-first ordering keeps the pool busy."""
    cost = {'LEARN': 0, 'SHUFFLED': 1, 'HOMEO': 1.5, 'FROZEN': 2}
    specs = [(c, s, kw) for c, s in sorted(plan, key=lambda cs: cost.get(cs[0], 9))]
    conds = sorted({c for c, _ in plan}, key=lambda c: cost.get(c, 9))
    print(f"{len(specs)} sessions ({', '.join(f'{c}x{sum(1 for cc, _ in plan if cc == c)}' for c in conds)}), "
          f"{workers} workers, {kw.get('n_trials')} trials each")
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_job, specs):
            out.append(r)
    print(f"TOTAL {(time.time()-t0)/60:.1f} min")
    return out


# ── incremental, crash-safe runner (--out-dir) ───────────────────
# `run` above keeps every session in memory and writes one JSON at the very end:
# one exception, a crash or Ctrl-C loses everything, and workers print nothing
# until a session ends. With --out-dir each session owns its files instead, so a
# multi-hour run can lose at most the sessions still in flight — and not even
# their curves, which are checkpointed after every test block and batch.

def _utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _sname(cond, seed):
    return f"{cond}_s{seed}"


def _paths(out_dir, name):
    return dict(final=os.path.join(out_dir, 'sessions', name + '.json'),
                error=os.path.join(out_dir, 'sessions', name + '.error.txt'),
                partial=os.path.join(out_dir, 'partial', name + '.json'),
                # a finished session whose final file could not be written is parked
                # here (outside sessions/, so it is never aggregated by accident);
                # --resume promotes it instead of rerunning the session
                rescue=os.path.join(out_dir, 'partial', name + '.final.json'),
                log=os.path.join(out_dir, 'logs', name + '.log'))

# Waits (s) between attempts to write a finished session's file. The rename inside
# _atomic_write already retries for ~20 s; this outer layer rides out a longer
# lock (a virus scanner, a sync client) before the result is parked instead.
FINAL_WRITE_RETRY_S = (5, 15, 30, 60)
DEFAULT_CRASH_RETRIES = 2


def _atomic_write(path, text):
    """
    Write `text` to `path` atomically: a temp file in the same directory,
    flushed and fsynced, then os.replace — a crash or a concurrent reader sees
    the old file or the new one, never half of one. The rename is retried
    briefly because on Windows it fails while another process holds the target
    open (e.g. someone tailing a partial file).
    """
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.',
                               suffix='.tmp', dir=d)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        for k in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if k == 19:
                    raise
                time.sleep(0.1 * (k + 1))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _atomic_json(path, obj):
    _atomic_write(path, json.dumps(obj, indent=1))


def _remove(path):
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)


def _fmt(v, f='.3f'):
    return 'n/a' if v is None or not np.isfinite(v) else format(v, f)


def _save_final(P, r, line):
    """
    Write a finished session's file. A write that fails (a scanner or sync client
    holding the file, a full disk) is retried over a couple of minutes; if it never
    succeeds the result is parked at P['rescue'] — so the simulation is not lost and
    --resume can promote it — and OSError is raised for the caller to record.
    """
    err = None
    for k, wait in enumerate((0,) + tuple(FINAL_WRITE_RETRY_S)):
        time.sleep(wait)
        try:
            _atomic_json(P['final'], r)
            return
        except OSError as e:
            err = e
            line(f"# final write failed ({type(e).__name__}: {e}); attempt {k + 1}")
    try:
        _atomic_json(P['rescue'], r)
        where = P['rescue']
    except OSError as e:
        where = f"nowhere (the rescue copy failed too: {e})"
    raise OSError(f"could not write {P['final']} ({err!r}); the finished result is "
                  f"parked at {where}")


def _job_dir(spec):
    """
    Run one (condition, seed) session and own its files: the log, the partial
    trajectory after every block and batch, and finally the session JSON (then the
    partial is removed). Never raises for an ordinary failure — that goes to
    <name>.error.txt with its traceback and comes back as a record, so the other
    sessions carry on and the partial file keeps the curve up to the failure.

    spec: dict(cond, seed, kw, out_dir, run_config, code, attempt, and the test
    hooks fail_at / crash_at / crash_n — an exception at the first checkpoint at
    or after trial `fail_at`; a hard process death (no traceback, no cleanup) on
    each of the first `crash_n` attempts at the first checkpoint at or after
    trial `crash_at`).
    """
    cond, seed, kw = spec['cond'], spec['seed'], spec['kw']
    out_dir, code, attempt = spec['out_dir'], spec['code'], spec.get('attempt', 0)
    fail_at, crash_at = spec.get('fail_at'), spec.get('crash_at')
    name = _sname(cond, seed)
    P = _paths(out_dir, name)
    t0 = time.time()
    with open(P['log'], 'a', encoding='utf-8') as log:
        def line(msg):
            log.write(msg + '\n'); log.flush()

        line(f"# {_utc()} start {name} pid {os.getpid()} attempt {attempt + 1} "
             f"n_trials {kw['n_trials']} block_mode {kw.get('block_mode', 'legacy')}")
        train_key = f"{kw['taskdef'].train_noise:.2f}"
        last = dict(held=None, sweep=None, at=None)

        def progress(kind, snap):
            # Checkpoint first, so even an injected failure leaves the curve. A
            # checkpoint that cannot be written (a Windows scanner holding the
            # file, a full disk) is logged and skipped rather than killing an
            # hour of simulation; the final write below is the one that counts.
            try:
                _atomic_json(P['partial'], snap)
            except OSError as e:
                line(f"# partial checkpoint failed: {type(e).__name__}: {e}")
            rate = snap['rate_trace'][-1] if snap['rate_trace'] else None
            ro = snap['ro_trace'][-1] if snap['ro_trace'] else None
            el = time.time() - t0
            if kind == 'block':
                b = snap['test_blocks'][-1]
                acc = b['acc_by_noise']
                last.update(held=b.get('heldout_acc', acc.get(train_key,
                                                             next(iter(acc.values())))),
                            sweep=b.get('train_sweep_acc'), at=b['trial'])
                extra = (f" | silent {b['heldout_silent']} tied {b['heldout_tied']}"
                         if 'heldout_silent' in b else '')
                line(f"block trial {snap['trial']:6d} | held-out {_fmt(last['held'])}"
                     f" | train-sweep {_fmt(last['sweep'])}{extra}"
                     f" | rate {_fmt(rate, '.2f')} Hz | readout w {_fmt(ro, '.4f')}"
                     f" | {el:.1f} s")
            else:
                d = snap.get('diag_trace') or [{}]
                stim = d[-1].get('rate_stim_hz', {}).get('all')
                line(f"batch trial {snap['trial']:6d} | train acc {_fmt(snap['train_curve'][-1])}"
                     f" | held-out {_fmt(last['held'])} (trial {last['at']})"
                     f" | train-sweep {_fmt(last['sweep'])}"
                     f" | rate {_fmt(rate, '.2f')} Hz (stim {_fmt(stim, '.2f')})"
                     f" | readout w {_fmt(ro, '.4f')} | {el:.1f} s")
            # An orphan (the runner was killed outright) must not keep computing for
            # hours and then race a later --resume for the same files.
            parent = multiprocessing.parent_process()
            if parent is not None and not parent.is_alive():
                line(f"# {_utc()} the runner process is gone; stopping (partial kept)")
                os._exit(3)
            if fail_at is not None and snap['trial'] >= fail_at:
                raise RuntimeError(f"injected failure at trial {snap['trial']} "
                                   f"(--inject-failure test hook)")
            if (crash_at is not None and attempt < spec.get('crash_n', 1)
                    and snap['trial'] >= crash_at):
                line(f"# {_utc()} injected hard crash (--inject-crash test hook)")
                os._exit(77)

        try:
            import torch
            torch.set_num_threads(1)
            from bioneuron import pattern_battery as pb
            with contextlib.redirect_stdout(log):          # [BrainNet] chatter
                r = pb.run_session(cond, seed=seed, device=torch.device('cpu'),
                                   verbose=False, progress=progress, **kw)
            r['wall_s'] = time.time() - t0
            r['run_config'] = spec['run_config']
            r['code_sha256'] = code                    # the src this session ran with
            _save_final(P, r, line)
            _remove(P['partial']); _remove(P['rescue']); _remove(P['error'])
            line(f"# {_utc()} done {name} in {r['wall_s']:.1f} s | final "
                 + ' '.join(f"nu{k}={v:.3f}" for k, v in r['final_test'].items()))
            return dict(name=name, condition=cond, seed=seed, ok=True,
                        wall_s=r['wall_s'], final_test=r['final_test'])
        except KeyboardInterrupt:
            # Ctrl-C reaches every process on the console. Not a failure of the
            # session: no error file, the partial stays, --resume reruns it.
            with contextlib.suppress(OSError):
                line(f"# {_utc()} INTERRUPTED {name} after {time.time() - t0:.1f} s "
                     f"(partial kept)")
            return dict(name=name, condition=cond, seed=seed, ok=False,
                        interrupted=True, wall_s=time.time() - t0, error='interrupted')
        except Exception:
            tb = traceback.format_exc()
            with contextlib.suppress(OSError):             # best effort: the record
                _atomic_write(P['error'], f"{name} failed at {_utc()} after "
                                          f"{time.time() - t0:.1f} s\n\n{tb}")
            with contextlib.suppress(OSError):             # below is returned anyway
                line(f"# {_utc()} FAILED {name}: {tb.strip().splitlines()[-1]}")
            return dict(name=name, condition=cond, seed=seed, ok=False,
                        wall_s=time.time() - t0, error=tb.strip().splitlines()[-1])


def _worker_main(spec, conn):
    """
    Entry point of one session's own process. _job_dir owns every ordinary outcome;
    this wrapper only makes sure the runner hears back from whatever escapes it (an
    interrupt outside the simulation loop, a log file that cannot be opened).
    """
    name = _sname(spec['cond'], spec['seed'])
    try:
        res = _job_dir(spec)
    except BaseException as e:
        intr = isinstance(e, KeyboardInterrupt)
        tb = traceback.format_exc()
        if not intr:
            with contextlib.suppress(OSError):
                _atomic_write(_paths(spec['out_dir'], name)['error'],
                              f"{name} failed at {_utc()}\n\n{tb}")
        res = dict(name=name, condition=spec['cond'], seed=spec['seed'], ok=False,
                   interrupted=intr, wall_s=float('nan'),
                   error=tb.strip().splitlines()[-1])
    with contextlib.suppress(OSError, ValueError):     # the runner may be gone
        conn.send(res)
    conn.close()


def _check_existing(path, cond, seed, cfg, code=None):
    """(usable, reason) for an existing final session file."""
    try:
        with open(path, encoding='utf-8') as f:
            r = json.load(f)
    except Exception as e:                       # truncated / corrupt -> rerun
        return False, f"unreadable ({type(e).__name__}: {e})"
    if not isinstance(r, dict) or r.get('condition') != cond or r.get('seed') != seed:
        return False, f"holds {r.get('condition') if isinstance(r, dict) else '?'}" \
                      f" seed {r.get('seed') if isinstance(r, dict) else '?'}"
    missing = [k for k in ('final_test', 'train_curve', 'test_blocks') if k not in r]
    if missing:
        return False, f"incomplete (no {', '.join(missing)})"
    if r.get('run_config') != cfg:
        diff = sorted(k for k in set(cfg) | set(r.get('run_config') or {})
                      if (r.get('run_config') or {}).get(k) != cfg.get(k))
        raise SystemExit(f"{path} was run with different settings ({', '.join(diff)}); "
                         f"refusing to mix them in one aggregate — use a fresh --out-dir")
    if code is not None and r.get('code_sha256') != code:
        old = r.get('code_sha256') or {}
        diff = sorted(k for k in set(code) | set(old) if old.get(k) != code.get(k))
        print(f"  WARNING {os.path.basename(path)} came from different source "
              f"({', '.join(diff) or 'no hashes recorded'}); keeping it, and the "
              f"aggregate's meta.provenance lists every variant", flush=True)
    return True, 'ok'


def _start(ctx, spec):
    """Start one session in its own process; its result comes back over a private pipe."""
    rx, tx = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_worker_main, args=(spec, tx), daemon=True,
                    name=_sname(spec['cond'], spec['seed']))
    p.start()
    tx.close()           # drop the parent's copy, or a dead child never shows as EOF
    return dict(proc=p, conn=rx, spec=spec, t0=time.time())


def _finished(a):
    """The result record of a session process once it has ended, else None."""
    got = None
    try:
        if a['conn'].poll():
            got = a['conn'].recv()
    except (EOFError, OSError):              # the process died with nothing sent
        got = None
    if got is None and a['proc'].is_alive():
        return None
    a['proc'].join(60)
    if a['proc'].is_alive():                 # result sent but stuck in interpreter exit
        a['proc'].terminate(); a['proc'].join(10)
    with contextlib.suppress(OSError):
        a['conn'].close()
    if got is not None:
        return got
    s = a['spec']
    return dict(name=_sname(s['cond'], s['seed']), condition=s['cond'], seed=s['seed'],
                ok=False, crashed=True, wall_s=time.time() - a['t0'],
                error=f"worker process died abruptly (exit code {a['proc'].exitcode})")


def _reap(a):
    """Stop a session process that is still running (interrupt) and release its pipe."""
    if a['proc'].is_alive():
        a['proc'].terminate()
    a['proc'].join(10)
    with contextlib.suppress(OSError):
        a['conn'].close()


def run_dir(plan, workers, kw_for, cfg_for, out_dir, resume=False, hooks=None,
            retries=DEFAULT_CRASH_RETRIES, code=None):
    """
    The --out-dir runner. plan: list of (condition, seed); kw_for(cond) gives that
    condition's run_session kwargs and cfg_for(cond) its JSON-comparable settings
    fingerprint, stored in each session file and checked on --resume. `code` is
    src_hashes(): stored in each session so a resumed aggregate can say which
    source produced which session. `hooks` are the test hooks, {(cond, seed):
    dict(fail_at=, crash_at=, crash_n=)} (see _job_dir).

    Every session gets its OWN process (at most `workers` at a time, started in
    seed-major order). A session killed from outside — out of memory, a native
    crash, one python.exe ended by hand — therefore costs only that session: it is
    restarted from trial 0, up to `retries` times, then recorded as failed. A
    Python exception inside a session is deterministic and never retried. Ctrl-C
    stops the workers (their partials stay) and returns interrupted=True.

    Returns (results of the sessions run now, names skipped as already done,
    interrupted).
    """
    for sub in ('sessions', 'partial', 'logs', 'figs'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for sub in ('sessions', 'partial', 'logs'):          # left by a killed writer
        for f in glob.glob(os.path.join(out_dir, sub, '.*.tmp')):
            _remove(f)
    rank = {c: i for i, c in enumerate(['LEARN', 'SHUFFLED', 'HOMEO', 'FROZEN'])}
    order = sorted(plan, key=lambda cs: (cs[1], rank.get(cs[0], 9)))   # seed-major
    todo, skipped = [], []
    for c, s in order:
        name = _sname(c, s)
        P = _paths(out_dir, name)
        have = [p for p in (P['final'], P['rescue']) if os.path.exists(p)]
        if have:
            if not resume:
                raise SystemExit(f"{have[0]} already exists: pass --resume to keep "
                                 f"finished sessions, or use a fresh --out-dir")
            ok, why = _check_existing(have[0], c, s, cfg_for(c), code)
            if ok and have[0] == P['rescue']:        # finished, but its file never landed
                try:
                    with open(P['rescue'], encoding='utf-8') as f:
                        _atomic_write(P['final'], f.read())
                    _remove(P['rescue']); _remove(P['error'])
                    print(f"  {name}: promoted the parked result of an earlier run")
                except OSError as e:
                    ok, why = False, f"parked result could not be promoted ({e})"
            if ok:
                skipped.append(name)
                continue
            print(f"  {name}: existing file {why}; rerunning")
        todo.append((c, s))
    n_workers = max(1, min(workers, len(todo)))
    print(f"{len(order)} sessions planned, {len(skipped)} already done, "
          f"{len(todo)} to run, {n_workers} workers -> {out_dir}", flush=True)
    results = []
    if not todo:
        return results, skipped, False

    def make_spec(c, s, attempt):
        h = (hooks or {}).get((c, s), {})
        return dict(cond=c, seed=s, kw=kw_for(c), out_dir=out_dir, run_config=cfg_for(c),
                    code=code, attempt=attempt, fail_at=h.get('fail_at'),
                    crash_at=h.get('crash_at'), crash_n=h.get('crash_n', 1))

    trials = {c: kw_for(c)['n_trials'] for c, _ in todo}
    total, done = sum(trials[c] for c, _ in todo), 0
    ok_trials, ok_wall = 0, 0.0          # finished sessions: what a trial costs here
    t0 = time.time()
    ctx = multiprocessing.get_context('spawn')
    queue = collections.deque((c, s, 0) for c, s in todo)      # seed-major FIFO
    active, interrupted = {}, False
    try:
        while queue or active:
            while queue and len(active) < n_workers:
                c, s, attempt = queue.popleft()
                active[_sname(c, s)] = _start(ctx, make_spec(c, s, attempt))
            mp_connection.wait([x for a in active.values()
                                for x in (a['conn'], a['proc'].sentinel)], timeout=0.5)
            for name in list(active):
                a = active[name]
                res = _finished(a)
                if res is None:
                    continue
                del active[name]
                c, s, attempt = a['spec']['cond'], a['spec']['seed'], a['spec']['attempt']
                if res.get('interrupted'):         # Ctrl-C hit the worker first
                    interrupted = True
                    break
                P = _paths(out_dir, name)
                if res.get('crashed') and attempt < retries:
                    print(f"  {name}: {res['error']} after {res['wall_s'] / 60:.1f} min; "
                          f"restarting from trial 0 (retry {attempt + 1}/{retries})",
                          flush=True)
                    with contextlib.suppress(OSError), \
                            open(P['log'], 'a', encoding='utf-8') as lg:
                        lg.write(f"# {_utc()} {res['error']}; restarting "
                                 f"(retry {attempt + 1}/{retries})\n")
                    queue.appendleft((c, s, attempt + 1))   # keep paired seeds together
                    continue
                if res.get('crashed'):             # out of retries
                    res['error'] += f" (attempt {attempt + 1} of {retries + 1})"
                    with contextlib.suppress(OSError):
                        _atomic_write(P['error'], f"{name}: {res['error']}\n")
                res['restarts'] = attempt
                results.append(res)
                done += trials[c]
                if res['ok']:
                    ok_trials += trials[c]; ok_wall += res['wall_s']
                el = time.time() - t0
                # Remaining trials (sessions in flight counted whole, so a slight
                # overestimate) at the measured per-trial wall time, spread over the
                # workers that will still have something to do.
                left = len(todo) - len(results)
                eta = (ok_wall / ok_trials * (total - done) / max(1, min(n_workers, left))
                       if ok_trials and left else 0.0)
                what = (' '.join(f"nu{kk}={v:.3f}" for kk, v in res['final_test'].items())
                        if res['ok'] else f"FAILED: {res['error']}")
                print(f"  [{len(results)}/{len(todo)}] {name:12s} "
                      f"{res['wall_s'] / 60:6.1f} min | {what} | elapsed {el / 60:.1f} min"
                      f" | ETA {eta / 60:.0f} min", flush=True)
            if interrupted:
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        running = list(active)
        for a in active.values():
            _reap(a)
    if interrupted:
        print(f"\ninterrupted: stopped {len(running)} running session(s) "
              f"({', '.join(running) or 'none'}) and {len(queue)} not yet started. "
              f"Finished sessions are kept; rerun the same command with --resume.",
              flush=True)
    print(f"TOTAL {(time.time() - t0) / 60:.1f} min")
    return results, skipped, interrupted


# ── batched GPU engine (--engine gpu) ─────────────────────────────
# Opt-in. Sessions run `batch` at a time as ONE batched simulation on the GPU
# (bioneuron.pattern_gpu): each session is still the unmodified run_session, so
# its record has the same keys, plus `engine`. Results are repeatable bit for bit
# and do not depend on which sessions share a batch, but they are NOT the CPU
# runner's numbers: the noise comes from a per-session CUDA generator, and
# float32 sums run in a different order (see pattern_gpu's docstring).
def _gpu_engine_info(batch):
    import torch
    from bioneuron import pattern_gpu as pg
    return dict(name='pattern_gpu', batch=batch, noise='philox',
                philox_seed_base=pg.PHILOX_SEED_BASE,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch=torch.__version__)


def _gpu_groups(todo, kw_for, batch):
    """Seed-major chunks of at most `batch` sessions that share run_session kwargs
    (a batch needs one call schedule, so e.g. --trials-by-cond splits it)."""
    groups = collections.OrderedDict()
    for c, s in todo:
        groups.setdefault(json.dumps(kw_for(c)['n_trials']), []).append((c, s))
    for members in groups.values():
        for i in range(0, len(members), batch):
            yield members[i:i + batch]


def run_gpu(plan, batch, **kw):
    """The in-memory runner (`run`) on the batched GPU engine."""
    import torch
    from bioneuron import pattern_gpu as pg
    if not torch.cuda.is_available():
        raise SystemExit("--engine gpu needs CUDA")
    rank = {'LEARN': 0, 'SHUFFLED': 1, 'HOMEO': 2, 'FROZEN': 3}
    order = sorted(plan, key=lambda cs: (cs[1], rank.get(cs[0], 9)))
    info = _gpu_engine_info(batch)
    print(f"{len(order)} sessions, batched GPU engine, batch {batch}, "
          f"{kw.get('n_trials')} trials each")
    t0, out = time.time(), []
    for chunk in _gpu_groups(order, lambda c: kw, batch):
        tb = time.time()
        rs = pg.run_sessions_batched(chunk, device='cuda', verbose=False, **kw)
        wall = time.time() - tb
        for r in rs:
            r['wall_s'] = wall
            r['engine'] = dict(info, batch_size=len(chunk))
            ft = r['final_test']
            print(f"  done {r['condition']:9s} seed {r['seed']} "
                  + ' '.join(f'nu{k}={v:.2f}' for k, v in ft.items())
                  + f" | sel {r['sel_initial']:+.2f}->{r['sel_final']:+.2f}", flush=True)
        out.extend(rs)
        print(f"  batch of {len(chunk)} in {wall / 60:.1f} min", flush=True)
    print(f"TOTAL {(time.time()-t0)/60:.1f} min")
    return out


def run_dir_gpu(plan, batch, kw_for, cfg_for, out_dir, resume=False, code=None):
    """
    run_dir on the batched GPU engine: the same files (sessions/, partial/, logs/,
    resume and settings checks), but sessions run `batch` at a time in THIS
    process. A Python exception fails the whole batch (each session gets the
    traceback in its .error.txt); there is no crash-retry, because there is no
    per-session process to restart. Returns (results, skipped, interrupted).
    """
    import torch
    from bioneuron import pattern_gpu as pg
    if not torch.cuda.is_available():
        raise SystemExit("--engine gpu needs CUDA")
    for sub in ('sessions', 'partial', 'logs', 'figs'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for sub in ('sessions', 'partial', 'logs'):
        for f in glob.glob(os.path.join(out_dir, sub, '.*.tmp')):
            _remove(f)
    rank = {c: i for i, c in enumerate(['LEARN', 'SHUFFLED', 'HOMEO', 'FROZEN'])}
    order = sorted(plan, key=lambda cs: (cs[1], rank.get(cs[0], 9)))   # seed-major
    todo, skipped = [], []
    for c, s in order:                       # resume logic as in run_dir
        name = _sname(c, s)
        P = _paths(out_dir, name)
        have = [p for p in (P['final'], P['rescue']) if os.path.exists(p)]
        if have:
            if not resume:
                raise SystemExit(f"{have[0]} already exists: pass --resume to keep "
                                 f"finished sessions, or use a fresh --out-dir")
            ok, why = _check_existing(have[0], c, s, cfg_for(c), code)
            if ok and have[0] == P['rescue']:
                try:
                    with open(P['rescue'], encoding='utf-8') as f:
                        _atomic_write(P['final'], f.read())
                    _remove(P['rescue']); _remove(P['error'])
                    print(f"  {name}: promoted the parked result of an earlier run")
                except OSError as e:
                    ok, why = False, f"parked result could not be promoted ({e})"
            if ok:
                skipped.append(name)
                continue
            print(f"  {name}: existing file {why}; rerunning")
        todo.append((c, s))
    print(f"{len(order)} sessions planned, {len(skipped)} already done, "
          f"{len(todo)} to run, batched GPU engine (batch {batch}) -> {out_dir}", flush=True)
    results, interrupted, t0 = [], False, time.time()
    info = _gpu_engine_info(batch)
    try:
        for chunk in _gpu_groups(todo, kw_for, batch):
            tb = time.time()
            logs = {}
            for c, s in chunk:
                logs[(c, s)] = open(_paths(out_dir, _sname(c, s))['log'], 'a', encoding='utf-8')
                logs[(c, s)].write(f"# {_utc()} start {_sname(c, s)} batched GPU engine, "
                                   f"batch of {len(chunk)}, n_trials {kw_for(c)['n_trials']}\n")
                logs[(c, s)].flush()

            def progress_for(c, s):
                P, lg = _paths(out_dir, _sname(c, s)), logs[(c, s)]

                def progress(kind, snap):
                    try:
                        _atomic_json(P['partial'], snap)
                    except OSError as e:
                        lg.write(f"# partial checkpoint failed: {type(e).__name__}: {e}\n")
                    tc = snap['train_curve']
                    lg.write(f"{kind} trial {snap['trial']:6d} | train acc "
                             f"{_fmt(tc[-1] if tc else None)} | {time.time() - tb:.1f} s\n")
                    lg.flush()
                return progress

            specs = [(c, s, dict(kw_for(c), progress=progress_for(c, s))) for c, s in chunk]
            try:
                with contextlib.redirect_stdout(io.StringIO()):     # [BrainNet] chatter
                    recs = pg.run_sessions_batched(specs, device='cuda', verbose=False)
                err = None
            except KeyboardInterrupt:
                interrupted = True
                for lg in logs.values():
                    lg.write(f"# {_utc()} INTERRUPTED (partial kept)\n"); lg.close()
                break
            except Exception:
                err = traceback.format_exc()
            wall = time.time() - tb
            for (c, s), lg in logs.items():
                name = _sname(c, s)
                P = _paths(out_dir, name)
                if err is not None:
                    with contextlib.suppress(OSError):
                        _atomic_write(P['error'], f"{name} failed at {_utc()} (batched GPU "
                                                  f"engine, batch of {len(chunk)})\n\n{err}")
                    lg.write(f"# {_utc()} FAILED {name}: {err.strip().splitlines()[-1]}\n")
                    results.append(dict(name=name, condition=c, seed=s, ok=False,
                                        wall_s=wall, error=err.strip().splitlines()[-1],
                                        restarts=0))
                else:
                    r = recs[chunk.index((c, s))]
                    r['wall_s'] = wall
                    r['engine'] = dict(info, batch_size=len(chunk))
                    r['run_config'] = cfg_for(c)
                    r['code_sha256'] = code
                    try:
                        _save_final(P, r, lambda m, _lg=lg: _lg.write(m + '\n'))
                        _remove(P['partial']); _remove(P['rescue']); _remove(P['error'])
                        lg.write(f"# {_utc()} done {name} in {wall:.1f} s (batch) | final "
                                 + ' '.join(f"nu{k}={v:.3f}" for k, v in r['final_test'].items())
                                 + '\n')
                        results.append(dict(name=name, condition=c, seed=s, ok=True,
                                            wall_s=wall, final_test=r['final_test'], restarts=0))
                    except OSError as e:
                        results.append(dict(name=name, condition=c, seed=s, ok=False,
                                            wall_s=wall, error=str(e), restarts=0))
                lg.close()
            print(f"  batch of {len(chunk)} ({chunk[0][0]} s{chunk[0][1]} .. "
                  f"{chunk[-1][0]} s{chunk[-1][1]}) {'FAILED' if err else 'done'} in "
                  f"{wall / 60:.1f} min | {len(results)}/{len(todo)} sessions | elapsed "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    if interrupted:
        print("\ninterrupted: finished sessions are kept; rerun the same command with "
              "--resume.", flush=True)
    print(f"TOTAL {(time.time() - t0) / 60:.1f} min")
    return results, skipped, interrupted


def load_sessions(out_dir):
    """Every final session file in <out_dir>/sessions, in condition-then-seed order."""
    rank = {c: i for i, c in enumerate(['LEARN', 'SHUFFLED', 'HOMEO', 'FROZEN'])}
    out = []
    for f in sorted(glob.glob(os.path.join(out_dir, 'sessions', '*.json'))):
        try:
            with open(f, encoding='utf-8') as fh:
                out.append(json.load(fh))
        except Exception as e:
            print(f"  skipping unreadable {f}: {type(e).__name__}: {e}")
    return sorted(out, key=lambda r: (rank.get(r['condition'], 9), r['seed']))


def failures_in(out_dir):
    """Sessions with an error file and no final file (still failed)."""
    out = []
    for f in sorted(glob.glob(os.path.join(out_dir, 'sessions', '*.error.txt'))):
        name = os.path.basename(f)[:-len('.error.txt')]
        if os.path.exists(os.path.join(out_dir, 'sessions', name + '.json')):
            continue
        with open(f, encoding='utf-8') as fh:
            lines = fh.read().strip().splitlines()
        out.append(dict(name=name, error=lines[-1] if lines else '', file=f))
    return out


# ── provenance ────────────────────────────────────────────────────
def src_hashes():
    """sha256 of every bioneuron/*.py and experiments/*.py, by file name.

    These are the files that sat together in src/ before the package moved to
    src/bioneuron/ (the library) and experiments/ (the runners), so the keys
    are the same as in older study files. The package is located without
    importing it, so hashing still happens before any worker imports it.
    """
    import importlib.util
    pkg = importlib.util.find_spec('bioneuron').submodule_search_locations[0]
    out = {}
    for d in (pkg, HERE):
        for p in sorted(glob.glob(os.path.join(d, '*.py'))):
            with open(p, 'rb') as f:
                out[os.path.basename(p)] = hashlib.sha256(f.read()).hexdigest()
    return out


def provenance(argv, workers, code=None):
    """Environment and code identity for meta: enough to say what produced a file."""
    import torch

    def git(*args):
        try:
            r = subprocess.run(['git', *args], cwd=HERE, capture_output=True,
                               text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except Exception:                          # no git, not a repo, timeout
            return None

    sha = git('rev-parse', 'HEAD')
    status = git('status', '--porcelain', '--untracked-files=no')
    return dict(
        argv=list(argv), cwd=os.getcwd(),
        python=platform.python_version(), platform=platform.platform(),
        torch=torch.__version__, numpy=np.__version__,
        matplotlib=matplotlib.__version__,
        git_sha=sha, git_dirty=(bool(status) if status is not None else None),
        git_dirty_files=(status.splitlines()[:50] if status else []),
        src_sha256=code if code is not None else src_hashes(),
        cpu_count=os.cpu_count(), workers=workers,
        torch_threads_per_worker=1)                # set in _job / _job_dir


# ── aggregation ───────────────────────────────────────────────────
def aggregate(sessions, conditions, train_noise):

    def ms(x):
        x = np.asarray(x, float)
        return [float(np.nanmean(x)), float(np.nanstd(x))]

    agg = {}
    for c in conditions:
        rows = [r for r in sessions if r['condition'] == c]
        if not rows:
            continue
        # curves can differ in length only if trials differ; they don't here
        tc = np.array([r['train_curve'] for r in rows], float)
        st = np.array([r['sel_trace'] for r in rows], float)
        rt = np.array([r['rate_trace'] for r in rows], float)
        noise_keys = list(rows[0]['final_test'].keys())
        blocks = list(zip(*[r['test_blocks'] for r in rows]))
        agg[c] = {
            'n_seeds': len(rows),
            'train_mean': tc.mean(0).tolist(), 'train_sd': tc.std(0).tolist(),
            'sel_mean': st.mean(0).tolist(), 'sel_sd': st.std(0).tolist(),
            'rate_mean': rt.mean(0).tolist(), 'rate_sd': rt.std(0).tolist(),
            'final_by_noise': {k: ms([r['final_test'][k] for r in rows])
                               for k in noise_keys},
            'early_by_noise': {k: ms([r['early_test'][k] for r in rows])
                               for k in noise_keys},
            'sel_final': ms([r['sel_final'] for r in rows]),
            'sel_initial': ms([r['sel_initial'] for r in rows]),
            'novel_entropy_final': ms([r['test_blocks'][-1]['novel_entropy']
                                       for r in rows]),
            'rate_final': ms([r['rate_trace'][-1] if r['rate_trace'] else np.nan
                              for r in rows]),
            'weight_mean': ms([r['weight_mean'] for r in rows]),
            # test-block trajectory at the training noise level (NaN when a
            # block did not probe it: balanced blocks are clean-only)
            'block_trials': [b[0]['trial'] for b in blocks],
            'block_acc_train_noise': [ms([s['acc_by_noise']
                                          .get(f"{train_noise:.2f}", np.nan) for s in b])
                                      for b in blocks],
            'S_final_mean': np.mean([r['S_final'] for r in rows], axis=0).tolist(),
            'S_initial_mean': np.mean([r['S_initial'] for r in rows], axis=0).tolist(),
            'confusion_sum': np.sum([r['confusion_tail'] for r in rows],
                                    axis=0).tolist(),
            # per-exemplar clean accuracy (the decisive measure on posinv)
            'exemplar_acc': {k: ms([r['exemplar_acc'][k] for r in rows])
                             for k in rows[0].get('exemplar_acc', {})},
            'exemplars_solved': ms([r.get('exemplars_solved', np.nan) for r in rows]),
            'exemplars_solved_each': [r.get('exemplars_solved') for r in rows],
            'n_exemplars': rows[0].get('n_exemplars'),
        }
        if blocks and all('heldout_acc' in s for s in blocks[0]):
            # balanced blocks: the full-sweep trajectories (absent in legacy
            # mode, so a legacy aggregate is unchanged)
            for key in ('heldout_acc', 'heldout_acc_tie_credit', 'train_sweep_acc'):
                agg[c]['block_' + key] = [ms([s[key] for s in b]) for b in blocks]
            # and each seed's own curve: the plateau question is about the
            # block-to-block noise within a seed, which the mean +- SD hides
            agg[c]['block_seeds'] = [r['seed'] for r in rows]
            agg[c]['block_heldout_acc_each'] = [[blk['heldout_acc'] for blk in r['test_blocks']]
                                                for r in rows]
    return agg


# ── figures ───────────────────────────────────────────────────────
def make_figures(agg, meta, prefix='', fig_dir=None):
    FIGS = fig_dir or globals()['FIGS']           # default: docs/pattern_figs
    os.makedirs(FIGS, exist_ok=True)
    plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans',
                         'axes.titlecolor': INK, 'axes.labelcolor': INK,
                         'text.color': INK, 'figure.dpi': 300})
    conds = [c for c in meta['conditions'] if c in agg]
    chance = meta['chance']
    batch = meta['batch']
    n_written = 0
    # right edge of the training-trial axes: the LONGEST condition, not whichever
    # was drawn last (conditions can differ in length: --trials-by-cond FROZEN=600)
    x_end = max(len(agg[c]['train_mean']) for c in conds) * batch

    # Fig 1 — training accuracy over trials (the learning curve)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for c in conds:
        m = np.array(agg[c]['train_mean']); sd = np.array(agg[c]['train_sd'])
        x = (np.arange(len(m)) + 1) * batch
        ax.plot(x, m, color=COND_COLOR[c], lw=1.9)
        ax.fill_between(x, m - sd, m + sd, color=COND_COLOR[c], alpha=0.13, lw=0)
        ax.text(x[-1] * 1.01, m[-1], c, color=COND_COLOR[c], fontsize=8.5,
                va='center')                     # direct label (contrast relief)
    ax.axhline(chance, color=MUTED, lw=0.9, ls='--')
    ax.text(batch, chance + 0.012, 'chance', color=MUTED, fontsize=8)
    ax.set_xlabel('training trial'); ax.set_ylabel('accuracy (own choice, scored)')
    ax.set_xlim(batch, x_end * 1.16); ax.set_ylim(0, 1)
    ax.set_title('Learning to recognise overlapping patterns',
                 fontweight='bold', loc='left', fontsize=11)
    _style(ax); fig.tight_layout()
    fig.savefig(os.path.join(FIGS, prefix + 'fig1_learning.png'), bbox_inches='tight')
    plt.close(fig); n_written += 1

    # Fig 2 — generalisation: held-out accuracy vs corruption level
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    nz = sorted(agg[conds[0]]['final_by_noise'], key=float)
    x = [float(k) for k in nz]
    for c in conds:
        m = np.array([agg[c]['final_by_noise'][k][0] for k in nz])
        sd = np.array([agg[c]['final_by_noise'][k][1] for k in nz])
        ax.plot(x, m, '-o', color=COND_COLOR[c], lw=1.9, ms=6, zorder=3)
        ax.fill_between(x, m - sd, m + sd, color=COND_COLOR[c], alpha=0.13, lw=0)
        ax.text(x[-1] + 0.012, m[-1], c, color=COND_COLOR[c], fontsize=8.5,
                va='center')
    if meta.get('logreg_ceiling'):
        cm = [meta['logreg_ceiling'][k] for k in nz]
        ax.plot(x, cm, ls=':', color=CEILING, lw=1.6, zorder=2)
        ax.text(x[-1] + 0.012, cm[-1], 'logistic ceiling', color=CEILING,
                fontsize=8, va='center')
    ax.axhline(chance, color=MUTED, lw=0.9, ls='--')
    ax.text(x[0], chance + 0.012, 'chance', color=MUTED, fontsize=8)
    ax.axvline(meta['train_noise'], color=GRID, lw=1.2, zorder=1)
    ax.text(meta['train_noise'] - 0.008, 0.03, 'trained here', color=MUTED,
            fontsize=8, rotation=90, ha='right')
    ax.set_xlabel('corruption level (fraction of pattern replaced)')
    ax.set_ylabel('held-out accuracy')
    ax.set_xlim(-0.02, x[-1] + 0.13); ax.set_ylim(0, 1.03)
    ax.set_title('Generalisation to unseen corruptions',
                 fontweight='bold', loc='left', fontsize=11)
    _style(ax); fig.tight_layout()
    fig.savefig(os.path.join(FIGS, prefix + 'fig2_generalisation.png'), bbox_inches='tight')
    plt.close(fig); n_written += 1

    ref = 'LEARN' if 'LEARN' in agg else conds[0]
    # Selectivity is undefined when no class has exclusive pixels (the
    # position-invariant task); skip those two figures rather than draw NaN.
    has_sel = any(np.isfinite(np.asarray(agg[c]['sel_mean'], float)).any()
                  for c in conds)
    if has_sel:
        # Fig 3 — selectivity index over training (the mechanism)
        fig, ax = plt.subplots(figsize=(6.8, 3.4))
        for c in conds:
            m = np.array(agg[c]['sel_mean']); sd = np.array(agg[c]['sel_sd'])
            x = (np.arange(len(m)) + 1) * batch
            ax.plot(x, m, color=COND_COLOR[c], lw=1.9)
            ax.fill_between(x, m - sd, m + sd, color=COND_COLOR[c], alpha=0.13, lw=0)
            ax.text(x[-1] * 1.01, m[-1], c, color=COND_COLOR[c], fontsize=8.5,
                    va='center')
        ax.axhline(0, color=MUTED, lw=0.9, ls='--')
        ax.set_xlabel('training trial')
        ax.set_ylabel('selectivity index\n(diagonal − off-diagonal)')
        ax.set_xlim(batch, x_end * 1.16)
        ax.set_title('Class-specific weight structure, not blanket potentiation',
                     fontweight='bold', loc='left', fontsize=11)
        _style(ax); fig.tight_layout()
        fig.savefig(os.path.join(FIGS, prefix + 'fig3_selectivity.png'), bbox_inches='tight')
        plt.close(fig); n_written += 1

        # Fig 4 — selectivity matrices, before vs after (LEARN)
        S0 = np.array(agg[ref]['S_initial_mean']); S1 = np.array(agg[ref]['S_final_mean'])
        vmin, vmax = float(min(S0.min(), S1.min())), float(max(S0.max(), S1.max()))
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.2))
        for ax, S, ttl in zip(axes, (S0, S1), ('before training', 'after training')):
            im = ax.imshow(S, cmap='Blues', vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(S))); ax.set_yticks(range(len(S)))
            ax.set_xlabel('motor group'); ax.set_title(ttl, fontsize=9.5, loc='left')
            for i in range(len(S)):
                for j in range(len(S)):
                    v = S[i, j]
                    ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7.5,
                            color='white' if v > (vmin + vmax) / 2 else INK)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        axes[0].set_ylabel('class (its exclusive pixels)')
        fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03).outline.set_visible(False)
        fig.suptitle(f'{ref}: mean weight, class-exclusive pixels -> motor groups',
                     fontweight='bold', x=0.02, ha='left', fontsize=11)
        fig.savefig(os.path.join(FIGS, prefix + 'fig4_selectivity_matrix.png'),
                    bbox_inches='tight')
        plt.close(fig); n_written += 1

    # Fig 5 — long-run stability: population rate under homeostasis + iSTDP
    fig, ax = plt.subplots(figsize=(6.8, 3.3))
    for c in conds:
        m = np.array(agg[c]['rate_mean']); sd = np.array(agg[c]['rate_sd'])
        x = (np.arange(len(m)) + 1) * batch
        ax.plot(x, m, color=COND_COLOR[c], lw=1.9)
        ax.fill_between(x, m - sd, m + sd, color=COND_COLOR[c], alpha=0.13, lw=0)
        ax.text(x[-1] * 1.01, m[-1], c, color=COND_COLOR[c], fontsize=8.5,
                va='center')
    ax.axhline(meta['target_rate_hz'], color=MUTED, lw=0.9, ls='--')
    ax.text(batch, meta['target_rate_hz'] * 1.04, 'homeostatic set-point',
            color=MUTED, fontsize=8)
    ax.set_xlabel('training trial'); ax.set_ylabel('mean population rate (Hz)')
    ax.set_xlim(batch, x_end * 1.16)
    ax.set_title('Long-run stability of the reward-driven network',
                 fontweight='bold', loc='left', fontsize=11)
    _style(ax); fig.tight_layout()
    fig.savefig(os.path.join(FIGS, prefix + 'fig5_stability.png'), bbox_inches='tight')
    plt.close(fig); n_written += 1

    # Fig 6 — confusion matrix over the final fifth of training (LEARN)
    C = np.array(agg[ref]['confusion_sum'], float)
    n = C.shape[0]
    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    im = ax.imshow(Cn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(n + 1))
    ax.set_xticklabels([str(i) for i in range(n)] + ['none'])
    ax.set_yticks(range(n))
    ax.set_xlabel('chosen group'); ax.set_ylabel('true class')
    for i in range(n):
        for j in range(n + 1):
            ax.text(j, i, f'{Cn[i, j]:.2f}', ha='center', va='center', fontsize=7.5,
                    color='white' if Cn[i, j] > 0.5 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04).outline.set_visible(False)
    ax.set_title(f'{ref}: confusion, final fifth of training',
                 fontweight='bold', loc='left', fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, prefix + 'fig6_confusion.png'), bbox_inches='tight')
    plt.close(fig); n_written += 1

    # Fig 7 — balanced test blocks (--block-mode balanced only): held-out accuracy
    # over training, each seed's own curve plus the mean +- SD, and the same
    # network's accuracy on its TRAINING exemplars (dashed)
    bal = [c for c in conds if 'block_heldout_acc' in agg[c]]
    if bal:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        for c in bal:
            g = agg[c]
            x = np.array(g['block_trials'], float)
            for each in g.get('block_heldout_acc_each', []):
                ax.plot(x, each, color=COND_COLOR[c], lw=0.6, alpha=0.25)
            m = np.array([v[0] for v in g['block_heldout_acc']])
            sd = np.array([v[1] for v in g['block_heldout_acc']])
            ax.plot(x, m, color=COND_COLOR[c], lw=1.9)
            ax.fill_between(x, m - sd, m + sd, color=COND_COLOR[c], alpha=0.13, lw=0)
            ax.plot(x, [v[0] for v in g['block_train_sweep_acc']], color=COND_COLOR[c],
                    lw=1.1, ls='--')
            ax.text(x[-1] + 0.01 * x_end, m[-1], c, color=COND_COLOR[c], fontsize=8.5,
                    va='center')
        ax.axhline(chance, color=MUTED, lw=0.9, ls='--')
        ax.text(0, chance + 0.012, 'chance', color=MUTED, fontsize=8)
        ax.set_xlabel('training trial')
        ax.set_ylabel('accuracy on every exemplar\n(solid held-out, dashed training)')
        ax.set_xlim(0, x_end * 1.16); ax.set_ylim(0, 1)
        ax.set_title('Held-out accuracy over a long run',
                     fontweight='bold', loc='left', fontsize=11)
        _style(ax); fig.tight_layout()
        fig.savefig(os.path.join(FIGS, prefix + 'fig7_heldout_trajectory.png'),
                    bbox_inches='tight')
        plt.close(fig); n_written += 1

    print(f"wrote {n_written} figures to {FIGS}")


# ── entry point ───────────────────────────────────────────────────
def parse_plan(text, n_seeds, conditions, allowed=None):
    """'LEARN:3,SHUFFLED:1,FROZEN:1' -> [(cond, seed), ...]. Empty -> all x all,
    where 'all' is `conditions` (the default trio); `allowed` (default
    `conditions`) is what an explicit plan may name, e.g. the opt-in HOMEO."""
    if not text:
        return [(c, s) for c in conditions for s in range(n_seeds)]
    allowed = conditions if allowed is None else allowed
    plan = []
    for part in text.split(','):
        cond, n = part.split(':')
        cond = cond.strip().upper()
        if cond not in allowed:
            raise SystemExit(f"unknown condition {cond!r} in --plan")
        plan += [(cond, s) for s in range(int(n))]
    return plan


def parse_trials_by_cond(text, allowed):
    """'FROZEN=600,HOMEO=3000' -> {'FROZEN': 600, 'HOMEO': 3000}."""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(','))):
        cond, n = part.split('=')
        cond = cond.strip().upper()
        if cond not in allowed:
            raise SystemExit(f"unknown condition {cond!r} in --trials-by-cond")
        out[cond] = int(n)
    return out


def parse_hooks(fail_text, crash_text):
    """
    The hidden test hooks. --inject-failure 'COND:seed[:trial]' raises inside that
    session at its first checkpoint at or after `trial`; --inject-crash
    'COND:seed[:trial[:n]]' kills its process outright on each of the first n
    attempts (default 1). Both take comma-separated lists.
    -> {(cond, seed): dict(fail_at=, crash_at=, crash_n=)}
    """
    hooks = {}
    for kind, text in (('fail', fail_text), ('crash', crash_text)):
        for part in filter(None, (p.strip() for p in text.split(','))):
            f = part.split(':')
            h = hooks.setdefault((f[0].upper(), int(f[1])), {})
            at = int(f[2]) if len(f) > 2 else 0
            if kind == 'fail':
                h['fail_at'] = at
            else:
                h.update(crash_at=at, crash_n=int(f[3]) if len(f) > 3 else 1)
    return hooks


def build_meta(a, td, plan, conds, sessions):
    """The study meta exactly as it has always been written (key order kept)."""
    from bioneuron import pattern_battery as pb
    U = td.class_union()
    meta = {
        'seeds': sorted({s for _, s in plan}), 'plan': plan,
        'N': a.N, 'n_trials': a.trials, 'conditions': conds,
        'chance': sessions[0]['chance'], 'batch': 50,
        'train_noise': td.train_noise, 'test_noise': td.noise_levels,
        'target_rate_hz': 5.0, 'task': td.name, 'arm': a.arm,
        'grow': a.grow, 'extra_random': a.extra_random,
        'labels': td.labels, 'neuromod_lr': a.lr, 'net_kw': td.net_kw,
        'class_union_overlap': (U.astype(int) @ U.astype(int).T).tolist(),
        'n_synapses': sessions[0]['n_synapses'],
    }
    if getattr(a, 'degree_mode', 'legacy_cap') != 'legacy_cap':
        meta['degree_mode'] = a.degree_mode      # absent = the published legacy_cap
    if getattr(a, 'max_out_degree_set', False):
        meta['max_out_degree'] = a.max_out_degree
    if getattr(a, 'no_floor_topups', False):
        meta['floor_topups'] = False
    if getattr(a, 'floor_prune_protect', None) is not None:
        meta['floor_protects_pruning'] = a.floor_prune_protect
    if a.task == 'posinv' or a.task in pb.RECOG_TASKS:
        # The logistic fit is degenerate by symmetry on this task (see
        # pattern_battery.logreg_ceiling), so report the exact linear bound and
        # a nonlinear ceiling instead of a misleading "linear ceiling". The
        # hv4/adjpair tasks use the scipy-free exact bound (this environment
        # has no scipy, where pb.linear_bound would return -1).
        best, total = (pb.linear_bound_exact(td.exemplars) if a.task in pb.RECOG_TASKS
                       else pb.linear_bound(td.exemplars))
        meta['linear_bound'] = {'best': best, 'total': total,
                                'clean_accuracy': best / total}
        meta['nonlinear_ceiling'] = pb.nonlinear_ceiling(
            td.exemplars, td.noise_levels, train_noise=td.train_noise)
        meta['logreg_ceiling'] = {}
    else:
        meta['logreg_ceiling'] = pb.logreg_ceiling(td.exemplars, td.noise_levels)
    if a.task in pb.RECOG_TASKS:
        # the screening criteria 1-2 of docs/recog/PLAN.md, stored with the study
        # (own key: print_summary reads 'association_baseline' only alongside a
        # held-out split, which these tasks do not have)
        info = pb.pixel_class_information(td)
        meta['recog_baselines'] = dict(
            routing=pb.routing_baseline(td.exemplars, td.noise_levels),
            association=pb.association_baseline(td)['by_noise'],
            naive_bayes=pb.naive_bayes_baseline(td)['by_noise'],
            max_pixel_mi_bits=info['max_mi_bits'])
    if td.holdout is not None:
        # meta['logreg_ceiling'] above is fit AND scored on the training
        # exemplars (and fit at the default 0.25 corruption, not td.train_noise);
        # kept unchanged so stored numbers stay comparable. The keys below are
        # the held-out baselines a generalisation claim has to be read against:
        # a fixed per-pixel association vote and Bernoulli naive Bayes (both
        # counted on the train split, scored on the held-out split), and a
        # logistic readout fit on the train split at the training corruption
        # level and scored on the held-out split.
        info = pb.pixel_class_information(td)
        assoc = pb.association_baseline(td)
        meta['association_baseline'] = assoc['by_noise']
        meta['naive_bayes_baseline'] = pb.naive_bayes_baseline(td)['by_noise']
        meta['logreg_ceiling_holdout'] = pb.logreg_ceiling(
            td.exemplars, td.noise_levels, train_noise=td.train_noise,
            holdout=td.holdout)
        meta['pixel_information'] = dict(
            max_mi_bits=info['max_mi_bits'], mi_bits=info['mi_bits'],
            class_entropy_bits=info['class_entropy_bits'],
            max_p_class_given_on=info['max_p_class_given_on'])
        meta['baseline_eval_split'] = assoc['eval_split']
    return meta


def protocol(a, kw, trials_by_cond, plan=()):
    """Every setting a session ran with that the legacy meta left implicit."""
    import inspect
    from bioneuron import pattern_battery as pb
    sig = inspect.signature(pb.run_session).parameters
    return dict(
        n_test_blocks=a.blocks, probes_per_noise=a.probes,
        block_mode=a.block_mode, block_reps=a.block_reps, block_every=a.block_every,
        diagnostics=a.diagnostics, exemplar_reps=a.exemplar_reps,
        group_size=a.group_size, k_res_out=a.k_res_out, homeostasis=not a.no_homeo,
        n_trials_by_condition=trials_by_cond,
        # the consolidation rate each condition actually ran with (HOMEO forces 0)
        neuromod_lr_effective={c: (0.0 if c == 'HOMEO' else kw['neuromod_lr'])
                               for c in sorted({c for c, _ in plan})},
        tau_elig=sig['tau_elig'].default, batch=sig['batch'].default,
        loop=dict(pb.SESSION_LOOP_KW), stim_amp=kw['taskdef'].stim_amp,
        isolate_credit=sig['isolate_credit'].default,
        rng_streams=dict(training='default_rng(seed)', test='default_rng(5000 + seed)',
                         noise='global torch RNG, torch.manual_seed(seed) at build'))


def main():
    from bioneuron import pattern_battery as pb
    utc_start, t_start = _utc(), time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=1500)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--N', type=int, default=200)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--probes', type=int, default=20)
    ap.add_argument('--task', default='random',
                    choices=['random', 'shapes', 'posinv', 'rowcount'] + list(pb.RECOG_TASKS))
    ap.add_argument('--lr', type=float, default=0.08,
                    help='consolidation rate; 0.005 is the corrected value')
    ap.add_argument('--group-size', type=int, default=20)
    ap.add_argument('--plan', default='',
                    help="seeds per condition, e.g. 'LEARN:3,SHUFFLED:1,FROZEN:1' "
                         "(HOMEO is opt-in: name it here)")
    ap.add_argument('--posinv-net', default='',
                    help='JSON dict of build_pattern_net overrides for the posinv arm '
                         '(also the input/architecture overrides of hv4, adjpair3, adjpair4)')
    ap.add_argument('--k-res-out', type=int, default=None)
    ap.add_argument('--exemplar-reps', type=int, default=10)
    ap.add_argument('--no-homeo', action='store_true',
                    help='disable homeostatic scaling (growth-collapse probe)')
    ap.add_argument('--grow', action='store_true',
                    help='enable the growth cone and pruning (structural plasticity)')
    ap.add_argument('--degree-mode', choices=('legacy_cap', 'floor'), default='legacy_cap',
                    help="out-degree rule with --grow: 'legacy_cap' (published, default) "
                         "or 'floor' (min_out_degree is a floor, no cap)")
    ap.add_argument('--max-out-degree', default=argparse.SUPPRESS,   # absent = library default
                    type=lambda v: None if v.lower() == 'none' else int(v),
                    help="with --degree-mode floor: cap on outgoing synapses per "
                         "neuron, or 'none' for no cap (default: the library's, 50)")
    ap.add_argument('--no-floor-topups', action='store_true',
                    help='with --degree-mode floor: ablate the floor top-ups')
    ap.add_argument('--floor-prune-protect', dest='floor_prune_protect',
                    action='store_const', const=True, default=None,
                    help='with --degree-mode floor: pruning never goes below the floor '
                         '(off by default since experiments/degree_floor)')
    ap.add_argument('--no-floor-prune-protect', dest='floor_prune_protect',
                    action='store_const', const=False,
                    help='with --degree-mode floor: pruning ignores the floor (the default)')
    ap.add_argument('--extra-random', type=int, default=0,
                    help='degree-matched control: add N random synapses at build time')
    ap.add_argument('--out', default='', help='JSON path (default docs/pattern_study.json, '
                                              'or <out-dir>/aggregate.json)')
    ap.add_argument('--fig-prefix', default='', help='prefix for figure filenames')
    ap.add_argument('--arm', default='', help='free-text arm label stored in meta')
    ap.add_argument('--figures-only', action='store_true')
    # ── long-run options; every default is the old behaviour ──
    ap.add_argument('--out-dir', default='',
                    help='incremental crash-safe mode: per-session files, partials, '
                         'logs, aggregate.json and figs/ under this directory')
    ap.add_argument('--resume', action='store_true',
                    help='with --out-dir: keep finished sessions, run only the rest')
    ap.add_argument('--block-mode', default='legacy', choices=pb.BLOCK_MODES,
                    help="'balanced': every held-out exemplar x --block-reps plus every "
                         "training exemplar, on an isolated copy of the network")
    ap.add_argument('--block-reps', type=int, default=4,
                    help='balanced mode: presentations of each held-out exemplar per block')
    ap.add_argument('--block-every', type=int, default=None,
                    help='test-block cadence in trials (overrides --blocks)')
    ap.add_argument('--diagnostics', action='store_true',
                    help='per-batch stability record (always on in balanced mode)')
    ap.add_argument('--trials-by-cond', default='',
                    help="with --out-dir: per-condition trial counts, e.g. 'FROZEN=600'")
    ap.add_argument('--crash-retries', type=int, default=DEFAULT_CRASH_RETRIES,
                    help='with --out-dir: times a session whose worker process was killed '
                         'from outside (out of memory, native crash) is restarted from '
                         'trial 0 before it counts as failed; an exception inside a '
                         'session is never retried')
    ap.add_argument('--engine', default='cpu', choices=['cpu', 'gpu'],
                    help="'gpu': run --batch sessions at a time as one batched simulation "
                         "on the GPU (bioneuron.pattern_gpu). Repeatable, but NOT the CPU "
                         "runner's numbers (different noise generator); default 'cpu'")
    ap.add_argument('--batch', type=int, default=64,
                    help='--engine gpu: sessions per batched simulation')
    ap.add_argument('--inject-failure', default='', help=argparse.SUPPRESS)  # test hooks
    ap.add_argument('--inject-crash', default='', help=argparse.SUPPRESS)
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out_dir) if a.out_dir else ''
    if not out_dir and (a.resume or a.trials_by_cond or a.inject_failure
                        or a.inject_crash):
        raise SystemExit("--resume, --trials-by-cond, --inject-failure and "
                         "--inject-crash need --out-dir")
    out_path = a.out or (os.path.join(out_dir, 'aggregate.json') if out_dir else JSON_PATH)
    fig_dir = os.path.join(out_dir, 'figs') if out_dir else None

    if a.figures_only:
        with open(out_path) as f:
            out = json.load(f)
        make_figures(out['agg'], out['meta'], a.fig_prefix, fig_dir)
        print_summary(out['agg'], out['meta'])
        return

    posinv_net = json.loads(a.posinv_net) if a.posinv_net else None
    td = pb.task_def(a.task, posinv_net=posinv_net)
    plan = parse_plan(a.plan, a.seeds, pb.CONDITIONS, pb.ALL_CONDITIONS)
    kw = dict(n_trials=a.trials, N=a.N, n_test_blocks=a.blocks,
              probes_per_noise=a.probes, neuromod_lr=a.lr,
              group_size=a.group_size, taskdef=td,
              exemplar_reps=a.exemplar_reps, grow=a.grow,
              extra_random=a.extra_random,
              homeostasis=not a.no_homeo)
    # opt-in session options, passed only when set, so the default call is
    # literally the old one
    if a.degree_mode != 'legacy_cap':
        kw['degree_mode'] = a.degree_mode
    a.max_out_degree_set = hasattr(a, 'max_out_degree')
    if a.max_out_degree_set:
        if a.degree_mode != 'floor':
            ap.error('--max-out-degree needs --degree-mode floor')
        kw['max_out_degree'] = a.max_out_degree
    if a.no_floor_topups:
        if a.degree_mode != 'floor':
            ap.error('--no-floor-topups needs --degree-mode floor')
        kw['floor_topups'] = False
    if a.floor_prune_protect is not None:
        if a.degree_mode != 'floor':
            ap.error('--[no-]floor-prune-protect needs --degree-mode floor')
        kw['floor_protects_pruning'] = a.floor_prune_protect
    if a.block_mode != 'legacy':
        kw.update(block_mode=a.block_mode, block_reps=a.block_reps)
    if a.block_every is not None:
        kw['block_every'] = a.block_every
    if a.diagnostics:
        kw['diagnostics'] = True
    if a.k_res_out is not None:
        # threaded through build_pattern_net via the TaskDef's net overrides
        td.net_kw['k_res_out'] = a.k_res_out
    trials_by_cond = parse_trials_by_cond(a.trials_by_cond, pb.ALL_CONDITIONS)
    code = src_hashes()          # hashed before any worker imports the source
    requested = list(plan)       # `plan` below may grow by sessions found on disk
    interrupted = False

    gpu = a.engine == 'gpu'
    if gpu and (a.inject_failure or a.inject_crash):
        raise SystemExit("--engine gpu does not support the injection test hooks")
    if gpu and a.batch < 1:
        raise SystemExit("--batch must be >= 1")
    if not out_dir:
        sessions = run_gpu(plan, a.batch, **kw) if gpu else run(plan, a.workers, **kw)
    else:
        def kw_for(c):
            return dict(kw, n_trials=trials_by_cond.get(c, a.trials))

        def cfg_for(c):
            k = {key: v for key, v in kw_for(c).items() if key != 'taskdef'}
            k.update(task=td.name, net_kw=td.net_kw, block_mode=a.block_mode,
                     block_reps=a.block_reps, block_every=a.block_every,
                     diagnostics=a.diagnostics)
            if gpu:        # so --resume never mixes CPU and GPU sessions
                k['engine'] = 'pattern_gpu'
            return json.loads(json.dumps(k))           # JSON-comparable

        if gpu:
            results, skipped, interrupted = run_dir_gpu(
                plan, a.batch, kw_for, cfg_for, out_dir, resume=a.resume, code=code)
        else:
            results, skipped, interrupted = run_dir(
                plan, a.workers, kw_for, cfg_for, out_dir, resume=a.resume,
                hooks=parse_hooks(a.inject_failure, a.inject_crash),
                retries=a.crash_retries, code=code)
        sessions = load_sessions(out_dir)
        failures = failures_in(out_dir)
        if not sessions:
            _atomic_json(out_path, {'meta': dict(failures=failures, interrupted=interrupted,
                                                 utc_start=utc_start, utc_end=_utc()),
                                    'agg': {}, 'sessions': []})
            raise SystemExit(130 if interrupted else
                             f"no session finished; failures: {failures}")
        # load_sessions takes EVERY finished file in the directory (a resumed or
        # extended run adds to what is there), so the plan recorded in meta lists
        # those too, and the surprise is announced rather than silent.
        extra = [(r['condition'], r['seed']) for r in sessions
                 if (r['condition'], r['seed']) not in set(requested)]
        if extra:
            print(f"WARNING: {len(extra)} finished session(s) in {out_dir}{os.sep}sessions "
                  f"are not in this --plan ({', '.join(_sname(c, s) for c, s in extra)}); "
                  f"they are aggregated too. Use a fresh --out-dir for a clean aggregate.",
                  flush=True)
        plan = list(plan) + extra

    conds = [c for c in pb.ALL_CONDITIONS if any(r['condition'] == c for r in sessions)]
    agg = aggregate(sessions, conds, td.train_noise)
    meta = build_meta(a, td, plan, conds, sessions)
    # ── additive provenance keys: what produced this file ──
    meta['protocol'] = protocol(a, kw, trials_by_cond, plan)
    meta['provenance'] = provenance(sys.argv, a.workers, code)
    if gpu:                          # additive: absent from every CPU-engine file
        meta['engine'] = _gpu_engine_info(a.batch)
    meta['utc_start'], meta['utc_end'] = utc_start, _utc()
    meta['wall_s_total'] = time.time() - t_start
    meta['session_wall_s'] = {_sname(r['condition'], r['seed']): r.get('wall_s')
                              for r in sessions}
    if out_dir:
        meta['out_dir'] = out_dir
        meta['sessions_aggregated'] = [_sname(r['condition'], r['seed']) for r in sessions]
        meta['sessions_missing'] = sorted(set(_sname(c, s) for c, s in requested)
                                          - set(meta['sessions_aggregated']))
        meta['sessions_not_in_plan'] = [_sname(c, s) for c, s in extra]
        meta['failures'] = failures
        meta['resumed_skipped'] = skipped
        meta['interrupted'] = interrupted
        meta['crash_retries'] = a.crash_retries
        # sessions this invocation had to restart because their process was killed
        meta['session_restarts'] = {r['name']: r['restarts'] for r in results
                                    if r.get('restarts')}
        # A resumed run can mix sessions from different invocations; this says so
        # if their source differed (the top-level src_sha256 is only this one's).
        variants = {}
        for r in sessions:
            variants.setdefault(json.dumps(r.get('code_sha256'), sort_keys=True),
                                []).append(_sname(r['condition'], r['seed']))
        other = [dict(src_sha256=json.loads(k), sessions=v) for k, v in variants.items()
                 if json.loads(k) != code]
        meta['provenance']['sessions_match_current_src'] = not other
        meta['provenance']['sessions_other_src'] = other
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if not out_dir:
        with open(out_path, 'w') as f:
            json.dump({'meta': meta, 'agg': agg, 'sessions': sessions}, f, indent=1)
        print(f"wrote {out_path}")
        make_figures(agg, meta, a.fig_prefix)
        print_summary(agg, meta)
        return
    _atomic_json(out_path, {'meta': meta, 'agg': agg, 'sessions': sessions})
    print(f"wrote {out_path}")
    # The data is already safe on disk; a figure or summary that cannot handle
    # it must not turn a finished run into an error.
    try:
        make_figures(agg, meta, a.fig_prefix, fig_dir)
    except Exception as e:
        plt.close('all')
        print(f"figures skipped ({type(e).__name__}: {e}); the data is in {out_path}")
    try:
        print_summary(agg, meta)
    except Exception as e:
        print(f"summary skipped ({type(e).__name__}: {e})")
    if failures:
        print(f"\n{len(failures)} session(s) FAILED: "
              + ', '.join(f['name'] for f in failures)
              + f" -- tracebacks in {os.path.join(out_dir, 'sessions')}, *.error.txt; "
                f"rerun the same command with --resume")
    if interrupted:
        print(f"\nINTERRUPTED: the aggregate above covers {len(sessions)} finished "
              f"session(s); the rest are in meta.sessions_missing. "
              f"Rerun the same command with --resume.")
        raise SystemExit(130)
    if failures:
        raise SystemExit(1)


def print_summary(agg, meta):
    """Console table. Noise columns come from the data, since the random task
    and the shape task use different corruption ladders."""
    first = next(iter(agg.values()))
    keys = sorted(first['final_by_noise'], key=float)
    head = ' '.join(f"{'nu' + k:>12s}" for k in keys)
    print(f"\n{'condition':10s} {'train end':>9s} {head} {'selectivity':>13s} {'rate Hz':>8s}")
    for c in meta['conditions']:
        if c not in agg:
            continue
        g = agg[c]
        cells = ' '.join(f"{g['final_by_noise'][k][0]:6.2f}+-{g['final_by_noise'][k][1]:.2f}"
                         for k in keys)
        print(f"{c:10s} {g['train_mean'][-1]:9.2f} {cells} "
              f"{g['sel_final'][0]:7.2f}+-{g['sel_final'][1]:.2f} "
              f"{g['rate_final'][0]:8.1f}")
    if any('exemplars_solved' in g for g in agg.values()):
        n_ex = next(iter(agg.values())).get('n_exemplars')
        print(f"\n{'condition':10s} exemplars solved (clean, per seed)   "
              f"per-exemplar clean accuracy")
        for c in meta['conditions']:
            if c not in agg:
                continue
            g = agg[c]
            per = ' '.join(f"{k}={v[0]:.2f}" for k, v in g['exemplar_acc'].items())
            print(f"{c:10s} {str(g['exemplars_solved_each']):>14s} of {n_ex}      {per}")
    print(f"\nchance = {meta['chance']:.2f}")
    if meta.get('linear_bound'):
        lb = meta['linear_bound']
        print(f"linear bound (exact): {lb['best']}/{lb['total']} exemplars = "
              f"{lb['clean_accuracy']:.3f} clean accuracy")
        print(f"nonlinear (quadratic) ceiling: {meta['nonlinear_ceiling']}")
    if meta.get('logreg_ceiling'):
        print(f"logistic ceiling: {meta['logreg_ceiling']}")
    if meta.get('association_baseline'):
        print(f"held-out baselines: association {meta['association_baseline']} | "
              f"naive Bayes {meta['naive_bayes_baseline']} | "
              f"logistic {meta['logreg_ceiling_holdout']}")


if __name__ == '__main__':
    main()
