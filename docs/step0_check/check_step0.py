"""
check_step0.py -- did BrainNet's step-0 growth-cone sweep touch the tested 600-trial studies?

Implements docs/step0_check/PLAN.md (registered 2026-10-14). Measurement only: nothing under
src/ or tests/ is edited. The src tree to test is passed as an argument, so the same script
runs against a pristine `git archive HEAD src` and against a patched scratch copy.

Sub-commands
------------
  worker  --src SRC --spec SPEC.json --out OUT.json [--plain]
          Rebuild ONE session exactly as pattern_battery.run_session does (by calling run_session
          itself, with read-only instrumentation) and stop when the first 50-trial batch has been
          scored. Records: synapse count after build / after step 0 / after warmup / after test
          block 0 / after the first trial / after 50 trials, the neurons that spike at step 0,
          what the step-0 sweep formed and pruned, whether any sweep moved the global RNG state,
          per-trial choice / motor-group spike counts / synapse count, per-step population
          spike counts, a rolling hash of every spike vector, and hashes of W, mask, V and the
          RNG state at the end. --plain skips the wrappers (used once, to show that the
          instrumentation does not change the dynamics).
  drive   --docs DOCS --work WORK --variant NAME=SRC [--variant ...] --select all|seed0 --workers 2
          Builds the session list from the result files' own metadata and runs the workers
          (resumable: a session whose output file exists is skipped).
  report  --docs DOCS --work WORK --out-dir OUT --pristine NAME --patched NAME [--patched NAME]
          Compares the traces against each other and against what the result files recorded;
          writes step0_check.json (and prints tables for REPORT.md).

Run with the project interpreter, e.g.
  PYTHONIOENCODING=utf-8 D:/Projects/itsAlive/env/python.exe -I check_step0.py drive ...
"""
from __future__ import annotations
import argparse, copy, difflib, hashlib, json, os, subprocess, sys, time
from fractions import Fraction
from math import gcd

# ----------------------------------------------------------------------------------------------
#  The studies: every (file, arm) the paper's three tested 600-trial studies draw on.
#  Configuration is NOT typed here: it is read from each file's meta and sessions (see build_specs).
# ----------------------------------------------------------------------------------------------
FILES = [
    # key,                 file,                              study (as the paper names it),             arm label,         paper/analysis role
    ('orient4_controls',   'pattern_study8.json',            'orientation-4 reward controls',            'orient4',         'paper Sec. results-routing (this file is 500 trials, not 600)'),
    ('rowcount_controls',  'rowcount_study.json',            'row-count reward controls',                'rowcount',        'paper Sec. rowcount; its LEARN condition is also the FROZEN-STRUCTURE arm of the structural study'),
    ('growth_grown_v1',    'rowcount_grown.json',            'structural plasticity: GROWN',             'grown (v1)',      'paper tab:growth numbers reproduce from this file; probe harness did not freeze growth'),
    ('growth_grown_v2',    'rowcount_grown_v2.json',         'structural plasticity: GROWN',             'grown (v2)',      'rerun after the probe fix; read by analyze_structure.py / structure_stats.json'),
    ('growth_random_plateau', 'rowcount_random.json',        'structural plasticity: RANDOM-PLATEAU',    'random-plateau',  'density-matched random control (5023 extra synapses)'),
    ('growth_random_mean', 'rowcount_random_mean.json',      'structural plasticity: RANDOM-MEAN',       'random-mean',     'second density point (3868 extra synapses)'),
    ('growth_nohomeo_v1',  'rowcount_grown_nohomeo.json',    'structural plasticity: GROWN no-homeo (post hoc)', 'grown-nohomeo (v1)', 'paper tab:growth mechanism-probe row reproduces from this file'),
    ('growth_nohomeo_v2',  'rowcount_grown_nohomeo_v2.json', 'structural plasticity: GROWN no-homeo (post hoc)', 'grown-nohomeo (v2)', 'rerun after the probe fix; read by analyze_structure.py'),
]
N_FIRST = 50           # trials compared in step 2 (and the size of the first scored batch)


def _lcm(a, b):
    return a * b // gcd(a, b)


def build_specs(docs):
    """One spec per (file, condition, seed), configuration read from the file itself."""
    specs = []
    for key, fname, study, arm, role in FILES:
        with open(os.path.join(docs, fname)) as f:
            d = json.load(f)
        meta, S = d['meta'], d['sessions']
        # n_test_blocks / probes_per_noise are not in the older metas: read them off the sessions.
        n_blocks = len(S[0]['test_blocks']) - 1
        den = 1
        for s in S:
            for tb in s['test_blocks']:
                for v in tb['acc_by_noise'].values():
                    den = _lcm(den, Fraction(v).limit_denominator(60).denominator)
        task = meta['task']
        task_name, _, variant = task.partition('/')
        for s in S:
            specs.append(dict(
                key=key, file=fname, study=study, arm=arm, role=role,
                condition=s['condition'], seed=int(s['seed']),
                task=task_name, shape_variant=variant or 'orient4',
                kw=dict(n_trials=int(s['n_trials']), N=int(meta['N']), n_test_blocks=int(n_blocks),
                        probes_per_noise=int(den), neuromod_lr=float(s['neuromod_lr']),
                        group_size=20, exemplar_reps=10,
                        grow=bool(s.get('grow', meta.get('grow') or False)),
                        extra_random=int(s.get('extra_random', meta.get('extra_random') or 0)),
                        homeostasis=bool(s.get('homeostasis', True))),
                recorded=dict(
                    n_synapses_end=int(s['n_synapses']),
                    n_synapses_initial=s.get('n_synapses_initial'),
                    syn_trace0=(s['syn_trace'][0] if s.get('syn_trace') else None),
                    syn_trace=(s['syn_trace'] if s.get('syn_trace') else None),
                    train_curve0=float(s['train_curve'][0]),
                    block0_acc=s['test_blocks'][0]['acc_by_noise'],
                    block0_sel=s['test_blocks'][0].get('selectivity'),
                    final_acc=s['final_test'],
                    n_grown_end=(s.get('end_struct') or {}).get('n_grown'),
                    meta_n_synapses=meta.get('n_synapses'), meta_arm=meta.get('arm'),
                    meta_net_kw=meta.get('net_kw'), meta_neuromod_lr=meta.get('neuromod_lr'))))
    return specs


def spec_name(sp):
    return f"{sp['key']}__{sp['condition']}_s{sp['seed']}"


# ----------------------------------------------------------------------------------------------
#  worker
# ----------------------------------------------------------------------------------------------
class StopRun(Exception):
    pass


def worker(args):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    src = os.path.abspath(args.src)
    sys.path.insert(0, src)
    import core                        # noqa: E402  (flat import, as the study workers do)
    import closed_loop                 # noqa: E402
    import pattern_battery as pb       # noqa: E402
    assert os.path.dirname(os.path.abspath(core.__file__)) == src, core.__file__
    assert os.path.dirname(os.path.abspath(pb.__file__)) == src, pb.__file__

    with open(args.spec) as f:
        sp = json.load(f)
    kw = dict(sp['kw'])
    td = pb.task_def(sp['task'], sp['shape_variant'])

    def rng_hash():
        h = hashlib.sha1()
        h.update(torch.get_rng_state().numpy().tobytes())
        st = np.random.get_state()
        h.update(st[1].tobytes()); h.update(repr((st[0], st[2], st[3], st[4])).encode())
        return h.hexdigest()[:16]

    rec = dict(spec={k: v for k, v in sp.items() if k != 'recorded'}, src=src,
               sha256={fn: hashlib.sha256(open(os.path.join(src, fn), 'rb').read()).hexdigest()[:16]
                       for fn in ('core.py', 'pattern_battery.py', 'closed_loop.py')},
               torch=torch.__version__, numpy=np.__version__, plain=bool(args.plain))
    spikes_per_step, chain, holder = [], hashlib.sha1(), {}
    cur = dict(step=-1)
    rec.update(sweeps=[], trials=[], step0=None)

    def ck():
        return chain.copy().hexdigest()[:16]

    def hashes(brain):
        syn = brain.synapses
        h = {}
        h['W'] = hashlib.sha1(syn.W.detach().cpu().numpy().tobytes()).hexdigest()[:16]
        h['mask'] = hashlib.sha1(syn.mask.detach().cpu().numpy().tobytes()).hexdigest()[:16]
        h['V'] = hashlib.sha1(brain.population.V.detach().cpu().numpy().tobytes()).hexdigest()[:16]
        h['elig'] = (hashlib.sha1(syn.elig.detach().cpu().numpy().tobytes()).hexdigest()[:16]
                     if getattr(syn, 'elig', None) is not None else None)
        h['rng'] = rng_hash()
        return h

    if not args.plain:
        orig_step = core.BrainNet.step
        orig_sweep = core.GrowthCone.sweep
        orig_build = pb.build_pattern_net
        orig_trial = pb.PatternLoop.trial
        orig_warm = closed_loop.ClosedLoop.warmup

        def build(*a, **k):
            brain, L = orig_build(*a, **k)
            holder['brain'] = brain
            rec['n_built'] = brain.synapses.num_synapses()
            rec['rng_after_build'] = rng_hash()
            rec['inhibitory_total'] = int(brain.population.is_inhibitory.sum().item())
            return brain, L

        def step(self, I_ext=None, dt=1e-4):
            i0 = self.step_i
            cur['step'] = i0
            if i0 == 0:
                rec['step0'] = dict(
                    n_syn_before=self.synapses.num_synapses(),
                    formed_before=self.growth.synapses_formed, pruned_before=self.growth.synapses_pruned,
                    step_count_before=self.growth.step_count, dt=dt,
                    seek_interval=self.params.seek_interval, prune_interval=self.params.prune_interval,
                    seek_corr_threshold=self.params.seek_corr_threshold,
                    acetylcholine=float(self.modulator.acetylcholine),
                    rng_before=rng_hash())
            spikes, st = orig_step(self, I_ext, dt)
            sp = spikes.detach().cpu().numpy()
            spikes_per_step.append(int(st['n_spikes']))
            chain.update(sp.tobytes())
            if i0 == 0:
                rec['step0'].update(
                    n_spikes=int(st['n_spikes']),
                    spiking_neurons=np.flatnonzero(sp).tolist(),
                    n_syn_after=int(st['n_synapses']),
                    new_synapses_reported=int(st['new_synapses']),
                    formed_after=self.growth.synapses_formed, pruned_after=self.growth.synapses_pruned,
                    step_count_after=self.growth.step_count, rng_after=rng_hash())
            return spikes, st

        def sweep(self, population, synapses):
            r0 = rng_hash()
            n0 = synapses.num_synapses()
            f0, p0 = self.synapses_formed, self.synapses_pruned
            active = int(population.spike_history.any(dim=1).sum().item())
            out = orig_sweep(self, population, synapses)
            r1 = rng_hash()
            rec['sweeps'].append(dict(step=cur['step'], n_before=n0, n_after=synapses.num_synapses(),
                                      formed=self.synapses_formed - f0, pruned=self.synapses_pruned - p0,
                                      neurons_with_any_spike_in_history=active,
                                      rng_moved=(r0 != r1)))
            return out

        def trial(self, mask, target_class, reward_target=None):
            r = orig_trial(self, mask, target_class, reward_target)
            rec['trials'].append(dict(
                target=r['target'], choice=r['choice'], correct=r['correct'], rewarded=r['rewarded'],
                counts=r['counts'], n_syn=self.brain.synapses.num_synapses(),
                steps=len(spikes_per_step), chain=ck()))
            return r

        def warm(self):
            orig_warm(self)
            rec['after_warmup'] = dict(n_syn=self.brain.synapses.num_synapses(), steps=len(spikes_per_step),
                                       chain=ck(), rng=rng_hash())

        pb.build_pattern_net = build
        core.BrainNet.step = step
        core.GrowthCone.sweep = sweep
        pb.PatternLoop.trial = trial
        closed_loop.ClosedLoop.warmup = warm

    def progress(kind, snap):
        brain = holder.get('brain')
        if kind == 'block' and 'block0' not in rec:
            tb = snap['test_blocks'][-1]
            rec['block0'] = dict(trial=tb['trial'], acc_by_noise=tb['acc_by_noise'],
                                 novel_entropy=tb['novel_entropy'], selectivity=tb['selectivity'])
            if brain is not None:
                rec['after_block0'] = dict(n_syn=brain.synapses.num_synapses(), steps=len(spikes_per_step),
                                           chain=ck())
        if kind == 'batch' and 'batch1' not in rec:
            rec['batch1'] = dict(trial=snap['trial'], train_curve0=snap['train_curve'][0],
                                 syn_trace0=snap['syn_trace'][0], rate0=snap['rate_trace'][0],
                                 ro0=snap['ro_trace'][0])
            if brain is not None:
                rec['final_hashes'] = hashes(brain)
                rec['n_syn_end'] = brain.synapses.num_synapses()
                rec['steps_end'] = len(spikes_per_step)
                rec['chain_end'] = ck()
            if not args.full:
                raise StopRun()

    t0 = time.time()
    status = 'ok'
    try:
        if args.plain:
            # a plain run needs the brain for the hash: grab it from the progress snapshot-free path
            _orig_build = pb.build_pattern_net

            def build_plain(*a, **k):
                brain, L = _orig_build(*a, **k)
                holder['brain'] = brain
                return brain, L
            pb.build_pattern_net = build_plain
        res = pb.run_session(sp['condition'], seed=sp['seed'], device=torch.device('cpu'), verbose=False,
                             taskdef=td, progress=progress, **kw)
        status = 'finished-without-stop'
        if args.full:
            keep = ('final_test', 'n_synapses', 'n_synapses_initial', 'syn_trace', 'exemplars_solved', 'weight_mean',
                    'rate_trace', 'train_curve', 'end_struct', 'syn_after_first_batch')
            rec['full'] = {k: res.get(k) for k in keep}
            rec['full']['test_blocks_acc'] = [tb['acc_by_noise'] for tb in res['test_blocks']]
            if holder.get('brain') is not None:
                rec['full']['final_hashes_end_of_session'] = hashes(holder['brain'])
    except StopRun:
        status = 'stopped-after-first-batch'
    except Exception as e:                                          # noqa: BLE001
        import traceback
        status = 'error: ' + traceback.format_exc()
    rec['status'] = status
    rec['wall_s'] = time.time() - t0
    rec['spikes_per_step'] = spikes_per_step
    rec['total_spikes_first_batch_window'] = int(sum(spikes_per_step))
    tmp = args.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rec, f)
    os.replace(tmp, args.out)
    tag = os.path.basename(os.path.dirname(src))
    print(f"{spec_name(sp)} [{tag}] {status[:40]} {rec['wall_s']:.1f}s", flush=True)


# ----------------------------------------------------------------------------------------------
#  drive
# ----------------------------------------------------------------------------------------------
def drive(args):
    specs = build_specs(args.docs)
    if args.select == 'seed0':
        specs = [s for s in specs if s['seed'] == 0]
    elif args.select.startswith('seeds:'):
        want = {int(x) for x in args.select[6:].split(',')}
        specs = [s for s in specs if s['seed'] in want]
    if args.only:
        keys = set(args.only.split(','))
        specs = [s for s in specs if s['key'] in keys]
    if args.cond:
        specs = [s for s in specs if s['condition'] in set(args.cond.split(','))]
    jobs = []
    for var in args.variant:
        vname, vsrc = var.split('=', 1)
        os.makedirs(os.path.join(args.work, vname), exist_ok=True)
        os.makedirs(os.path.join(args.work, 'specs'), exist_ok=True)
        os.makedirs(os.path.join(args.work, 'logs'), exist_ok=True)
        for sp in specs:
            out = os.path.join(args.work, vname, spec_name(sp) + '.json')
            if os.path.exists(out):
                continue
            sf = os.path.join(args.work, 'specs', spec_name(sp) + '.json')
            with open(sf, 'w') as f:
                json.dump(sp, f)
            jobs.append((vname, vsrc, sf, out, spec_name(sp)))
    print(f"{len(jobs)} jobs to run, {args.workers} workers", flush=True)
    running = []
    t0 = time.time()
    done = 0
    py = sys.executable
    while jobs or running:
        while jobs and len(running) < args.workers:
            vname, vsrc, sf, out, nm = jobs.pop(0)
            log = open(os.path.join(args.work, 'logs', f'{vname}__{nm}.log'), 'w')
            cmd = [py, '-I', os.path.abspath(__file__), 'worker', '--src', vsrc, '--spec', sf, '--out', out]
            if vname.startswith('plain'):          # uninstrumented run (instrumentation-neutrality check)
                cmd.append('--plain')
            if vname.startswith('full'):           # whole 600-trial session, uninstrumented (post hoc length checks)
                cmd += ['--plain', '--full']
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=args.work)
            running.append((p, nm, vname, log, time.time()))
        time.sleep(2)
        for item in list(running):
            p, nm, vname, log, ts = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                done += 1
                print(f"[{(time.time()-t0)/60:6.1f} min] {done} done: {vname}/{nm} rc={p.returncode} "
                      f"({time.time()-ts:.0f}s)", flush=True)
    print("ALL DONE", flush=True)


# ----------------------------------------------------------------------------------------------
#  report
# ----------------------------------------------------------------------------------------------
def load_trace(work, variant, name):
    p = os.path.join(work, variant, name + '.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def first_divergence(a, b):
    """Index of the first differing per-step spike count, or None."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def step1_row(sp, tr):
    s0 = tr['step0']
    rc = sp['recorded']
    n_built = tr['n_built']
    row = dict(
        key=sp['key'], arm=sp['arm'], condition=sp['condition'], seed=sp['seed'],
        n_built=n_built,
        step0_spikes=s0['n_spikes'], step0_spiking_neurons=s0['spiking_neurons'],
        step0_syn_before=s0['n_syn_before'], step0_syn_after=s0['n_syn_after'],
        step0_added_net=s0['n_syn_after'] - s0['n_syn_before'],
        step0_formed=s0['formed_after'] - s0['formed_before'],
        step0_pruned=s0['pruned_after'] - s0['pruned_before'],
        step0_new_synapses_reported=s0['new_synapses_reported'],
        step0_sweep_ran=(s0['step_count_after'] - s0['step_count_before']) == 1,
        step0_rng_moved_by_sweep=(tr['sweeps'][0]['rng_moved'] if tr['sweeps'] and tr['sweeps'][0]['step'] == 0 else None),
        n_after_warmup=tr['after_warmup']['n_syn'], n_after_block0=tr['after_block0']['n_syn'],
        n_after_trial1=tr['trials'][0]['n_syn'], n_after_50=tr['n_syn_end'],
        spikes_in_first_300_steps=sum(tr['spikes_per_step'][:300]),
        n_sweeps_in_window=len(tr['sweeps']),
        sweeps_that_moved_rng=sum(1 for s in tr['sweeps'] if s['rng_moved']),
        first_batch_acc=tr['batch1']['train_curve0'], syn_after_first_batch=tr['batch1']['syn_trace0'],
        block0_acc=tr['block0']['acc_by_noise'],
        # comparison with what the result file recorded
        rec_n_synapses_end=rc['n_synapses_end'], rec_n_synapses_initial=rc['n_synapses_initial'],
        rec_syn_trace0=rc['syn_trace0'], rec_train_curve0=rc['train_curve0'], rec_block0_acc=rc['block0_acc'],
        rec_n_grown_end=rc['n_grown_end'])
    fixed = (not sp['kw']['grow'])
    chk = {}
    if fixed:
        chk['built_eq_recorded_end'] = (n_built == rc['n_synapses_end'])
    if rc['n_synapses_initial'] is not None:
        chk['built_eq_recorded_initial'] = (n_built == rc['n_synapses_initial'])
    if rc['syn_trace0'] is not None:
        chk['syn_first_batch_eq_recorded'] = (tr['batch1']['syn_trace0'] == rc['syn_trace0'])
    chk['first_batch_acc_eq_recorded'] = abs(tr['batch1']['train_curve0'] - rc['train_curve0']) < 1e-9
    chk['block0_acc_eq_recorded'] = all(abs(tr['block0']['acc_by_noise'][k] - v) < 1e-9
                                         for k, v in rc['block0_acc'].items())
    row['check_vs_recorded'] = chk
    return row


def compare(tp, tq):
    """Pristine trace tp against patched trace tq over the first 50 trials."""
    out = {}
    out['n_built_equal'] = tp['n_built'] == tq['n_built']
    out['rng_after_build_equal'] = tp['rng_after_build'] == tq['rng_after_build']
    out['spikes_step_equal'] = tp['spikes_per_step'] == tq['spikes_per_step']
    out['first_divergent_step'] = first_divergence(tp['spikes_per_step'], tq['spikes_per_step'])
    out['n_steps'] = (len(tp['spikes_per_step']), len(tq['spikes_per_step']))
    out['spike_hash_equal'] = tp['chain_end'] == tq['chain_end']
    out['choices_equal'] = [t['choice'] for t in tp['trials']] == [t['choice'] for t in tq['trials']]
    out['motor_counts_equal'] = [t['counts'] for t in tp['trials']] == [t['counts'] for t in tq['trials']]
    out['syn_per_trial_equal'] = [t['n_syn'] for t in tp['trials']] == [t['n_syn'] for t in tq['trials']]
    out['n_trials_compared'] = min(len(tp['trials']), len(tq['trials']))
    out['block0_equal'] = tp['block0'] == tq['block0']
    out['final_state_hashes_equal'] = tp['final_hashes'] == tq['final_hashes']
    out['final_hash_fields_differing'] = [k for k in tp['final_hashes'] if tp['final_hashes'][k] != tq['final_hashes'].get(k)]
    out['n_syn_end'] = (tp['n_syn_end'], tq['n_syn_end'])
    out['total_spikes'] = (tp['total_spikes_first_batch_window'], tq['total_spikes_first_batch_window'])
    out['first_batch_acc'] = (tp['batch1']['train_curve0'], tq['batch1']['train_curve0'])
    out['bit_identical'] = bool(out['n_built_equal'] and out['spikes_step_equal'] and out['spike_hash_equal']
                                and out['choices_equal'] and out['motor_counts_equal']
                                and out['syn_per_trial_equal'] and out['final_state_hashes_equal'])
    # sweep ledger of the pristine run vs the patched run (grown arms)
    out['sweeps_pristine'] = len(tp['sweeps']); out['sweeps_patched'] = len(tq['sweeps'])
    out['pruned_pristine'] = sum(s['pruned'] for s in tp['sweeps']); out['pruned_patched'] = sum(s['pruned'] for s in tq['sweeps'])
    out['formed_pristine'] = sum(s['formed'] for s in tp['sweeps']); out['formed_patched'] = sum(s['formed'] for s in tq['sweeps'])
    return out


def report(args):
    specs = build_specs(args.docs)
    by_name = {spec_name(s): s for s in specs}
    out = dict(plan='docs/step0_check/PLAN.md (registered 2026-10-14, before any measurement)',
               generated=time.strftime('%Y-%m-%d %H:%M:%S'),
               pristine_variant=args.pristine, patched_variants=args.patched)
    # patches as diffs
    diffs = {}
    for v in [args.pristine] + args.patched:
        pass
    pr_src = open(os.path.join(args.work, 'variants.json')).read() if os.path.exists(os.path.join(args.work, 'variants.json')) else '{}'
    variants = json.loads(pr_src)
    out['variants'] = variants
    ref = open(os.path.join(variants[args.pristine], 'core.py'), encoding='utf-8').read().splitlines(keepends=True)
    for v in args.patched:
        new = open(os.path.join(variants[v], 'core.py'), encoding='utf-8').read().splitlines(keepends=True)
        diffs[v] = ''.join(difflib.unified_diff(ref, new, 'src/core.py (HEAD)', f'src/core.py ({v})'))
    out['patch_diffs'] = diffs

    # ---- step 1
    rows, missing = [], []
    for nm, sp in by_name.items():
        tr = load_trace(args.work, args.pristine, nm)
        if tr is None or not str(tr.get('status', '')).startswith('stopped'):
            missing.append(nm)
            continue
        rows.append(step1_row(sp, tr))
    out['step1_sessions'] = rows
    out['step1_missing'] = missing

    # per (key, condition) summary
    summ = {}
    for r in rows:
        k = (r['key'], r['condition'])
        d = summ.setdefault(k, dict(key=r['key'], arm=r['arm'], condition=r['condition'], seeds=[], n_built=[],
                                    step0_spikes=[], step0_added=[], step0_formed=[], step0_pruned=[],
                                    rng_moved=[], checks={}))
        d['seeds'].append(r['seed']); d['n_built'].append(r['n_built'])
        d['step0_spikes'].append(r['step0_spikes']); d['step0_added'].append(r['step0_added_net'])
        d['step0_formed'].append(r['step0_formed']); d['step0_pruned'].append(r['step0_pruned'])
        d['rng_moved'].append(r['sweeps_that_moved_rng'])
        for ck_, v in r['check_vs_recorded'].items():
            d['checks'].setdefault(ck_, []).append(bool(v))
    out['step1_summary'] = [dict(v, n_seeds=len(v['seeds']),
                                 max_step0_spikes=max(v['step0_spikes']), sum_step0_added=sum(v['step0_added']),
                                 sum_step0_formed=sum(v['step0_formed']), sum_step0_pruned=sum(v['step0_pruned']),
                                 sweeps_that_moved_rng=sum(v['rng_moved']),
                                 checks={c: f"{sum(b)}/{len(b)}" for c, b in v['checks'].items()})
                            for v in summ.values()]

    # ---- step 2
    cmp_rows = []
    for pv in args.patched:
        for nm, sp in by_name.items():
            tp = load_trace(args.work, args.pristine, nm)
            tq = load_trace(args.work, pv, nm)
            if tp is None or tq is None or not str(tq.get('status', '')).startswith('stopped'):
                continue
            c = compare(tp, tq)
            c.update(patched=pv, key=sp['key'], arm=sp['arm'], condition=sp['condition'], seed=sp['seed'],
                     plan_session=(sp['seed'] == 0))
            cmp_rows.append(c)
    out['step2_comparisons'] = cmp_rows

    # ---- instrumentation neutrality (plain run vs instrumented run), if present
    neut = []
    for nm in sorted(by_name):
        tp = load_trace(args.work, 'plain', nm)
        tr = load_trace(args.work, args.pristine, nm)
        if tp is not None and tr is not None:
            neut.append(dict(name=nm, final_hashes_equal=(tp['final_hashes'] == tr['final_hashes']),
                             first_batch_acc=(tp['batch1']['train_curve0'], tr['batch1']['train_curve0']),
                             syn_first_batch=(tp['batch1']['syn_trace0'], tr['batch1']['syn_trace0'])))
    out['instrumentation_neutrality'] = neut

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'step0_check.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', os.path.join(args.out_dir, 'step0_check.json'), '| step1 sessions', len(rows),
          '| missing', len(missing), '| step2 comparisons', len(cmp_rows))



def tables(args):
    """Print the markdown tables used in REPORT.md from step0_check.json."""
    with open(args.json) as f:
        d = json.load(f)
    L = []
    names = {k: (study, arm) for k, _f, study, arm, _r in FILES}
    order = [k for k, *_ in FILES]
    cond_order = {'LEARN': 0, 'SHUFFLED': 1, 'FROZEN': 2}
    # ---- headline
    L.append('### T1. Answer by study and condition\n')
    L.append('| study / arm | condition | sessions | spikes at step 0 (max over seeds) | synapses formed at step 0 | pruned at step 0 | sweep moved RNG | patch A: 50 trials bit-identical | patch B: 50 trials bit-identical |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    cmp_by = {}
    for c in d['step2_comparisons']:
        cmp_by.setdefault((c['key'], c['condition'], c['patched']), []).append(c)
    for v in sorted(d['step1_summary'], key=lambda v: (order.index(v['key']), cond_order[v['condition']])):
        def ident(pv):
            cs = cmp_by.get((v['key'], v['condition'], pv), [])
            if not cs:
                return 'not run'
            n_id = sum(1 for c in cs if c['bit_identical'])
            return f"{n_id}/{len(cs)}"
        study, arm = names[v['key']]
        L.append(f"| {study} ({arm}) | {v['condition']} | {v['n_seeds']} | {v['max_step0_spikes']} | {v['sum_step0_formed']} | "
                 f"{v['sum_step0_pruned']} | {v['sweeps_that_moved_rng']} | {ident('patched')} | {ident('patchedB')} |")
    # ---- step 2 detail
    L.append('\n### T2. Step 2 (counterfactual) detail\n')
    L.append('| patch | study / arm | cond | seed | in registered set | bit-identical | first divergent step | synapses at trial 50 (orig / patched) | spikes in window (orig / patched) | first-batch acc (orig / patched) | pruned in window (orig / patched) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for c in sorted(d['step2_comparisons'], key=lambda c: (c['patched'], order.index(c['key']), cond_order[c['condition']], c['seed'])):
        L.append(f"| {c['patched']} | {c['arm']} | {c['condition']} | {c['seed']} | {'yes' if c['plan_session'] else 'extension'} | "
                 f"{'yes' if c['bit_identical'] else 'NO'} | {c['first_divergent_step']} | {c['n_syn_end'][0]} / {c['n_syn_end'][1]} | "
                 f"{c['total_spikes'][0]} / {c['total_spikes'][1]} | {c['first_batch_acc'][0]:.2f} / {c['first_batch_acc'][1]:.2f} | "
                 f"{c['pruned_pristine']} / {c['pruned_patched']} |")
    # ---- per-session step 1
    L.append('\n### T3. Step 1, every session\n')
    L.append('| study / arm | cond | seed | built | spikes @ step 0 | formed @ 0 | pruned @ 0 | after warmup | after trial 1 | after 50 trials | recorded end (initial) | built = recorded | block-0 acc reproduced | first-batch acc reproduced | syn after batch 1 (recorded) |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in sorted(d['step1_sessions'], key=lambda r: (order.index(r['key']), cond_order[r['condition']], r['seed'])):
        ck = r['check_vs_recorded']
        bm = ck.get('built_eq_recorded_end', ck.get('built_eq_recorded_initial'))
        rec_s = f"{r['rec_n_synapses_end']}" + (f" ({r['rec_n_synapses_initial']})" if r['rec_n_synapses_initial'] is not None else '')
        L.append(f"| {r['arm']} | {r['condition']} | {r['seed']} | {r['n_built']} | {r['step0_spikes']} | {r['step0_formed']} | {r['step0_pruned']} | "
                 f"{r['n_after_warmup']} | {r['n_after_trial1']} | {r['n_after_50']} | {rec_s} | "
                 f"{'-' if bm is None else ('yes' if bm else 'NO')} | {'yes' if ck['block0_acc_eq_recorded'] else 'NO'} | "
                 f"{'yes' if ck['first_batch_acc_eq_recorded'] else 'NO'} | "
                 f"{r['syn_after_first_batch']} ({r['rec_syn_trace0'] if r['rec_syn_trace0'] is not None else '-'}) |")
    text = '\n'.join(L)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('worker'); w.add_argument('--src', required=True); w.add_argument('--spec', required=True)
    w.add_argument('--out', required=True); w.add_argument('--plain', action='store_true')
    w.add_argument('--full', action='store_true', help='run the whole session (no stop after the first batch); post hoc check')
    d = sub.add_parser('drive'); d.add_argument('--docs', required=True); d.add_argument('--work', required=True)
    d.add_argument('--variant', action='append', required=True, help='NAME=SRC_DIR (repeatable)')
    d.add_argument('--select', default='all', help="all | seed0 | seeds:0,1,2")
    d.add_argument('--only', default='', help='comma list of study keys')
    d.add_argument('--cond', default='', help='comma list of conditions (LEARN,SHUFFLED,FROZEN)')
    d.add_argument('--workers', type=int, default=2)
    r = sub.add_parser('report'); r.add_argument('--docs', required=True); r.add_argument('--work', required=True)
    r.add_argument('--out-dir', required=True); r.add_argument('--pristine', required=True)
    r.add_argument('--patched', action='append', default=[])
    t = sub.add_parser('tables'); t.add_argument('--json', required=True); t.add_argument('--out', default='')
    a = ap.parse_args()
    if a.cmd == 'tables':
        tables(a)
        return
    if a.cmd == 'worker':
        worker(a)
    elif a.cmd == 'drive':
        assert a.workers <= 2, 'CPU budget: at most 2 worker processes'
        os.makedirs(a.work, exist_ok=True)
        vp = os.path.join(a.work, 'variants.json')
        cur = json.load(open(vp)) if os.path.exists(vp) else {}
        for v in a.variant:
            n, s = v.split('=', 1)
            cur[n] = os.path.abspath(s)
        json.dump(cur, open(vp, 'w'), indent=1)
        drive(a)
    else:
        report(a)


if __name__ == '__main__':
    main()
