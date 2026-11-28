"""
Tests for the long-run harness (pattern_battery balanced blocks / diagnostics /
HOMEO, run_pattern_study --out-dir / --resume).

Every new behaviour is opt-in, so the first thing checked is that the default
path still reproduces HEAD bit-for-bit (spike raster, result record, final
weights). Then: balanced test blocks must not interfere with training at all
(identical training trajectory whatever the block schedule), the incremental
runner must survive a failing session, a worker process killed from outside and
Ctrl-C, and resume to an identical aggregate, and HOMEO must move weights only
through homeostasis and iSTDP.

Run directly (`python tests/test_long_run_harness.py`) or with pytest.
Simulates short sessions: about 2 minutes on a laptop CPU. The tests that drive
the runner through its command line only wait on subprocesses, so _run_all starts
them in background threads and the in-process simulations overlap with them.
"""
import os, sys, io, json, copy, time, shutil, hashlib, tempfile, atexit
import contextlib, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, '..', 'experiments'))   # the study runner

import pytest
import numpy as np
import torch
# One thread, as in the study workers: these ops are tiny, so threading only adds
# synchronisation cost, and the hashes below must not depend on the core count.
torch.set_num_threads(1)
from bioneuron import core
from bioneuron import pattern_battery as pb
import run_pattern_study as rps

CPU = torch.device('cpu')


# ── instrumentation ──────────────────────────────────────────────
@contextlib.contextmanager
def _quiet():
    """Swallow the [BrainNet] construction chatter."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@contextlib.contextmanager
def _raster():
    """
    One running SHA-1 over every step's spike vector of every BrainNet
    CONSTRUCTED inside the block, plus their step counts. Deep copies never run
    __init__, so steps taken by a probe copy are excluded by construction —
    what is hashed is exactly the original network's own trajectory.
    """
    rec = dict(h=hashlib.sha1(), steps=0, brains=[])
    o_init, o_step = core.BrainNet.__init__, core.BrainNet.step

    def _init(self, *a, **k):
        o_init(self, *a, **k)
        rec['brains'].append(self)

    def _step(self, *a, **k):
        sp, st = o_step(self, *a, **k)
        if any(self is b for b in rec['brains']):
            rec['h'].update(sp.detach().cpu().numpy().astype(np.uint8).tobytes())
            rec['steps'] += 1
        return sp, st

    core.BrainNet.__init__, core.BrainNet.step = _init, _step
    try:
        yield rec
    finally:
        core.BrainNet.__init__, core.BrainNet.step = o_init, o_step


@contextlib.contextmanager
def _choices():
    """Record every training choice (probe copies never call trial())."""
    out = []
    orig = pb.PatternLoop.trial

    def _trial(self, *a, **k):
        r = orig(self, *a, **k)
        out.append(r['choice'])
        return r

    pb.PatternLoop.trial = _trial
    try:
        yield out
    finally:
        pb.PatternLoop.trial = orig


def _canon(x):
    """Stable bytes for a nested result (dicts/lists/arrays/floats)."""
    if isinstance(x, dict):
        return b'{' + b','.join(repr(k).encode() + b':' + _canon(x[k])
                                for k in sorted(x, key=str)) + b'}'
    if isinstance(x, (list, tuple)):
        return b'[' + b','.join(_canon(v) for v in x) + b']'
    if isinstance(x, np.ndarray):
        return repr(x.dtype).encode() + repr(x.shape).encode() + x.tobytes()
    if isinstance(x, torch.Tensor):
        return _canon(x.detach().cpu().numpy())
    if isinstance(x, (float, np.floating)):
        return float(x).hex().encode() if np.isfinite(x) else repr(float(x)).encode()
    return repr(x).encode()


def _sha1(b):
    return hashlib.sha1(b).hexdigest()


def _w_sha1(brain):
    syn = brain.synapses
    return _sha1(syn.mask.cpu().numpy().tobytes()
                 + syn.W.detach().cpu().contiguous().numpy().tobytes())


# ── (a) the default path reproduces HEAD ─────────────────────────
# A short rowcount LEARN session at the published settings (N=150, lr 0.005),
# legacy blocks. batch=10 so the diagnostics variant below has 3 batch records.
LEGACY_KW = dict(n_trials=30, N=150, task='rowcount', neuromod_lr=0.005, seed=0,
                 n_test_blocks=2, probes_per_noise=4, exemplar_reps=2, batch=10,
                 verbose=False)


def _legacy_digest(**extra):
    """Run the legacy workload; return (digest, record, diag_trace)."""
    with _quiet(), _raster() as rec:
        r = pb.run_session('LEARN', device=CPU, keep_model=True, **LEGACY_KW, **extra)
    brain = r.pop('_model')['brain']
    diag = r.pop('diag_trace', None)
    return dict(raster_sha1=rec['h'].hexdigest(), steps=rec['steps'],
                step_i=int(brain.step_i), result_sha1=_sha1(_canon(r)),
                W_sha1=_w_sha1(brain)), r, diag


# Golden values from HEAD bf8b376 — obtained by
#   git archive bf8b376 src | tar -x -C <tmp>
# then, in a fresh interpreter with torch.set_num_threads(1) and <tmp>/src FIRST
# on sys.path, importing core and pattern_battery (so HEAD's modules are the
# cached ones), loading this file with importlib and calling _legacy_digest()[0].
# HEAD's run_session has none of the new keyword arguments, so the workload is
# the same call. (The values are identical with torch's default thread count.)
# (14700 steps = 300 warmup + 30 x 240 training + 3 legacy blocks of 8 and a
# 36-presentation exemplar sweep, 120 steps each.)
GOLDEN_LEGACY = dict(raster_sha1='4cd54b325d7c719c290d513018fee1015c87d6e8',
                     steps=14700, step_i=14700,
                     result_sha1='e5a0662e918277faf4e30a76fd89f0cffe9fc579',
                     W_sha1='42679504a26cfeff5fbfdc2a9c41527f19ddeb6f')


def test_legacy_session_matches_head():
    """Default path: spike raster, result record and final weights equal HEAD's."""
    d, r, diag = _legacy_digest()
    assert diag is None and 'block_mode' not in r, "legacy record gained keys"
    assert d == GOLDEN_LEGACY, f"\n got  {d}\n want {GOLDEN_LEGACY}"


@pytest.mark.slow
def test_legacy_diagnostics_and_progress_are_read_only():
    """--diagnostics and a progress callback leave the legacy run bit-identical."""
    events = []

    def progress(kind, snap):
        json.dumps(snap)                       # the partial file must serialise
        events.append((kind, snap['trial'], len(snap['test_blocks']),
                       len(snap['train_curve'])))

    d, r, diag = _legacy_digest(diagnostics=True, progress=progress)
    assert d == GOLDEN_LEGACY, f"\n got  {d}\n want {GOLDEN_LEGACY}"
    assert [e[:2] for e in events] == [('block', 0), ('batch', 10), ('block', 15),
                                       ('batch', 20), ('batch', 30), ('block', 30)], events
    assert len(diag) == 3 and [x['trial'] for x in diag] == [10, 20, 30]
    x = diag[-1]
    assert set(x['proj']) == {'pix->motor', 'pix->res', 'resE->motor', 'resI->motor',
                              'resE->res', 'resI->res', 'motor->res', 'other'}
    assert x['proj']['other']['n'] == 0, "a synapse outside the built projections"
    n_built = sum(v['n'] for v in x['proj'].values())
    assert n_built == r['n_synapses'], (n_built, r['n_synapses'])
    assert x['readout_w'] == r['ro_trace'][-1]
    assert abs(x['readout_w'] - x['proj']['pix->motor']['w_mean']) < 1e-6
    assert x['rate_ema_hz'] == r['rate_trace'][-1]
    assert x['rate_stim_hz']['pixels'] > x['rate_stim_hz']['res_inh'] >= 0
    assert len(x['motor_counts']) == 3 and 0 <= x['silent_frac'] <= 1
    assert 0 <= x['expected'] <= 1 and x['da_mean'] >= 0
    assert all(0 <= v['frac_zero'] <= 1 and 0 <= v['frac_wmax'] <= 1
               for v in x['proj'].values() if v['n'])


# ── (b) balanced blocks never touch the training trajectory ──────
def _mini_rowcount(n_train=2, n_hold=1):
    """
    rowcount cut to 2 training and 1 held-out exemplar per class (default), so a
    balanced block is 3 + 6 presentations instead of 18x4 + 36 — the same code
    path at a fraction of the cost.
    """
    td = pb.task_def('rowcount')
    return pb.TaskDef([E[:n_train] for E in td.exemplars], td.noise_levels,
                      td.train_noise, td.novel, dict(td.net_kw), td.stim_amp,
                      td.labels, 'rowcount-mini',
                      holdout=[H[:n_hold] for H in td.holdout])


BAL_KW = dict(n_trials=10, N=150, neuromod_lr=0.005, seed=0, batch=5,
              block_reps=1, exemplar_reps=1, verbose=False)
_RUNS = {}


def _run(name, condition='LEARN', **kw):
    """One short session on the mini task, cached by name across tests."""
    if name not in _RUNS:
        with _quiet(), _raster() as rec, _choices() as ch:
            r = pb.run_session(condition, device=CPU, taskdef=_mini_rowcount(),
                               keep_model=True, **dict(BAL_KW, **kw))
            rng = torch.get_rng_state()
        m = r.pop('_model')
        _RUNS[name] = dict(raster=rec['h'].hexdigest(), steps=rec['steps'],
                           step_i=int(m['brain'].step_i), choices=list(ch),
                           rng=rng, W=m['brain'].synapses.W.clone(), r=r, model=m)
    return _RUNS[name]


TRAINING_KEYS = ('train_curve', 'rate_trace', 'ro_trace', 'sel_trace', 'syn_trace',
                 'diag_trace', 'confusion_tail', 'end_struct', 'weight_mean',
                 'weight_sd', 'S_final')


@pytest.mark.slow
def test_balanced_blocks_do_not_touch_training():
    """Training is bit-identical with blocks every 5, every 10, or none at all."""
    n = BAL_KW['n_trials']
    runs = {'every5': _run('bal5', block_mode='balanced', block_every=5),
            'every10': _run('bal10', block_mode='balanced', block_every=10),
            'none': _run('bal0', block_mode='balanced', n_test_blocks=0)}
    ref = runs['none']
    # the blocks never advanced the original network's own step counter
    assert ref['step_i'] == ref['steps'] == 300 + n * 240, ref['step_i']
    for name, x in runs.items():
        assert x['raster'] == ref['raster'], f"{name}: training spike raster differs"
        assert x['step_i'] == ref['step_i'], f"{name}: step counter differs"
        assert x['choices'] == ref['choices'], f"{name}: training choices differ"
        assert torch.equal(x['W'], ref['W']), f"{name}: final weights differ"
        assert torch.equal(x['rng'], ref['rng']), f"{name}: global RNG state differs"
        for k in TRAINING_KEYS:
            assert _canon(x['r'][k]) == _canon(ref['r'][k]), f"{name}: {k} differs"
    trials = {k: [b['trial'] for b in x['r']['test_blocks']] for k, x in runs.items()}
    assert trials == {'every5': [0, 5, 10], 'every10': [0, 10], 'none': [10]}, trials
    # a block depends only on the network state at its trial
    b5 = {b['trial']: b for b in runs['every5']['r']['test_blocks']}
    for b in runs['every10']['r']['test_blocks'] + runs['none']['r']['test_blocks']:
        assert _canon(b) == _canon(b5[b['trial']]), f"block at {b['trial']} differs"
    assert _canon(runs['none']['r']['exemplar_acc']) == \
        _canon(runs['every5']['r']['exemplar_acc']), "end-of-session sweep differs"
    b = runs['every5']['r']['test_blocks'][-1]
    assert b['mode'] == 'balanced' and b['n_heldout'] == 3 and b['n_train'] == 6
    assert b['acc_by_noise'] == {'0.00': b['heldout_acc']}
    assert set(b['heldout_exemplar_acc']) == {f"{c}:0" for c in range(3)}
    assert b['heldout_silent'] + b['heldout_tied'] <= 3
    assert len(b['heldout_class_acc']) == 3 and len(b['train_class_acc']) == 3
    assert runs['every5']['r']['block_mode'] == 'balanced'
    assert len(runs['every5']['r']['diag_trace']) == n // BAL_KW['batch']  # always on


@pytest.mark.slow
def test_legacy_blocks_do_interfere():
    """
    Positive control for the test above: legacy probes DO change training. And
    balanced mode's trajectory is the plain, unprobed one: it equals a legacy
    run whose only block is the one after training.
    """
    a = _run('leg3', block_mode='legacy', n_test_blocks=3, probes_per_noise=2)
    z = _run('leg0', block_mode='legacy', n_test_blocks=0, probes_per_noise=2)
    bal = _run('bal0', block_mode='balanced', n_test_blocks=0)
    assert not torch.equal(a['W'], z['W']), "legacy probe schedule left W unchanged"
    assert a['choices'] != z['choices'], "legacy probes left every later choice unchanged"
    assert z['choices'] == bal['choices'] and torch.equal(z['W'], bal['W']), \
        "balanced training differs from the unprobed legacy trajectory"
    assert _canon(z['r']['train_curve']) == _canon(bal['r']['train_curve'])


@pytest.mark.slow
def test_balanced_noninterference_every_condition_and_growth():
    """
    The guarantee above for the other reward paths and the structural arm:
    SHUFFLED, FROZEN, HOMEO and LEARN with the growth cone on, each with a block
    at trial 0 plus the final one versus the final one alone. Compared: spike
    raster, step counter, choices, global RNG, and every tensor/number held by the
    network, its synapses (incl. the existence mask), modulator, growth object and
    loop.
    """
    for cond, extra in (('SHUFFLED', {}), ('FROZEN', {}), ('HOMEO', {}),
                        ('LEARN', dict(grow=True))):
        got = []
        for blocks in (dict(block_every=3), dict(n_test_blocks=0)):
            with _quiet(), _raster() as rec, _choices() as ch:
                r = pb.run_session(cond, device=CPU, taskdef=_mini_rowcount(),
                                   keep_model=True, **dict(BAL_KW, n_trials=3, batch=3,
                                                           block_mode='balanced',
                                                           **blocks, **extra))
                rng = torch.get_rng_state()
            m = r.pop('_model')
            got.append(dict(raster=rec['h'].hexdigest(), steps=rec['steps'],
                            step_i=int(m['brain'].step_i), choices=list(ch),
                            rng=rng, W=_w_sha1(m['brain']), state=_state(m['loop']),
                            r=r))
        a, z = got
        assert [b['trial'] for b in a['r']['test_blocks']] == [0, 3], cond
        assert [b['trial'] for b in z['r']['test_blocks']] == [3], cond
        assert a['steps'] == z['steps'] == a['step_i'] == z['step_i'] == 300 + 3 * 240, cond
        assert a['raster'] == z['raster'], f"{cond}: training spike raster differs"
        assert a['choices'] == z['choices'], f"{cond}: training choices differ"
        assert a['W'] == z['W'], f"{cond}: final weights/mask differ"
        assert torch.equal(a['rng'], z['rng']), f"{cond}: global RNG state differs"
        assert a['state'] == z['state'], f"{cond}: network/loop state differs"
        for k in TRAINING_KEYS:
            assert _canon(a['r'][k]) == _canon(z['r'][k]), f"{cond}: {k} differs"
        if extra.get('grow'):
            assert a['r']['syn_trace'], "growth arm recorded no synapse trace"


def _state(loop) -> bytes:
    """Everything a probe could perturb in the original network, as bytes."""
    b = loop.brain
    parts = []
    for obj in (b, b.population, b.synapses, b.modulator, b.growth, loop):
        for k, v in sorted(vars(obj).items()):
            if isinstance(v, torch.Tensor) or isinstance(v, (int, float, bool)):
                parts.append(k.encode() + _canon(v))
    parts.append(_canon({k: len(v) for k, v in b._log.items()}))
    parts.append(_canon(list(b.oscillation.signal)))
    parts.append(_canon(list(b.criticality.counts)))
    parts.append(_canon(b.params.__dict__))
    parts.append(_canon(torch.get_rng_state()))
    return b''.join(parts)


def test_probe_copy_leaves_original_untouched():
    """A block on a copy changes nothing; leaving _log out of the copy changes no result."""
    m = _run('bal0', block_mode='balanced', n_test_blocks=0)['model']
    loop, td = m['loop'], m['taskdef']
    before = _state(loop)
    a = pb.balanced_block(loop, td.holdout, td.exemplars, reps=1)
    assert _state(loop) == before, "balanced_block changed the original network"
    orig = pb.probe_copy
    pb.probe_copy = lambda lp: copy.deepcopy(lp)       # full copy, _log included
    try:
        full = pb.balanced_block(loop, td.holdout, td.exemplars, reps=1)
    finally:
        pb.probe_copy = orig
    assert _state(loop) == before, "full-copy block changed the original network"
    assert _canon(a) == _canon(full), "excluding _log from the copy changed the result"
    lc = pb.probe_copy(loop)
    assert lc.brain is not loop.brain and lc.brain.params is not loop.brain.params
    assert lc.brain.population.params is lc.brain.params      # sharing kept inside
    assert lc.brain.population.modulator is lc.brain.modulator
    assert all(len(v) == 0 for v in lc.brain._log.values())
    assert len(loop.brain._log['time']) > 0                   # the original keeps its log


# ── (d) HOMEO: no consolidation, only homeostasis + iSTDP ────────
def _column_ratio_spread(W_end, W0, rows, cols):
    """Per column: spread of W_end/W0 over the given pre-synaptic rows (max-min)."""
    A, B = W_end[np.ix_(rows, cols)], W0[np.ix_(rows, cols)]
    spread = []
    for j in range(len(cols)):
        on = B[:, j] > 0
        if on.sum() > 1:
            q = A[on, j] / B[on, j]
            spread.append(float(q.max() - q.min()))
    return np.array(spread)


@pytest.mark.slow
def test_homeo_condition():
    """HOMEO: rate 0, label recorded, excitatory weights change only by column scaling."""
    assert 'HOMEO' in pb.ALL_CONDITIONS and 'HOMEO' not in pb.CONDITIONS
    h = _run('homeo', condition='HOMEO', n_test_blocks=0, probes_per_noise=1)
    l = _run('bal0', block_mode='balanced', n_test_blocks=0)        # LEARN control
    r, p = h['r'], h['model']['brain'].params
    assert r['condition'] == 'HOMEO'
    assert r['neuromod_lr'] == 0.0 and r['neuromod_lr_requested'] == 0.005,         (r['neuromod_lr'], r.get('neuromod_lr_requested'))
    assert p.neuromod_lr == 0.0, p.neuromod_lr
    assert p.enable_homeostasis and p.enable_istdp and p.A_plus > 0
    assert l['r']['condition'] == 'LEARN' and l['r']['neuromod_lr'] == 0.005
    assert 'neuromod_lr_requested' not in l['r']
    td = _mini_rowcount()
    with _quiet():
        b0, L = pb.build_pattern_net(N=150, n_pixels=9, n_classes=3, seed=0,
                                     neuromod_lr=0.0, **td.net_kw)
    W0 = b0.synapses.W.numpy()
    Wh, Wl = h['W'].numpy(), l['W'].numpy()
    inh = h['model']['brain'].population.is_inhibitory.numpy()
    exc = np.flatnonzero(~inh)
    # Excitatory synapses are never touched by iSTDP, and homeostatic scaling
    # multiplies a neuron's whole input column by one factor: with consolidation
    # off, W_end/W0 is therefore constant down every column over excitatory
    # sources. With it on, reward moves individual synapses and the column
    # ratio is not constant.
    cols = np.arange(150)
    sh = _column_ratio_spread(Wh, W0, exc, cols)
    sl = _column_ratio_spread(Wl, W0, exc, cols)
    moved = np.abs(Wh - W0)[np.ix_(exc, cols)].max()
    assert moved > 1e-4, "homeostasis never acted (test would be vacuous)"
    assert sh.max() < 1e-5, f"HOMEO excitatory weights moved non-uniformly: {sh.max()}"
    assert sl.max() > 1e-3, f"LEARN control shows no consolidation: {sl.max()}"


# ── (c) the incremental runner ───────────────────────────────────
def test_parse_plan_homeo_is_opt_in():
    allowed = pb.ALL_CONDITIONS
    assert rps.parse_plan('', 2, pb.CONDITIONS, allowed) == \
        [(c, s) for c in ['LEARN', 'SHUFFLED', 'FROZEN'] for s in range(2)]
    assert rps.parse_plan('HOMEO:2, learn:1', 2, pb.CONDITIONS, allowed) == \
        [('HOMEO', 0), ('HOMEO', 1), ('LEARN', 0)]
    assert rps.parse_trials_by_cond('FROZEN=600, homeo=30', allowed) == \
        {'FROZEN': 600, 'HOMEO': 30}
    for bad in ('NOPE:1',):
        try:
            rps.parse_plan(bad, 1, pb.CONDITIONS, allowed)
        except SystemExit:
            pass
        else:
            raise AssertionError("an unknown condition was accepted")


def test_parse_hooks():
    assert rps.parse_hooks('', '') == {}
    assert rps.parse_hooks('homeo:0:7', 'LEARN:1, SHUFFLED:0:3:2') == {
        ('HOMEO', 0): dict(fail_at=7),
        ('LEARN', 1): dict(crash_at=0, crash_n=1),
        ('SHUFFLED', 0): dict(crash_at=3, crash_n=2)}


def _job_spec(cond, seed, out_dir, fail_at=None, attempt=0, **kw):
    """A _job_dir spec on the mini task: 10 trials, 2 batches, blocks every 5."""
    kwargs = dict(n_trials=10, N=150, neuromod_lr=0.005, taskdef=_mini_rowcount(),
                  batch=5, exemplar_reps=1, block_mode='balanced', block_reps=1,
                  block_every=5)
    kwargs.update(kw)
    return dict(cond=cond, seed=seed, kw=kwargs, out_dir=out_dir,
                run_config={'n_trials': kwargs['n_trials']},
                code={'pattern_battery.py': 'x'}, attempt=attempt, fail_at=fail_at)


def _session_dirs(d):
    for sub in ('sessions', 'partial', 'logs'):
        os.makedirs(os.path.join(d, sub))


@pytest.mark.slow
def test_job_dir_files_log_and_partial():
    """A session writes its log, checkpoints every block and batch, then the final file."""
    d = tempfile.mkdtemp(prefix='lrh_job_')
    try:
        _session_dirs(d)
        P = rps._paths(d, 'HOMEO_s0')
        res = rps._job_dir(_job_spec('HOMEO', 0, d))
        assert res['ok'] and res['name'] == 'HOMEO_s0', res
        assert os.path.exists(P['final']) and not os.path.exists(P['partial'])
        assert not os.path.exists(P['error'])
        with open(P['final'], encoding='utf-8') as f:
            r = json.load(f)
        assert r['condition'] == 'HOMEO' and r['neuromod_lr'] == 0.0
        assert r['run_config'] == {'n_trials': 10} and r['code_sha256']
        assert r['block_mode'] == 'balanced' and len(r['diag_trace']) == 2
        lines = open(P['log'], encoding='utf-8').read().splitlines()
        kinds = [ln.split()[0] for ln in lines if ln.startswith(('block', 'batch'))]
        assert kinds == ['block', 'batch', 'block', 'batch', 'block'], kinds
        batch = [ln for ln in lines if ln.startswith('batch')][-1]
        for token in ('held-out', 'train-sweep', 'rate', 'readout w', ' s'):
            assert token in batch, (token, batch)
        assert lines[0].startswith('# ') and 'attempt 1' in lines[0] \
            and lines[-1].startswith('# ') and 'done HOMEO_s0' in lines[-1]
        # no temp files left behind by the atomic writes
        assert not [f for f in os.listdir(os.path.join(d, 'sessions')) if f.endswith('.tmp')]

        # the same session failing at the first batch: error file, curve kept, nothing raised
        P2 = rps._paths(d, 'LEARN_s0')
        res = rps._job_dir(_job_spec('LEARN', 0, d, fail_at=3))
        assert not res['ok'] and 'injected failure' in res['error'], res
        assert not os.path.exists(P2['final'])
        err = open(P2['error'], encoding='utf-8').read()
        assert 'Traceback' in err and 'injected failure at trial 5' in err, err
        with open(P2['partial'], encoding='utf-8') as f:
            part = json.load(f)
        assert part['partial'] and part['trial'] == 5 and len(part['train_curve']) == 1
        assert len(part['test_blocks']) == 1 and len(part['diag_trace']) == 1
        assert [x['name'] for x in rps.failures_in(d)] == ['LEARN_s0']
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.mark.slow
def test_final_write_failure_is_parked_then_promoted_on_resume():
    """
    A finished session whose file cannot be written (a scanner holding it) is
    retried, then parked outside sessions/ rather than lost; --resume promotes it
    instead of rerunning the session. Failing to write an error file is harmless.
    """
    d = tempfile.mkdtemp(prefix='lrh_fin_')
    orig = rps._atomic_json, rps._atomic_write, rps.FINAL_WRITE_RETRY_S
    try:
        _session_dirs(d)
        P = rps._paths(d, 'HOMEO_s0')
        spec = _job_spec('HOMEO', 0, d, n_trials=5)

        def locked(path, obj):                # the session file is locked, all else writes
            if os.path.abspath(path) == os.path.abspath(P['final']):
                raise PermissionError(13, 'locked by a scanner')
            return orig[0](path, obj)

        def no_error_file(path, text):        # ... and so is the error file
            if os.path.abspath(path) == os.path.abspath(P['error']):
                raise PermissionError(13, 'locked by a scanner')
            return orig[1](path, text)

        rps._atomic_json, rps._atomic_write, rps.FINAL_WRITE_RETRY_S = \
            locked, no_error_file, (0, 0)
        res = rps._job_dir(spec)              # must not raise
        rps._atomic_json, rps._atomic_write, rps.FINAL_WRITE_RETRY_S = orig
        assert not res['ok'] and 'parked at' in res['error'], res
        assert not os.path.exists(P['final']) and not os.path.exists(P['error'])
        parked = _load(P['rescue'])
        assert parked['condition'] == 'HOMEO' and parked['final_test']
        log = open(P['log'], encoding='utf-8').read()
        assert log.count('final write failed') == 3, log      # first try + 2 retries

        def kw_for(c):
            return spec['kw']

        def cfg_for(c):
            return spec['run_config']

        try:
            rps.run_dir([('HOMEO', 0)], 1, kw_for, cfg_for, d, resume=False,
                        code=spec['code'])
        except SystemExit as e:
            assert 'already exists' in str(e)
        else:
            raise AssertionError("a parked result was silently overwritten without --resume")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            results, skipped, interrupted = rps.run_dir(
                [('HOMEO', 0)], 1, kw_for, cfg_for, d, resume=True, code=spec['code'])
        assert (results, skipped, interrupted) == ([], ['HOMEO_s0'], False)
        assert 'promoted' in out.getvalue()
        assert _load(P['final']) == parked
        assert not os.path.exists(P['rescue']) and not os.path.exists(P['error'])
    finally:
        rps._atomic_json, rps._atomic_write, rps.FINAL_WRITE_RETRY_S = orig
        shutil.rmtree(d, ignore_errors=True)


def _cli(args, out_dir, check=True):
    """Run run_pattern_study.py as a user would; returns (returncode, stdout)."""
    cmd = [sys.executable, os.path.join(EXP, 'run_pattern_study.py'),
           '--task', 'rowcount', '--N', '150', '--lr', '0.005', '--trials', '10',
           '--blocks', '1', '--probes', '2', '--exemplar-reps', '1',
           '--workers', '2', '--out-dir', out_dir] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                       env=dict(os.environ, PYTHONIOENCODING='utf-8'), timeout=600)
    if check and p.returncode != 0:
        raise AssertionError(f"exit {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p.returncode, p.stdout + p.stderr


def _load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _content(agg_path):
    """An aggregate minus what legitimately differs between two runs of it."""
    d = _load(agg_path)
    for s in d['sessions']:
        s.pop('wall_s')
    drop = ('utc_start', 'utc_end', 'wall_s_total', 'session_wall_s', 'provenance',
            'resumed_skipped', 'failures', 'session_restarts')
    return d['agg'], d['sessions'], {k: v for k, v in d['meta'].items() if k not in drop}


def _same(x, y):
    """Equality of loaded JSON that treats NaN as equal to NaN (json.load makes
    a fresh float object per NaN, and nan != nan)."""
    return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def _pid_alive(pid):
    if os.name == 'nt':                  # (os.kill(pid, 0) would terminate it here)
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'],
                             capture_output=True, text=True).stdout
        return f" {pid} " in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _chain_complete(root):
    """Normal run -> delete one session file -> --resume reruns only that one -> a
    smaller plan into the same directory."""
    out = os.path.join(root, 'complete')
    plan = ['--plan', 'LEARN:1,HOMEO:1']
    agg = os.path.join(out, 'aggregate.json')
    _cli(plan, out)
    S = os.path.join(out, 'sessions')
    first = _content(agg)
    meta = _load(agg)['meta']
    names = sorted(os.listdir(S))
    keep = os.path.join(S, 'LEARN_s0.json')
    kept_bytes, kept_mtime = open(keep, 'rb').read(), os.path.getmtime(keep)
    os.remove(os.path.join(S, 'HOMEO_s0.json'))
    time.sleep(0.05)
    _, text = _cli(plan + ['--resume'], out)
    st = dict(names=names, first=first, meta=meta, text=text, again=_content(agg),
              kept_same=(open(keep, 'rb').read() == kept_bytes
                         and os.path.getmtime(keep) == kept_mtime),
              resume_meta=_load(agg)['meta'], out=out)
    # a smaller plan into the same directory: every finished file is still aggregated,
    # and the surprise is announced rather than silent
    _, st['text3'] = _cli(['--plan', 'LEARN:1', '--resume'], out)
    st['meta3'] = _load(agg)['meta']
    return st


def _chain_failure(root):
    """A session that raises: the others finish, the failure is listed, --resume
    fixes it. A second session's worker process is killed from outside on its first
    attempt and must be restarted without anyone noticing."""
    out = os.path.join(root, 'failing')
    plan = ['--plan', 'LEARN:1,HOMEO:1']
    code, text1 = _cli(plan + ['--inject-failure', 'HOMEO:0:0',
                               '--inject-crash', 'LEARN:0:0:1'], out, check=False)
    S = os.path.join(out, 'sessions')
    pf = os.path.join(out, 'partial', 'HOMEO_s0.json')
    st = dict(code=code, text1=text1, sessions1=sorted(os.listdir(S)),
              partial1=sorted(os.listdir(os.path.join(out, 'partial'))),
              part=_load(pf) if os.path.exists(pf) else None,
              meta1=_load(os.path.join(out, 'aggregate.json'))['meta'],
              learn_log=open(os.path.join(out, 'logs', 'LEARN_s0.log'),
                             encoding='utf-8').read(),
              error=(open(os.path.join(S, 'HOMEO_s0.error.txt'), encoding='utf-8').read()
                     if os.path.exists(os.path.join(S, 'HOMEO_s0.error.txt')) else ''))
    code2, text2 = _cli(plan + ['--resume'], out, check=False)
    st.update(code2=code2, text2=text2, sessions2=sorted(os.listdir(S)),
              partial2=sorted(os.listdir(os.path.join(out, 'partial'))),
              meta2=_load(os.path.join(out, 'aggregate.json'))['meta'], out=out)
    return st


def _chain_crash(root):
    """A worker process killed from outside on EVERY attempt: after --crash-retries
    it is a failure of that one session; the other two sessions finish."""
    out = os.path.join(root, 'crashing')
    code, text = _cli(['--plan', 'LEARN:1,HOMEO:1,SHUFFLED:1', '--workers', '3',
                       '--crash-retries', '1', '--inject-crash', 'HOMEO:0:0:5'],
                      out, check=False)
    S = os.path.join(out, 'sessions')
    err = os.path.join(S, 'HOMEO_s0.error.txt')
    return dict(code=code, text=text, sessions=sorted(os.listdir(S)),
                partial=sorted(os.listdir(os.path.join(out, 'partial'))),
                error=open(err, encoding='utf-8').read() if os.path.exists(err) else '',
                log=open(os.path.join(out, 'logs', 'HOMEO_s0.log'), encoding='utf-8').read(),
                meta=_load(os.path.join(out, 'aggregate.json'))['meta'])


def _chain_interrupt(root):
    """Ctrl-C while HOMEO runs (simulated by _thread.interrupt_main in the runner's
    own process): LEARN is finished and kept, HOMEO's worker is stopped and its
    partial kept, the aggregate is written, the exit code is 130."""
    out = os.path.join(root, 'interrupted')
    argv = ['run_pattern_study.py', '--task', 'rowcount', '--N', '150', '--lr', '0.005',
            '--trials', '30', '--blocks', '1', '--probes', '2', '--exemplar-reps', '1',
            '--workers', '1', '--plan', 'LEARN:1,HOMEO:1', '--out-dir', out]
    driver = (
        "import sys, os, time, threading, _thread\n"
        f"sys.path.insert(0, {EXP!r})\n"
        "import run_pattern_study as rps\n"
        f"flag = os.path.join({out!r}, 'partial', 'HOMEO_s0.json')\n"
        "def fire():\n"
        "    while not os.path.exists(flag):\n"
        "        time.sleep(0.05)\n"
        "    _thread.interrupt_main()\n"
        "threading.Thread(target=fire, daemon=True).start()\n"
        f"sys.argv = {argv!r}\n"
        "rps.main()\n")
    p = subprocess.run([sys.executable, '-c', driver], capture_output=True, text=True,
                       encoding='utf-8', timeout=600,
                       env=dict(os.environ, PYTHONIOENCODING='utf-8'))
    S = os.path.join(out, 'sessions')
    log = open(os.path.join(out, 'logs', 'HOMEO_s0.log'), encoding='utf-8').read()
    pid = int(log.split(' pid ')[1].split()[0])
    for _ in range(100):                           # the worker must be gone
        if not _pid_alive(pid):
            break
        time.sleep(0.1)
    return dict(code=p.returncode, text=p.stdout + p.stderr, sessions=sorted(os.listdir(S)),
                partial=sorted(os.listdir(os.path.join(out, 'partial'))), log=log,
                meta=_load(os.path.join(out, 'aggregate.json'))['meta'],
                worker_alive=_pid_alive(pid))


# The CLI chains only wait on subprocesses, so they run in background threads while
# the in-process simulations run in the main one (see _run_all).
CHAINS = dict(complete=_chain_complete, failure=_chain_failure, crash=_chain_crash,
              interrupt=_chain_interrupt)
_BG = dict(pool=None, futures={}, root=None)


def _bg_future(key):
    """The future of chain `key`, started (once) on a background thread if needed."""
    if _BG['pool'] is None:
        _BG['root'] = tempfile.mkdtemp(prefix='lrh_cli_')
        atexit.register(shutil.rmtree, _BG['root'], True)
        _BG['pool'] = ThreadPoolExecutor(3)
    if key not in _BG['futures']:
        _BG['futures'][key] = _BG['pool'].submit(CHAINS[key], _BG['root'])
    return _BG['futures'][key]


def _bg(key):
    return _bg_future(key).result()


def _start_background():
    """Start every chain now, without waiting for any of them (idempotent)."""
    for key in CHAINS:
        _bg_future(key)


@pytest.mark.slow
def test_runner_resume_and_failure_isolation():
    """--out-dir end to end: per-session files, resume, aggregate identity, failure isolation."""
    A, B = _bg('complete'), _bg('failure')

    # ── complete run, then delete + resume ──
    assert A['names'] == ['HOMEO_s0.json', 'LEARN_s0.json'], A['names']
    assert A['kept_same'], "--resume rewrote a finished session"
    assert '1 already done, 1 to run' in A['text'], A['text']
    assert _same(A['again'], A['first']), "the aggregate after --resume differs from the first"
    assert A['resume_meta']['resumed_skipped'] == ['LEARN_s0']
    agg, sessions, meta = A['first']
    assert sorted(agg) == ['HOMEO', 'LEARN'] and meta['conditions'] == ['LEARN', 'HOMEO']
    assert meta['plan'] == [['LEARN', 0], ['HOMEO', 0]], meta['plan']
    h = [s for s in sessions if s['condition'] == 'HOMEO'][0]
    assert h['neuromod_lr'] == 0.0 and h['neuromod_lr_requested'] == 0.005
    assert meta['protocol']['neuromod_lr_effective'] == {'HOMEO': 0.0, 'LEARN': 0.005}
    # an aggregate must not be gated on the figures: 10 trials = no training batch
    assert 'figures skipped' in A['text'] or os.listdir(os.path.join(A['out'], 'figs'))
    pr = A['meta']['provenance']
    for k in ('argv', 'python', 'torch', 'numpy', 'git_sha', 'git_dirty', 'src_sha256',
              'cpu_count', 'workers', 'torch_threads_per_worker'):
        assert k in pr, k
    assert pr['torch_threads_per_worker'] == 1 and pr['workers'] == 2
    assert set(pr['src_sha256']) >= {'pattern_battery.py', 'run_pattern_study.py',
                                     'core.py'}
    assert len(pr['src_sha256']['core.py']) == 64
    assert pr['sessions_match_current_src'] is True
    for k in ('protocol', 'utc_start', 'utc_end', 'session_wall_s', 'wall_s_total'):
        assert k in A['meta'], k
    assert set(A['meta']['session_wall_s']) == {'LEARN_s0', 'HOMEO_s0'}
    assert A['meta']['protocol']['block_mode'] == 'legacy'
    assert A['meta']['utc_start'] <= A['meta']['utc_end']
    assert A['meta']['interrupted'] is False and A['meta']['crash_retries'] == 2
    for n in ('LEARN_s0', 'HOMEO_s0'):
        assert os.path.exists(os.path.join(A['out'], 'logs', n + '.log'))
    assert os.listdir(os.path.join(A['out'], 'partial')) == []

    # ── a failing session: others finish, failure listed, --resume completes ──
    assert B['code'] == 1, B['text1']
    assert B['sessions1'] == ['HOMEO_s0.error.txt', 'LEARN_s0.json'], B['sessions1']
    assert 'injected failure' in B['error'] and 'Traceback' in B['error']
    assert B['partial1'] == ['HOMEO_s0.json'], "the crashed session's curve was lost"
    part = B['part']
    assert part['partial'] and len(part['test_blocks']) == 1
    assert [f['name'] for f in B['meta1']['failures']] == ['HOMEO_s0']
    assert B['meta1']['sessions_aggregated'] == ['LEARN_s0']
    assert B['meta1']['sessions_missing'] == ['HOMEO_s0']
    assert 'FAILED' in B['text1'] and '--resume' in B['text1']
    assert B['code2'] == 0, B['text2']
    assert B['sessions2'] == ['HOMEO_s0.json', 'LEARN_s0.json'], B['sessions2']
    assert B['partial2'] == [] and B['meta2']['failures'] == []
    assert B['meta2']['sessions_missing'] == []
    assert B['meta2']['resumed_skipped'] == ['LEARN_s0']
    # the rerun HOMEO is the very session the complete run produced
    got = _content(os.path.join(B['out'], 'aggregate.json'))
    assert _same(got[:2], A['first'][:2]), \
        "failure + resume gave a different result than an uninterrupted run"


@pytest.mark.slow
def test_runner_declares_sessions_that_are_not_in_the_plan():
    """Rerunning a smaller plan into the same --out-dir still aggregates every
    finished file, but the plan in meta lists them and a warning is printed."""
    A = _bg('complete')
    assert 'WARNING' in A['text3'] and 'HOMEO_s0' in A['text3'], A['text3']
    m = A['meta3']
    assert m['sessions_not_in_plan'] == ['HOMEO_s0'], m['sessions_not_in_plan']
    assert m['plan'] == [['LEARN', 0], ['HOMEO', 0]] and m['seeds'] == [0]
    assert m['sessions_aggregated'] == ['LEARN_s0', 'HOMEO_s0']
    assert m['sessions_missing'] == [] and m['conditions'] == ['LEARN', 'HOMEO']
    # an ordinary run has nothing to declare
    assert A['meta']['sessions_not_in_plan'] == [] and A['resume_meta']['sessions_not_in_plan'] == []


@pytest.mark.slow
def test_runner_worker_killed_from_outside_is_isolated_and_retried():
    """
    One session per process: a worker killed outright (os._exit — no traceback, no
    cleanup, like an out-of-memory kill) costs only that session. It is restarted
    from trial 0 and finishes identically; once --crash-retries is used up it is a
    recorded failure and the other sessions are untouched.
    """
    B, C = _bg('failure'), _bg('crash')
    # recovered: LEARN died on its first attempt (exit code 77), the retry finished
    assert 'LEARN_s0.json' in B['sessions1'], B['sessions1']
    assert 'worker process died abruptly (exit code 77)' in B['text1'], B['text1']
    assert 'restarting from trial 0 (retry 1/2)' in B['text1']
    assert B['meta1']['session_restarts'] == {'LEARN_s0': 1}, B['meta1']['session_restarts']
    assert B['learn_log'].count(' start LEARN_s0 ') == 2 and 'attempt 2' in B['learn_log']
    assert B['meta1']['failures'][0]['name'] == 'HOMEO_s0'        # the real failure only
    # exhausted: HOMEO died on both of its two attempts
    assert C['code'] == 1, C['text']
    assert C['sessions'] == ['HOMEO_s0.error.txt', 'LEARN_s0.json', 'SHUFFLED_s0.json'], \
        C['sessions']
    assert 'worker process died abruptly (exit code 77) (attempt 2 of 2)' in C['error']
    assert C['partial'] == ['HOMEO_s0.json'], "the killed session's curve was lost"
    assert C['log'].count(' start HOMEO_s0 ') == 2 and 'retry 1/1' in C['log']
    m = C['meta']
    assert m['sessions_aggregated'] == ['LEARN_s0', 'SHUFFLED_s0']
    assert m['sessions_missing'] == ['HOMEO_s0'] and m['crash_retries'] == 1
    assert [f['name'] for f in m['failures']] == ['HOMEO_s0']
    assert m['session_restarts'] == {'HOMEO_s0': 1}
    assert 'FAILED' in C['text'] and '--resume' in C['text']


@pytest.mark.slow
def test_runner_interrupt_stops_workers_and_aggregates_finished():
    """Ctrl-C: the running worker is stopped (not left orphaned, not retried, not
    recorded as a failure), the finished session is kept and aggregated, the
    partial stays, and the exit code is 130."""
    D = _bg('interrupt')
    assert D['code'] == 130, f"{D['code']}\n{D['text']}"
    assert D['sessions'] == ['LEARN_s0.json'], D['sessions']       # no HOMEO error file
    assert D['partial'] == ['HOMEO_s0.json']
    assert 'interrupted' in D['text'] and '--resume' in D['text']
    assert D['log'].count(' start HOMEO_s0 ') == 1 and 'restarting' not in D['log']
    assert not D['worker_alive'], "the worker outlived the runner"
    m = D['meta']
    assert m['interrupted'] is True and m['sessions_aggregated'] == ['LEARN_s0']
    assert m['sessions_missing'] == ['HOMEO_s0'] and m['failures'] == []


def test_resume_refuses_mixed_settings():
    """A finished session from another configuration is never mixed into an aggregate."""
    d = tempfile.mkdtemp(prefix='lrh_cfg_')
    try:
        os.makedirs(os.path.join(d, 'sessions'))
        path = os.path.join(d, 'sessions', 'LEARN_s0.json')
        rec = dict(condition='LEARN', seed=0, final_test={}, train_curve=[],
                   test_blocks=[], run_config={'n_trials': 10}, code_sha256={'a.py': '1'})
        with open(path, 'w') as f:
            json.dump(rec, f)
        assert rps._check_existing(path, 'LEARN', 0, {'n_trials': 10}, {'a.py': '1'}) \
            == (True, 'ok')
        try:
            rps._check_existing(path, 'LEARN', 0, {'n_trials': 20})
        except SystemExit as e:
            assert 'n_trials' in str(e)
        else:
            raise AssertionError("mixed settings were accepted")
        assert not rps._check_existing(path, 'LEARN', 1, {'n_trials': 10})[0]
        with open(path, 'w') as f:
            f.write('{"condition": "LEARN", "seed"')           # truncated
        ok, why = rps._check_existing(path, 'LEARN', 0, {'n_trials': 10})
        assert not ok and 'unreadable' in why, why
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_figures_handle_balanced_blocks_and_unequal_lengths():
    """Balanced aggregates draw (incl. the held-out trajectory), even with unequal lengths."""
    bal = _run('bal5', block_mode='balanced', block_every=5)['r']
    short = copy.deepcopy(_run('homeo', condition='HOMEO', n_test_blocks=0,
                               probes_per_noise=1)['r'])
    for k in ('train_curve', 'sel_trace', 'rate_trace'):      # a shorter condition
        short[k] = short[k][:1]
    sessions = [dict(bal, wall_s=0.0), dict(short, wall_s=0.0)]
    conds = ['LEARN', 'HOMEO']
    agg = rps.aggregate(sessions, conds, 0.0)
    assert agg['LEARN']['block_trials'] == [0, 5, 10]
    assert len(agg['LEARN']['block_heldout_acc']) == 3
    assert agg['LEARN']['block_heldout_acc_each'] == [[b['heldout_acc'] for b in bal['test_blocks']]]
    assert 'block_heldout_acc' not in agg['HOMEO'], "legacy aggregate gained keys"
    meta = dict(conditions=conds, chance=1 / 3, batch=5, train_noise=0.0,
                target_rate_hz=5.0, logreg_ceiling={'0.00': 1.0})
    d = tempfile.mkdtemp(prefix='lrh_fig_')
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rps.make_figures(agg, meta, 't_', d)
        got = sorted(os.listdir(d))
        assert 't_fig7_heldout_trajectory.png' in got and 't_fig1_learning.png' in got, got
    finally:
        rps.plt.close('all')
        shutil.rmtree(d, ignore_errors=True)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    t00 = time.time()
    _start_background()
    for t in tests:
        t0 = time.time()
        try:
            t(); print(f"  PASS {t.__name__} ({time.time() - t0:.1f}s)", flush=True)
        except AssertionError as e:
            failed += 1; print(f"  FAIL {t.__name__}: {e}", flush=True)
        except Exception as e:
            failed += 1; print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{len(tests)-failed}/{len(tests)} passed in {time.time() - t00:.0f}s")
    return failed


if __name__ == '__main__':
    raise SystemExit(1 if _run_all() else 0)
