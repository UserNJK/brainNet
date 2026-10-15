"""
make_report.py -- turn the per-session traces written by check_step0.py into step0_check.json and the
markdown tables of REPORT.md.

Registered plan: docs/step0_check/PLAN.md. Measurement only; nothing under src/ or tests/ is edited.

    PYTHONIOENCODING=utf-8 D:/Projects/itsAlive/env/python.exe -I make_report.py \
        --docs D:/Projects/itsAlive/ohToBeAlive/docs --work <scratch>/step0/out \
        --out-dir D:/Projects/itsAlive/ohToBeAlive/docs/step0_check

Variants (directories of src copies, listed in WORK/variants.json):
  pristine   = `git archive HEAD src`, unpatched ("original core"), HEAD probe harness
  patched    = patch A: `self.step_i > 0 and` on the sweep condition (PLAN step 2: skip the sweep at step 0)
  patchedB   = patch B (post hoc): skip the wiring at step 0 but still advance GrowthCone.step_count
  pristineV1 / patchedV1 / patchedBV1 = the same three cores with the two probe-time lines
               `p.seek_interval = 10 ** 9; p.prune_interval = 10 ** 9` removed from PatternLoop.probe_detail
               (post hoc reconstruction of the probe harness that produced the two v1 growth files)
  plain      = pristine, run without the instrumentation (instrumentation-neutrality check)
"""
from __future__ import annotations
import argparse, difflib, itertools, json, os, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_step0 import FILES, build_specs, spec_name, load_trace, compare   # noqa: E402

V1_KEYS = ('growth_grown_v1', 'growth_nohomeo_v1')
GROWN_KEYS = ('growth_grown_v1', 'growth_grown_v2', 'growth_nohomeo_v1', 'growth_nohomeo_v2')
COND_ORDER = {'LEARN': 0, 'SHUFFLED': 1, 'FROZEN': 2}
KEY_ORDER = [k for k, *_ in FILES]
# (harness label, baseline variant, patch A variant, patch B variant)
HARNESSES = {
    'HEAD': ('pristine', 'patched', 'patchedB'),
    'v1-reconstruction': ('pristineV1', 'patchedV1', 'patchedBV1'),
}


def harnesses_for(key):
    return ['HEAD', 'v1-reconstruction'] if key in V1_KEYS else ['HEAD']


def trial_of_step(tr, step):
    """CONVENTION for every "trial N" in step0_check.json and in the report.

    Trial N is 1-based and counts training trials after the block-0 probes. In the traced window (block-0 probes,
    then 50 trials of exactly 240 brain.step calls each, no probe in between) trial N covers the step indices
    [after_block0.steps + 240 (N-1), after_block0.steps + 240 N), where after_block0.steps is 4620 for the row-count,
    random and growth files and 9900 for the orientation-4 file. The index is derived from the cumulative step count
    recorded when PatternLoop.trial returns: a step that lies between the end of trial N-1 and the end of trial N is
    attributed to trial N (so any step run outside PatternLoop.trial between two trials would count as part of the
    FOLLOWING trial; there is none in the traced window, whose per-trial step counts are all 240). Steps before the
    end of the block-0 probes (the 300 warm-up steps and the probes) give 0; steps after trial 50 give 51.
    'first_trial_with_different_synapse_count' is the first trial whose end-of-trial synapse count differs."""
    if step is None:
        return None
    for k, t in enumerate(tr['trials']):
        if step < t['steps']:
            return k + 1 if step >= (tr['trials'][k - 1]['steps'] if k else tr['after_block0']['steps']) else 0
    return len(tr['trials']) + 1


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def step1_fields(sp, tr, harness):
    s0 = tr['step0']
    rc = sp['recorded']
    n_built = tr['n_built']
    fixed = not sp['kw']['grow']
    # what the result file recorded, with the meaning of its fields (the two v1 files store the count after
    # 50 trials in n_synapses_initial: growth_cone_experiment.md, "In the first run, 'initial' was actually the
    # count after 50 trials").
    checks = {}
    if sp['key'] in V1_KEYS:
        checks['syn_after_50_trials_eq_file(n_synapses_initial)'] = tr['batch1']['syn_trace0'] == rc['n_synapses_initial']
    elif rc['n_synapses_initial'] is not None:
        checks['built_eq_file(n_synapses_initial)'] = n_built == rc['n_synapses_initial']
    elif fixed:
        checks['built_eq_file(n_synapses)'] = n_built == rc['n_synapses_end']
    if rc['syn_trace0'] is not None:
        checks['syn_after_50_trials_eq_file(syn_trace[0])'] = tr['batch1']['syn_trace0'] == rc['syn_trace0']
    elif fixed:
        checks['syn_after_50_trials_eq_file(n_synapses)'] = tr['n_syn_end'] == rc['n_synapses_end']
    checks['first_batch_train_acc_eq_file'] = abs(tr['batch1']['train_curve0'] - rc['train_curve0']) < 1e-12
    checks['block0_acc_eq_file'] = all(abs(tr['block0']['acc_by_noise'][k] - v) < 1e-12 for k, v in rc['block0_acc'].items())
    sw0 = tr['sweeps'][0] if tr['sweeps'] and tr['sweeps'][0]['step'] == 0 else None
    return dict(
        key=sp['key'], file=sp['file'], study=sp['study'], arm=sp['arm'], harness=harness,
        condition=sp['condition'], seed=sp['seed'], structure='fixed' if fixed else 'grown',
        registered_counterfactual_session=(sp['seed'] == 0),
        synapses_after_build=n_built,
        synapses_after_step0=s0['n_syn_after'],
        synapses_after_warmup_300_steps=tr['after_warmup']['n_syn'],
        synapses_after_first_trial=tr['trials'][0]['n_syn'],
        synapses_after_50_trials=tr['n_syn_end'],
        spikes_at_step0=s0['n_spikes'],
        spiking_neurons_at_step0=s0['spiking_neurons'],
        sweep_ran_at_step0=(s0['step_count_after'] - s0['step_count_before']) == 1,
        neurons_with_any_spike_in_history_at_step0_sweep=(sw0['neurons_with_any_spike_in_history'] if sw0 else None),
        synapses_formed_at_step0=s0['formed_after'] - s0['formed_before'],
        synapses_pruned_at_step0=s0['pruned_after'] - s0['pruned_before'],
        synapses_net_change_at_step0=s0['n_syn_after'] - s0['n_syn_before'],
        rng_moved_by_step0_sweep=(sw0['rng_moved'] if sw0 else None),
        seek_interval=s0['seek_interval'], prune_interval=s0['prune_interval'],
        sweeps_in_first_50_trial_window=len(tr['sweeps']),
        sweeps_in_window_that_moved_rng=sum(1 for s in tr['sweeps'] if s['rng_moved']),
        steps_in_window=tr['steps_end'], total_spikes_in_window=tr['total_spikes_first_batch_window'],
        first_50_trials_train_acc=tr['batch1']['train_curve0'],
        state_hashes_after_50_trials=tr['final_hashes'], spike_vector_hash_over_window=tr['chain_end'],
        file_recorded=dict(n_synapses=rc['n_synapses_end'], n_synapses_initial=rc['n_synapses_initial'],
                           syn_trace0=rc['syn_trace0'], train_curve0=rc['train_curve0']),
        checks_vs_result_file=checks,
        reproduces_result_file=all(checks.values()),
        trace_wall_s=round(tr['wall_s'], 1), src_sha256=tr['sha256'])


def cf_fields(tp, tq, key_for_trial):
    c = compare(tp, tq)
    d = dict(
        ran=True, bit_identical=bool(c['bit_identical']),
        first_divergent_step=c['first_divergent_step'],
        first_divergent_trial=trial_of_step(tp, c['first_divergent_step']),
        first_trial_with_different_synapse_count=(lambda i: None if i is None else i + 1)(
            first_diff([t['n_syn'] for t in tp['trials']], [t['n_syn'] for t in tq['trials']])),
        first_trial_with_different_choice=(lambda i: None if i is None else i + 1)(
            first_diff([t['choice'] for t in tp['trials']], [t['choice'] for t in tq['trials']])),
        n_trials_compared=c['n_trials_compared'],
        spike_counts_per_step_equal=bool(c['spikes_step_equal']), choices_equal=bool(c['choices_equal']),
        motor_counts_equal=bool(c['motor_counts_equal']), synapses_per_trial_equal=bool(c['syn_per_trial_equal']),
        final_state_hashes_equal=bool(c['final_state_hashes_equal']),
        final_hash_fields_differing=c['final_hash_fields_differing'],
        synapses_after_50_trials=dict(original=c['n_syn_end'][0], patched=c['n_syn_end'][1]),
        total_spikes_in_window=dict(original=c['total_spikes'][0], patched=c['total_spikes'][1]),
        first_50_trials_train_acc=dict(original=c['first_batch_acc'][0], patched=c['first_batch_acc'][1]),
        sweeps_in_window=dict(original=c['sweeps_pristine'], patched=c['sweeps_patched']),
        synapses_pruned_in_window=dict(original=c['pruned_pristine'], patched=c['pruned_patched']),
        synapses_formed_in_window=dict(original=c['formed_pristine'], patched=c['formed_patched']))
    d['n_choices_different'] = sum(1 for a, b in zip(tp['trials'], tq['trials']) if a['choice'] != b['choice'])
    return d


# ---- v1 / v2 growth files (outside the registered question) -------------------------------------------------
def sign_flip_p(d):
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def boot_ci(d):
    rng = np.random.default_rng(0)
    m = rng.choice(d, size=(20000, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def growth_generations(docs):
    def arm(fn):
        with open(os.path.join(docs, fn)) as f:
            D = json.load(f)
        return {s['seed']: s for s in D['sessions'] if s['condition'] == 'LEARN'}
    F, R, M = arm('rowcount_study.json'), arm('rowcount_random.json'), arm('rowcount_random_mean.json')
    seeds = list(range(8))
    acc = lambda A, ks=seeds: np.array([A[s]['final_test']['0.00'] for s in ks])
    blk = lambda A, bi: np.array([A[s]['test_blocks'][bi]['acc_by_noise']['0.00'] for s in seeds])
    coll = lambda t: t[-1] < 0.6 * max(t)
    gens = {}
    for g, (fg, fh) in {'v1': ('rowcount_grown.json', 'rowcount_grown_nohomeo.json'),
                        'v2': ('rowcount_grown_v2.json', 'rowcount_grown_nohomeo_v2.json')}.items():
        G, H = arm(fg), arm(fh)
        r = dict(grown_file=fg, nohomeo_file=fh)
        ex = np.array([G[s]['exemplars_solved'] for s in seeds], float)
        exh = np.array([H[s]['exemplars_solved'] for s in seeds], float)
        r['grown'] = dict(acc_mean=float(acc(G).mean()), acc_sd=float(acc(G).std(ddof=1)), exemplars_mean=float(ex.mean()),
                          exemplars_sd=float(ex.std(ddof=1)), final_synapses_mean=float(np.mean([G[s]['n_synapses'] for s in seeds])),
                          final_synapses_per_seed=[G[s]['n_synapses'] for s in seeds],
                          n_synapses_initial_field_per_seed=[G[s]['n_synapses_initial'] for s in seeds],
                          collapsed_seeds_final_below_60pct_of_peak=[s for s in seeds if coll(G[s]['syn_trace'])],
                          last_two_syn_trace_per_seed={s: G[s]['syn_trace'][-2:] for s in seeds},
                          final_acc_per_seed=[round(float(x), 4) for x in acc(G)],
                          mean_weight_per_seed=[round(float(G[s]['weight_mean']), 3) for s in seeds],
                          rate_max_per_seed_hz=[round(float(max(G[s]['rate_trace'])), 1) for s in seeds],
                          n_syn_drops_gt_1000=int(sum((np.diff(np.array(G[s]['syn_trace'], float)) < -1000).sum() for s in seeds)))
        r['nohomeo'] = dict(acc_mean=float(acc(H).mean()), acc_sd=float(acc(H).std(ddof=1)), exemplars_mean=float(exh.mean()),
                            exemplars_sd=float(exh.std(ddof=1)), final_synapses_mean=float(np.mean([H[s]['n_synapses'] for s in seeds])),
                            collapsed_seeds_final_below_60pct_of_peak=[s for s in seeds if coll(H[s]['syn_trace'])],
                            n_syn_drops_gt_1000=int(sum((np.diff(np.array(H[s]['syn_trace'], float)) < -1000).sum() for s in seeds)),
                            two_highest_peak_rates_hz=[round(float(x), 1) for x in sorted(max(H[s]['rate_trace']) for s in seeds)[-2:]])
        fam = [acc(G) - acc(F), acc(G) - acc(R), acc(R) - acc(F)]
        ph = holm([sign_flip_p(x) for x in fam])
        d = fam[0]; lo, hi = boot_ci(d)
        d2 = fam[1]; lo2, hi2 = boot_ci(d2)
        r['grown_minus_frozen'] = dict(diff=float(d.mean()), ci95=[lo, hi], p_signflip=sign_flip_p(d), p_holm=float(ph[0]),
                                       dz=float(d.mean() / d.std(ddof=1)), seeds_favouring_frozen=int((d < 0).sum()))
        r['grown_minus_random_plateau'] = dict(diff=float(d2.mean()), ci95=[lo2, hi2], p_signflip=sign_flip_p(d2), p_holm=float(ph[1]),
                                               dz=float(d2.mean() / d2.std(ddof=1)), seeds_favour_random=int((d2 < 0).sum()),
                                               seeds_favour_grown=int((d2 > 0).sum()), seeds_tied=int((d2 == 0).sum()))
        r['random_plateau_minus_frozen_p_holm'] = float(ph[2])
        stable = [s for s in seeds if not coll(G[s]['syn_trace'])]
        gs, rs = acc(G, stable), acc(R, stable)
        r['stable_seed_subset'] = dict(seeds=stable, grown_acc=float(gs.mean()), random_plateau_acc=float(rs.mean()),
                                       diff=float((gs - rs).mean()), p_signflip=sign_flip_p(gs - rs),
                                       grown_synapses=float(np.mean([G[s]['n_synapses'] for s in stable])),
                                       random_plateau_synapses=float(np.mean([R[s]['n_synapses'] for s in stable])))
        r['grown_minus_frozen_by_block_1to4'] = [dict(block=bi, diff=float((blk(G, bi) - blk(F, bi)).mean()),
                                                      seeds_favouring_grown=int(((blk(G, bi) - blk(F, bi)) > 0).sum())) for bi in (1, 2, 3, 4)]
        r['trial120'] = dict(grown=float(blk(G, 1).mean()), frozen=float(blk(F, 1).mean()))
        r['collapsed_seeds_acc_at_trial_480'] = {s: round(float(G[s]['test_blocks'][4]['acc_by_noise']['0.00']), 3)
                                                 for s in seeds if coll(G[s]['syn_trace'])}
        dh = acc(H) - acc(G)
        r['nohomeo_minus_grown'] = dict(diff=float(dh.mean()), seeds_lower=int((dh < 0).sum()))
        gens[g] = r
    gens['frozen_structure'] = dict(acc_mean=float(acc(F).mean()), acc_sd=float(acc(F).std(ddof=1)),
                                    exemplars_mean=float(np.mean([F[s]['exemplars_solved'] for s in seeds])),
                                    final_synapses_mean=float(np.mean([F[s]['n_synapses'] for s in seeds])))
    gens['random_plateau'] = dict(acc_mean=float(acc(R).mean()), acc_sd=float(acc(R).std(ddof=1)),
                                  final_synapses_mean=float(np.mean([R[s]['n_synapses'] for s in seeds])))
    gens['random_mean'] = dict(acc_mean=float(acc(M).mean()), acc_sd=float(acc(M).std(ddof=1)),
                               final_synapses_mean=float(np.mean([M[s]['n_synapses'] for s in seeds])))
    return gens


def whole_session_checks(args, specs):
    """Post hoc: whole 600-trial sessions run uninstrumented (`--plain --full`). Variants fullV1 (v1-harness reconstruction),
    fullP (pristine core, HEAD harness) and fullA (patch A, HEAD harness). Compared with the result file (V1, P) and with each
    other (P against A)."""
    out = []
    files = {}
    def file_session(sp):
        if sp['file'] not in files:
            with open(os.path.join(args.docs, sp['file'])) as f:
                files[sp['file']] = json.load(f)
        for s_ in files[sp['file']]['sessions']:
            if s_['condition'] == sp['condition'] and int(s_['seed']) == sp['seed']:
                return s_
    fields = ['final_test', 'n_synapses', 'n_synapses_initial', 'syn_trace', 'exemplars_solved', 'weight_mean', 'rate_trace', 'train_curve']
    for sp in specs:
        nm = spec_name(sp)
        tr = {v: load_trace(args.work, v, nm) for v in ('fullV1', 'fullP', 'fullA')}
        tr = {v: t for v, t in tr.items() if t is not None and t.get('full') and str(t.get('status', '')).startswith('finished')}
        if not tr:
            continue
        fs = file_session(sp)
        rec = dict(session=nm, key=sp['key'], condition=sp['condition'], seed=sp['seed'], file=sp['file'], variants_run=sorted(tr))
        for v, t in tr.items():
            f = t['full']
            cmp_ = {k: (f.get(k) == fs.get(k)) for k in fields if k in fs}
            cmp_['test_blocks_acc'] = (f['test_blocks_acc'] == [tb['acc_by_noise'] for tb in fs['test_blocks']])
            rec[v] = dict(final_test=f['final_test'], n_synapses=f['n_synapses'], exemplars_solved=f['exemplars_solved'],
                          syn_trace=f['syn_trace'], file_final_test=fs['final_test'], file_n_synapses=fs['n_synapses'],
                          file_syn_trace=fs.get('syn_trace'), equal_to_result_file_field_by_field=cmp_,
                          equal_to_result_file_all_fields=all(v_ for k_, v_ in cmp_.items() if not (sp['key'] in V1_KEYS and k_ == 'n_synapses_initial')),
                          note=('for the two v1 files n_synapses_initial in the file is the count after 50 trials (a bookkeeping error fixed in HEAD, '
                                'docs/growth_cone_experiment.md), so that one field is excluded from the all-fields comparison; '
                                'HEAD records the count at build: %s' % f.get('n_synapses_initial')) if sp['key'] in V1_KEYS else '',
                          wall_s=round(t['wall_s'], 1))
        if 'fullP' in tr and 'fullA' in tr:
            fp, fa = tr['fullP']['full'], tr['fullA']['full']
            same = {k: (fp.get(k) == fa.get(k)) for k in fields}
            same['test_blocks_acc'] = fp['test_blocks_acc'] == fa['test_blocks_acc']
            same['final_state_hashes'] = fp['final_hashes_end_of_session'] == fa['final_hashes_end_of_session']
            rec['patchA_vs_pristine'] = dict(identical_field_by_field=same, bit_identical_whole_session=all(same.values()),
                                              final_test=dict(pristine=fp['final_test'], patched=fa['final_test']),
                                              n_synapses=dict(pristine=fp['n_synapses'], patched=fa['n_synapses']),
                                              exemplars_solved=dict(pristine=fp['exemplars_solved'], patched=fa['exemplars_solved']),
                                              n_trials_with_equal_syn_trace_entries=sum(1 for x, y in zip(fp['syn_trace'], fa['syn_trace']) if x == y),
                                              syn_trace_pristine=fp['syn_trace'], syn_trace_patched=fa['syn_trace'])
        out.append(rec)
    return out


def single_session_context(docs, wsc):
    """The one 600-trial GROWN v2 pair (seed 0) set against the seed-to-seed SD of the same file. Descriptive only:
    one session says nothing about whether the distribution of final accuracies moves."""
    rec = next((w for w in wsc if w['key'] == 'growth_grown_v2' and 'patchA_vs_pristine' in w), None)
    if rec is None:
        return None
    with open(os.path.join(docs, 'rowcount_grown_v2.json')) as f:
        D = json.load(f)
    accs = np.array([s['final_test']['0.00'] for s in D['sessions'] if s['condition'] == 'LEARN'], float)
    sd = float(accs.std(ddof=1))
    pa = rec['patchA_vs_pristine']['final_test']['patched']['0.00']
    pp = rec['patchA_vs_pristine']['final_test']['pristine']['0.00']
    return dict(
        session=rec['session'], file='rowcount_grown_v2.json',
        final_accuracy_pristine=pp, final_accuracy_patchA=pa, difference=pa - pp,
        probes_per_block=18, difference_in_probes=round((pa - pp) * 18, 6),
        seed_sd_of_final_accuracy_8_LEARN_seeds=sd, difference_over_seed_sd=abs(pa - pp) / sd,
        statement='the change is not "well inside" the seed SD (0.84 of it); one session cannot say whether the distribution of GROWN '
                  'accuracies moves, and the effect on the mean, SD, collapse count or the GROWN-minus-FROZEN contrast is not measured')


def build_margins(out_dir):
    """Summary of min_weight_margin.json (written by min_weight_margin.py; build-only, no trial is simulated)."""
    p = os.path.join(out_dir, 'min_weight_margin.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        m = json.load(f)
    return dict(source='docs/step0_check/min_weight_margin.json (min_weight_margin.py)', summary=m['summary'])


def conventions_and_scope(ms=None):
    """Definitions and scope limits added after the audit of the first report text. `ms` = build_margins summary (numbers are quoted from it)."""
    gap = f"{ms['min_gap_to_threshold_mv']:.2f} mV (highest initial V {ms['max_v_at_build_mv']:.2f} mV against a threshold of {ms['v_thresh_values'][0]:.0f} mV)" if ms else 'n/a'
    minw = f"{ms['fixed_min_w_existing']:.4f}" if ms else 'n/a'
    return dict(
        trial_index=('1-based training trial after the block-0 probes; see make_report.trial_of_step. A step between the end of trial N-1 '
                     'and the end of trial N belongs to trial N. In the traced window each trial is exactly 240 steps and no probe '
                     'falls inside it.'),
        orientation4_trial_count=('PLAN.md calls the orientation-4 controls one of "the three tested 600-trial studies", but '
                                  'docs/pattern_study8.json has n_trials = 500 in its meta and in every session, and the paper says 500 '
                                  '(docs/bioneuron_pattern_arxiv.tex, Sec. results-routing). The PLAN label is wrong and is not edited; '
                                  'the study is measured as it was run.'),
        patch_roles=('Patch A (one line, `self.step_i > 0 and` on the sweep condition) is the registered counterfactual (PLAN step 2). '
                     'Patch B (skip the wiring at step 0 but still advance GrowthCone.step_count) is post hoc. They differ only in the '
                     'prune cadence of grown arms: the step-0 sweep counts as sweep 1 toward `prune_every`, so under A every prune pass '
                     'falls one sweep (50 steps) later than in the original. B keeps that offset and reproduces the existing grown files '
                     'bit for bit (34/34); A is the simplest fix and moves the grown-arm trajectories (34/34 diverge).'),
        grown_arm_bar=('The PLAN bar for grown arms is reporting-only ("expected to be small", not defined numerically). Any statement '
                       'that no grown number must be re-run is a judgement, not a registered result. Measured individual-seed changes in '
                       'synapses at trial 50 under patch A: GROWN v2 -9.7% to +2.7% (mean absolute 2.0%), no-homeo v2 -18.6% to +28.6% '
                       '(mean absolute 13.0%, 4 up / 4 down). Under a strict reading of "anything else means re-run" the grown arms are arguable.'),
        step0_correlation_value=('Two neurons that both spike at step 0 have identical rows of h_norm; core.py z-scores with the unbiased std '
                                 '(torch .std) and divides the matmul by T = 500, so corr = (T-1)/T = 0.998 (checked numerically), not 1. '
                                 'Above the default threshold 0.35 either way.'),
        threshold_margin_conditions=('The step-0 spike margin holds at norepinephrine = 1.0 and acetylcholine = 1.0, which the pattern studies never '
                                     'change: core.py:765 lowers the effective threshold by 3 mV per unit of (norepinephrine - 1) and the noise term '
                                     'scales with norepinephrine. The nominal rest-to-threshold distance is 15 mV; the realised distance of the closest '
                                     f'neuron at build, over 96 builds, is {gap}; per-step noise is about 1 mV '
                                     '(noise_std 1.5 x sqrt(0.5 ms)). Measured in 112/112 sessions: 0 spikes at step 0; not proven.'),
        weight_margin=('The fixed-structure step-0 sweep also calls synapses.prune() (W < 0.005). The smallest built weight among existing synapses '
                       f'over the 64 fixed-structure builds is {minw} (none of the 96 builds has one below 0.005). The no-op claim for the fixed '
                       'arms is bounded to: zero step-0 spikes and no built weight below the prune threshold (both measured), in the '
                       'configurations measured.'),
        inherited_not_rechecked=('"In the 6000-trial run the synapse count was constant in all 32 sessions" comes from the PLAN and the paper. '
                                 'After the audit it was checked against the stored files (docs/rowcount_long/sessions 24 + '
                                 'docs/rowcount_long_frozen/sessions 8: n_synapses_initial == n_synapses and a constant syn_trace in 32/32), '
                                 'which is a check of stored results, not a re-run and not a step-0 measurement of those sessions.'),
        not_measured=['docs/posinv_full.json, docs/posinv_resonly.json, docs/posinv_iso_full.json, docs/posinv_iso_resonly.json (position-invariance and credit isolation)',
                      'docs/lr_sweep.json, lr_sweep_random.json, lr_sweep_shapes.json, lr_sweep_shapes_iso013.json, lr_sweep_shapes_isolated.json (consolidation-rate and credit-isolation sweeps)',
                      'docs/rowcount_long/ and docs/rowcount_long_frozen/ (6000-trial run: only the stored-file constancy above)',
                      'docs/rowcount_baselines.json (per-pixel-vote baselines; run from the same core)',
                      'docs/agent_demo.json and docs/task_comparison.json (agent demonstration and task comparison)',
                      'the passkey-lobe runs under docs/passkey/ (the lobe disables the sweep with seek_corr_threshold = 2.0)'],
        unmeasured_population_level=('Not measured for GROWN and GROWN-no-homeo: the effect of patch A on the mean, SD, collapse counts or the '
                                     'GROWN-minus-FROZEN contrast. Measured: 50-trial trajectory divergence (34/34 sessions) and one 600-trial pair '
                                     '(n = 1).'))


def git(*a):
    try:
        return subprocess.check_output(['git', *a], cwd=os.path.dirname(os.path.abspath(__file__)), text=True).strip()
    except Exception:                                                           # noqa: BLE001
        return None


def report(args):
    specs = build_specs(args.docs)
    with open(os.path.join(args.work, 'variants.json')) as f:
        variants = json.load(f)

    def udiff(fn, a, b, la, lb):
        x = open(os.path.join(variants[a], fn), encoding='utf-8').read().splitlines(keepends=True)
        y = open(os.path.join(variants[b], fn), encoding='utf-8').read().splitlines(keepends=True)
        return ''.join(difflib.unified_diff(x, y, la, lb))

    out = dict(
        plan='docs/step0_check/PLAN.md (registered 2026-10-14, before any measurement)',
        generated=time.strftime('%Y-%m-%d %H:%M:%S'),
        head_commit=git('rev-parse', 'HEAD'), branch=git('rev-parse', '--abbrev-ref', 'HEAD'),
        note_on_head='the src/ copy measured is `git archive HEAD src` taken at c5698ca; src/ is unchanged between c5698ca and the current HEAD',
        variants={k: v for k, v in variants.items()},
        patch_diffs=dict(
            A_skip_sweep_at_step0=udiff('core.py', 'pristine', 'patched', 'src/core.py (HEAD)', 'src/core.py (patch A)'),
            B_skip_wiring_keep_prune_counter=udiff('core.py', 'pristine', 'patchedB', 'src/core.py (HEAD)', 'src/core.py (patch B)'),
            v1_probe_harness_reconstruction=udiff('pattern_battery.py', 'pristine', 'pristineV1',
                                                  'src/pattern_battery.py (HEAD)', 'src/pattern_battery.py (v1 probe harness)')))
    studies = {}
    for sp in specs:
        d = studies.setdefault(sp['key'], dict(file=sp['file'], study=sp['study'], arm=sp['arm'], role=sp['role'],
                                               run_session_kwargs=sp['kw'], task=sp['task'] + ('/' + sp['shape_variant'] if sp['task'] == 'shapes' else ''),
                                               meta_arm=sp['recorded']['meta_arm'], meta_net_kw=sp['recorded']['meta_net_kw'],
                                               meta_neuromod_lr=sp['recorded']['meta_neuromod_lr'], conditions=[], seeds=[]))
        if sp['condition'] not in d['conditions']:
            d['conditions'].append(sp['condition'])
        if sp['seed'] not in d['seeds']:
            d['seeds'].append(sp['seed'])
    out['studies'] = studies

    sessions, missing = [], []
    for sp in specs:
        nm = spec_name(sp)
        for h in harnesses_for(sp['key']):
            base, va, vb = HARNESSES[h]
            tr = load_trace(args.work, base, nm)
            if tr is None or not str(tr.get('status', '')).startswith('stopped'):
                missing.append((nm, h, 'baseline'))
                continue
            row = step1_fields(sp, tr, h)
            for lab, pv in (('patch_A_skip_sweep_at_step0', va), ('patch_B_skip_wiring_keep_prune_counter', vb)):
                tq = load_trace(args.work, pv, nm)
                if tq is None or not str(tq.get('status', '')).startswith('stopped'):
                    row[lab] = dict(ran=False)
                else:
                    row[lab] = cf_fields(tr, tq, sp['key'])
            sessions.append(row)
    out['sessions'] = sessions
    out['missing_baseline_traces'] = missing

    # ---- per study x condition x harness summary
    cells = {}
    for r in sessions:
        k = (r['key'], r['condition'], r['harness'])
        c = cells.setdefault(k, dict(key=r['key'], arm=r['arm'], study=r['study'], file=r['file'], condition=r['condition'],
                                     harness=r['harness'], structure=r['structure'], seeds=[], rows=[]))
        c['seeds'].append(r['seed']); c['rows'].append(r)
    summary = []
    for k in sorted(cells, key=lambda k: (KEY_ORDER.index(k[0]), COND_ORDER[k[1]], k[2])):
        c = cells[k]; rows = c['rows']
        ent = dict(key=c['key'], arm=c['arm'], study=c['study'], file=c['file'], condition=c['condition'], harness=c['harness'],
                   structure=c['structure'], n_sessions=len(rows), seeds=sorted(c['seeds']),
                   step0_spikes_per_seed=[r['spikes_at_step0'] for r in sorted(rows, key=lambda r: r['seed'])],
                   max_step0_spikes=max(r['spikes_at_step0'] for r in rows),
                   neurons_with_any_spike_in_history_at_step0_max=max(r['neurons_with_any_spike_in_history_at_step0_sweep'] or 0 for r in rows),
                   sum_formed_at_step0=sum(r['synapses_formed_at_step0'] for r in rows),
                   sum_pruned_at_step0=sum(r['synapses_pruned_at_step0'] for r in rows),
                   sum_net_change_at_step0=sum(r['synapses_net_change_at_step0'] for r in rows),
                   step0_sweep_ran_in=sum(1 for r in rows if r['sweep_ran_at_step0']),
                   sessions_where_a_sweep_moved_rng=sum(1 for r in rows if r['rng_moved_by_step0_sweep'] or r['sweeps_in_window_that_moved_rng']),
                   built_synapses_min_max=[min(r['synapses_after_build'] for r in rows), max(r['synapses_after_build'] for r in rows)],
                   reproduces_result_file=f"{sum(1 for r in rows if r['reproduces_result_file'])}/{len(rows)}")
        for lab, short in (('patch_A_skip_sweep_at_step0', 'A'), ('patch_B_skip_wiring_keep_prune_counter', 'B')):
            have = [r for r in rows if r[lab]['ran']]
            reg = [r for r in have if r['registered_counterfactual_session']]
            ent[f'patch{short}'] = dict(
                n_run=len(have), n_identical=sum(1 for r in have if r[lab]['bit_identical']),
                seeds_run=sorted(r['seed'] for r in have),
                registered_seed0_identical=(None if not reg else bool(reg[0][lab]['bit_identical'])),
                seeds_diverging=sorted(r['seed'] for r in have if not r[lab]['bit_identical']),
                synapse_delta_at_trial_50=[r[lab]['synapses_after_50_trials']['patched'] - r[lab]['synapses_after_50_trials']['original']
                                           for r in sorted(have, key=lambda r: r['seed'])],
                synapses_at_trial_50_original=[r[lab]['synapses_after_50_trials']['original'] for r in sorted(have, key=lambda r: r['seed'])],
                first_divergent_trial=[r[lab]['first_divergent_trial'] for r in sorted(have, key=lambda r: r['seed'])])
        # verdict against the registered bars
        zero_added = (ent['sum_net_change_at_step0'] == 0 and ent['sum_formed_at_step0'] == 0 and ent['sum_pruned_at_step0'] == 0)
        ent['bar_zero_synapses_added_at_step0_all_seeds'] = bool(zero_added)
        if c['structure'] == 'fixed':
            reg_ok = ent['patchA']['registered_seed0_identical']
            ent['bar_no_effect_met_registered_set'] = bool(zero_added and reg_ok)
            ent['bar_no_effect_met_all_seeds_patchA'] = bool(zero_added and ent['patchA']['n_run'] == ent['n_sessions']
                                                           and ent['patchA']['n_identical'] == ent['n_sessions'])
        summary.append(ent)
    out['summary_by_study_condition'] = summary

    # ---- instrumentation neutrality
    neut = []
    for sp in specs:
        nm = spec_name(sp)
        tp = load_trace(args.work, 'plain', nm)
        tr = load_trace(args.work, 'pristine', nm)
        if tp is not None and tr is not None:
            neut.append(dict(session=nm, plain_status=tp['status'], final_state_hashes_equal=(tp['final_hashes'] == tr['final_hashes']),
                             first_50_trials_train_acc=dict(plain=tp['batch1']['train_curve0'], instrumented=tr['batch1']['train_curve0']),
                             synapses_after_50_trials=dict(plain=tp['batch1']['syn_trace0'], instrumented=tr['batch1']['syn_trace0'])))
    out['instrumentation_neutrality'] = neut

    out['v1_v2_growth_files'] = growth_generations(args.docs)
    out['whole_session_checks_post_hoc'] = whole_session_checks(args, specs)
    out['single_session_600_trial_context'] = single_session_context(args.docs, out['whole_session_checks_post_hoc'])
    out['build_margins'] = build_margins(args.out_dir)
    out['conventions_and_scope'] = conventions_and_scope((out['build_margins'] or {}).get('summary'))
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'step0_check.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', os.path.join(args.out_dir, 'step0_check.json'), '| sessions rows', len(sessions), '| missing', len(missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--docs', required=True); ap.add_argument('--work', required=True); ap.add_argument('--out-dir', required=True)
    report(ap.parse_args())


if __name__ == '__main__':
    main()
