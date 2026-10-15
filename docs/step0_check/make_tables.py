"""
make_tables.py -- markdown tables for REPORT.md, generated from step0_check.json (so no number is typed by hand).

    python make_tables.py step0_check.json [out.md]

Prints / writes fragments separated by lines of the form  <<<NAME>>>  so build_report.py can paste them into a template.
"""
from __future__ import annotations
import json, sys

COND_ORDER = {'LEARN': 0, 'SHUFFLED': 1, 'FROZEN': 2}
KEY_ORDER = ['orient4_controls', 'rowcount_controls', 'growth_random_plateau', 'growth_random_mean',
             'growth_grown_v2', 'growth_nohomeo_v2', 'growth_grown_v1', 'growth_nohomeo_v1']
A = 'patch_A_skip_sweep_at_step0'
B = 'patch_B_skip_wiring_keep_prune_counter'


def frac(e, short):
    p = e['patch' + short]
    if not p['n_run']:
        return 'not run'
    return f"{p['n_identical']}/{p['n_run']}"


def seeds_txt(p):
    return 'all 8' if p['n_run'] == 8 else (f"seed(s) {','.join(map(str, p['seeds_run']))}" if p['n_run'] else '-')


def t1(d):
    L = ['| study (result file) | arm | condition | probe harness | sessions | neurons spiking at step 0 (max over seeds) | synapses formed / pruned at step 0 (all seeds) | patch A, first 50 trials bit-identical: registered seed 0 | patch A: all seeds run | patch B (post hoc): seeds run | verdict against the PLAN.md bar |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for e in sorted(d['summary_by_study_condition'], key=lambda e: (KEY_ORDER.index(e['key']), COND_ORDER[e['condition']], e['harness'])):
        reg = e['patchA']['registered_seed0_identical']
        if e['structure'] == 'fixed':
            ok = e['bar_no_effect_met_registered_set']
            verdict = ('**No effect: bar met** (registered set' + (', and every seed' if e['bar_no_effect_met_all_seeds_patchA'] else '') + ')') if ok else '**Bar NOT met**'
        else:
            verdict = (f"Grown arm: {e['sum_formed_at_step0']} synapses added at step 0; trajectories diverge under A in "
                       f"{e['patchA']['n_run'] - e['patchA']['n_identical']}/{e['patchA']['n_run']} sessions, "
                       f"identical under B in {e['patchB']['n_identical']}/{e['patchB']['n_run']}")
        L.append(f"| {e['study']} (`{e['file']}`) | {e['arm']} | {e['condition']} | {e['harness']} | {e['n_sessions']} | {e['max_step0_spikes']} | "
                 f"{e['sum_formed_at_step0']} / {e['sum_pruned_at_step0']} | {'yes' if reg else ('NO' if reg is False else '-')} | "
                 f"{frac(e, 'A')} ({seeds_txt(e['patchA'])}) | {frac(e, 'B')} ({seeds_txt(e['patchB'])}) | {verdict} |")
    return chr(10).join(L)


def t_study(d, keys, cond_filter=None):
    """Per-session table for the given study keys."""
    L = ['| arm | harness | cond | seed | synapses after build | after step 0 | after warm-up (300 steps) | after trial 1 | after 50 trials | spikes at step 0 | formed / pruned at step 0 | file reproduced | patch A: 50 trials bit-identical | patch A: first divergent trial (1-based) | patch A: synapses at trial 50 (orig / patched) | patch B: bit-identical |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    rows = [r for r in d['sessions'] if r['key'] in keys]
    for r in sorted(rows, key=lambda r: (KEY_ORDER.index(r['key']), COND_ORDER[r['condition']], r['harness'], r['seed'])):
        a, b = r[A], r[B]
        def ident(x):
            return '-' if not x['ran'] else ('yes' if x['bit_identical'] else 'NO')
        fd = '-' if not a['ran'] or a['bit_identical'] else a['first_divergent_trial']
        sy = '-' if not a['ran'] else f"{a['synapses_after_50_trials']['original']} / {a['synapses_after_50_trials']['patched']}"
        L.append(f"| {r['arm']} | {r['harness']} | {r['condition']} | {r['seed']}{'*' if r['registered_counterfactual_session'] else ''} | {r['synapses_after_build']} | {r['synapses_after_step0']} | "
                 f"{r['synapses_after_warmup_300_steps']} | {r['synapses_after_first_trial']} | {r['synapses_after_50_trials']} | {r['spikes_at_step0']} | "
                 f"{r['synapses_formed_at_step0']} / {r['synapses_pruned_at_step0']} | {'yes' if r['reproduces_result_file'] else 'NO'} | {ident(a)} | {fd} | {sy} | {ident(b)} |")
    return '\n'.join(L)


def t_grown_a(d):
    L = ['| arm | harness | seed | first step where the spike counts differ | trial containing it (1-based) | synapses at trial 50 (orig / patch A) | change | choices that differ (of 50) | prune-pass removals in window (orig / patch A) | patch B bit-identical |',
         '|---|---|---|---|---|---|---|---|---|---|']
    rows = [r for r in d['sessions'] if r['structure'] == 'grown' and r[A]['ran']]
    for r in sorted(rows, key=lambda r: (KEY_ORDER.index(r['key']), r['harness'], r['seed'])):
        a, b = r[A], r[B]
        o, p = a['synapses_after_50_trials']['original'], a['synapses_after_50_trials']['patched']
        L.append(f"| {r['arm']} | {r['harness']} | {r['seed']}{'*' if r['registered_counterfactual_session'] else ''} | {a['first_divergent_step']} | {a['first_divergent_trial']} | {o} / {p} | {p - o:+d} ({100.0 * (p - o) / o:+.1f}%) | "
                 f"{a['n_choices_different']} | {a['synapses_pruned_in_window']['original']} / {a['synapses_pruned_in_window']['patched']} | "
                 f"{'-' if not b['ran'] else ('yes' if b['bit_identical'] else 'NO')} |")
    return '\n'.join(L)


def t_repro(d):
    L = ['| result file | arm | harness | sessions reproduced exactly (block-0 accuracy, accuracy of first 50 trials, synapse count) |', '|---|---|---|---|']
    for e in sorted(d['summary_by_study_condition'], key=lambda e: (KEY_ORDER.index(e['key']), COND_ORDER[e['condition']], e['harness'])):
        L.append(f"| `{e['file']}` | {e['arm']} / {e['condition']} | {e['harness']} | {e['reproduces_result_file']} |")
    return '\n'.join(L)


def t_v1v2(d):
    g = d['v1_v2_growth_files']
    v1, v2 = g['v1'], g['v2']
    def pm(m, s, n=3):
        return f"{m:.{n}f} +- {s:.{n}f}"
    rows = [
        ('GROWN held-out accuracy (mean +- SD, 8 seeds)', pm(v1['grown']['acc_mean'], v1['grown']['acc_sd']), pm(v2['grown']['acc_mean'], v2['grown']['acc_sd']), 'tab:growth, abstract (0.56 +- 0.12), text'),
        ('GROWN exemplars solved /18', pm(v1['grown']['exemplars_mean'], v1['grown']['exemplars_sd'], 1), pm(v2['grown']['exemplars_mean'], v2['grown']['exemplars_sd'], 1), 'tab:growth, text'),
        ('GROWN synapses, mean over seeds ("final")', f"{v1['grown']['final_synapses_mean']:.0f}", f"{v2['grown']['final_synapses_mean']:.0f}", 'tab:growth (6547, dagger)'),
        ('GROWN synapses, per seed', ' '.join(map(str, v1['grown']['final_synapses_per_seed'])), ' '.join(map(str, v2['grown']['final_synapses_per_seed'])), 'tab:growth footnote (3471 and 2602)'),
        ('GROWN last two synapse-trace points (end of training), collapsing seeds', '; '.join(f"seed {s}: {v[0]} -> {v[1]}" for s, v in v1['grown']['last_two_syn_trace_per_seed'].items() if v[1] < 0.6 * max(v)), '; '.join(f"seed {s}: {v[0]} -> {v[1]}" for s, v in v2['grown']['last_two_syn_trace_per_seed'].items() if v[1] < 0.8 * max(v)) + ' (only seed with a large drop)', 'text: seed 1 7693 -> 2714, seed 7 7647 -> 2351'),
        ('GROWN collapse count (final < 60% of own peak)', f"{len(v1['grown']['collapsed_seeds_final_below_60pct_of_peak'])}/8 (seeds {v1['grown']['collapsed_seeds_final_below_60pct_of_peak']})", f"{len(v2['grown']['collapsed_seeds_final_below_60pct_of_peak'])}/8", 'tab:growth (2/8), abstract, text'),
        ('GROWN - FROZEN: paired difference [bootstrap 95% CI]', f"{v1['grown_minus_frozen']['diff']:+.3f} [{v1['grown_minus_frozen']['ci95'][0]:+.3f}, {v1['grown_minus_frozen']['ci95'][1]:+.3f}]", f"{v2['grown_minus_frozen']['diff']:+.3f} [{v2['grown_minus_frozen']['ci95'][0]:+.3f}, {v2['grown_minus_frozen']['ci95'][1]:+.3f}]", 'tab:growth, text'),
        ('GROWN - FROZEN: exact sign-flip p / Holm p / d_z / seeds favouring frozen', f"{v1['grown_minus_frozen']['p_signflip']:.4f} / {v1['grown_minus_frozen']['p_holm']:.3f} / {v1['grown_minus_frozen']['dz']:.2f} / {v1['grown_minus_frozen']['seeds_favouring_frozen']} of 8", f"{v2['grown_minus_frozen']['p_signflip']:.4f} / {v2['grown_minus_frozen']['p_holm']:.3f} / {v2['grown_minus_frozen']['dz']:.2f} / {v2['grown_minus_frozen']['seeds_favouring_frozen']} of 8", 'tab:growth (p_Holm = 0.023), text (p = 0.0078, d_z = -1.10, all eight seeds)'),
        ('GROWN - RANDOM-PLATEAU: difference [CI]', f"{v1['grown_minus_random_plateau']['diff']:+.3f} [{v1['grown_minus_random_plateau']['ci95'][0]:+.3f}, {v1['grown_minus_random_plateau']['ci95'][1]:+.3f}]", f"{v2['grown_minus_random_plateau']['diff']:+.3f} [{v2['grown_minus_random_plateau']['ci95'][0]:+.3f}, {v2['grown_minus_random_plateau']['ci95'][1]:+.3f}]", 'tab:growth, text'),
        ('GROWN - RANDOM-PLATEAU: Holm p / d_z / seeds (random, grown, tie)', f"{v1['grown_minus_random_plateau']['p_holm']:.2f} / {v1['grown_minus_random_plateau']['dz']:.2f} / {v1['grown_minus_random_plateau']['seeds_favour_random']}, {v1['grown_minus_random_plateau']['seeds_favour_grown']}, {v1['grown_minus_random_plateau']['seeds_tied']}", f"{v2['grown_minus_random_plateau']['p_holm']:.2f} / {v2['grown_minus_random_plateau']['dz']:.2f} / {v2['grown_minus_random_plateau']['seeds_favour_random']}, {v2['grown_minus_random_plateau']['seeds_favour_grown']}, {v2['grown_minus_random_plateau']['seeds_tied']}", 'tab:growth, text, Limitations (d_z = -0.58)'),
        ('RANDOM-PLATEAU - FROZEN: Holm p', f"{v1['random_plateau_minus_frozen_p_holm']:.2f}", f"{v2['random_plateau_minus_frozen_p_holm']:.2f}", 'tab:growth, text (0.19; identical files on both sides, only the Holm family changes)'),
        ('stable-seed subset: GROWN vs RANDOM-PLATEAU accuracy (post hoc)', f"{v1['stable_seed_subset']['grown_acc']:.3f} vs {v1['stable_seed_subset']['random_plateau_acc']:.3f}, diff {v1['stable_seed_subset']['diff']:+.3f}, p {v1['stable_seed_subset']['p_signflip']:.2f}, synapses {v1['stable_seed_subset']['grown_synapses']:.0f} vs {v1['stable_seed_subset']['random_plateau_synapses']:.0f} (seeds {v1['stable_seed_subset']['seeds']})", f"{v2['stable_seed_subset']['grown_acc']:.3f} vs {v2['stable_seed_subset']['random_plateau_acc']:.3f}, diff {v2['stable_seed_subset']['diff']:+.3f}, p {v2['stable_seed_subset']['p_signflip']:.2f}, synapses {v2['stable_seed_subset']['grown_synapses']:.0f} vs {v2['stable_seed_subset']['random_plateau_synapses']:.0f} (all 8 seeds: no collapse by the 60% rule)", 'text: 0.620 vs 0.648, 7717 vs 7666, p = 0.75'),
        ('GROWN - FROZEN at test blocks 1-4: mean difference (seeds favouring grown)', '; '.join(f"{x['diff']:+.3f} ({x['seeds_favouring_grown']})" for x in v1['grown_minus_frozen_by_block_1to4']), '; '.join(f"{x['diff']:+.3f} ({x['seeds_favouring_grown']})" for x in v2['grown_minus_frozen_by_block_1to4']), 'text: within 0.07, two to four of eight seeds'),
        ('trial-120 accuracy, grown vs frozen', f"{v1['trial120']['grown']:.2f} vs {v1['trial120']['frozen']:.2f}", f"{v2['trial120']['grown']:.2f} vs {v2['trial120']['frozen']:.2f}", 'text: 0.49 vs 0.51'),
        ('collapsing seeds: accuracy at trial 480', ', '.join(f"seed {s}: {a}" for s, a in v1['collapsed_seeds_acc_at_trial_480'].items()), '(none)', 'text: 0.67 and 0.89'),
        ('GROWN: drops of >1000 synapses between 50-trial samples, all seeds', str(v1['grown']['n_syn_drops_gt_1000']), str(v2['grown']['n_syn_drops_gt_1000']), 'text: 2 (homeostatic) vs 16'),
        ('GROWN-NO-HOMEO held-out accuracy', pm(v1['nohomeo']['acc_mean'], v1['nohomeo']['acc_sd']), pm(v2['nohomeo']['acc_mean'], v2['nohomeo']['acc_sd']), 'tab:growth (0.375 +- 0.180), text'),
        ('GROWN-NO-HOMEO exemplars solved /18', pm(v1['nohomeo']['exemplars_mean'], v1['nohomeo']['exemplars_sd'], 1), pm(v2['nohomeo']['exemplars_mean'], v2['nohomeo']['exemplars_sd'], 1), 'tab:growth (5.9 +- 3.8), text'),
        ('GROWN-NO-HOMEO synapses, mean', f"{v1['nohomeo']['final_synapses_mean']:.0f}", f"{v2['nohomeo']['final_synapses_mean']:.0f}", 'tab:growth (5124)'),
        ('GROWN-NO-HOMEO collapse count', f"{len(v1['nohomeo']['collapsed_seeds_final_below_60pct_of_peak'])}/8", f"{len(v2['nohomeo']['collapsed_seeds_final_below_60pct_of_peak'])}/8", 'tab:growth (4/8), text'),
        ('GROWN-NO-HOMEO drops of >1000 synapses, all seeds', str(v1['nohomeo']['n_syn_drops_gt_1000']), str(v2['nohomeo']['n_syn_drops_gt_1000']), 'text: 16'),
        ('GROWN-NO-HOMEO two highest peak rates (Hz)', ' and '.join(map(str, v1['nohomeo']['two_highest_peak_rates_hz'])), ' and '.join(map(str, v2['nohomeo']['two_highest_peak_rates_hz'])), 'text: 61.7 and 65.1'),
        ('GROWN-NO-HOMEO minus GROWN: difference (seeds lower)', f"{v1['nohomeo_minus_grown']['diff']:+.3f} ({v1['nohomeo_minus_grown']['seeds_lower']} of 8)", f"{v2['nohomeo_minus_grown']['diff']:+.3f} ({v2['nohomeo_minus_grown']['seeds_lower']} of 8)", 'text: 0.188 below, seven of eight'),
    ]
    L = ['| statistic (same code, same seeds) | v1 files (`rowcount_grown.json`, `rowcount_grown_nohomeo.json`) | v2 files (`..._v2.json`) | where the paper prints it |', '|---|---|---|---|']
    for a, b, c, w in rows:
        L.append(f'| {a} | {b} | {c} | {w} |')
    return '\n'.join(L)


def legend(d):
    """Definitions the tables rely on (trial index, patch roles, bar wording)."""
    c = d['conventions_and_scope']
    return '\n'.join([
        '- Trial N: ' + c['trial_index'],
        '- Orientation-4 study: ' + c['orientation4_trial_count'],
        '- Patches: ' + c['patch_roles'],
        '- Grown-arm bar: ' + c['grown_arm_bar'],
        '- Step-0 correlation: ' + c['step0_correlation_value'],
    ])


def t_margin(d):
    """Build-only margins behind the 'no-op for the fixed arms' statement (min_weight_margin.py)."""
    b = d.get('build_margins')
    if not b:
        return '(min_weight_margin.json not present)'
    s = b['summary']
    c = d['conventions_and_scope']
    return '\n'.join([
        '| quantity (96 built networks; 64 fixed-structure) | measured |', '|---|---|',
        f"| smallest weight among existing synapses, fixed-structure builds | {s['fixed_min_w_existing']:.4f} (prune threshold 0.005) |",
        f"| synapses below the prune threshold at build, all 96 builds | {s['all_total_below_prune_threshold']} |",
        f"| highest initial membrane potential of any neuron | {s['max_v_at_build_mv']:.2f} mV (threshold {s['v_thresh_values'][0]:.0f} mV) |",
        f"| smallest distance to threshold at build | {s['min_gap_to_threshold_mv']:.2f} mV (nominal rest-to-threshold 15 mV) |",
        f"| norepinephrine / acetylcholine at build | {s['norepinephrine_values']} / {s['acetylcholine_values']} |",
        f"| enable_exp / noise_std / noise_sqrt_dt | {s['enable_exp_values']} / {s['noise_std_values']} / {s['noise_sqrt_dt_values']} |",
        '', c['threshold_margin_conditions'], '', c['weight_margin']])


def t_scope(d):
    """What the report does not measure."""
    c = d['conventions_and_scope']
    return '\n'.join(['- ' + x for x in c['not_measured']] + ['', c['unmeasured_population_level'], '', c['inherited_not_rechecked']])


def t_single(d):
    s = d.get('single_session_600_trial_context')
    if not s:
        return '(not available)'
    return (f"GROWN v2 seed 0, 600 trials, final accuracy {s['final_accuracy_pristine']:.3f} (original) vs {s['final_accuracy_patchA']:.3f} (patch A): "
            f"{abs(s['difference_in_probes']):.0f} of {s['probes_per_block']} probes, difference {abs(s['difference']):.3f}, i.e. "
            f"{s['difference_over_seed_sd']:.2f} of the seed SD ({s['seed_sd_of_final_accuracy_8_LEARN_seeds']:.3f}), so not 'well inside' it. "
            "One session cannot say whether the distribution of GROWN accuracies moves; the effect on the mean, SD, collapse count or the "
            "GROWN-minus-FROZEN contrast is not measured.")


def main():
    d = json.load(open(sys.argv[1]))
    frags = {
        'LEGEND': legend(d),
        'T_MARGIN': t_margin(d),
        'T_SCOPE': t_scope(d),
        'T_SINGLE': t_single(d),
        'T1': t1(d),
        'T_ORIENT': t_study(d, ['orient4_controls']),
        'T_ROWCOUNT': t_study(d, ['rowcount_controls']),
        'T_RANDOM': t_study(d, ['growth_random_plateau', 'growth_random_mean']),
        'T_GROWN_V2': t_study(d, ['growth_grown_v2', 'growth_nohomeo_v2']),
        'T_GROWN_V1': t_study(d, ['growth_grown_v1', 'growth_nohomeo_v1']),
        'T_GROWN_A': t_grown_a(d),
        'T_REPRO': t_repro(d),
        'T_V1V2': t_v1v2(d),
    }
    text = ''.join(f'<<<{k}>>>\n{v}\n' for k, v in frags.items())
    if len(sys.argv) > 2:
        open(sys.argv[2], 'w', encoding='utf-8').write(text)
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(text)


if __name__ == '__main__':
    main()
