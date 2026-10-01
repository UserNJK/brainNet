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
"""
from __future__ import annotations
import os, sys, json, time, argparse
from concurrent.futures import ProcessPoolExecutor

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
COND_COLOR = {'LEARN': '#0072B2', 'SHUFFLED': '#E69F00', 'FROZEN': '#009E73'}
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
    import pattern_battery as pb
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
    cost = {'LEARN': 0, 'SHUFFLED': 1, 'FROZEN': 2}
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
            # test-block trajectory at the training noise level
            'block_trials': [b[0]['trial'] for b in blocks],
            'block_acc_train_noise': [ms([s['acc_by_noise']
                                          [f"{train_noise:.2f}"] for s in b])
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
    return agg


# ── figures ───────────────────────────────────────────────────────
def make_figures(agg, meta, prefix=''):
    os.makedirs(FIGS, exist_ok=True)
    plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans',
                         'axes.titlecolor': INK, 'axes.labelcolor': INK,
                         'text.color': INK, 'figure.dpi': 300})
    conds = [c for c in meta['conditions'] if c in agg]
    chance = meta['chance']
    batch = meta['batch']
    n_written = 0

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
    ax.set_xlim(batch, x[-1] * 1.16); ax.set_ylim(0, 1)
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
        ax.set_xlim(batch, x[-1] * 1.16)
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
    ax.set_xlim(batch, x[-1] * 1.16)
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

    print(f"wrote {n_written} figures to {FIGS}")


# ── entry point ───────────────────────────────────────────────────
def parse_plan(text, n_seeds, conditions):
    """'LEARN:3,SHUFFLED:1,FROZEN:1' -> [(cond, seed), ...]. Empty -> all x all."""
    if not text:
        return [(c, s) for c in conditions for s in range(n_seeds)]
    plan = []
    for part in text.split(','):
        cond, n = part.split(':')
        cond = cond.strip().upper()
        if cond not in conditions:
            raise SystemExit(f"unknown condition {cond!r} in --plan")
        plan += [(cond, s) for s in range(int(n))]
    return plan


def main():
    import pattern_battery as pb
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=1500)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--N', type=int, default=200)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--probes', type=int, default=20)
    ap.add_argument('--task', default='random', choices=['random', 'shapes', 'posinv', 'rowcount'])
    ap.add_argument('--lr', type=float, default=0.08,
                    help='consolidation rate; 0.005 is the corrected value')
    ap.add_argument('--group-size', type=int, default=20)
    ap.add_argument('--plan', default='',
                    help="seeds per condition, e.g. 'LEARN:3,SHUFFLED:1,FROZEN:1'")
    ap.add_argument('--posinv-net', default='',
                    help='JSON dict of build_pattern_net overrides for the posinv arm')
    ap.add_argument('--k-res-out', type=int, default=None)
    ap.add_argument('--exemplar-reps', type=int, default=10)
    ap.add_argument('--no-homeo', action='store_true',
                    help='disable homeostatic scaling (growth-collapse probe)')
    ap.add_argument('--grow', action='store_true',
                    help='enable the growth cone and pruning (structural plasticity)')
    ap.add_argument('--extra-random', type=int, default=0,
                    help='degree-matched control: add N random synapses at build time')
    ap.add_argument('--out', default='', help='JSON path (default docs/pattern_study.json)')
    ap.add_argument('--fig-prefix', default='', help='prefix for figure filenames')
    ap.add_argument('--arm', default='', help='free-text arm label stored in meta')
    ap.add_argument('--figures-only', action='store_true')
    a = ap.parse_args()
    out_path = a.out or JSON_PATH

    if a.figures_only:
        with open(out_path) as f:
            out = json.load(f)
        make_figures(out['agg'], out['meta'], a.fig_prefix)
        print_summary(out['agg'], out['meta'])
        return

    posinv_net = json.loads(a.posinv_net) if a.posinv_net else None
    td = pb.task_def(a.task, posinv_net=posinv_net)
    plan = parse_plan(a.plan, a.seeds, pb.CONDITIONS)
    kw = dict(n_trials=a.trials, N=a.N, n_test_blocks=a.blocks,
              probes_per_noise=a.probes, neuromod_lr=a.lr,
              group_size=a.group_size, taskdef=td,
              exemplar_reps=a.exemplar_reps, grow=a.grow,
              extra_random=a.extra_random,
              homeostasis=not a.no_homeo)
    if a.k_res_out is not None:
        # threaded through build_pattern_net via the TaskDef's net overrides
        td.net_kw['k_res_out'] = a.k_res_out

    sessions = run(plan, a.workers, **kw)
    conds = [c for c in pb.CONDITIONS if any(r['condition'] == c for r in sessions)]
    agg = aggregate(sessions, conds, td.train_noise)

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
    if a.task == 'posinv':
        # The logistic fit is degenerate by symmetry on this task (see
        # pattern_battery.logreg_ceiling), so report the exact linear bound and
        # a nonlinear ceiling instead of a misleading "linear ceiling".
        best, total = pb.linear_bound(td.exemplars)
        meta['linear_bound'] = {'best': best, 'total': total,
                                'clean_accuracy': best / total}
        meta['nonlinear_ceiling'] = pb.nonlinear_ceiling(
            td.exemplars, td.noise_levels, train_noise=td.train_noise)
        meta['logreg_ceiling'] = {}
    else:
        meta['logreg_ceiling'] = pb.logreg_ceiling(td.exemplars, td.noise_levels)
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
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'meta': meta, 'agg': agg, 'sessions': sessions}, f, indent=1)
    print(f"wrote {out_path}")
    make_figures(agg, meta, a.fig_prefix)
    print_summary(agg, meta)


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
