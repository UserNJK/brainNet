"""
make_rowcount_baselines.py — the baselines the row-count "recognition" claim lacked.

The row-count task rules out routing (no class owns a private pixel, so the
no-learning router sits at chance), and the paper read that as "the pixels are
individually uninformative, so solving it is recognition". It is not: every
pixel still leans toward its own row, and a fixed per-pixel vote solves the
task. This script puts numbers on that, with no simulation, for every built-in
task:

  chance, routing baseline, per-pixel information (P(class | pixel on), MI),
  association baseline (fixed graded vote), Bernoulli naive Bayes, the logistic
  ceiling exactly as run_pattern_study stores it (fit at 0.25 corruption,
  scored on the TRAINING exemplars), the logistic ceiling refit at the task's
  own training corruption and scored on the HELD-OUT split, the quadratic
  ceiling (3x3 tasks), and the preflight verdict of the matching agent;

plus reward-only bandit learning curves (a 27-weight softmax trained by
REINFORCE — a sample-efficiency yardstick, not a biological model) and the
spiking network's held-out accuracy, read from rowcount_stats.json and
rowcount_study.json rather than typed in. On rowcount the trials the bandit
needs to reach the network's accuracy are reported for BOTH readouts (greedy
argmax and the sampled policy, see SNN_READOUT_NOTE) at 10-trial resolution,
for each learning rate and over several bandit seeds: the answer depends on
all three.

posinv is the negative control: no pixel carries marginal class information,
so every association baseline must sit at chance there.

    python make_rowcount_baselines.py          # writes rowcount_baselines.json
"""
from __future__ import annotations
import os, sys, json, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', 'experiments')))   # agents.py
from bioneuron import pattern_battery as pb                     # noqa: E402
from agents import REGISTRY, preflight                         # noqa: E402

OUT = os.path.join(HERE, 'rowcount_baselines.json')

# built-in task name -> the agent that compiles to the same stimulus alphabet
TASKS = [('rowcount', 'row-count'), ('shapes', 'orientation-4'),
         ('random', 'overlap-36'), ('posinv', 'orientation-invariant')]
BANDIT = dict(n_trials=600, lrs=(0.05, 0.2, 1.0), n_inits=100, seed=0)
# dense on rowcount so "trials to reach the network's accuracy" is resolvable
# to 10 trials
ROWCOUNT_CHECKPOINTS = list(range(0, 601, 10))
# One bandit seed fixes 100 training streams, and the mean over them still
# moves by about its SEM between seeds (~0.013 greedy at 100 trials), which
# shifts a first crossing by a checkpoint or two. The rowcount comparison is
# therefore repeated over these seeds (seed 0 is the curve stored in full).
BANDIT_REPLICATE_SEEDS = (0, 1, 2, 3, 4)
SNN_READOUT_NOTE = (
    "The SNN's 0.729 is a single stochastic decision per held-out presentation "
    "(argmax of motor-group spike counts, silent = wrong). 'policy' (expected "
    "accuracy of sampling the softmax) is the bandit's matching single "
    "stochastic choice; 'greedy' (argmax of the learned weights) is the most "
    "favourable reading of the same weights. Quote both.")


def snn_reference() -> dict:
    """The spiking network's held-out row-count accuracy, as the study stored it."""
    st = json.load(open(os.path.join(HERE, 'rowcount_stats.json')))
    t = next(r for r in st['tests'] if r['test'].startswith('LEARN vs SHUFFLED, clean'))
    meta = json.load(open(os.path.join(HERE, 'rowcount_study.json')))['meta']
    return dict(learn_clean_heldout_mean=t['mean_a'], learn_clean_heldout_sd=t['sd_a'],
                n_seeds=st['n_seeds'], n_trials=meta['n_trials'], N=meta['N'],
                neuromod_lr=meta['neuromod_lr'],
                source='rowcount_stats.json (LEARN mean_a/sd_a) + rowcount_study.json meta')


def first_reaching(cps, curve, level):
    """First checkpoint whose mean accuracy reaches `level` (None if never)."""
    for t, s in zip(cps, curve):
        if s['mean'] >= level:
            return t
    return None


def task_baselines(task: str, agent: str) -> dict:
    t0 = time.time()
    td = pb.task_def(task)
    info = pb.pixel_class_information(td)
    assoc = pb.association_baseline(td)
    nb = pb.naive_bayes_baseline(td)
    row = dict(
        task=td.name, agent=agent, n_classes=td.n_classes, n_pixels=td.n_pixels,
        chance=1.0 / td.n_classes, noise_levels=td.noise_levels,
        train_noise=td.train_noise,
        n_train_exemplars=int(sum(len(E) for E in td.exemplars)),
        n_holdout_exemplars=(int(sum(len(E) for E in td.holdout))
                             if td.holdout is not None else 0),
        private_pixels=[len(e) for e in pb.exclusive_pixels(td.class_union())],
        baseline_eval_split=assoc['eval_split'],
        routing_baseline=pb.routing_baseline(td.exemplars, td.noise_levels),
        pixel_information=dict(
            max_mi_bits=info['max_mi_bits'], min_mi_bits=float(min(info['mi_bits'])),
            mi_bits=info['mi_bits'], class_entropy_bits=info['class_entropy_bits'],
            max_p_class_given_on=info['max_p_class_given_on'],
            p_class_given_on=info['p_class_given_on']),
        association_baseline=assoc['by_noise'], association_tie_frac=assoc['tie_frac'],
        naive_bayes_baseline=nb['by_noise'], naive_bayes_tie_frac=nb['tie_frac'],
        # exactly the call run_pattern_study makes (default train_noise=0.25,
        # scored on the training exemplars) — the number the paper's table quotes
        logreg_ceiling_as_stored=pb.logreg_ceiling(td.exemplars, td.noise_levels),
        logreg_ceiling_train=pb.logreg_ceiling(td.exemplars, td.noise_levels,
                                               train_noise=td.train_noise),
    )
    if td.holdout is not None:
        row['logreg_ceiling_holdout'] = pb.logreg_ceiling(
            td.exemplars, td.noise_levels, train_noise=td.train_noise,
            holdout=td.holdout)
    if td.n_pixels == 9:                     # 81 pair features; 1296 at 36 px
        row['quadratic_ceiling_train'] = pb.nonlinear_ceiling(
            td.exemplars, td.noise_levels, train_noise=td.train_noise)
    best, total = pb.linear_bound(td.exemplars)
    row['linear_bound'] = (f"{best}/{total}" if best >= 0
                           else 'unavailable (needs scipy)')
    pf = preflight(REGISTRY.spec(agent))
    row['preflight_verdict'] = pf['verdict']
    row['association_solved_threshold'] = pb.ASSOCIATION_SOLVED
    cps = ROWCOUNT_CHECKPOINTS if task == 'rowcount' else (0, 50, 100, 200, 300, 600)
    row['bandit'] = pb.reward_bandit_baseline(td, checkpoints=cps, **BANDIT)
    # console only: keeping wall time out of the JSON makes a re-run byte-identical
    print(f"   ({td.name}: {time.time() - t0:.1f}s)")
    return row


def main():
    snn = snn_reference()
    out = dict(
        about='Baselines below recognition for every built-in task; see the '
              'module docstring of docs/make_rowcount_baselines.py.',
        snn_rowcount=snn, bandit_config={**BANDIT, 'lrs': list(BANDIT['lrs'])},
        tasks={})
    for task, agent in TASKS:
        row = task_baselines(task, agent)
        out['tasks'][task] = row
        print(f"== {row['task']} ({row['n_classes']} classes, eval on "
              f"{row['baseline_eval_split']}) | verdict {row['preflight_verdict']}")
        print(f"   chance {row['chance']:.3f} | router {row['routing_baseline']}")
        print(f"   association {row['association_baseline']} | naive Bayes "
              f"{row['naive_bayes_baseline']}")
        print(f"   max pixel MI {row['pixel_information']['max_mi_bits']:.3f} of "
              f"{row['pixel_information']['class_entropy_bits']:.3f} bits | max "
              f"P(class|on) {row['pixel_information']['max_p_class_given_on']:.3f}")
        print(f"   logistic as stored {row['logreg_ceiling_as_stored']}"
              + (f" | held-out {row['logreg_ceiling_holdout']}"
                 if 'logreg_ceiling_holdout' in row else ''))
        b = row['bandit']
        for lr, c in b['curves'].items():
            at = {t: round(s['mean'], 3) for t, s in zip(b['checkpoints'], c['greedy'])
                  if t in (0, 50, 100, 200, 300, 600)}
            ap = {t: round(s['mean'], 3) for t, s in zip(b['checkpoints'], c['policy'])
                  if t in (0, 50, 100, 200, 300, 600)}
            print(f"   bandit lr {lr:>4s}  greedy {at}")
            print(f"   {'':12s}policy {ap}")

    # the comparison the paper needs, on rowcount
    rc = out['tasks']['rowcount']
    b = rc['bandit']
    level = snn['learn_clean_heldout_mean']
    cmp = {}
    for lr, c in b['curves'].items():
        i600 = b['checkpoints'].index(snn['n_trials'])
        cmp[lr] = dict(
            greedy_at_snn_trials=c['greedy'][i600], policy_at_snn_trials=c['policy'][i600],
            first_checkpoint_greedy_reaches_snn=first_reaching(b['checkpoints'], c['greedy'], level),
            first_checkpoint_policy_reaches_snn=first_reaching(b['checkpoints'], c['policy'], level))
    # the same crossings over several bandit seeds (seed 0 = the curve above)
    td_rc = pb.task_def('rowcount')
    runs = {BANDIT['seed']: b}
    for s in BANDIT_REPLICATE_SEEDS:
        if s not in runs:
            runs[s] = pb.reward_bandit_baseline(td_rc, checkpoints=ROWCOUNT_CHECKPOINTS,
                                                **{**BANDIT, 'seed': s})
    seeds = list(BANDIT_REPLICATE_SEEDS)
    rep = {}
    for lr in b['curves']:
        r = dict(seeds=seeds)
        for ro in ('greedy', 'policy'):
            first = [first_reaching(runs[s]['checkpoints'], runs[s]['curves'][lr][ro], level)
                     for s in seeds]
            reached = [f for f in first if f is not None]
            r[f'{ro}_first_reaches_snn'] = first
            r[f'{ro}_first_reaches_snn_range'] = (
                [min(reached), max(reached)] if reached else None)
            r[f'{ro}_n_seeds_never_reach'] = len(first) - len(reached)
            r[f'{ro}_mean_at'] = {
                str(t): [runs[s]['curves'][lr][ro][runs[s]['checkpoints'].index(t)]['mean']
                         for s in seeds] for t in (100, 200, 300, 600)}
        rep[lr] = r
    out['rowcount_vs_snn'] = dict(
        snn_heldout=level, snn_trials=snn['n_trials'],
        router=rc['routing_baseline']['0.00'],
        association=rc['association_baseline']['0.00'],
        naive_bayes=rc['naive_bayes_baseline']['0.00'],
        logreg_heldout=rc['logreg_ceiling_holdout']['0.00'],
        readout_note=SNN_READOUT_NOTE,
        checkpoint_resolution_trials=ROWCOUNT_CHECKPOINTS[1] - ROWCOUNT_CHECKPOINTS[0],
        bandit=cmp, bandit_seed_replicates=rep)
    print(f"\nrowcount, held-out clean: SNN {level:.4f} after {snn['n_trials']} trials "
          f"({snn['n_seeds']} seeds) | router {out['rowcount_vs_snn']['router']:.3f} | "
          f"association {out['rowcount_vs_snn']['association']:.3f} | naive Bayes "
          f"{out['rowcount_vs_snn']['naive_bayes']:.3f} | logistic held-out "
          f"{out['rowcount_vs_snn']['logreg_heldout']:.3f}")
    for lr, d in cmp.items():
        print(f"   bandit lr {lr:>4s}: at {snn['n_trials']} trials greedy "
              f"{d['greedy_at_snn_trials']['mean']:.3f} policy "
              f"{d['policy_at_snn_trials']['mean']:.3f} | first reaches SNN: greedy "
              f"@{d['first_checkpoint_greedy_reaches_snn']} policy "
              f"@{d['first_checkpoint_policy_reaches_snn']}")
    print(f"   over bandit seeds {seeds} (first checkpoint reaching the SNN, "
          f"{out['rowcount_vs_snn']['checkpoint_resolution_trials']}-trial resolution; "
          f"None = not within {snn['n_trials']}):")
    for lr, r in rep.items():
        print(f"   bandit lr {lr:>4s}: greedy {r['greedy_first_reaches_snn']} | "
              f"policy {r['policy_first_reaches_snn']} | policy @600 "
              f"{[round(v, 3) for v in r['policy_mean_at']['600']]}")
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
