"""
run_agent_demo.py — one substrate, several agents, tailored outputs.

Admits two agents from agents.REGISTRY through the full procedure (validate ->
preflight -> calibrate -> train) and has each answer queries in its own
vocabulary. Writes docs/agent_demo.json, which the paper quotes.

    python run_agent_demo.py --trials 500
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np
import torch

from bioneuron import pattern_battery as pb
from agents import REGISTRY

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'docs', 'agent_demo.json'))


def grid(p, rows, cols):
    return ['' .join('#' if p[r * cols + c] else '.' for c in range(cols))
            for r in range(rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--agents', default='orientation-4,overlap-36')
    a = ap.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(123)
    report = {'trials': a.trials, 'seed': a.seed, 'agents': {}}

    for name in a.agents.split(','):
        spec = REGISTRY.spec(name)
        t0 = time.time()
        agent = REGISTRY.admit(name, trials=a.trials, seed=a.seed)
        rec = agent.record
        queries = []
        # every clean class pattern, then one corrupted exemplar per class
        for lab, ex in spec.classes:
            clean = spec.pattern(lab)
            queries.append(('clean', lab, clean))
        k = spec.k_on
        for lab, ex in spec.classes:
            noisy = pb.corrupt(spec.pattern(lab), spec.train_swaps / k if spec.train_swaps else 1 / k, rng)
            queries.append((f'{max(1, spec.train_swaps)}-swap', lab, noisy))
        # a pattern the agent was never taught (specificity control)
        nov = np.zeros(spec.n_pixels, bool); nov[list(spec.novel[0])] = True
        queries.append(('novel', None, nov))

        answers = []
        for kind, truth, pat in queries:
            r = REGISTRY.ask(name, pat)
            answers.append(dict(kind=kind, truth=truth, **r,
                                grid=grid(pat, *spec.grid) if spec.n_pixels <= 16 else None))
            print(f"  [{name}] {kind:8s} truth={str(truth):12s} -> "
                  f"{str(r['label']):12s} conf={r['confidence']:.2f}"
                  f"{'  (abstained)' if r['abstained'] else ''}", flush=True)
        report['agents'][name] = dict(
            purpose=spec.purpose, labels=spec.labels, grid=spec.grid,
            neuromod_lr=spec.neuromod_lr, N=spec.N, provenance=spec.provenance,
            preflight=rec['preflight'], calibration=rec['calibration'],
            final_test=rec['final_test'], exemplar_acc=rec['exemplar_acc'],
            exemplars_solved=rec['exemplars_solved'],
            n_exemplars=rec['n_exemplars'], answers=answers,
            wall_min=round((time.time() - t0) / 60, 1))
        print(f"== {name}: final {rec['final_test']} | solved "
              f"{rec['exemplars_solved']}/{rec['n_exemplars']} | "
              f"{(time.time()-t0)/60:.1f} min", flush=True)

    with open(OUT, 'w') as f:
        json.dump(report, f, indent=1, default=float)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
