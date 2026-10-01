"""
Print the Markdown tables for docs/desire_dalefix/COMPARISON.md straight from the
JSON files (no hand-copied numbers).

usage: python make_comparison_tables.py <july_json> <head_repro_dir> <fixed_dir> <stale_before_json>
"""
import sys, json, math
import numpy as np
july = json.load(open(sys.argv[1]))
head = json.load(open(sys.argv[2] + '/desire_study.json'))
head_per = json.load(open(sys.argv[2] + '/per_seed.json'))['per']
fix = json.load(open(sys.argv[3] + '/desire_study.json'))
fix_per = json.load(open(sys.argv[3] + '/per_seed.json'))['per']
stale = json.load(open(sys.argv[4]))['stale']

C, M = july['conditions'], july['markers']
f = lambda x: f"{x:.3f}"
ms = lambda p: f"{f(p[0])} ± {f(p[1])}"

print("### H. HEAD reproduces July exactly?\n")
same = json.dumps(july['agg'], sort_keys=True) == json.dumps(head['agg'], sort_keys=True)
print(f"`agg` block of docs/desire_study.json (July) == HEAD re-run: **{same}**\n")
if not same:
    for c in C:
        for k in july['agg'][c]:
            if july['agg'][c][k] != head['agg'][c][k]:
                print(f"- differs: {c}.{k}")

print("\n### T1. Raw markers, mean ± s.d. over seeds 0-4 (population s.d., as in the JSON)\n")
print("| condition | marker | July (old code) | Dale-fixed | Δ (fixed − July) |")
print("|---|---|---:|---:|---:|")
for c in C:
    for m in M + ['desire_index']:
        o = july['agg'][c]['markers'][m] if m != 'desire_index' else july['agg'][c]['desire_index']
        n = fix['agg'][c]['markers'][m] if m != 'desire_index' else fix['agg'][c]['desire_index']
        lab = m if m != 'desire_index' else '**desire index** (capped at √2 = 1.414)'
        print(f"| {c} | {lab} | {ms(o)} | {ms(n)} | {n[0]-o[0]:+.3f} |")

print("\n### T2. Phases and pathway weight change, mean ± s.d.\n")
print("| condition | quantity | July (old code) | Dale-fixed |")
print("|---|---|---:|---:|")
for c in C:
    for p in ['naive', 'trained', 'extinguished', 'reinstated']:
        print(f"| {c} | probe: {p} | {ms(july['agg'][c]['phases'][p])} | {ms(fix['agg'][c]['phases'][p])} |")
    for k in ['dW_cue', 'dW_ctrl']:
        print(f"| {c} | {k} | {ms(july['agg'][c][k])} | {ms(fix['agg'][c][k])} |")

print("\n### T3. Per-seed desire index and directed credit (old = HEAD re-run, which equals July)\n")
print("| seed | INTACT DI old → fixed | DA-LESION DI old → fixed | DECOUPLED DI old → fixed "
      "| INTACT directed credit old → fixed | DECOUPLED directed credit old → fixed | INTACT tops DI? old / fixed |")
print("|---:|---|---|---|---|---|---|")
for i in range(len(head['seeds'])):
    di = lambda per, c: per[c]['desire_index'][i]
    dc = lambda per, c: per[c]['markers']['directed_credit'][i]
    top = lambda per: all(di(per, 'INTACT') > di(per, c) for c in C if c != 'INTACT')
    print(f"| {head['seeds'][i]} | {f(di(head_per,'INTACT'))} → {f(di(fix_per,'INTACT'))} "
          f"| {f(di(head_per,'DA-LESION'))} → {f(di(fix_per,'DA-LESION'))} "
          f"| {f(di(head_per,'DECOUPLED'))} → {f(di(fix_per,'DECOUPLED'))} "
          f"| {f(dc(head_per,'INTACT'))} → {f(dc(fix_per,'INTACT'))} "
          f"| {f(dc(head_per,'DECOUPLED'))} → {f(dc(fix_per,'DECOUPLED'))} "
          f"| {top(head_per)} / {top(fix_per)} |")

print("\n### T4. Per-marker winner, seed by seed (which condition scores highest)\n")
print("| marker | old (HEAD re-run = July) | Dale-fixed |")
print("|---|---|---|")
for m in M:
    def winners(per):
        out = []
        for i in range(len(head['seeds'])):
            v = {c: per[c]['markers'][m][i] for c in C}
            best = max(v.values())
            w = [c for c in C if v[c] == best]
            out.append('/'.join(w) if len(w) < 3 else 'tie')
        return ', '.join(out)
    print(f"| {m} | {winners(head_per)} | {winners(fix_per)} |")

print("\n### T5. Stale-sign neurons under the OLD code (HEAD core), N=160\n")
print("| seed | pathway neurons transmitting as inhibitory (of 100) | cue (20) | ctrl (20) | action (30) | ctrl_out (30) "
      "| neurons flagged inhibitory (all 160) | neurons transmitting inhibitory (all 160) |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
for s, v in stale.items():
    r = v['INTACT']
    print(f"| {s} | {r['pathway_total']} | {r['cue']} | {r['ctrl']} | {r['action']} | {r['ctrl_out']} "
          f"| {r['flag_inhibitory_total']} | {r['transmit_inhibitory_total']} |")
tot = [v['INTACT']['pathway_total'] for v in stale.values()]
print(f"\nmean {np.mean(tot):.1f} of 100 (range {min(tot)}-{max(tot)}); identical in all three "
      f"conditions of each seed: {all(len({json.dumps(x, sort_keys=True) for x in v.values()}) == 1 for v in stale.values())}")

print("\n### Appendix — full-precision values from the JSONs\n")
print("```")
for name, d in (('JULY docs/desire_study.json', july), ('FIXED docs/desire_dalefix/desire_study.json', fix)):
    print(name)
    for c in C:
        print(f"  {c}: desire_index={d['agg'][c]['desire_index']}")
        for m in M:
            print(f"    {m}={d['agg'][c]['markers'][m]}")
print("```")
