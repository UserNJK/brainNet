"""
screen_tables.py -- markdown tables for SCREEN.md, straight from the JSON files

    python screen_tables.py > tables.md

Prints (1) the task-level criteria table, (2) the 24-row screen table in the order
of the screen (task, architecture, input), (3) the ranking of the configurations
that meet criteria 1-4, and (4) the calibration ladder when calibration.json
exists. Numbers are copied, never retyped.
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f3(x):
    return 'n/a' if x is None else f"{x:.3f}"


def criteria_table(scr):
    out = ["| task | n exemplars | k | routing | assoc. vote | naive Bayes | linear bound (exact) | "
           "pairwise-product ceiling | 1 | 2 | 3 | 4 | preflight verdict |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, c in scr['criteria'].items():
        clean = '0.00'
        lb = c['linear_bound_exact']
        out.append(
            f"| {c['label']} {t} | {c['n_exemplars']} | {c['k_on']} | "
            f"{max(c['routing'].values()):.3f} | {max(c['association'].values()):.3f} | "
            f"{max(c['naive_bayes'].values()):.3f} | {lb[0]}/{lb[1]} = {lb[0]/lb[1]:.3f} | "
            f"{c['nonlinear_ceiling'][clean]:.3f} | "
            + ' | '.join('yes' if c[k] else 'NO' for k in ('pass1', 'pass2', 'pass3', 'pass4'))
            + f" | {c['preflight_verdict']} |")
    return '\n'.join(out)


def screen_table(scr):
    out = ["| cand. | task | arch | p_pix_res | w_ff | NCM | NCM stim | NCM pixels | linear readout | "
           "solved | SNR (B/W) | eta2 | mean spikes | frozen decode | bar |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in scr['configs']:
        out.append(
            f"| {r['label']} | {r['task']} | {r['arch']} | {r['p_pix_res']} | {r['w_ff']} | "
            f"{r['ncm']:.3f} | {r['ncm_other_window']:.3f} | {r['ncm_pixels']:.3f} | "
            f"{r['lin']:.3f} | {r['solved']}/{r['n_exemplars']} | {r['snr']:.2f} | "
            f"{r['eta2']:.3f} | {r['mean_spikes']:.2f} | {r['decode_acc_frozen']:.3f} | "
            f"{'MEETS' if r['meets_bar'] else 'no'} |")
    return '\n'.join(out)


def ranking(scr, n=8):
    out = ["| rank | id | NCM | SNR (B/W) | linear readout | solved |", "|---|---|---|---|---|---|"]
    elig = [r for r in scr['configs'] if r['meets_1_4']]
    elig.sort(key=lambda r: (round(r['ncm'], 9), r['snr']), reverse=True)
    for i, r in enumerate(elig[:n], 1):
        out.append(f"| {i} | {r['id']} | {r['ncm']:.3f} | {r['snr']:.2f} | {r['lin']:.3f} | "
                   f"{r['solved']}/{r['n_exemplars']} |")
    return '\n'.join(out)


def calibration_table(cal):
    out = ["| neurons biased | gain b | decode accuracy | groups used | silent | choice share | "
           "offline NCM, same presentations |", "|---|---|---|---|---|---|---|"]
    for r in cal['results']:
        out.append(f"| {r['subset']} | {r['gain']} | {r['acc']:.3f} | {r['groups_used']} | "
                   f"{r['silent']:.2f} | {[round(x, 2) for x in r['choice_share']]} | "
                   f"{r['ncm_fresh']:.3f} |")
    return '\n'.join(out)


def binom_se(acc, n):
    """SE of a class-balanced accuracy over n presentations (n/2 per class) when the
    true accuracy is 0.5: the mean of two independent halves, 0.5 / sqrt(n)."""
    return 0.5 / n ** 0.5


def ladder_table(files):
    """One table over several calibration files (ladder, 120-rep, null controls)."""
    out = ["| file | preferences | neurons biased | gain b | n | decode accuracy | +/- SE (at 0.5) | "
           "choice share (g0, g1) | silent | offline NCM, same presentations |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for fn in files:
        cal = load(fn)
        if not cal:
            continue
        tag = 'measured' if cal.get('null_seed') is None else f"permuted (null seed {cal['null_seed']})"
        for r in cal['results']:
            out.append(f"| {fn} | {tag} | {r['subset']} | {r['gain']} | {r['n']} | {r['acc']:.3f} | "
                       f"{binom_se(r['acc'], r['n']):.3f} | "
                       f"({r['choice_share'][0]:.2f}, {r['choice_share'][1]:.2f}) | {r['silent']:.2f} | "
                       f"{r['ncm_fresh']:.3f} |")
    return '\n'.join(out)


if __name__ == '__main__':
    scr = load('screen.json')
    print('## criteria\n'); print(criteria_table(scr))
    print('\n## screen\n'); print(screen_table(scr))
    print('\n## ranking\n'); print(ranking(scr))
    cal = load('calibration.json')
    if cal:
        print('\n## calibration\n'); print(calibration_table(cal))
    print('\n## calibration, all files\n')
    print(ladder_table(['calibration_reps40.json', 'calibration_reps120.json',
                        'calibration_null_s1.json', 'calibration_null_s2.json']))
