"""
posthoc_mechanism.py - POST HOC, not registered. Reads posthoc/replay_{G7,G8}_s*.{json,npz}
and asks what the execution window does to an explored dead group's weights, and why that
does not make the group win.

Window: training trials 5000-5999. "Dead" = fewer than 100 deterministic wins there.
Group k is rewarded when chosen on a class-k trial.

1. Per group (as the epsilon-greedy replay table): chosen, rewarded, decode / window spikes
   when chosen, excitatory eligibility at the decision and at the window end, mean RPE, and
   the drive change per rewarded / unrewarded choice and over the 1000 trials.
   drive = sum dW (E presyn) - sum dW (I presyn) over the trial's gate period.
2. The same drive change split by phase: A window (or G5's plain steps), B settle,
   C next presentation.
3. Class selectivity. Class templates r_c = mean per-neuron decode-window spike counts
   (all 150 neurons) over the class-c trials in the window. The linear drive proxy of group
   g on class c is P_g(c) = sum_i sign_i r_c,i sum_{j in g} W_ij over every presynaptic
   neuron (reservoir and pixels; only R->M entries change). For a dead group k, each
   gate-period change dW is split into
       common  = mean_c dP_k(c)                  (moves k's drive on every class)
       discrim = dP_k(k) - mean_{c != k} dP_k(c) (moves k's own class against the others)
   Only `discrim` helps k win its class without also winning the others.
4. The gap on the dead group's own class: P_k(k) - max_{g != k} P_g(k) at trial 5000 and
   after trial 5999, and how much of its change comes from k versus from the rivals.
5. The gap's trajectory: the same gap (templates fixed) at the decisions of trials 0, 1000,
   ..., 5000 and after 5999, split into the frozen pixel->motor part and the learned R->M part
   (P_g(c) = P_pix + P_res), with the strongest rival's own drive for scale.
   Proxy validity: how often argmax_g of the per-trial proxy equals the deterministic winner.

Writes posthoc/mechanism.json and prints markdown.     python posthoc_mechanism.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'posthoc')
EG_ANALYSIS = os.path.normpath(os.path.join(HERE, '..', 'epsilon_greedy', 'posthoc',
                                            'analysis.json'))
L0, L1, DEAD, NG, GS = 5000, 6000, 100, 3, 20
CONDS, SEEDS = ('G7', 'G8'), range(8)
PH = ('A', 'B', 'C')


def ema_rpe(rewarded):
    e, out = 0.5, []
    for r in rewarded:
        rpe = float(r) - e
        out.append(rpe)
        e += 0.05 * rpe
    return np.array(out)


def load(cond, s):
    base = os.path.join(P, f'replay_{cond}_s{s}')
    if not os.path.exists(base + '.npz'):
        return None
    m = json.load(open(base + '.json'))
    z = dict(np.load(base + '.npz'))
    return m, z


def motor_slice(z):
    """Motor neurons are the 60 columns of W_full0; they are neither reservoir nor
    presynaptic onto motor. Recovered from the counts layout: pixels 0..o0-1, motor o0..o0+59."""
    res = z['rowsE'] | z['rowsI']
    presyn = np.flatnonzero(np.abs(z['W_full0']).sum(1) > 0)
    pix = [i for i in presyn if not res[i]]
    o0 = max(pix) + 1
    assert not res[o0:o0 + NG * GS].any()
    return slice(o0, o0 + NG * GS)


def analyse(cond, s, m, z):
    det, act, tg = (np.array(m[k]) for k in ('det', 'act', 'target'))
    win = np.array(m['window'], bool); xp = np.array(m['explore'], bool)
    rewarded = act == tg
    rpe = ema_rpe(rewarded)
    dop = np.maximum(0.0, 1.0 + 2.0 * rpe)
    dop_ok = bool(np.allclose(dop, z['dopamine'], atol=1e-6))
    ms = motor_slice(z)
    cm = z['c_dec'][:, ms].astype(float).reshape(-1, NG, GS).sum(2)     # decode counts / group
    wspk = np.array(m['wspk'], float)
    drive_ph = z['dWE'] - z['dWI']                                      # [T, 3 phases, 3 groups]
    drive = drive_ph.sum(1)
    idx = np.arange(L0, L1)
    dead = [k for k in range(NG) if (det[idx] == k).sum() < DEAD]

    # templates and proxy
    sign = z['sign'].astype(float)
    Wf = z['W_full0'].astype(float).copy()                              # [N, 60]
    ii, jj = z['idx'][:, 0], z['idx'][:, 1]
    snaps, st = z['snaps'], list(z['snap_trials'])
    def W_at(snap):
        W = Wf.copy(); W[ii, jj] = snap; return W
    W5, W6 = W_at(snaps[st.index(L0)]), W_at(snaps[st.index(L1)])
    cd = z['c_dec'][idx].astype(float)
    tmpl = np.array([cd[tg[idx] == c].mean(0) for c in range(NG)])     # [3, N]
    ce = z['c_early'][idx].astype(float)
    tmpl_e = np.array([ce[tg[idx] == c].mean(0) for c in range(NG)])
    def Pmat(W, T):                                                     # [group, class]
        return np.array([[float((sign * T[c]) @ W[:, g * GS:(g + 1) * GS].sum(1))
                          for c in range(NG)] for g in range(NG)])
    # dP of each gate-period change, per class, onto the gated group's columns
    S = (sign[ii][None, :] * tmpl[:, ii])                               # [3 classes, nnz]
    S_e = (sign[ii][None, :] * tmpl_e[:, ii])
    dPc = z['dW_gate'].astype(float) @ S.T                              # [1000, 3 classes]
    dPc_e = z['dW_gate'].astype(float) @ S_e.T
    gcol = jj // GS
    for t in range(L1 - L0):                                            # sanity: gated cols only
        v = z['dW_gate'][t]
        assert np.all(v[gcol != act[L0 + t]] == 0)
    def cosm(T):
        X = sign[None, :] * T
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        C = X @ X.T
        return float(C[~np.eye(NG, dtype=bool)].mean())
    tmpl_cos = dict(dec=cosm(tmpl), early=cosm(tmpl_e))
    prox = z['proxy_dec'][idx]
    validity = dict(dec=float(np.mean(prox.argmax(1) == det[idx])),
                    early=float(np.mean(z['proxy_early'][idx].argmax(1) == det[idx])))

    rows = {}
    for k in range(NG):
        ch = idx[act[idx] == k]
        if len(ch) == 0:
            continue
        rw, un = ch[rewarded[ch]], ch[~rewarded[ch]]
        f = lambda a, sel: float(a[sel].mean()) if len(sel) else None
        r = dict(role='dead' if k in dead else 'live', n=int(len(ch)),
                 n_explored=int(xp[ch].sum()), n_window=int(win[ch].sum()), n_rew=int(len(rw)),
                 spikes=float(cm[ch, k].mean()), wspikes=float(wspk[ch, k].mean()),
                 winner_spikes=float(cm[ch].max(1).mean()),
                 eligE_dec=float(z['eligE_dec'][ch, k].mean()),
                 eligE_w=float(z['eligE_w'][ch, k].mean()),
                 rpe=float(rpe[ch].mean()),
                 drive_rew=f(drive[:, k], rw), drive_unrew=f(drive[:, k], un),
                 drive_net=float(drive[ch, k].sum()),
                 phase_rew={p: f(drive_ph[:, i, k], rw) for i, p in enumerate(PH)},
                 phase_unrew={p: f(drive_ph[:, i, k], un) for i, p in enumerate(PH)},
                 phase_net={p: float(drive_ph[ch, i, k].sum()) for i, p in enumerate(PH)})
        loc = ch - L0
        D = dPc[loc]; De = dPc_e[loc]
        common = D.mean(1)
        discrim = D[:, k] - np.delete(D, k, 1).mean(1)
        discrim_e = De[:, k] - np.delete(De, k, 1).mean(1)
        rr = rewarded[ch]
        r.update(
            common_rew=float(common[rr].mean()) if rr.any() else None,
            common_unrew=float(common[~rr].mean()) if (~rr).any() else None,
            discrim_rew=float(discrim[rr].mean()) if rr.any() else None,
            discrim_unrew=float(discrim[~rr].mean()) if (~rr).any() else None,
            common_net=float(common.sum()), discrim_net=float(discrim.sum()),
            discrim_net_early_tmpl=float(discrim_e.sum()),
            abs_common=float(np.abs(common).mean()), abs_discrim=float(np.abs(discrim).mean()),
            abs_common_e=float(np.abs(De.mean(1)).mean()), abs_discrim_e=float(np.abs(discrim_e).mean()),
            common_net_e=float(De.mean(1).sum()))
        if k in dead:
            P5, P6 = Pmat(W5, tmpl), Pmat(W6, tmpl)
            rivals = [g for g in range(NG) if g != k]
            gap5 = P5[k, k] - max(P5[g, k] for g in rivals)
            gap6 = P6[k, k] - max(P6[g, k] for g in rivals)
            top6 = max(rivals, key=lambda g: P6[g, k])
            on_k = idx[tg[idx] == k]
            res_rows = z['rowsE'] | z['rowsI']
            traj = []
            for t_s, snap in zip(st, snaps):
                Pt = Pmat(W_at(snap), tmpl)
                Wr = W_at(snap); Wr[~res_rows] = 0
                Wp = W_at(snap); Wp[res_rows] = 0
                Pr, Pp = Pmat(Wr, tmpl), Pmat(Wp, tmpl)
                rv = max(rivals_k := [g for g in range(NG) if g != k], key=lambda g: Pt[g, k])
                Pe = Pmat(W_at(snap), tmpl_e)
                rve = max(rivals_k, key=lambda g: Pe[g, k])
                traj.append(dict(trial=int(t_s), own=float(Pt[k, k]), rival=float(Pt[rv, k]),
                                 gap_early_tmpl=float(Pe[k, k] - Pe[rve, k]),
                                 rival_early_tmpl=float(Pe[rve, k]),
                                 rival_group=int(rv), gap=float(Pt[k, k] - Pt[rv, k]),
                                 gap_pix=float(Pp[k, k] - Pp[rv, k]),
                                 gap_res=float(Pr[k, k] - Pr[rv, k])))
            r.update(
                traj=traj,
                P5=P5.tolist(), P6=P6.tolist(), gap5=float(gap5), gap6=float(gap6),
                own_change=float(P6[k, k] - P5[k, k]),
                rival_change=float(P6[top6, k] - P5[top6, k]), top_rival=int(top6),
                rank_on_own_class=float(np.mean(
                    (prox[on_k - L0, k] < prox[on_k - L0].max(1)))),
            )
        rows[k] = r
    return dict(dead=dead, groups=rows, validity=validity, tmpl_cos=tmpl_cos,
                dopamine_matches=dop_ok,
                match=bool(m['replay_matches_main']), gate_other_max=m['gate_other_max'])


def fmt(x, p=3, sign=True):
    return 'n/a' if x is None else (f'{x:+.{p}f}' if sign else f'{x:.{p}f}')


def main():
    res = {c: {} for c in CONDS}
    for c in CONDS:
        for s in SEEDS:
            L = load(c, s)
            if L is not None:
                res[c][s] = analyse(c, s, *L)
    print('replay matches main:', {c: {s: r['match'] for s, r in res[c].items()} for c in CONDS})
    print('dopamine rebuilt == recorded:', {c: all(r['dopamine_matches'] for r in res[c].values())
                                             for c in CONDS})
    print('max |dW| onto ungated groups:', max(r['gate_other_max'] for c in CONDS
                                              for r in res[c].values()))
    print('class-template cosine, mean off-diagonal (signed counts, all presyn):',
          {c: {k: round(float(np.mean([r['tmpl_cos'][k] for r in res[c].values()])), 3)
               for k in ('dec', 'early')} for c in CONDS})
    print('proxy validity (argmax == det, 5000-5999):',
          {c: {k: round(float(np.mean([r['validity'][k] for r in res[c].values()])), 3)
               for k in ('dec', 'early')} for c in CONDS})

    pooled = {}
    for c in CONDS:
        print(f'\n### {c}: per group, trials 5000-5999')
        print('| seed | group | role | chosen (window) | rewarded | decode spikes when chosen '
              '(winner) | window spikes | eligE decision → window end | mean RPE | '
              'drive, rewarded | drive, unrewarded | net drive |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for s, R in res[c].items():
            for k, r in R['groups'].items():
                print(f'| {s} | g{k} | {"**dead**" if r["role"] == "dead" else "live"} | '
                      f'{r["n"]} ({r["n_window"]}) | {r["n_rew"]} | {r["spikes"]:.1f} '
                      f'({r["winner_spikes"]:.1f}) | {r["wspikes"]:.1f} | {r["eligE_dec"]:.2f} → '
                      f'{r["eligE_w"]:.2f} | {fmt(r["rpe"])} | {fmt(r["drive_rew"])} | '
                      f'{fmt(r["drive_unrew"])} | {r["drive_net"]:+.2f} |')
        out = {}
        for role in ('dead', 'live'):
            G = [r for R in res[c].values() if R['dead'] for r in R['groups'].values()
                 if r['role'] == role]
            if not G:
                continue
            mean = lambda key: float(np.mean([g[key] for g in G if g[key] is not None]))
            o = dict(groups=len(G), chosen=mean('n'), window=mean('n_window'),
                     rewarded_fraction=float(np.mean([g['n_rew'] / g['n'] for g in G])),
                     **{k: mean(k) for k in ('spikes', 'winner_spikes', 'wspikes', 'eligE_dec',
                                             'eligE_w', 'rpe', 'drive_rew', 'drive_unrew',
                                             'drive_net')})
            for key in ('phase_rew', 'phase_unrew', 'phase_net'):
                o[key] = {p: float(np.mean([g[key][p] for g in G if g[key][p] is not None]))
                          for p in PH}
            for key in ('common_rew', 'common_unrew', 'discrim_rew', 'discrim_unrew',
                        'common_net', 'discrim_net', 'discrim_net_early_tmpl', 'abs_common',
                        'abs_discrim', 'abs_common_e', 'abs_discrim_e', 'common_net_e'):
                o[key] = mean(key)
            if role == 'dead':
                for key in ('gap5', 'gap6', 'own_change', 'rival_change', 'rank_on_own_class'):
                    o[key] = mean(key)
            out[role] = o
        pooled[c] = out

    print('\n### pooled over seeds with a dead group (mean of per-group values)')
    keys = [('groups', 'groups', 0), ('chosen', 'chosen, of 1000', 0),
            ('window', 'window trials, of 1000', 0),
            ('rewarded_fraction', 'rewarded fraction when chosen', 3),
            ('spikes', 'decode spikes when chosen', 1), ('winner_spikes', "winner's spikes", 1),
            ('wspikes', 'window spikes when chosen', 1),
            ('eligE_dec', 'eligE at decision', 2), ('eligE_w', 'eligE at window end', 2),
            ('rpe', 'mean RPE when chosen', 3), ('drive_rew', 'drive per rewarded choice', 3),
            ('drive_unrew', 'drive per unrewarded choice', 3),
            ('drive_net', 'net drive over 1000 trials', 2)]
    print('| | ' + ' | '.join(f'{c} {r}' for c in CONDS for r in ('dead', 'live')) + ' |')
    print('|---|' + '---|' * (2 * len(CONDS)))
    for key, lab, p in keys:
        cells = []
        for c in CONDS:
            for r in ('dead', 'live'):
                v = pooled[c].get(r, {}).get(key)
                cells.append('n/a' if v is None else f'{v:.{p}f}')
        print(f'| {lab} | ' + ' | '.join(cells) + ' |')

    print('\n### phase split of the drive change (pooled dead / live groups)')
    print('| condition | role | outcome | A window | B settle | C next presentation |')
    print('|---|---|---|---|---|---|')
    for c in CONDS:
        for r in ('dead', 'live'):
            o = pooled[c].get(r)
            if o is None:
                continue
            for key, lab in (('phase_rew', 'per rewarded'), ('phase_unrew', 'per unrewarded'),
                             ('phase_net', 'net, 1000 trials')):
                print(f'| {c} | {r} | {lab} | ' + ' | '.join(fmt(o[key][p]) for p in PH) + ' |')

    print('\n### dead groups: common vs discriminative change (proxy units)')
    print('| condition | seed | group | common, rewarded | common, unrewarded | discrim, rewarded '
          '| discrim, unrewarded | net common | net discrim (pre-WTA templates) | gap at 5000 → 6000 '
          '| own change | top rival change | proxy ranks it below a rival on its class |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for c in CONDS:
        for s, R in res[c].items():
            for k in R['dead']:
                r = R['groups'][k]
                print(f'| {c} | {s} | g{k} | {fmt(r["common_rew"])} | {fmt(r["common_unrew"])} | '
                      f'{fmt(r["discrim_rew"])} | {fmt(r["discrim_unrew"])} | '
                      f'{r["common_net"]:+.2f} | {r["discrim_net"]:+.2f} '
                      f'({r["discrim_net_early_tmpl"]:+.2f}) | {r["gap5"]:+.2f} → {r["gap6"]:+.2f} | '
                      f'{r["own_change"]:+.2f} | {r["rival_change"]:+.2f} (g{r["top_rival"]}) | '
                      f'{r["rank_on_own_class"]:.3f} |')
    print('\n### common vs discriminative, pooled (mean per choice; net over 1000 trials)')
    print('| condition | role | common, rewarded | common, unrewarded | discrim, rewarded | '
          'discrim, unrewarded | mean abs common | mean abs discrim | net common | net discrim |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for c in CONDS:
        for role in ('dead', 'live'):
            o = pooled[c].get(role)
            if o is None:
                continue
            print(f'| {c} | {role} | {fmt(o["common_rew"])} | {fmt(o["common_unrew"])} | '
                  f'{fmt(o["discrim_rew"])} | {fmt(o["discrim_unrew"])} | {o["abs_common"]:.3f} | '
                  f'{o["abs_discrim"]:.3f} | {o["common_net"]:+.2f} | {o["discrim_net"]:+.2f} |')
    print('\n### dead groups: own-class gap over training (templates fixed to 5000-5999)')
    print('| condition | seed | group | ' + ' | '.join(f'gap @{t}' for t in
          [d['trial'] for d in next(iter(res['G7'].values()))['groups'][
              next(iter(res['G7'].values()))['dead'][0]]['traj']]) +
          ' | pixel part @6000 | R→M part @6000 | rival drive @6000 |')
    print('|---|---|---|' + '---|' * 10)
    for c in CONDS:
        for s, R in res[c].items():
            for k in R['dead']:
                tr = R['groups'][k]['traj']
                print(f'| {c} | {s} | g{k} | ' + ' | '.join(f'{d["gap"]:+.0f}' for d in tr) +
                      f' | {tr[-1]["gap_pix"]:+.0f} | {tr[-1]["gap_res"]:+.0f} | '
                      f'{tr[-1]["rival"]:.0f} |')
        G = [R['groups'][k]['traj'] for R in res[c].values() for k in R['dead']]
        pooled[c]['dead']['traj_mean'] = {d['trial']: dict(
            gap=float(np.mean([g[i]['gap'] for g in G])),
            gap_pix=float(np.mean([g[i]['gap_pix'] for g in G])),
            gap_res=float(np.mean([g[i]['gap_res'] for g in G])),
            rival=float(np.mean([g[i]['rival'] for g in G])),
            gap_early_tmpl=float(np.mean([g[i]['gap_early_tmpl'] for g in G])),
            rival_early_tmpl=float(np.mean([g[i]['rival_early_tmpl'] for g in G])),
            own=float(np.mean([g[i]['own'] for g in G]))) for i, d in enumerate(G[0])}
        print(f'{c} pooled:', {t: {k: round(v, 1) for k, v in d.items()}
                               for t, d in pooled[c]['dead']['traj_mean'].items()})
    for c in CONDS:
        for role in ('dead', 'live'):
            o = pooled[c].get(role)
            if o:
                print(f'{c} {role} pre-WTA templates: |common| {o["abs_common_e"]:.3f} |discrim| '
                      f'{o["abs_discrim_e"]:.3f} ratio {o["abs_discrim_e"] / o["abs_common_e"]:.3f}; '
                      f'decode templates ratio {o["abs_discrim"] / o["abs_common"]:.3f}; net common '
                      f'(pre-WTA) {o["common_net_e"]:+.2f}, net discrim (pre-WTA) '
                      f'{o["discrim_net_early_tmpl"]:+.2f}')
    for c in CONDS:
        o = pooled[c]['dead']
        print(f'{c} pooled dead: common rew {o["common_rew"]:+.3f} unrew {o["common_unrew"]:+.3f}; '
              f'discrim rew {o["discrim_rew"]:+.3f} unrew {o["discrim_unrew"]:+.3f}; net common '
              f'{o["common_net"]:+.2f} discrim {o["discrim_net"]:+.2f} (pre-WTA '
              f'{o["discrim_net_early_tmpl"]:+.2f}); |common| {o["abs_common"]:.3f} |discrim| '
              f'{o["abs_discrim"]:.3f}; gap {o["gap5"]:+.2f} → {o["gap6"]:+.2f}; own '
              f'{o["own_change"]:+.2f} rival {o["rival_change"]:+.2f}; below a rival on own class '
              f'{o["rank_on_own_class"]:.3f}')
    D7, D8 = pooled['G7']['dead'], pooled['G8']['dead']
    T7, T8 = D7['traj_mean'], D8['traj_mean']
    derived = dict(
        G7_over_G8_drive_rew=D7['drive_rew'] / D8['drive_rew'],
        G7_over_G8_drive_unrew=D7['drive_unrew'] / D8['drive_unrew'],
        G7_dead_over_live_drive_rew=D7['drive_rew'] / pooled['G7']['live']['drive_rew'],
        G7_dead_phase_share_rew={p: D7['phase_rew'][p] / sum(D7['phase_rew'].values()) for p in PH},
        rel_gap={c: {t: dict(decode=d['gap'] / d['rival'],
                             pre_wta=d['gap_early_tmpl'] / d['rival_early_tmpl'])
                     for t, d in T.items()} for c, T in (('G7', T7), ('G8', T8))},
        gap_over_net_discrim={c: dict(decode=abs(T[L1]['gap'] / D['discrim_net']),
                                      pre_wta=abs(T[L1]['gap_early_tmpl'] / D['discrim_net_early_tmpl']))
                              for c, T, D in (('G7', T7, D7), ('G8', T8, D8))},
        gap_share_by_2000={c: dict(decode=T[2000]['gap'] / T[L1]['gap'],
                                   pre_wta=T[2000]['gap_early_tmpl'] / T[L1]['gap_early_tmpl'])
                           for c, T in (('G7', T7), ('G8', T8))})
    print('\nderived:', json.dumps(derived, indent=1))
    g5 = json.load(open(EG_ANALYSIS))['pooled'] if os.path.exists(EG_ANALYSIS) else None
    if g5:
        print('\nG5 replay (epsilon_greedy, pooled):',
              {r: {k: round(v, 3) for k, v in g5[r].items()} for r in g5})
    json.dump(dict(window=[L0, L1], per_seed={c: {str(s): r for s, r in res[c].items()}
                                              for c in CONDS},
                   pooled=pooled, derived=derived, G5_pooled=g5),
              open(os.path.join(P, 'mechanism.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
