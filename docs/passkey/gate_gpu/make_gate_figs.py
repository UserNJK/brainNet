"""
Figures for the design-B gate check (docs/passkey/gate_gpu/REPORT.md), read
straight from the gate.json files:

  fig_gate.png   (a) key decodable at the digit, (b) at the question, against
                 the time each token is presented, per lobe, with the analog
                 rate-reservoir reference; (c) within-chunk forgetting curves.

    python docs/passkey/gate_gpu/make_gate_figs.py
"""
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                   # docs/passkey
MS = [10, 50, 100, 200, 500]
# Okabe-Ito, as elsewhere in this repo
COL = {'FROZEN': '#009E73', 'STP': '#CC79A7', 'STP_RES': '#0072B2'}
LAB = {'FROZEN': 'frozen lobe', 'STP': 'STP on every axon', 'STP_RES': 'STP on reservoir axons'}
INK, MUTED, GRID = '#1a1a2e', '#555555', '#d8d8d8'


def load(run, ms):
    p = os.path.join(ROOT, run, f't{ms}ms', 'gate.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def series(run, variant, key):
    xs, ys = [], []
    for ms in MS:
        g = load(run, ms)
        if g and variant in g['lobes']:
            xs.append(ms); ys.append(g['lobes'][variant][key])
    return xs, ys


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(-0.02, 1.05)
    ax.axhline(0.1, color='#999', lw=0.8, ls=':')


fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for k, (key, title) in enumerate([('encode_at_key', '(a) key decodable at the digit'),
                                   ('read_d0', '(b) key decodable at the question')]):
    for v, run in [('FROZEN', 'gate_gpu'), ('STP', 'gate_gpu'), ('STP_RES', 'gate_gpu_stpres')]:
        xs, ys = series(run, v, key)
        ax[k].plot(xs, ys, 'o-', color=COL[v], label=LAB[v], lw=1.8, ms=4.5)
    g = load('gate_gpu', 100)
    if key == 'read_d0' and g:
        ax[k].axhline(g['references']['esn_tokens_leak0.1'], color='#E69F00', lw=1.2, ls='--',
                      label='rate reservoir (no spikes)')
    ax[k].set_xscale('log'); ax[k].set_xticks(MS); ax[k].set_xticklabels([str(m) for m in MS])
    ax[k].set_xlabel('ms each token is presented', color=INK, fontsize=9)
    ax[k].set_title(title, color=INK, fontsize=10, loc='left')
    style(ax[k])
ax[0].set_ylabel('ridge-probe accuracy (chance 0.10)', color=INK, fontsize=9)
ax[1].legend(fontsize=8, frameon=False, loc='center right')

# (c) forgetting curves
for ms, ls in [(50, '--'), (100, '-')]:
    p = os.path.join(ROOT, 'gate_gpu_decay', f't{ms}ms', 'gate.json')
    if not os.path.exists(p):
        continue
    g = json.load(open(p, encoding='utf-8'))
    for v in ('FROZEN', 'STP_RES'):
        d = g['lobes'][v].get('decay')
        if not d:
            continue
        ks = sorted(int(x) for x in d)
        ax[2].plot(ks, [d[str(x)]['acc'] for x in ks], marker='o', ls=ls, color=COL[v], lw=1.6,
                   ms=4, label=f"{LAB[v]}, {ms} ms/token")
ax[2].axvspan(3.6, 4.4, color='#eee', zorder=0)
ax[2].text(4, 0.02, 'second\ndigit', ha='center', va='bottom', fontsize=7.5, color=MUTED)
ax[2].set_xlabel('tokens after the digit (2-token window)', color=INK, fontsize=9)
ax[2].set_title('(c) forgetting within the chunk', color=INK, fontsize=10, loc='left')
ax[2].legend(fontsize=7.5, frameon=False, loc='upper right')
style(ax[2])
fig.tight_layout()
out = os.path.join(HERE, 'fig_gate.png')
fig.savefig(out, dpi=150)
print('wrote', out)
