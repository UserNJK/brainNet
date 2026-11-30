"""
Bit-identity harness for the Dale's-law sign fix.

Runs identical deterministic workloads against a given source tree and records,
per workload: SHA-1 of the full spike raster (every BrainNet.step's spike vector,
in order, for every BrainNet constructed), the step count, total spike count,
the final synaptic weight sum (float64) and a SHA-1 of the final weight tensor,
plus a SHA-1 of the workload's returned result where there is one.

usage: python bitid.py <src_dir> <out_json>
"""
import os, sys, json, hashlib, pickle, time
src_dir, out_json = os.path.abspath(sys.argv[1]), sys.argv[2]
sys.path.insert(0, src_dir)

import numpy as np
import torch
import core
assert os.path.abspath(core.__file__).startswith(src_dir), core.__file__
CPU = torch.device('cpu')

# ── instrument BrainNet: one running SHA-1 over every step's spike vector ──
_REC = {'h': None, 'steps': 0, 'spikes': 0, 'brains': []}
_orig_init, _orig_step = core.BrainNet.__init__, core.BrainNet.step

def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    _REC['brains'].append(self)

def _step(self, *a, **k):
    spikes, state = _orig_step(self, *a, **k)
    _REC['h'].update(spikes.detach().cpu().numpy().astype(np.uint8).tobytes())
    _REC['steps'] += 1; _REC['spikes'] += int(spikes.sum())
    return spikes, state

core.BrainNet.__init__, core.BrainNet.step = _init, _step


def _weights(syn):
    h = hashlib.sha1()
    if hasattr(syn, 'pre') and hasattr(syn, 'w'):     # sparse edge list
        t = syn.w.detach().cpu().contiguous()
        h.update(syn.pre.cpu().numpy().tobytes()); h.update(syn.post.cpu().numpy().tobytes())
    else:                                            # dense [N,N]
        t = syn.W.detach().cpu().contiguous()
        h.update(syn.mask.cpu().numpy().tobytes())
    h.update(t.numpy().tobytes())
    return float(t.double().sum()), h.hexdigest()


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


def workload(name, fn):
    _REC.update(h=hashlib.sha1(), steps=0, spikes=0, brains=[])
    torch.manual_seed(12345); np.random.seed(12345)
    t0 = time.time()
    res = fn()
    out = dict(raster_sha1=_REC['h'].hexdigest(), steps=_REC['steps'],
               total_spikes=_REC['spikes'], n_brains=len(_REC['brains']),
               weights=[_weights(b.synapses) for b in _REC['brains']],
               result_sha1=(hashlib.sha1(_canon(res)).hexdigest()
                            if res is not None else None),
               secs=round(time.time() - t0, 1))
    print(f"{name:28s} steps={out['steps']:6d} spikes={out['total_spikes']:8d} "
          f"raster={out['raster_sha1'][:12]} W={[round(w[0], 6) for w in out['weights']]} "
          f"({out['secs']}s)", flush=True)
    return out


# ── (i) rowcount LEARN session via pattern_battery (uses set_cell_params) ──
def w_rowcount():
    import pattern_battery as pb
    r = pb.run_session('LEARN', n_trials=40, task='rowcount', neuromod_lr=0.005,
                       seed=0, device=CPU, n_test_blocks=2, probes_per_noise=4,
                       batch=20, verbose=False)
    r.pop('_model', None)
    return r


# ── (ii) structured cortex (set_cell_params + delays) ──
def w_cortex():
    from cortex import build_cortex, excitatory_indices
    b = build_cortex(N=300, columns=2, device=CPU, seed=1)
    exc = excitatory_indices(b)
    I = torch.zeros(300); I[exc] = 3.0
    for _ in range(400):
        b.step(I, dt=1e-4)
    return None


# ── (iii) default BrainNet, random input, dense and sparse backends ──
def _random_run(params, N=200, T=600, seed=0):
    b = core.BrainNet(N=N, params=params, device=CPU, seed=seed)
    g = torch.Generator().manual_seed(seed + 99)
    for _ in range(T):
        b.step(torch.rand(N, generator=g) * 6.0, dt=1e-4)
    return None

def w_dense():  return _random_run(core.NeuronParams(degree_mode='legacy_cap'))
def w_sparse(): return _random_run(core.NeuronParams(degree_mode='legacy_cap', sparse_synapses=True))
def w_dense_stp_delay():   # the enable_stp sign path (core.py `self.sign * apply_stp`)
    return _random_run(core.NeuronParams(degree_mode='legacy_cap', enable_stp=True, enable_delays=True,
                                         enable_istdp=True, enable_homeostasis=True,
                                         homeo_interval=100))
def w_sparse_stp():
    return _random_run(core.NeuronParams(degree_mode='legacy_cap', sparse_synapses=True, enable_stp=True,
                                         enable_istdp=True))


# ── (iv) awareness battery builders, short runs ──
def w_awareness():
    import awareness_battery as ab
    for build in (ab.build_awake, ab.build_anesthetized, ab.build_shuffled):
        b = build(200, CPU, seed=0)
        ab._run(b, 500, 1e-4, stim_idx=list(range(20)), stim_amp=4.0,
                stim_window=(100, 160))
    return None


# ── POSITIVE CONTROL: desire_battery.build has the in-place identity edit, so
#    this one SHOULD differ between HEAD and the fix. ──
def w_desire_control():
    import desire_battery as db
    brain, cue, action, ctrl, ctrl_out = db.build(160, CPU, 0)
    stim = torch.zeros(160); stim[cue] = 6.0
    for _ in range(300):
        brain.step(stim, dt=1e-4)
    return None


WORK = [('rowcount_LEARN_s0', w_rowcount), ('cortex_N300', w_cortex),
        ('dense_default', w_dense), ('sparse_default', w_sparse),
        ('dense_stp_delay_istdp', w_dense_stp_delay), ('sparse_stp_istdp', w_sparse_stp),
        ('awareness_builders', w_awareness),
        ('POSCTRL_desire_build', w_desire_control)]

if __name__ == '__main__':
    import contextlib, io
    print("core:", core.__file__, "| sign is property:",
          isinstance(getattr(core.NeuronPopulation, 'sign', None), property))
    out = {}
    for name, fn in WORK:
        with contextlib.redirect_stdout(io.StringIO()) as buf:   # silence [BrainNet] chatter
            try:
                r = workload(name, fn)
            except Exception as e:
                r = {'error': repr(e)}
        line = [l for l in buf.getvalue().splitlines() if l.startswith(name)]
        print(line[0] if line else f"{name}: {r}", flush=True)
        out[name] = r
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=1)
