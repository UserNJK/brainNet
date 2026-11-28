"""One smoke test per plasticity rule: the weight (or efficacy) moves the right way.

Each test drives a 2- or 3-neuron SynapseMatrix with hand-written spike trains,
so the expected sign follows from the rule itself and the test is deterministic
and sub-second. The network-level versions live in test_bioneuron.py.
"""
import torch

from bioneuron.core import NeuromodulatorState, NeuronParams, SynapseMatrix

CPU = torch.device("cpu")
DT = 1e-3                                    # 1 ms steps


def spikes(*fired, n=2):
    s = torch.zeros(n)
    for i in fired:
        s[i] = 1.0
    return s


def pair_train(syn, first, second, n_pairs=10, gap_steps=50, mod=None, istdp=None):
    """Repeat: `first` fires, next step `second` fires, then silence."""
    mod = mod or NeuromodulatorState()
    for _ in range(n_pairs):
        for t in range(gap_steps):
            s = spikes(first) if t == 0 else spikes(second) if t == 1 else spikes()
            if istdp is None:
                syn.apply_stdp(s, DT, mod)
            else:
                syn.apply_istdp(s, DT, istdp)


def one_synapse(params, w=0.5):
    syn = SynapseMatrix(2, params, CPU)
    syn.add_synapse(0, 1, w)
    return syn


# ── STDP (Bi & Poo 1998) ────────────────────────────────────────────
def test_stdp_pre_before_post_potentiates_and_reverse_depresses():
    p = NeuronParams()
    ltp = one_synapse(p); pair_train(ltp, first=0, second=1)
    ltd = one_synapse(p); pair_train(ltd, first=1, second=0)
    assert float(ltp.W[0, 1]) > 0.5
    assert float(ltd.W[0, 1]) < 0.5


# ── inhibitory STDP (Vogels et al. 2011) ────────────────────────────
def test_istdp_strengthens_inhibition_onto_an_active_cell_and_weakens_it_onto_a_silent_one():
    p = NeuronParams(eta_istdp=0.01)
    is_inh = torch.tensor([True, False])      # neuron 0 is the inhibitory presynaptic cell
    # Postsynaptic cell 1 fires right after every inhibitory spike, far above rho_target.
    active = one_synapse(p, w=0.3)
    pair_train(active, first=0, second=1, n_pairs=40, gap_steps=5, istdp=is_inh)
    # Postsynaptic cell 1 stays silent: only the depression offset -alpha acts.
    silent = one_synapse(p, w=0.3)
    for _ in range(40):
        for t in range(5):
            silent.apply_istdp(spikes(0) if t == 0 else spikes(), DT, is_inh)
    assert float(active.W[0, 1]) > 0.3
    assert float(silent.W[0, 1]) < 0.3


# ── short-term plasticity (Tsodyks-Markram) ─────────────────────────
def release_train(params, n_spikes=6, isi_steps=5):
    syn = SynapseMatrix(2, params, CPU)
    gains = []
    for _ in range(n_spikes):
        for t in range(isi_steps):
            g = syn.apply_stp(spikes(0) if t == 0 else spikes(), DT)
            if t == 0:
                gains.append(float(g[0]))
    return gains, syn


def test_stp_depressing_synapse_releases_less_with_each_spike():
    gains, syn = release_train(NeuronParams(U_stp=0.6, tau_rec=500.0, tau_facil=0.0))
    assert all(b < a for a, b in zip(gains, gains[1:])), gains
    assert float(syn.stp_x[0]) < 1.0                    # resources depleted
    assert float(syn.stp_x[1]) == 1.0                   # silent axon untouched


def test_stp_facilitating_synapse_releases_more_with_each_spike():
    gains, syn = release_train(NeuronParams(U_stp=0.05, tau_rec=5.0, tau_facil=1500.0))
    assert gains[-1] > gains[0], gains
    assert float(syn.stp_u[0]) > 0.05                   # utilisation facilitated


# ── homeostatic synaptic scaling (Turrigiano & Nelson 2004) ────────
def test_homeostasis_scales_inputs_up_when_quiet_and_down_when_overactive():
    p = NeuronParams()
    syn = SynapseMatrix(3, p, CPU)
    syn.add_synapse(0, 1, 0.5)                          # input to a quiet cell
    syn.add_synapse(0, 2, 0.5)                          # input to an over-active cell
    rates = torch.tensor([5.0, 1.0, 20.0])              # target 5 Hz
    syn.homeostatic_scale(rates, target_hz=5.0, eta=0.05)
    assert float(syn.W[0, 1]) > 0.5
    assert float(syn.W[0, 2]) < 0.5


# ── three-factor reward learning (Fremaux & Gerstner 2016) ─────────
def test_three_factor_eligibility_then_dopamine_potentiates_and_cortisol_depresses():
    p = NeuronParams(enable_reward_learning=True, neuromod_lr=0.05)

    def tagged():
        syn = one_synapse(p)
        pair_train(syn, first=0, second=1, n_pairs=3)   # causal pairing lays a tag
        assert float(syn.W[0, 1]) == 0.5, "STDP alone must not move W under three-factor"
        assert float(syn.elig[0, 1]) > 0
        return syn

    reward, punish = tagged(), tagged()
    da = NeuromodulatorState(); da.dopamine = 2.0
    cort = NeuromodulatorState(); cort.cortisol = 1.0
    for _ in range(20):
        reward.apply_neuromodulation(da, DT)
        punish.apply_neuromodulation(cort, DT)
    assert float(reward.W[0, 1]) > 0.5
    assert float(punish.W[0, 1]) < 0.5
