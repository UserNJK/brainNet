# Quieter input: does lowering the drive of ordinary tokens let the lobe keep the passkey?

Run 2026-10-07/08 on the GPU engine. 100 ms per token, 1,000 episodes per condition (600 train /
200 validation / 200 test; the standard error near chance is about 0.02), frozen lobe vs
STP-on-reservoir-axons (STP_RES, recurrent weights ×15.17, fixed across conditions so it is the
same lobe everywhere). Code: `--drive-mode`, `--quiet`, `--oracle-from`, `--novelty-*` in
`src/run_passkey.py` (stage `gate`); the gain multiplies the input current of each written token
(top-down gain on the sensory sheet); the question is always read at full drive.
Table: `table.md` (`python docs/passkey/gate_gpu_quiet/make_table.py`), from each `gate.json`.

## Answer up front

**No.** In all ten conditions both lobes are at chance at the question (0.05–0.15; chance 0.10,
gate bar 0.7), and the reservoir's hidden state at the end of the chunk holds no key either
(STP facilitation `u` 0.065–0.14). That includes the oracle diagnostic that switches the input
off completely right after the digit's last appearance (about 19.5 silent tokens, roughly 2 s):
in silence the key is gone too.

## The conditions

| condition | what the gain does | uses the key position? |
|---|---|---|
| full | every token at gain 1 (baseline) | no |
| uniform ×0.5 | every token at half gain, key included | no |
| novelty, floor 0.1 / 0 | gain from how far a token is from the running mean of recent tokens | no |
| oracle ×0.5 / ×0.25 / ×0, quiet from sentence end | gain 1 through the key sentence, then quiet | **yes (diagnostic only)** |
| oracle ×0.5 / ×0.25 / ×0, quiet from last digit | gain 1 through the digit's last appearance, then quiet | **yes (diagnostic only)** |

## Results

| condition | lobe | at the digit | end of chunk | at the question | hidden STP u | hidden, all variables |
|---|---|---|---|---|---|---|
| full | frozen | 0.890 | 0.120 | 0.065 | 0.065 | 0.090 |
| full | STP_RES | 0.915 | 0.095 | 0.090 | 0.105 | 0.065 |
| uniform ×0.5 | frozen | 0.850 | 0.105 | 0.095 | 0.065 | 0.115 |
| uniform ×0.5 | STP_RES | 0.870 | 0.125 | 0.085 | 0.140 | 0.065 |
| novelty, floor 0.1 | frozen | 0.440 | 0.120 | 0.085 | 0.065 | 0.090 |
| novelty, floor 0.1 | STP_RES | 0.335 | 0.120 | 0.095 | 0.105 | 0.085 |
| novelty, floor 0 | frozen | 0.175 | 0.110 | 0.050 | 0.065 | 0.105 |
| novelty, floor 0 | STP_RES | 0.215 | 0.135 | 0.150 | 0.095 | 0.095 |
| oracle ×0, from sentence end | frozen | 0.890 | 0.110 | 0.080 | 0.065 | 0.140 |
| oracle ×0, from sentence end | STP_RES | 0.915 | 0.105 | 0.100 | 0.090 | 0.110 |
| oracle ×0.5, from last digit | frozen | 0.890 | 0.080 | 0.075 | 0.065 | 0.110 |
| oracle ×0.5, from last digit | STP_RES | 0.915 | 0.095 | 0.090 | 0.100 | 0.100 |
| oracle ×0.25, from last digit | frozen | 0.890 | 0.095 | 0.090 | 0.065 | 0.100 |
| oracle ×0.25, from last digit | STP_RES | 0.915 | 0.065 | 0.110 | 0.090 | 0.080 |
| oracle ×0, from last digit | frozen | 0.890 | 0.110 | 0.075 | 0.065 | 0.140 |
| oracle ×0, from last digit | STP_RES | 0.915 | 0.120 | 0.080 | 0.065 | 0.095 |

(Oracle ×0.5 and ×0.25 from the sentence end are in `table.md`; they look like the ×0 row.)
The frozen lobe has no STP, so its `u` column is a constant and sits at the tie-break level.

What the rows show:

1. **Oracle from the sentence end did not test silence after the key.** It kept full drive for
   the rest of the key sentence (11 tokens after the digit), and the forgetting curve shows the
   key is overwritten within 2–3 tokens, so the quiet phase came too late. Its forgetting curves
   at 0–8 tokens are identical to the baseline. This was an error in the experiment's spec;
   the "from last digit" runs are the corrected version.
2. **Silence right after the digit does not preserve the key either.** With the input off for
   about 2 s after the digit's last appearance, the question read and every hidden variable are
   at chance for both lobes. Removing interference alone is not enough.
3. **The novelty gate does not find the key.** The digit's novelty sits at the 45th percentile
   of all tokens (mean gain at the digit 0.100, the floor, against 0.186 over all tokens), so the
   gate quiets the digit along with everything else and take-up collapses (0.89 → 0.44 / 0.175).
4. **Halving every token's gain changes nothing measurable** besides a lower firing rate.

## Interpretation (observational)

While the key is being read, the whole reservoir fires at roughly 70–100 Hz. At those rates
facilitation is near its ceiling in almost every active synapse, so its pattern says little
about which digit was shown; the key lived only in fleeting rate differences that decay within
tens of milliseconds once input stops. Short-term synaptic working memory (Mongillo, Barak &
Tsodyks 2008) relies on the opposite regime: a low-rate background with a small, item-selective
population driven hard. The lobe's input code is dense and near threshold, so every neuron
takes part in every token.

## What it points to

- **A sparse, selective code.** Low background rate (bias well below threshold), each token
  driving a small subset strongly, and a reservoir operating at a few Hz; then re-test STP
  retention, ideally with the "from last digit" silence diagnostic first.
- **Salience-gated long-term storage** (STDP switched on at the key) remains the other route;
  it needs per-episode weights in the GPU engine.
