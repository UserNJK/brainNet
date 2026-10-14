# Addendum to PLAN.md: operating-point clarifications

Registered 2026-10-14, after the implementation and its code review, before any
Phase A or Phase B run. Smoke runs of 100 episodes were made during implementation to
check that the code runs; their outcomes are not used for any decision below.

1. **Currents.** The f–I curve (`fI_curve.json`) puts the rheobase near 0.75, so the
   registered 0.5-step grid cannot resolve the ≤ 2 Hz and 20 Hz points; a fine grid
   (0 to 3 in steps of 0.05) was added. Operating point: background `bias` 0.15 (a lone
   sensory neuron at ≈ 1.2 Hz); selected neurons `sel_bias` 3.0, `gain` 3.0 (93–98% of
   selected neurons at 100–200 Hz for k ∈ {4, 8, 16, 32} on GPT-2 token statistics);
   ping amplitudes 0.8, 1.65, 3.3 (≈ 20, 50, 100 Hz).
2. **STP_RES shares FROZEN's input pathway.** STP_RES takes FROZEN's calibrated
   `weight_scale` (flag `--inherit-weight-scale`), and only its `rec_scale` is matched to
   FROZEN's rate. This keeps the two lobes' input pathways identical, as in the dense
   gate, where both ran at weight scale 1. Matching `rec_scale` alone at weight scale 1
   would give STP_RES a different input pathway from FROZEN's.
3. **Rate matching when the rate is not monotonic.** In this regime the reservoir rate
   is not monotonic in `rec_scale`: at 0.25 the recurrent synapses barely matter and the
   reservoir is input-driven at about 3.3 Hz. The ends of [0.25, 256] therefore need not
   bracket the target. Use `--calib-scan` and take an interior crossing; if there are
   several, take the one closest to 1/U = 5 on a log scale (where resting recurrent
   efficacy matches FROZEN's). Record the scan.
4. **H1's probe.** The end-of-chunk u-probe uses the facilitation u after the silent gap
   that closes the chunk. This is the same state as `--hidden-probe`, reported as
   `u_end_of_chunk`.
5. **Probe fitting.** Every probe chooses λ on validation, refits on train + validation,
   and scores on the 200 test episodes, as every earlier gate probe did. "Fitted on
   train" in PLAN.md means that test episodes never enter a fit or the choice of λ.
6. **u-probe(k) sample size.** u-probe(k) drops episodes in which kpos + k runs past the
   end of the chunk (about 18% at k = 16). n_test is reported per k. H2 (k = 4) is unaffected.
