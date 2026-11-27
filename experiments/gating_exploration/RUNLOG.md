# Run log

## τ pilot (2026-11-27; PLAN.md §5)

Seed 100, G3, 1500 training trials, no intermediate blocks, 4 workers. The metric is the
180-trial held-out endpoint (noise seed 777 + 100). Wall time 494 s; each run trained for
436–439 s. Source: `runs/T2_G3_pilot_tau*_s100.json`, `pilot.csv`.

| τ (spikes) | held-out acc | start acc | exploration rate | silent | ties | deterministic-winner share, last 500 (g0 / g1 / g2) |
|---|---|---|---|---|---|---|
| 0.5 | 0.550 | 0.433 | 0.048 | 0 | 99 | 0.516 / 0.484 / 0.000 |
| **2** | **0.572** | 0.433 | 0.175 | 0 | 108 | 0.566 / 0.434 / 0.000 |
| 8 | 0.539 | 0.433 | 0.435 | 0 | 95 | 0.484 / 0.508 / 0.008 |
| 32 | 0.467 | 0.433 | 0.611 | 0 | 90 | 0.226 / 0.770 / 0.004 |

**Frozen: τ = 2.** It has the highest held-out accuracy. It is interior to the grid, so the grid
is not extended.

**Seen in the pilot, before the main run (descriptive):** at every τ, group 2 is almost never the
deterministic winner over the last 500 trials (≤ 0.8%), even at τ = 32, where 61% of actions
differ from the deterministic winner. Exploration does not keep that group winning on this seed.
One seed, 1500 trials. This is recorded here before any main-run result exists.
