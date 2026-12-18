# Pre-registration: generator-level security of the orbit sources (E1, E2)

Written 2026-12-08 02:55 (local time), before any of the runs below. The hypotheses, metrics and thresholds are
fixed here, and every result is reported whatever its direction. Script: experiments/v2/weak_keys.py.

## Question

The S-box criteria do not depend on the orbit source (Table 3). Does the source change the security of the
*generator*, that is, whether different keys give different S-boxes and whether the randomness that drives the
annealing repeats? A key-dependent S-box is secret, so key collisions and repeating decisions are cryptographic
weaknesses even when every individual S-box has DU 8.

## Sources, keys and grid

- Sources: the five chaotic sources of the ablation, with the portable maps of the revised generator
  (experiments/v2/ablation_v2.py): 12D heterogeneous (the paper), 12D homogeneous logistic, 8D heterogeneous,
  4D heterogeneous, 1D logistic. SHAKE-256 is the reference; it has no key collisions or cycles by construction
  (up to its generic bounds) and is not run.
- Coupling: G_i = (1 - eps) f_i + (eps / 3)(f_{i-1} + f_{i+1} + f_{i+d/2}) for d >= 4; the 1D map has no coupling.
  At eps = 0.1 this is exactly the generator of the paper (checked bit by bit before the runs).
- eps grid: 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 (the grid of Fig. 4).
- Keys: 1000 keys per (source, eps), batch_keys(1000, seed=20261208), the same keys in every cell.
- Key schedule, transient (2500 steps), 256 ranked samples and the stream U_t = floor(2^40 s_t) exactly as in the
  generator. The annealing horizon is the 10^6 steps of the stream that Stage 3 and Stage 4 consume.

## Metrics (per source and eps)

- M1 (key collisions): the generator's S-box is a deterministic function of the pair (P, stream), where P is the
  initial permutation and the stream is U_1 ... U_{10^6}. A key is *colliding* if its pair (compared through a
  64-bit hash of P and of the stream) equals that of another key of the sample. Reported: number of distinct
  pairs, number of distinct P, fraction of colliding keys.
- M2 (cycles within the annealing horizon): Brent's algorithm on the exact binary64 state, run over the transient
  and the 10^6 stream steps. A key is *cycling* if a cycle is detected within that horizon, so the annealing
  decisions repeat. Reported: fraction of cycling keys and the cycle lengths.
- M3 (context, not a decision criterion): largest Lyapunov exponent for the first 100 keys (2500 + 8000 steps,
  as in Fig. 4).
- A key is *weak* if it is colliding or cycling. A cell *fails* if at least one of its 1000 keys is weak. With 0
  weak keys out of 1000, the 95% upper bound of the weak-key rate is 0.3% (rule of three).

## Hypotheses

- H1 (design point): at eps = 0.1 no source has a weak key. (If a source fails here, the S-box quality of
  Table 3 hides a generator weakness at the design point itself.)
- H2 (robustness): the 12D heterogeneous lattice has no weak key at any eps of the grid, whereas the 12D
  homogeneous lattice (eps >= 0.7) and the 4D lattice (eps >= 0.8), which lost chaos in Fig. 4, have weak keys
  in more than 1% of keys in at least one of those cells.
- No directional prediction for the 8D lattice (near zero exponent at eps = 0.8) or for the 1D map.

## E2: finite-precision cycles at the design point

- At eps = 0.1, for each of the five sources and the same 1000 keys, Brent's algorithm on the binary64 state up
  to 10^7 steps (the bound used for the 12D lattice in Supplementary Note 3).
- Reported: fraction of keys with a cycle within 10^6 steps (the annealing horizon) and within 10^7 steps, and
  the transient and cycle lengths found.
- H3: the 12D heterogeneous lattice has no cycle within 10^7 steps for any key. For the 1D map, the random-mapping
  estimate for a 52-bit state predicts cycles within 10^7 steps for about 1% of keys and within 10^6 steps for
  about 0.01%; this estimate is stated for comparison, not as a decision rule.

## Confirmation with the full generator (amended 2026-12-08 03:05, still before any run)

For each failing cell, the first 8 weak keys are run through the full generator (Stage 3 and the constrained
Stage 4) at that eps, and the same 8 keys through the 12D heterogeneous lattice at the same eps. Reported: the
number of distinct S-boxes among the 8, and their DU and vectorial nonlinearity. This shows whether a weak key
of the generator also changes the S-box itself.

## Reporting

All cells are reported in a table (results/v2/weak_keys.json), including those in which a hypothesis fails. If H2
fails for the 12D heterogeneous lattice, or if loss of chaos does not produce weak keys in the other lattices,
the manuscript says so and the justification of the lattice stays at key capacity and robust chaos.
