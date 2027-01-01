# Protocol, lattice size and composition (frozen before the runs, 2027-01-01)

Known before freezing: the pilot `rsi/novelty_2027/size_mix_pilot.txt` (seed 20270101). This study uses new keys and new map sets (seed 20270102).

## Part A. Theory against measurement (identical maps)
Update x' = M f(x), M = (1-e) I + (e/3)(P + P^-1 + P^(d/2)), P the cyclic shift. Eigenvalues m_k = 1 - e + (e/3)(2 cos(2 pi k/d) + (-1)^k).
For identical maps f with Lyapunov exponent L_f > 0 the transverse exponents of the synchronous state are L_f + ln|m_k|, k = 1..d-1.
Prediction: the lattice synchronizes completely if and only if L_f + max_k ln|m_k| < 0.
Test: logistic map (r = 3.99), d = 4, 6, 8, 10, 12, 14, 16; e = 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, ..., 0.9; 40 keys; 20 000 steps; "synchronized" = spread max x_i - min x_i below 1e-12 at the last step.
Reported: agreement for every cell with |L_f + max ln|m_k|| >= 0.05; the cells closer to the boundary are listed separately.

## Part B. Weak keys against lattice size
Lattices: d = 4, 6, 8, 10, 12. Mixed: 40 random choices of d different maps out of the twelve, in random order. Identical: each of the maps f1, f4, f5, f6, f7, f11 repeated d times.
e = 0.1, 0.7, 0.8, 0.9; 10 keys per lattice; state followed for the transient plus 10^6 steps (run_key of experiments/v2/weak_keys.py).
Weak key: its stream is periodic within these steps, or its permutation and stream equal those of another of the 10 keys. A lattice fails if it has at least one weak key.
H1: for mixed lattices at strong coupling (e = 0.7, 0.8, 0.9 pooled per lattice: fails at any of them), the failure rate falls with d (one-sided Cochran-Armitage trend test, p < 0.05).
H2: at d = 12 the failure rate at strong coupling is lower for mixed than for identical lattices (one-sided Fisher exact test, p < 0.05).
H3: at e = 0.1 no mixed lattice of d = 12 fails.
Every result is reported whatever it is. Intervals: Clopper-Pearson 95%.
