# Protocol, screening rule for lattice arrangements (frozen before the validation runs, 2027-01-01)

Origin: exploratory analysis of Part B (screen_explore.py, 600 settings of mixed lattices). The threshold 0.1 was chosen there, so those data do not validate it.

Rule: for a lattice, compute the largest Lyapunov exponent at e = 0.7, 0.8, 0.9 for 5 screening keys (seed 777), 4000 steps after a 2500-step transient. Accept the lattice if the smallest of the 15 values exceeds 0.1, reject it otherwise (a value that is not a number counts as rejected).
Validation sample: 200 new random orders of the twelve maps (seed 20270104), none equal to an order used in Part B or to the order of the paper.
Outcome: weak keys as in PROTOCOL.md, 10 new keys (seed 20270105), e = 0.7, 0.8, 0.9, 10^6 steps. A lattice fails if it has at least one weak key in these 30 runs.
S1: at most 5% of accepted lattices fail (reported with the one-sided 95% Clopper-Pearson upper bound; confirmed if the observed share is at most 5%).
S2: accepted lattices fail less often than rejected ones (one-sided Fisher exact test, p < 0.05).
Both results are reported whatever they are. The order of the paper is screened by the same rule and reported.
