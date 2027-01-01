# Protocol: confirmatory ablation of the orbit source on 200 new keys

Written 2026-12-28 12:09 +0500, before any S-box was generated for these keys. Every result is reported, whatever its direction.

## What was known before
- An exploratory run (2026-12-02, 50 keys, earlier generator version) and the ablation of the article (2026-12-07, 100 keys, 50 of them the exploratory keys) both found no dependence of the nonlinearity or the differential uniformity (DU) on the orbit source.
- The margins (+-1 vectorial nonlinearity, +-0.25 average coordinate nonlinearity) were set after the exploratory run. They are used here unchanged, so for these 200 keys they are fixed in advance.
- On the 50 keys that the exploratory run did not use, one of ten intervals crossed a margin (average coordinate nonlinearity, lattice minus logistic map, [-0.055, 0.255]).
- The boomerang uniformity (BU) of the lattice was lower than that of the logistic map by 0.64 on the 100 keys (adjusted p 0.028) and by 0.68 on the 50 keys (adjusted p 0.32).

## Design
- Keys: batch_keys(200, seed=20261228), 200 random 512-bit keys. None occurs in any earlier result file of the project (checked).
- Sources: the six of Table 3 (12D heterogeneous lattice, 12D homogeneous logistic lattice, 8D and 4D heterogeneous lattices, one logistic map, SHAKE-256), coupling 0.1.
- Pipeline: experiments/v2/ablation_v2.py unchanged (10^6 proposals in Stage 3 and in the constrained Stage 4). 1200 S-boxes, run by rsi/confirm_run.py. Before the run, one stored S-box per source is regenerated and must be identical.
- The number of keys is fixed. There is no interim analysis, no early stop and no added key. An interrupted run is resumed with the same keys; the generator is deterministic, so a repeated task gives the same S-box.
- Analysis: rsi/confirm_analysis.py, which refuses incomplete data. Its code was tested on the 100 keys of the article and gives the published values. Paired differences are lattice minus other source; 95% percentile bootstrap intervals, 10 000 resamples of the keys, seed 1. The nonlinearities and the DU are recomputed from each S-box.
- Precision: with the standard deviations seen on the 100 keys (at most 0.53 for the average coordinate and 0.98 for the vectorial nonlinearity), each comparison has a power of at least 0.98 if the true difference is 0.1.

## Hypotheses
- H1 (primary, equivalence): for the final vectorial nonlinearity (margin +-1) and the average coordinate nonlinearity (margin +-0.25), all ten intervals (five sources, two criteria) lie inside the margins. H1 is confirmed only if all ten do, so no correction for multiple comparisons is needed.
- H2 (primary): every one of the 1200 S-boxes has DU 8.
- H3 (primary, difference): the BU of the lattice is lower than that of the logistic map (mean difference below 0 and two-sided Wilcoxon signed-rank p < 0.05; one comparison, chosen from the earlier result).
- Secondary, reported without a claim: Stage-3 vectorial and minimum coordinate nonlinearity (margins +-1); BU against every source with a margin of +-1 (half of its step of 2); Friedman and Holm-adjusted Wilcoxon tests for all criteria; the 100 and 200 keys pooled, for description.

## What each outcome changes in the article
- H1 confirmed: the equivalence claim stands, with these 200 keys as its main evidence. H1 not confirmed: the claim is limited to the comparisons that lie inside, and the others are called unsettled, or different if the interval excludes 0 and leaves the margin.
- H2 fails: "DU 8 for every S-box" is replaced by the counts.
- H3 confirmed: the article states a small BU difference between the lattice and the logistic map and gives its size. H3 not confirmed: the difference of the 100 keys is reported as not reproduced.
