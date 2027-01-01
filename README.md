# A coupling-robust heterogeneous map lattice for key-dependent S-box generation: code and data

Code and data for the article *A Coupling-Robust Heterogeneous Map Lattice for Key-Dependent S-Box Generation* (Elahi,
Khan, Shoaib and Zahid). Version 1.1.0 adds the lattice-design study, the screening rule, the basis nonlinearity, the
confirmatory source test and the baseline from 4-bit permutations. The generator itself is unchanged from version 1.0.0.

The generator turns a 512-bit key into an 8-bit S-box. SHAKE-256 expands the key into the initial state of a lattice of
twelve different maps; the ranking of 256 orbit samples gives the initial permutation, and two annealing stages driven by
the same orbit lower the differential uniformity to 8 and raise the nonlinearity. Only correctly rounded IEEE 754
operations are used, so a key gives the same S-box on every conforming platform.

## New in version 1.1.0

| Path | What it is |
|---|---|
| `experiments/lattice_design/PROTOCOL.md`, `study.py`, `analyse.py` | synchronization theory against simulation; weak keys against lattice size (230 lattices) |
| `experiments/lattice_design/PROTOCOL_SCREEN.md`, `screen.py`, `screen_report.py` | the screening rule and its validation on 200 new lattices |
| `experiments/lattice_design/screen_explore.py` | the exploratory analysis in which the threshold was chosen |
| `experiments/lattice_design/nlb.py`, `invariant.py`, `random_ref.py` | basis nonlinearity of published, generated and random S-boxes |
| `experiments/lattice_design/verify_theorems.py`, `independent_check.py` | checks with separate code |
| `rsi/confirm_*`, `results/v2/confirm_sboxes.jsonl` | confirmatory source test: protocol, code, 1200 S-boxes |
| `rsi/baseline_phi.py`, `rsi/baseline_phi.json` | baseline from 4-bit permutations |

Protocols and code were hashed before the runs (`FROZEN*.sha256`, `rsi/confirm_PREREG.sha256`); they were not deposited
in a public registry. Three files listed in `rsi/confirm_PREREG.sha256` (`experiments/v2/paired_v2.py`, `sbox12d/gen.py`,
`sbox12d/core.py`) have other hashes here, because their comments and docstrings were edited for publication; their code
is the same. The code was written with the help of an AI assistant (Claude, Anthropic), as the article states.

Run from the repository root, for example `python experiments/lattice_design/study.py A` or
`python experiments/lattice_design/independent_check.py` (about two minutes on 8 cores).

*Table, figure and appendix numbers below refer to the manuscript of version 1.0.0.*

## Archive and DOI

Version 1.1.0, the version of the article, is archived on Zenodo: https://doi.org/10.5281/zenodo.25870914.
Version 1.0.0 is archived on Zenodo:
https://doi.org/10.5281/zenodo.25397106. All versions: https://doi.org/10.5281/zenodo.25397105.

## Contents

| Path | What it is |
|---|---|
| `sbox12d/gen.py` | the portable generator of the article (`pipeline(key, constrained=True)`) |
| `sbox12d/pmath.py` | portable sine, Chebyshev polynomial and exponential (Appendix B of the article) |
| `sbox12d/core.py` | constants, maps and tables shared with the first (library-function) implementation |
| `sbox12d/metrics.py`, `sbox12d/pqc.py` | cryptographic criteria and the S-box-level tests T1–T6 |
| `experiments/v2/` | experiments of version 1.0.0; `run_all.sh` and `run_after.sh` run them in order |
| `experiments/v2/weak_keys.py` | pre-registered generator-level test (key collisions and periodic streams; Table 4, Fig. 4c, Table 25) |
| `experiments/ablation_coupling.py`, `experiments/lattice_maps.py` | coupling sweep of the Lyapunov spectra (Fig. 4a–b) |
| `experiments/portability/` | independent pure-Python lattice, cross-platform comparison and accuracy tests |
| `experiments/` | NIST SP 800-22 code, image-cipher demonstration, recomputation of published S-boxes |
| `external/sboxes/` | transcribed S-boxes of the published designs compared in the article |
| `results/v2/` | all results: 300 batch keys with both operating points (`batch.jsonl`), S-boxes I and II (`selected.json`), ablations, statistics, cost, generator-level test (`weak_keys*.json*`) and its pre-registration (`weak_keys_PREREG.md`, SHA-256 in `weak_keys_PREREG.sha256`) |
| `results/ablation_coupling.json` | Lyapunov spectra of the coupling sweep (Fig. 4a–b) |
| `tools/` | scripts that draw the figures |

## Reproducing the results

Python 3.12 with the packages of `requirements.txt`:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip
```

Generate S-box I from its key (about 49 s on one performance core of an Intel Core Ultra 7 255H, about three minutes
on one of its efficiency cores; the first call also compiles the code with Numba):

```python
from sbox12d import gen
key = bytes.fromhex("dc35401572af3d05d776b03826e3483954e1277941f42f5fe80ee54070dddf1f"
                    "3633369d3701f531f192b6ebb919ef0a9e5ece50d1381f2f292ff4597ccbc171")
S = gen.pipeline(key, constrained=True)
```

`experiments/v2/regen_selected.py` regenerates S-boxes I and II and compares them with `results/v2/selected.json`.
`bash experiments/v2/run_all.sh` followed by `bash experiments/v2/run_after.sh` reruns every experiment (several hours
on 16 cores). The cross-platform test needs only the Python standard library on the second platform:

```
python experiments/portability/orbit_ref.py experiments/portability/keys300.json my_platform.json portable
python experiments/portability/compare.py experiments/portability/win_gen_v2.json my_platform.json
```

The first command computes the ranking, the lattice state and the annealing stream for the 300 batch keys (the
stream for the first 20); the second compares the result with the Windows run of the article.

The generator-level test was pre-registered: `results/v2/weak_keys_PREREG.md` fixes its hypotheses, metrics and
thresholds, and its SHA-256 hash was recorded before any run. It is run in five steps (about an hour on 16 cores), and
Fig. 4 is drawn from its results and from the coupling sweep:

```
python experiments/v2/weak_keys.py check      # bit-exact agreement with the generator at eps = 0.1
python experiments/v2/weak_keys.py e1         # key collisions and cycles, 5 sources x 12 coupling strengths x 1000 keys
python experiments/v2/weak_keys.py e2         # cycles up to 10^7 steps at eps = 0.1
python experiments/v2/weak_keys.py confirm    # complete generator for weak keys of the failing settings
python experiments/v2/weak_keys.py summary    # writes results/v2/weak_keys.json
python experiments/ablation_coupling.py       # Lyapunov spectra of the coupling sweep
python experiments/v2/weak_keys_figure.py     # Fig. 4
```

## Security scope

The key is nominally 512 bits long; the article claims at most 256 bits of classical security (the strength of
SHAKE-256). The S-boxes are evaluated as components. No complete cipher is proposed, and the image cipher of
Appendix G of the article is a test bench, not a recommended design.

## License

Code: MIT License (`LICENSE`). Data and results: CC BY 4.0. Please cite the article (`CITATION.cff`).
