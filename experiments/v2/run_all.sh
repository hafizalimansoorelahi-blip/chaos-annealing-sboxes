#!/usr/bin/env bash
# Revised (v2) experiments, in the order the manuscript needs them. Run from the repository root.
# Each step appends to results/v2/run_all.log; a failed step does not stop the later ones.
PY=${PY:-.venv/Scripts/python.exe}
mkdir -p results/v2
run() { echo "=== $* ($(date))"; $PY -u "$@" || echo "!!! FAILED: $*"; }
{
run experiments/v2/batch_v2.py 300
run experiments/v2/summarize_v2.py
run experiments/v2/x7_ablation.py 100
run experiments/v2/keysens_v2.py
run experiments/v2/pqc_v2.py
run experiments/v2/image_swap.py
run experiments/v2/nist_v2.py
run experiments/recompute_published.py
run experiments/v2/equiv_keys.py
run experiments/v2/ablation_v2.py check
run experiments/v2/ablation_v2.py sboxes 100
NPROC=12 run experiments/v2/dynamics_v2.py all
echo "=== done ($(date))"
} >> results/v2/run_all.log 2>&1
