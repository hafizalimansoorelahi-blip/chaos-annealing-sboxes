#!/usr/bin/env bash
# Steps that run after run_all.sh: the repaired power-map ablation, the paired statistics and the cost
# measurements (timing on an otherwise idle machine). Run from the repository root.
PY=${PY:-.venv/Scripts/python.exe}
run() { echo "=== $* ($(date))"; $PY -u "$@" || echo "!!! FAILED: $*"; }
{
run experiments/v2/x7_ablation.py 100
run experiments/v2/paired_v2.py
run experiments/v2/cost_v2.py timing
run experiments/v2/cost_v2.py budget
# Table 6 of the article: the process pinned to one performance core (logical 10) and one efficiency core (logical 4)
# of the Intel Core Ultra 7 255H; experiments/v2/cpu_classes.py lists the core classes of another processor.
run experiments/v2/cost_v2.py timing_pinned 10 4
run experiments/v2/cost_v1_v2.py 13 200000
echo "=== done ($(date))"
} >> results/v2/run_after.log 2>&1
