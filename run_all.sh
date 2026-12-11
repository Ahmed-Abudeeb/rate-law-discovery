#!/usr/bin/env bash
# Reproduce every result in this repository (≈3 h on 4 cores; PySR adds ≈1 h).
# Usage: bash run_all.sh            (set WORKERS=8 to use more cores)
set -euo pipefail
cd "$(dirname "$0")"
WORKERS="${WORKERS:-4}"

python -m pytest                                   # simulators, metrics, discovery smoke tests
python scripts/run_benchmark.py --reps 3 --workers "$WORKERS"   # results/tables/benchmark.csv (resumable)
python scripts/run_pysr.py                         # results/tables/pysr.csv (needs Julia; auto-installed)
python scripts/run_arrhenius.py                    # non-isothermal case
python scripts/run_case_study.py                   # real 4-nitrophenol data
python scripts/make_figures.py                     # figures + summary tables
python scripts/build_notebooks.py                  # execute the story notebooks
