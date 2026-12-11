"""Benchmark: structure recovery / parameter error / prediction vs noise and data amount.

Usage::

    python scripts/run_benchmark.py                      # full grid (several hours on 4 cores)
    python scripts/run_benchmark.py --quick              # small smoke grid
    python scripts/run_benchmark.py --reps 3 --workers 8

Rows are appended to ``results/tables/benchmark.csv`` as jobs finish, and
finished jobs are skipped on restart, so the run can be interrupted safely.
Every (system, noise, data level, replicate) dataset is generated from a
fixed seed and shared by all methods, so methods are compared on identical data.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from ratelaw.data import DATA_LEVELS, make_dataset, make_test_sets  # noqa: E402
from ratelaw.discover import discover_sindy  # noqa: E402
from ratelaw.enumeration import enumerate_networks  # noqa: E402
from ratelaw.library import structure_to_str  # noqa: E402
from ratelaw.metrics import parameter_error, prediction_nrmse, structure_match, term_scores  # noqa: E402
from ratelaw.systems import ISOTHERMAL_SYSTEMS, get_system  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "benchmark.csv"

NOISES = [0.01, 0.02, 0.05, 0.10]
LEVELS = ["sparse", "medium", "rich"]
METHODS = ["sindy-fd", "sindy-sg", "sindy-spline", "sindy-integral", "enumeration"]
FIELDS = [
    "system", "noise", "level", "rep", "method", "exact", "precision", "recall", "f1",
    "n_false_terms", "n_missed_terms", "param_rel_err", "nrmse_train_fit", "nrmse_interp",
    "nrmse_extrap", "rational", "structure", "runtime_s",
]


def seed_for(system: str, noise: float, level: str, rep: int) -> int:
    names = list(ISOTHERMAL_SYSTEMS)
    return 100_000 * names.index(system) + 1_000 * NOISES.index(noise) + 100 * LEVELS.index(level) + rep


def run_job(job: tuple[str, float, str, int, str]) -> dict:
    system, noise, level, rep, method = job
    warnings.filterwarnings("ignore")
    s = get_system(system)
    exps = make_dataset(s, DATA_LEVELS[level], noise, seed_for(system, noise, level, rep))
    tests = make_test_sets(s, rep)
    t0 = time.time()
    try:
        if method == "enumeration":
            model = enumerate_networks(exps).model
        else:
            model = discover_sindy(exps, method).model
        err = ""
    except Exception as exc:  # keep the benchmark running; record the failure
        model, err = None, repr(exc)
    runtime = time.time() - t0
    row = {"system": system, "noise": noise, "level": level, "rep": rep, "method": method, "runtime_s": runtime}
    if model is None:
        row.update(exact=False, structure=f"ERROR {err}")
        return row
    found, true = model.structure(), s.model.structure()
    row.update(term_scores(found, true))
    row.update(
        exact=structure_match(found, true),
        param_rel_err=parameter_error(model, s.model),
        nrmse_train_fit=prediction_nrmse(model, exps),
        nrmse_interp=prediction_nrmse(model, tests["interpolation"]),
        nrmse_extrap=prediction_nrmse(model, tests["extrapolation"]),
        rational=model.D is not None,
        structure=structure_to_str(found, s.species),
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true", help="tiny grid for a smoke test")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--systems", nargs="*", default=list(ISOTHERMAL_SYSTEMS))
    ap.add_argument("--methods", nargs="*", default=METHODS)
    args = ap.parse_args()

    noises, levels, reps = NOISES, LEVELS, range(args.reps)
    if args.quick:
        noises, levels, reps = [0.05], ["medium"], range(1)
    jobs = [
        (sy, nz, lv, r, m)
        for r in reps for sy in args.systems for nz in noises for lv in levels for m in args.methods
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        import pandas as pd

        prev = pd.read_csv(args.out)
        done = {(a, float(b), c, int(d), e) for a, b, c, d, e in prev[["system", "noise", "level", "rep", "method"]].itertuples(index=False)}
    todo = [j for j in jobs if j not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.workers} workers", flush=True)
    new_file = not args.out.exists()
    with open(args.out, "a", newline="") as fh, Pool(args.workers, maxtasksperchild=50) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        t0 = time.time()
        for k, row in enumerate(pool.imap_unordered(run_job, todo), 1):
            w.writerow(row)
            fh.flush()
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{k}/{len(todo)}] {el/60:.1f} min elapsed, ETA {el/k*(len(todo)-k)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
