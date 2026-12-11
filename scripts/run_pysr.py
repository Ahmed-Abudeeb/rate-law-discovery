"""Symbolic-regression (PySR) comparison on a reduced grid (PySR is ~10-100x slower).

Grid: all isothermal systems x noise {1, 5, 10 %} x "medium" data x 3 replicates,
using the *same* datasets (same seeds) as ``run_benchmark.py``. Runs in one
process so Julia is compiled only once. Output: ``results/tables/pysr.csv``.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_benchmark import seed_for  # noqa: E402

from ratelaw.data import DATA_LEVELS, make_dataset, make_test_sets  # noqa: E402
from ratelaw.library import structure_to_str  # noqa: E402
from ratelaw.metrics import prediction_nrmse, structure_match, term_scores  # noqa: E402
from ratelaw.symbolic import discover_pysr  # noqa: E402
from ratelaw.systems import ISOTHERMAL_SYSTEMS, get_system  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "tables" / "pysr.csv"


def main(noises=(0.01, 0.05, 0.10), level: str = "medium", reps: int = 3) -> None:
    warnings.filterwarnings("ignore")
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    rows = done.to_dict("records")
    have = {(r["system"], r["noise"], r["rep"]) for r in rows}
    for rep in range(reps):
        for name in ISOTHERMAL_SYSTEMS:
            for noise in noises:
                if (name, noise, rep) in have:
                    continue
                s = get_system(name)
                exps = make_dataset(s, DATA_LEVELS[level], noise, seed_for(name, noise, level, rep))
                tests = make_test_sets(s, rep)
                t0 = time.time()
                res = discover_pysr(exps, seed=rep)
                found, true = res.structure, s.model.structure()
                row = {"system": name, "noise": noise, "level": level, "rep": rep, "method": "pysr",
                       "exact": res.valid and structure_match(found, true),
                       "structure": structure_to_str(found, s.species),
                       "expressions": "; ".join(f"d{k}/dt = {v}" for k, v in res.expressions.items()),
                       "nrmse_interp": prediction_nrmse(res, tests["interpolation"]),
                       "nrmse_extrap": prediction_nrmse(res, tests["extrapolation"]),
                       "runtime_s": time.time() - t0}
                row.update(term_scores(found, true))
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT, index=False)
                print(name, noise, rep, row["exact"], row["structure"], f"{row['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
