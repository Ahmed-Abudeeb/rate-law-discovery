"""Loader for the real 4-nitrophenol reduction dataset (Groppe et al., Zenodo 2025).

See ``data/real/groppe2025_4nip/README.md`` for provenance and licence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import Experiment

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "real" / "groppe2025_4nip"

# Sampling times in minutes, from the authors' notebook (the CSV "time" column is a sample index).
SAMPLE_TIMES_MIN = {
    "A": np.array([0.0, 2.0, 5.0, 8.0, 11.0, 15.0, 21.0, 30.0]),
    "B": np.array([0.0, 2.0, 5.0, 8.0, 11.0, 15.0, 21.0, 30.0]),
    "C": np.arange(0.0, 16.0, 2.0),
}


def load_4nip(catalyst: str, data_dir: Path = DATA_DIR) -> dict[str, Experiment]:
    """Return one :class:`Experiment` per curve (column) of ``data_Type{catalyst}.csv``.

    The single species is ``NiP`` = c(4-nitrophenol)/c0 (dimensionless).
    """
    df = pd.read_csv(Path(data_dir) / f"data_Type{catalyst}.csv")
    t = SAMPLE_TIMES_MIN[catalyst]
    if len(df) != len(t):
        raise ValueError("unexpected number of rows")
    out = {}
    for col in df.columns[1:]:
        C = df[col].to_numpy(float)[:, None]
        # the feed is known exactly: data are normalised by c0, so c(0)/c0 = 1
        out[f"Type {catalyst}: {col}"] = Experiment(t.copy(), C, np.array([1.0]), ["NiP"], meta={"curve": col})
    return out
