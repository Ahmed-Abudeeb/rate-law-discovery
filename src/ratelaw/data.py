"""Synthetic experiments: sparse sampling, realistic noise, several feeds.

Noise model
    ``C_obs = C_true + eps``, ``eps ~ N(0, (noise * s_i)^2)`` where ``s_i`` is
    the largest true concentration of species ``i`` over the whole dataset.

    This is an *absolute* error proportional to the calibration range of the
    analyser (GC/HPLC), which is how chromatographic errors behave in practice.
    A purely relative error (``sigma ~ C``) would vanish as a reactant is
    consumed, making late-time data unrealistically clean. Negative readings
    are kept (not clipped): clipping biases the low-concentration tail.

Sampling
    ``n_points`` uniformly spaced samples from ``t = 0`` to ``t_end`` per
    experiment, including the (noisy) ``t = 0`` sample. The nominal feed
    ``c0`` is stored separately: in a real lab the initial charge is known
    from weighing, and the models are simulated from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .model import RateModel


@dataclass
class Experiment:
    """One batch experiment.

    Attributes:
        t: sample times, shape ``(n,)``.
        C: observed concentrations, shape ``(n, n_species)``.
        c0: feed composition used to simulate models (shape ``(n_species,)``).
        species: species names.
        T: temperature in K (``None`` if isothermal / unknown).
        C_true: noise-free concentrations (synthetic data only).
    """

    t: np.ndarray
    C: np.ndarray
    c0: np.ndarray
    species: list[str]
    T: float | None = None
    C_true: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DataLevel:
    """Amount of data: number of experiments x samples per experiment."""

    name: str
    n_experiments: int
    n_points: int


DATA_LEVELS: dict[str, DataLevel] = {
    "sparse": DataLevel("sparse", 2, 8),
    "medium": DataLevel("medium", 3, 15),
    "rich": DataLevel("rich", 6, 30),
}

NOISE_LEVELS: list[float] = [0.0, 0.01, 0.02, 0.05, 0.10]


def simulate_experiments(
    model: RateModel | Callable,
    c0s: np.ndarray,
    t_end: float,
    n_points: int,
    noise: float,
    rng: np.random.Generator,
    species: list[str],
    T: float | None = None,
    noise_scale: np.ndarray | None = None,
) -> list[Experiment]:
    """Simulate experiments from a true model and add measurement noise.

    Args:
        model: ground-truth model (anything with ``simulate(c0, t)``).
        c0s: feeds, shape ``(n_experiments, n_species)``.
        t_end: experiment horizon.
        n_points: samples per experiment (uniform in ``[0, t_end]``).
        noise: noise level as a fraction of each species' range (e.g. 0.05).
        rng: random generator (controls the noise).
        species: species names.
        T: temperature to attach to the experiments.
        noise_scale: per-species ``s_i``; defaults to the max true value in
            these experiments.
    """
    t = np.linspace(0.0, t_end, n_points)
    trues = []
    for c0 in c0s:
        sol = model.simulate(c0, t)
        if sol is None:
            raise RuntimeError("Ground-truth simulation failed")
        trues.append(sol)
    if noise_scale is None:
        noise_scale = np.max(np.abs(np.concatenate(trues)), axis=0)
        noise_scale = np.where(noise_scale > 0, noise_scale, 1.0)
    exps = []
    for c0, Ct in zip(c0s, trues):
        C = Ct + rng.normal(size=Ct.shape) * noise * noise_scale
        exps.append(Experiment(t.copy(), C, np.asarray(c0, float), list(species), T, Ct, {"noise": noise}))
    return exps


def make_dataset(system, level: DataLevel, noise: float, seed: int) -> list[Experiment]:
    """Training data for an isothermal benchmark system (deterministic in ``seed``)."""
    rng = np.random.default_rng(seed)
    c0s = system.sample_c0(rng, level.n_experiments)
    return simulate_experiments(system.model, c0s, system.t_end, level.n_points, noise, rng, system.species)


def make_test_sets(system, seed: int, n: int = 4, n_points: int = 40) -> dict[str, list[Experiment]]:
    """Noise-free held-out experiments for prediction metrics.

    * ``interpolation``: new feeds inside the training ranges, same horizon;
    * ``extrapolation``: feeds 1-2x above the training maximum and a 2x longer
      horizon (tests whether the *mechanism*, not a curve fit, was learned).
    """
    rng = np.random.default_rng(10_000 + seed)
    interp = simulate_experiments(
        system.model, system.sample_c0(rng, n), system.t_end, n_points, 0.0, rng, system.species
    )
    extrap = simulate_experiments(
        system.model, system.sample_c0_extrapolation(rng, n), 2 * system.t_end, n_points, 0.0, rng,
        system.species,
    )
    return {"interpolation": interp, "extrapolation": extrap}


# ----------------------------------------------------------------- CSV I/O
def experiments_to_frame(exps: list[Experiment]) -> pd.DataFrame:
    """Long table: ``experiment, time, [T], <species...>``."""
    rows = []
    for e_id, e in enumerate(exps):
        df = pd.DataFrame(e.C, columns=e.species)
        df.insert(0, "time", e.t)
        df.insert(0, "experiment", e_id)
        if e.T is not None:
            df.insert(2, "T", e.T)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def frame_to_experiments(
    df: pd.DataFrame,
    species: list[str] | None = None,
    time_col: str = "time",
    exp_col: str = "experiment",
    temp_col: str = "T",
    c0: str = "smooth",
) -> list[Experiment]:
    """Parse a long-format concentration table into experiments.

    Every column that is not ``experiment``/``time``/``T`` is a species unless
    ``species`` is given. If there is no experiment column, all rows form one
    experiment.

    The initial condition used to simulate models is, by default, the GCV
    smoothing-spline value at the first sample time (``c0="smooth"``): a single
    noisy first reading would otherwise bias the whole fit (other terms
    compensate for a wrong starting point). Use ``c0="first"`` to take the
    first row as is (e.g. when it is the exactly known feed).
    """
    df = df.copy()
    if exp_col not in df.columns:
        df[exp_col] = 0
    if species is None:
        species = [c for c in df.columns if c not in (time_col, exp_col, temp_col)]
    exps = []
    for _, g in df.groupby(exp_col, sort=False):
        g = g.sort_values(time_col)
        C = g[species].to_numpy(float)
        T = float(g[temp_col].iloc[0]) if temp_col in g.columns else None
        t = g[time_col].to_numpy(float)
        start = C[0].copy()
        if c0 == "smooth" and len(t) >= 5:
            from .derivatives import fit_splines

            start = np.array([s_(t[0]) for s_ in fit_splines(t, C)], dtype=float)
        exps.append(Experiment(t, C, start, list(species), T))
    return exps


def read_csv(path: str | Path, **kwargs) -> list[Experiment]:
    """Read experiments from a long-format CSV (see :func:`frame_to_experiments`)."""
    return frame_to_experiments(pd.read_csv(path), **kwargs)
