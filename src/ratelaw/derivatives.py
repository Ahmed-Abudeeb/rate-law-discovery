"""Derivative estimation from sparse, noisy concentration profiles.

Three choices are compared in the benchmark:

``fd``
    Second-order finite differences (PySINDy ``FiniteDifference``). Unbiased
    but amplifies noise by ~``sigma/dt``. This is the textbook SINDy default.
``sg``
    Savitzky-Golay smoothing followed by finite differences (PySINDy
    ``SmoothedFiniteDifference``). Savitzky-Golay needs a window of several
    points, which is a problem with 8-15 samples per experiment.
``spline``
    A cubic smoothing spline whose penalty is chosen by generalised
    cross-validation (``scipy.interpolate.make_smoothing_spline``). The
    amount of smoothing adapts to the noise without any tuning, which is why
    it is the default for sparse kinetic data.

The integral formulation in :mod:`ratelaw.sindy` avoids differentiating the
data altogether.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pysindy as ps
from scipy.interpolate import CubicSpline, make_smoothing_spline

DiffMethod = Literal["fd", "sg", "spline"]


def fit_splines(t: np.ndarray, X: np.ndarray) -> list:
    """One GCV smoothing spline per column of ``X`` (falls back to interpolation)."""
    splines = []
    for j in range(X.shape[1]):
        try:
            spl = make_smoothing_spline(t, X[:, j])
        except (ValueError, np.linalg.LinAlgError):
            spl = CubicSpline(t, X[:, j])
        splines.append(spl)
    return splines


def smooth_and_differentiate(t: np.ndarray, X: np.ndarray, method: DiffMethod) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X_smoothed, dX/dt)`` evaluated at the sample times.

    Args:
        t: sample times (shape ``(n,)``).
        X: samples (shape ``(n, n_species)``).
        method: ``"fd"``, ``"sg"`` or ``"spline"``.
    """
    t = np.asarray(t, float)
    X = np.asarray(X, float)
    if method == "fd":
        return X, np.asarray(ps.FiniteDifference(order=2)(X, t))
    if method == "sg":
        n = len(t)
        window = max(5, (n // 3) | 1)  # odd, at least 5 points
        window = min(window, n if n % 2 == 1 else n - 1)
        sfd = ps.SmoothedFiniteDifference(
            smoother_kws={"window_length": window, "polyorder": 2}, save_smooth=True
        )
        dX = np.asarray(sfd(X, t))
        return np.asarray(sfd.smoothed_x_), dX
    if method == "spline":
        splines = fit_splines(t, X)
        Xs = np.column_stack([s(t) for s in splines])
        dX = np.column_stack([s.derivative()(t) for s in splines])
        return Xs, dX
    raise ValueError(f"Unknown derivative method {method!r}")
