"""Simulation-based scoring, nonlinear least-squares refit and confidence intervals.

Why refit by simulation?
    The sparse regression only *selects* terms; its coefficients are biased
    (errors in the estimated derivatives / integrals). The final parameters
    are therefore re-estimated by integrating the ODEs and minimising the
    misfit to the *raw* concentration data -- the classic kinetic parameter
    estimation every chemical engineer knows, but on an automatically
    discovered structure.

Residuals are divided by each species' characteristic concentration so all
species carry comparable weight (equivalent to weighted least squares with
``sigma_i ~ s_i``, matching the noise model of :mod:`ratelaw.data`).

Confidence intervals use the linearised covariance
``cov = s^2 (J^T J)^-1`` with ``s^2 = RSS/(n-p)`` and a Student-t quantile. They
are local (Wald) intervals; for strongly non-linear parameters such as
``Km`` a profile-likelihood interval would be more accurate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

from .data import Experiment
from .model import RateModel

FAIL_RESIDUAL = 10.0  # scaled residual assigned to every point of a failed simulation


def aicc(rss: float, n: int, k: int) -> float:
    """Corrected Akaike information criterion for Gaussian least squares."""
    rss = max(rss, 1e-300)
    base = n * np.log(rss / n) + 2 * k
    return float(base + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.inf))


def bic(rss: float, n: int, k: int) -> float:
    """Bayesian information criterion for Gaussian least squares."""
    return float(n * np.log(max(rss, 1e-300) / n) + k * np.log(n))


def residuals(model: RateModel, exps: list[Experiment], scale: np.ndarray) -> tuple[np.ndarray, bool]:
    """Scaled residuals ``(sim - obs)/scale`` over all experiments and species."""
    res = []
    ok = True
    for e in exps:
        sim = model.simulate(e.c0, e.t)
        if sim is None:
            ok = False
            res.append(np.full(e.C.size, FAIL_RESIDUAL))
        else:
            res.append(((sim - e.C) / scale).ravel())
    return np.concatenate(res), ok


@dataclass
class FitResult:
    """Outcome of evaluating / refitting one candidate structure."""

    model: RateModel
    rss: float
    n_obs: int
    k: int
    aicc: float
    bic: float
    success: bool
    param_names: list[str] = field(default_factory=list)
    values: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stderr: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ci_low: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ci_high: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def table(self) -> list[dict]:
        """Parameter table rows (name, value, std. error, 95% CI)."""
        return [
            {"parameter": n, "value": v, "stderr": s, "ci95_low": lo, "ci95_high": hi}
            for n, v, s, lo, hi in zip(self.param_names, self.values, self.stderr, self.ci_low, self.ci_high)
        ]


def evaluate(model: RateModel, exps: list[Experiment], scale: np.ndarray) -> FitResult:
    """Score a model without refitting (used to rank the threshold path)."""
    r, ok = residuals(model, exps, scale)
    rss, n, k = float(r @ r), r.size, model.n_params()
    return FitResult(model, rss, n, k, aicc(rss, n, k), bic(rss, n, k), ok)


def _param_index(model: RateModel) -> list[tuple[str, int, int]]:
    idx = [("N", t, i) for t, i in zip(*np.nonzero(model.N))]
    if model.D is not None:
        idx += [("D", j, i) for j, i in zip(*np.nonzero(model.D))]
    return idx


def _param_name(model: RateModel, kind: str, a: int, i: int) -> str:
    from .library import monomial_name

    sp = model.species[i]
    if kind == "N":
        return f"d{sp}: {monomial_name(tuple(model.monos[a]), model.species)}"
    return f"d{sp}: den {model.species[a]}"


def refit(
    model: RateModel, exps: list[Experiment], scale: np.ndarray, max_nfev: int = 300
) -> FitResult:
    """Nonlinear least-squares refit of all non-zero coefficients of ``model``."""
    idx = _param_index(model)
    if not idx:
        return evaluate(model, exps, scale)

    def build(x: np.ndarray) -> RateModel:
        N = np.zeros_like(model.N)
        D = None if model.D is None else np.zeros_like(model.D)
        for v, (kind, a, i) in zip(x, idx):
            if kind == "N":
                N[a, i] = v
            else:
                D[a, i] = v  # type: ignore[index]
        m = RateModel(model.species, model.monos, N, D)
        if m.D is None and D is not None:  # keep the slot even if a value hits 0
            m.D = D
        return m

    x0 = np.array([model.N[a, i] if k == "N" else model.D[a, i] for k, a, i in idx])  # type: ignore[index]
    fun = lambda x: residuals(build(x), exps, scale)[0]  # noqa: E731
    try:
        sol = least_squares(fun, x0, x_scale=np.maximum(np.abs(x0), 1e-8), method="trf", max_nfev=max_nfev)
        x = sol.x
        J = sol.jac
    except (ValueError, np.linalg.LinAlgError):
        return evaluate(model, exps, scale)
    fitted = build(x)
    r, ok = residuals(fitted, exps, scale)
    rss, n, k = float(r @ r), r.size, len(x)
    dof = max(n - k, 1)
    s2 = rss / dof
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    q = stats.t.ppf(0.975, dof)
    names = [_param_name(fitted, kind, a, i) for kind, a, i in idx]
    return FitResult(
        fitted, rss, n, k, aicc(rss, n, k), bic(rss, n, k), ok, names, x, se, x - q * se, x + q * se
    )
