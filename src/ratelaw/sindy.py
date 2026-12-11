"""Sparse regression (SINDy) for rate laws: derivative and integral forms.

For species ``i`` we look for a sparse ``xi`` and (optionally) ``a`` in

    dc_i/dt * (1 + sum_j a_ij c_j) = Theta(c) xi_i

which rearranges into a problem that is *linear* in the unknowns
(implicit-SINDy idea of Mangan et al., 2016)::

    dc_i/dt = Theta(c) xi_i - sum_j a_ij * c_j * dc_i/dt

``Theta`` holds the mass-action monomials of :mod:`ratelaw.library`. With
``rational=False`` the ``c_j dc_i/dt`` columns are dropped.

Derivative form
    rows are sample times, target is an estimated derivative.

Integral form (Schaeffer & McCalla, 2017)
    integrate both sides from the first sample::

        c_i(t_k) - c_i(t_0) = int Theta(c) dt  xi_i  -  sum_j a_ij int c_j dc_i

    The target is the *raw* data; the integrals act as low-pass filters, so
    no derivative of noisy data is needed. The rational columns are
    Stieltjes integrals ``int c_j dc_i`` and stay derivative-free too.
    The unknown ``c_i(t_0)`` is profiled out by centring every experiment.

All regressions run on non-dimensional variables (``c / c_max``,
``t / t_max``) so a single threshold grid works for every system, and the
sparsity threshold is *not tuned by hand*: a whole path of thresholds is
generated and the candidate models are ranked by AICc after simulation
(:mod:`ratelaw.discover`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pysindy as ps
from scipy.integrate import cumulative_trapezoid

from .data import Experiment
from .derivatives import DiffMethod, fit_splines, smooth_and_differentiate
from .library import eval_monomials, monomials
from .model import RateModel

Form = Literal["derivative", "integral"]


@dataclass
class Scaling:
    """Characteristic concentration per species and characteristic time."""

    c: np.ndarray
    t: float

    @classmethod
    def from_experiments(cls, exps: list[Experiment]) -> "Scaling":
        C = np.concatenate([e.C for e in exps])
        c = np.max(np.abs(C), axis=0)
        c = np.where(c > 0, c, 1.0)
        t = max(float(e.t[-1] - e.t[0]) for e in exps)
        return cls(c, t if t > 0 else 1.0)


@dataclass
class RegressionProblem:
    """Stacked linear problems, one per species."""

    Theta: list[np.ndarray]  # per species: (n_rows, n_mono [+ n_species])
    y: list[np.ndarray]  # per species: (n_rows,)
    monos: np.ndarray
    rational: bool
    form: Form


def build_problem(
    exps: list[Experiment],
    scaling: Scaling,
    form: Form = "integral",
    diff: DiffMethod = "spline",
    rational: bool = False,
    max_order: int = 2,
    n_sub: int = 20,
) -> RegressionProblem:
    """Assemble the SINDy regression problem from a set of experiments.

    Args:
        exps: training experiments.
        scaling: non-dimensionalisation.
        form: ``"derivative"`` or ``"integral"``.
        diff: derivative estimator for the derivative form.
        rational: include the ``c_j * dc_i/dt`` (denominator) columns.
        max_order: maximum total order of the monomials.
        n_sub: sub-intervals per sampling interval for the integral quadrature.
    """
    n = len(exps[0].species)
    monos = np.array(monomials(n, max_order), dtype=int)
    Theta: list[list[np.ndarray]] = [[] for _ in range(n)]
    Y: list[list[np.ndarray]] = [[] for _ in range(n)]
    for e in exps:
        ts = (e.t - e.t[0]) / scaling.t
        Xs = e.C / scaling.c
        if form == "derivative":
            Xsm, dX = smooth_and_differentiate(ts, Xs, diff)
            th = eval_monomials(Xsm, monos)
            for i in range(n):
                cols = [th]
                if rational:
                    cols.append(-Xsm * dX[:, [i]])
                Theta[i].append(np.hstack(cols))
                Y[i].append(dX[:, i])
        elif form == "integral":
            splines = fit_splines(ts, Xs)
            # dense grid that contains every sample time exactly
            dense = np.concatenate(
                [np.linspace(ts[k], ts[k + 1], n_sub, endpoint=False) for k in range(len(ts) - 1)] + [ts[-1:]]
            )
            idx = np.arange(len(ts)) * n_sub
            Xd = np.column_stack([s(dense) for s in splines])
            dXd = np.column_stack([s.derivative()(dense) for s in splines])
            Ith = cumulative_trapezoid(eval_monomials(Xd, monos), dense, axis=0, initial=0.0)[idx]
            for i in range(n):
                cols = [Ith]
                if rational:
                    Iimp = cumulative_trapezoid(-Xd * dXd[:, [i]], dense, axis=0, initial=0.0)[idx]
                    cols.append(Iimp)
                F = np.hstack(cols)
                y = Xs[:, i]
                Theta[i].append(F - F.mean(axis=0))  # profile out the unknown c_i(t0)
                Y[i].append(y - y.mean())
        else:
            raise ValueError(form)
    return RegressionProblem(
        [np.vstack(th) for th in Theta], [np.concatenate(y) for y in Y], monos, rational, form
    )


def unpack(coef: list[np.ndarray], problem: RegressionProblem) -> tuple[np.ndarray, np.ndarray | None]:
    """Split per-species coefficient vectors into numerator ``N`` and denominator ``D``."""
    n_mono = len(problem.monos)
    n = len(coef)
    N = np.column_stack([c[:n_mono] for c in coef])
    D = np.column_stack([c[n_mono:] for c in coef]) if problem.rational else None
    if D is not None and D.shape[0] != n:
        raise ValueError("bad denominator block")
    return N, D


def threshold_path(
    problem: RegressionProblem,
    thresholds: np.ndarray | None = None,
    alpha: float = 1e-5,
) -> list[tuple[float, np.ndarray, np.ndarray | None]]:
    """Run PySINDy's STLSQ over a grid of thresholds.

    Returns a list of ``(threshold, N_scaled, D_scaled)``.
    """
    if thresholds is None:
        thresholds = np.logspace(-3, 1.3, 40)
    out = []
    for thr in thresholds:
        coefs = []
        for Th, y in zip(problem.Theta, problem.y):
            opt = ps.STLSQ(threshold=float(thr), alpha=alpha, max_iter=25)
            with warnings.catch_warnings():  # "eliminated all coefficients" is expected at large thresholds
                warnings.simplefilter("ignore")
                opt.fit(Th, y.reshape(-1, 1))
            coefs.append(np.asarray(opt.coef_).ravel())
        N, D = unpack(coefs, problem)
        out.append((float(thr), N, D))
    return out


def lstsq_on_support(problem: RegressionProblem, masks: list[np.ndarray]) -> list[np.ndarray]:
    """Unregularised least squares restricted to a given support (one mask per species)."""
    coefs = []
    for Th, y, mask in zip(problem.Theta, problem.y, masks):
        c = np.zeros(Th.shape[1])
        if mask.any():
            c[mask] = np.linalg.lstsq(Th[:, mask], y, rcond=None)[0]
        coefs.append(c)
    return coefs


def to_physical(
    N_s: np.ndarray, D_s: np.ndarray | None, monos: np.ndarray, scaling: Scaling, species: list[str]
) -> RateModel:
    """Convert coefficients of the scaled problem into physical units.

    With ``c = s*c~`` and ``t = tau*t~``::

        N[t, i] = N~[t, i] * s_i / (tau * prod_j s_j**p_tj),   D[j, i] = D~[j, i] / s_j
    """
    s, tau = scaling.c, scaling.t
    mono_scale = np.prod(s[None, :] ** monos, axis=1)  # (n_terms,)
    N = N_s * s[None, :] / (tau * mono_scale[:, None])
    D = None if D_s is None else D_s / s[:, None]
    return RateModel(list(species), monos.copy(), N, D)
