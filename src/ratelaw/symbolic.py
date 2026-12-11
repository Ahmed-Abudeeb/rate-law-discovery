"""Symbolic regression (PySR) as a second, library-free discovery method.

SINDy searches a *fixed* library; symbolic regression searches the space of
expression trees built from ``+ - * /`` and the concentrations, so it can in
principle find saturating forms such as ``a*S/(b + S)`` without being told
about them. The price: it is a stochastic search, it is orders of magnitude
slower, and it needs derivative estimates (we use the GCV smoothing spline).

To score PySR with exactly the same metric as SINDy, each discovered
expression is converted with sympy to a rational function
``P(c)/Q(c)``, normalised so ``Q`` has constant term 1, and the monomials of
``P`` and ``Q`` are read off (:func:`expression_structure`). Coefficients
below ``rel_tol`` of the largest one are treated as numerical noise.

PySR requires Julia; it is installed automatically on first use
(needs network access to julialang-s3.julialang.org and pkg.julialang.org).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from .data import Experiment
from .derivatives import smooth_and_differentiate
from .library import Monomial, Structure
from .sindy import Scaling


def expression_structure(expr: sp.Expr, symbols: list[sp.Symbol], rel_tol: float = 1e-3) -> tuple[
    frozenset[Monomial], frozenset[Monomial], bool
]:
    """Numerator/denominator monomials of a rational expression.

    Returns ``(num, den, ok)``; ``ok`` is False if the expression is not a
    rational function of the symbols or the denominator has no constant term.
    """
    num, den = sp.fraction(sp.together(sp.expand(expr)))
    try:
        P = sp.Poly(sp.expand(num), *symbols)
        Q = sp.Poly(sp.expand(den), *symbols)
    except sp.PolynomialError:
        return frozenset(), frozenset(), False
    q_terms = dict(Q.terms())
    const = q_terms.get(tuple([0] * len(symbols)), 0.0)
    if abs(float(const)) < 1e-12:
        # e.g. a*S^2/S -> cancel common factors and retry once
        g = sp.cancel(num / den)
        n2, d2 = sp.fraction(g)
        P, Q = sp.Poly(sp.expand(n2), *symbols), sp.Poly(sp.expand(d2), *symbols)
        q_terms = dict(Q.terms())
        const = q_terms.get(tuple([0] * len(symbols)), 0.0)
        if abs(float(const)) < 1e-12:
            return frozenset(), frozenset(), False
    p_terms = {m: float(c) / float(const) for m, c in P.terms()}
    q_terms = {m: float(c) / float(const) for m, c in q_terms.items() if any(m)}
    pmax = max([abs(v) for v in p_terms.values()] + [1e-300])
    num_m = frozenset(m for m, v in p_terms.items() if abs(v) > rel_tol * pmax)
    # denominator terms are compared with the constant 1
    den_m = frozenset(m for m, v in q_terms.items() if abs(v) > rel_tol)
    ok = all(sum(m) > 0 for m in num_m)
    return num_m, den_m, ok


@dataclass
class PySRResult:
    expressions: dict[str, sp.Expr]
    structure: Structure
    valid: bool

    def simulate(self, c0: np.ndarray, t: np.ndarray) -> np.ndarray | None:
        from scipy.integrate import odeint

        syms = sp.symbols(list(self.expressions))
        fs = [sp.lambdify(syms, self.expressions[s], "numpy") for s in self.expressions]

        def rhs(c, _t):
            return [float(f(*c)) for f in fs]

        try:
            with np.errstate(all="raise"):
                y, info = odeint(rhs, c0, t, full_output=True, mxstep=5000)
        except (FloatingPointError, ZeroDivisionError, ValueError, OverflowError):
            return None
        return y if info["message"] == "Integration successful." and np.all(np.isfinite(y)) else None


def discover_pysr(
    exps: list[Experiment],
    niterations: int = 40,
    maxsize: int = 15,
    seed: int = 0,
    parsimony: float = 1e-3,
) -> PySRResult:
    """Fit one PySR model per species to spline-estimated rates.

    Regression is done in scaled variables (c/c_max, t/t_max) for numerical
    conditioning and converted back to physical units symbolically.
    """
    from pysr import PySRRegressor

    species = exps[0].species
    scaling = Scaling.from_experiments(exps)
    X, dX = [], []
    for e in exps:
        Xs, d = smooth_and_differentiate((e.t - e.t[0]) / scaling.t, e.C / scaling.c, "spline")
        X.append(Xs)
        dX.append(d)
    X = np.vstack(X)
    dX = np.vstack(dX)
    syms = sp.symbols(species)
    exprs: dict[str, sp.Expr] = {}
    struct: Structure = {}
    valid = True
    for i, name in enumerate(species):
        model = PySRRegressor(
            niterations=niterations,
            binary_operators=["+", "-", "*", "/"],
            maxsize=maxsize,
            parsimony=parsimony,
            model_selection="best",
            deterministic=True,
            parallelism="serial",
            random_state=seed,
            verbosity=0,
            progress=False,
            temp_equation_file=True,
        )
        model.fit(X, dX[:, i], variable_names=[f"s_{s}" for s in species])
        scaled = model.sympy()
        sub = {sp.Symbol(f"s_{s}"): syms[j] / float(scaling.c[j]) for j, s in enumerate(species)}
        phys = sp.simplify(scaled.subs(sub) * float(scaling.c[i]) / float(scaling.t))
        exprs[name] = phys
        num, den, ok = expression_structure(phys, list(syms))
        struct[name] = (num, den)
        valid &= ok
    return PySRResult(exprs, struct, valid)
