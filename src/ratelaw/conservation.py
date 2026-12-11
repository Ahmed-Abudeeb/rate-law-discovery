"""Detect conservation laws (reaction invariants) from data and impose them.

In a closed batch reactor, atom / mass balances make some linear combinations
``w . c`` constant in time (e.g. ``A + B`` for ``A <=> B``; ``A + C`` and
``B + C`` for ``A + B -> C``). Such *reaction invariants* (Asbjornsen 1972;
Bonvin & Rippin 1990) are visible directly in the data -- no kinetics needed.

Purely data-driven SINDy knows nothing about them and, with noisy data, may
pick a model with ``dA/dt != -dB/dt`` that fits slightly better but violates
mass conservation and extrapolates badly. Here the invariants are

1. **detected** from the measurements: every small-integer vector
   ``w in {0,1,2}^n`` is tested; it is accepted if ``w . c`` shows no trend
   within the experiments (von Neumann ratio test: successive differences
   are as large as the deviations from the mean, as for pure noise) *and*
   the variation of ``w . c`` is small compared with the variation of the
   species it combines (otherwise, at high noise, everything would look
   "conserved");
2. **imposed** as a soft constraint in every coupled NLS fit: the rates
   must satisfy ``W . rate(c) = 0`` at every measured composition (for
   mass-action laws: each rate term is balanced; for rational laws the
   denominators must also match). Detection is deliberately liberal:
   each detected set is only a *hypothesis*, and discovery runs with and
   without it, the information criterion deciding (a false invariant
   distorts the fit and loses).

(:meth:`Invariants.complete` -- hard elimination of dependent species -- is
kept for analysis; it is not used in the search because eliminated species
inherit *numerically* cancelling terms that sparse pruning cannot remove.)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .data import Experiment
from .model import RateModel


@dataclass
class Invariants:
    """Accepted conservation laws ``W c = const`` and the induced elimination."""

    W: np.ndarray  # (k, n)
    dependent: list[int]
    independent: list[int]

    @property
    def k(self) -> int:
        return self.W.shape[0]

    def describe(self, species: list[str]) -> list[str]:
        out = []
        for w in self.W:
            terms = [f"{'' if v == 1 else int(v)}{sp}" for v, sp in zip(w, species) if v != 0]
            out.append(" + ".join(terms) + " = const")
        return out

    def complete(self, model: RateModel) -> RateModel:
        """Fill the columns of the dependent species from ``W dc/dt = 0``.

        With ``W = [W_ind | W_dep]``: ``rate_dep = -W_dep^-1 W_ind rate_ind``.
        A shared denominator is required (true for all single-site saturating
        forms); if the independent species have different denominators the
        dependent rate is not representable and ``None``-like zero model is avoided
        by taking the denominator of the dominant contributor.
        """
        if self.k == 0:
            return model
        Wd = self.W[:, self.dependent]
        Wi = self.W[:, self.independent]
        A = -np.linalg.solve(Wd, Wi)  # (n_dep, n_ind)
        N = model.N.copy()
        N[:, self.dependent] = model.N[:, self.independent] @ A.T
        D = None
        if model.D is not None:
            D = model.D.copy()
            for r, dep in enumerate(self.dependent):
                contrib = np.abs(A[r])
                src = self.independent[int(np.argmax(contrib))] if contrib.any() else self.independent[0]
                D[:, dep] = model.D[:, src]
        return RateModel(model.species, model.monos, N, D)


def von_neumann_ratio(z_per_exp: list[np.ndarray]) -> float:
    """Pooled von Neumann ratio ``eta = MSSD / (2 * variance)``.

    For a constant signal plus white noise ``eta ~ 1``; any trend in time makes
    the variance about the mean grow faster than the successive differences,
    so ``eta << 1``. (von Neumann, Ann. Math. Stat. 12, 1941.)
    """
    ssd = sum(float(np.sum(np.diff(z) ** 2)) for z in z_per_exp)
    n_d = sum(len(z) - 1 for z in z_per_exp)
    ss = sum(float(np.sum((z - z.mean()) ** 2)) for z in z_per_exp)
    n_v = sum(len(z) - 1 for z in z_per_exp)
    if ss <= 0:
        return np.inf
    return (ssd / n_d) / (2 * ss / n_v)


def detect_invariants(
    exps: list[Experiment], max_coef: int = 2, min_ratio: float = 0.5, rel_tol: float = 0.5
) -> Invariants:
    """Find small-integer conservation laws supported by the data.

    A candidate ``w`` is accepted when ``z = w . c`` shows no trend in time
    (von Neumann ratio ``>= min_ratio``) *and* its spread is at most
    ``rel_tol`` of the spread of the species it combines (so that at very
    high noise not everything is declared conserved).

    Args:
        exps: experiments.
        max_coef: largest integer coefficient tried in ``w``.
        min_ratio: minimum von Neumann ratio.
        rel_tol: maximum relative spread of ``w . c``.
    """
    n = len(exps[0].species)
    cands = []
    for w in itertools.product(range(max_coef + 1), repeat=n):
        w = np.array(w, float)
        if np.count_nonzero(w) < 2 or np.gcd.reduce(w.astype(int)) != 1:
            continue
        zs = [e.C @ w for e in exps]
        eta = von_neumann_ratio(zs)
        spread = np.sqrt(np.mean(np.concatenate([z - z.mean() for z in zs]) ** 2))
        species_var = np.sqrt(np.mean(np.concatenate([(e.C - e.C.mean(0)) ** 2 @ (w**2) for e in exps])))
        if species_var <= 0:
            continue
        if eta >= min_ratio and spread <= rel_tol * species_var:
            cands.append((-eta, w))
    cands.sort(key=lambda x: x[0])
    W: list[np.ndarray] = []
    for _, w in cands:
        if np.linalg.matrix_rank(np.array(W + [w])) > len(W):
            W.append(w)
        if len(W) == n - 1:
            break
    if not W:
        return Invariants(np.zeros((0, n)), [], list(range(n)))
    Wm = np.array(W)
    # choose dependent species greedily (last species with a non-zero weight,
    # keeping the dependent block invertible)
    dependent: list[int] = []
    for row in range(len(W)):
        for j in reversed(range(n)):
            if Wm[row, j] != 0 and j not in dependent:
                trial = dependent + [j]
                if np.linalg.matrix_rank(Wm[: row + 1][:, trial]) == len(trial):
                    dependent.append(j)
                    break
    if len(dependent) != len(W):
        return Invariants(np.zeros((0, n)), [], list(range(n)))
    independent = [j for j in range(n) if j not in dependent]
    return Invariants(Wm, dependent, independent)
