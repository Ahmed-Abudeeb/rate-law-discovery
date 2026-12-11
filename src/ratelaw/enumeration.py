"""Baseline: enumerate mass-action reaction networks and select by BIC / AICc.

This is how a kineticist traditionally attacks the problem: propose candidate
mechanisms, fit each one, and let an information criterion arbitrate.
Unlike SINDy, every candidate is a *reaction network*, so stoichiometry,
mass balance and positive rate constants hold by construction.

Reaction templates (``X, Y, Z`` distinct species):

========================  =================  =================
template                  stoichiometry      rate
========================  =================  =================
first-order conversion    ``X -> Y``         ``k X``
second-order conversion   ``X -> Y``         ``k X^2``
dimerisation              ``2X -> Y``        ``k X^2``
bimolecular               ``X + Y -> Z``     ``k X Y``
========================  =================  =================

A reversible reaction is simply two templates (``A -> B`` and ``B -> A``).

All networks of up to ``max_reactions`` reactions are enumerated (for three
species and two reactions: 231 networks). Fitting every one by ODE
simulation would be slow, so a two-stage search is used:

1. **Screening** -- the integral form makes every network *linear* in its
   rate constants: ``c(t) - c(t0) = sum_r nu_r k_r int m_r dt``. A
   non-negative least-squares fit (``scipy.optimize.nnls``) gives the RSS of
   every network in milliseconds; networks are ranked by BIC (ranking by
   RSS alone would always favour the largest networks).
2. **Refinement** -- the ``n_refine`` best networks are refitted by
   simulation-based nonlinear least squares (log-parametrised, ``k > 0``)
   and ranked by BIC (AICc is reported too; see :mod:`ratelaw.discover` for why
   BIC is the default when the goal is the true structure).

Limitations: only mass-action templates (saturating kinetics are, by design,
outside this hypothesis space), and the cost grows combinatorially with the
number of species and ``max_reactions``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy import stats

from .data import Experiment
from .derivatives import fit_splines
from .fitting import FitResult, aicc, bic, residuals
from .library import Monomial, eval_monomials
from .model import RateModel
from .sindy import Scaling
from scipy.integrate import cumulative_trapezoid


@dataclass(frozen=True)
class Reaction:
    """One reaction template instance."""

    nu: tuple[int, ...]  # net stoichiometric coefficients per species
    rate: Monomial  # rate monomial exponents
    label: str


def candidate_reactions(species: list[str]) -> list[Reaction]:
    """All template instances for the given species."""
    n = len(species)
    out: list[Reaction] = []

    def unit(i: int) -> list[int]:
        return [int(k == i) for k in range(n)]

    for x, y in itertools.permutations(range(n), 2):
        nu = [0] * n
        nu[x], nu[y] = -1, 1
        out.append(Reaction(tuple(nu), tuple(unit(x)), f"{species[x]} -> {species[y]} [k*{species[x]}]"))
        r2 = tuple(2 * v for v in unit(x))
        out.append(Reaction(tuple(nu), r2, f"{species[x]} -> {species[y]} [k*{species[x]}^2]"))
        nu2 = [0] * n
        nu2[x], nu2[y] = -2, 1
        out.append(Reaction(tuple(nu2), r2, f"2{species[x]} -> {species[y]} [k*{species[x]}^2]"))
    for x, y in itertools.combinations(range(n), 2):
        for z in range(n):
            if z in (x, y):
                continue
            nu = [0] * n
            nu[x], nu[y], nu[z] = -1, -1, 1
            rate = tuple(int(k in (x, y)) for k in range(n))
            out.append(
                Reaction(tuple(nu), rate, f"{species[x]} + {species[y]} -> {species[z]} [k*{species[x]}*{species[y]}]")
            )
    return out


def network_model(reactions: list[Reaction], ks: np.ndarray, species: list[str]) -> RateModel:
    """ODE model of a network: ``dc/dt = sum_r nu_r * k_r * m_r(c)``."""
    monos: list[Monomial] = []
    for r in reactions:
        if r.rate not in monos:
            monos.append(r.rate)
    N = np.zeros((len(monos), len(species)))
    for r, k in zip(reactions, ks):
        N[monos.index(r.rate)] += k * np.array(r.nu, float)
    return RateModel(list(species), np.array(monos, dtype=int).reshape(-1, len(species)), N)


@dataclass
class NetworkFit:
    reactions: list[Reaction]
    ks: np.ndarray
    fit: FitResult
    ks_ci: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    def describe(self) -> list[str]:
        return [
            f"{r.label}: k = {k:.4g}  (95% CI {lo:.4g} .. {hi:.4g})"
            for r, k, (lo, hi) in zip(self.reactions, self.ks, self.ks_ci)
        ]


@dataclass
class EnumerationResult:
    best: NetworkFit
    ranking: list[dict]

    @property
    def model(self) -> RateModel:
        return self.best.fit.model


def _integral_features(exps: list[Experiment], reactions: list[Reaction], scaling: Scaling, n_sub: int = 20):
    """Per reaction: integral of its rate monomial (scaled units), centred per experiment."""
    monos = np.array([r.rate for r in reactions], dtype=int)
    feats, targets = [], []
    for e in exps:
        ts = (e.t - e.t[0]) / scaling.t
        Xs = e.C / scaling.c
        spl = fit_splines(ts, Xs)
        dense = np.concatenate(
            [np.linspace(ts[k], ts[k + 1], n_sub, endpoint=False) for k in range(len(ts) - 1)] + [ts[-1:]]
        )
        idx = np.arange(len(ts)) * n_sub
        Xd = np.column_stack([s(dense) for s in spl])
        # integrate rates in *physical-concentration* monomials but scaled time
        I = cumulative_trapezoid(eval_monomials(Xd * scaling.c, monos), dense, axis=0, initial=0.0)[idx]
        feats.append(I - I.mean(axis=0))
        targets.append(e.C - e.C.mean(axis=0))
    return np.vstack(feats), np.vstack(targets)


def enumerate_networks(
    exps: list[Experiment],
    max_reactions: int = 2,
    n_refine: int = 8,
    max_nfev: int = 100,
    criterion: str = "bic",
) -> EnumerationResult:
    """Fit all mass-action networks with up to ``max_reactions`` reactions.

    Args:
        exps: training experiments.
        max_reactions: maximum network size (2 keeps the search at ~230
            networks for three species).
        n_refine: networks refitted by simulation-based nonlinear least squares.
        max_nfev: function evaluations per refit.
        criterion: ``"bic"`` (default, consistent model selection) or ``"aicc"``.
    """
    species = exps[0].species
    scaling = Scaling.from_experiments(exps)
    rxns = candidate_reactions(species)
    F, Y = _integral_features(exps, rxns, scaling)  # F: (rows, n_rxn), Y: (rows, n_sp)
    w = 1.0 / scaling.c  # species weights (same as the simulation residuals)

    screened = []
    for size in range(1, max_reactions + 1):
        for combo in itertools.combinations(range(len(rxns)), size):
            # stacked linear problem: for every species i, Y_i = sum_r nu_ir F_r k_r
            A = np.vstack([np.column_stack([rxns[r].nu[i] * F[:, r] for r in combo]) * w[i] for i in range(len(species))])
            b = np.concatenate([Y[:, i] * w[i] for i in range(len(species))])
            if not np.any(A):
                continue
            k_s, rnorm = nnls(A, b)
            if np.any(k_s <= 0):  # a reaction with k = 0 is a smaller network
                continue
            # rank by BIC, not RSS: a larger network always has RSS <= its
            # subsets, so ranking by RSS would crowd out small (true) networks
            screened.append((bic(max(rnorm**2, 1e-300), len(b), size), combo, k_s / scaling.t))
    screened.sort(key=lambda x: x[0])

    fits: list[NetworkFit] = []
    for _, combo, k0 in screened[:n_refine]:
        reactions = [rxns[r] for r in combo]

        def fun(logk: np.ndarray, reactions=reactions) -> np.ndarray:
            return residuals(network_model(reactions, np.exp(logk), species), exps, scaling.c)[0]

        sol = least_squares(fun, np.log(k0), method="trf", max_nfev=max_nfev)
        ks = np.exp(sol.x)
        model = network_model(reactions, ks, species)
        r, ok = residuals(model, exps, scaling.c)
        rss, n, k = float(r @ r), r.size, len(ks)
        dof = max(n - k, 1)
        cov = np.linalg.pinv(sol.jac.T @ sol.jac) * rss / dof
        se_log = np.sqrt(np.clip(np.diag(cov), 0, None))
        q = stats.t.ppf(0.975, dof)
        ci = np.column_stack([ks * np.exp(-q * se_log), ks * np.exp(q * se_log)])  # CI on log scale
        fr = FitResult(model, rss, n, k, aicc(rss, n, k), bic(rss, n, k), ok,
                       [r_.label for r_ in reactions], ks, ks * se_log, ci[:, 0], ci[:, 1])
        fits.append(NetworkFit(reactions, ks, fr, ci))
    fits.sort(key=lambda f: getattr(f.fit, criterion))
    ranking = [
        {
            "network": " ; ".join(r.label for r in f.reactions),
            "k": " ; ".join(f"{k:.4g}" for k in f.ks),
            "aicc": f.fit.aicc,
            "bic": f.fit.bic,
        }
        for f in fits
    ]
    return EnumerationResult(fits[0], ranking)
