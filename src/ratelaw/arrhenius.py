"""Temperature dependence: discover the structure per temperature, then fit Arrhenius.

Workflow (non-isothermal case study)::

    1. discover the rate law independently at each temperature
    2. majority vote on the structure (a structure that changes with T would
       itself be a warning sign: a change of mechanism or a failed discovery)
    3. refit every temperature on the voted structure (NLS + CIs)
    4. two-step estimate: weighted linear regression of ln|k| on (1/T - 1/T_ref)
    5. global estimate: one NLS over *all* temperatures with parameters
       (k_ref, Ea) per coefficient -- the statistically efficient estimator,
       used for prediction (isothermal at an unseen T, and a temperature ramp)

The reference-temperature form ``k = k_ref exp(-Ea/R (1/T - 1/T_ref))`` with
``T_ref`` in the middle of the data decorrelates ``k_ref`` and ``Ea``
(the classic ``A``-``Ea`` compensation problem).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

from .data import Experiment
from .discover import discover_sindy
from .fitting import FitResult, refit
from .library import structure_to_str
from .model import R_GAS, ArrheniusRateModel, RateModel
from .sindy import Scaling


@dataclass
class ArrheniusResult:
    structure: str
    votes: dict[str, int]
    per_T: dict[float, FitResult]
    two_step: list[dict]
    global_model: ArrheniusRateModel
    global_table: list[dict]


def _structure_model(model: RateModel) -> tuple:
    return tuple(sorted((sp, tuple(sorted(n)), tuple(sorted(d))) for sp, (n, d) in model.structure().items()))


def discover_arrhenius(
    exps_by_T: dict[float, list[Experiment]], method: str = "sindy-integral", T_ref: float | None = None
) -> ArrheniusResult:
    """Run the full temperature workflow on isothermal experiments at several temperatures."""
    temps = sorted(exps_by_T)
    if T_ref is None:
        T_ref = float(1.0 / np.mean(1.0 / np.array(temps)))  # centre of the data in 1/T
    found = {T: discover_sindy(exps_by_T[T], method) for T in temps}
    species = next(iter(exps_by_T.values()))[0].species
    keys = {T: _structure_model(r.model) for T, r in found.items()}
    counts = Counter(keys.values())
    voted = counts.most_common(1)[0][0]
    votes = {structure_to_str(found[next(T for T in temps if keys[T] == k)].model.structure(), species): c
             for k, c in counts.items()}
    template = next(found[T].model for T in temps if keys[T] == voted)

    # refit each temperature on the voted structure (warm start from the template)
    per_T: dict[float, FitResult] = {}
    for T in temps:
        start = found[T].model if keys[T] == voted else template
        per_T[T] = refit(start, exps_by_T[T], Scaling.from_experiments(exps_by_T[T]).c)

    # two-step Arrhenius regression, coefficient by coefficient
    names = per_T[temps[0]].param_names
    x = 1.0 / np.array(temps) - 1.0 / T_ref
    two_step = []
    for j, name in enumerate(names):
        k = np.array([per_T[T].values[j] for T in temps])
        se = np.array([per_T[T].stderr[j] for T in temps])
        if np.any(k == 0) or np.any(np.sign(k) != np.sign(k[0])):
            continue
        y = np.log(np.abs(k))
        w = (np.abs(k) / np.maximum(se, 1e-12)) ** 2  # var(ln k) ~ (se/k)^2
        X = np.column_stack([np.ones_like(x), x])
        WX = X * w[:, None]
        cov = np.linalg.inv(X.T @ WX)
        beta = cov @ (WX.T @ y)
        resid = y - X @ beta
        dof = max(len(temps) - 2, 1)
        s2 = max(float(resid @ (w * resid)) / dof, 1.0)  # inflate if scatter exceeds CIs
        cov = cov * s2
        q = stats.t.ppf(0.975, dof)
        Ea, Ea_se = -beta[1] * R_GAS, np.sqrt(cov[1, 1]) * R_GAS
        two_step.append({
            "parameter": name, "k_ref": float(np.sign(k[0]) * np.exp(beta[0])), "Ea_kJ_mol": float(Ea),
            "Ea_ci95_low": float(Ea - q * Ea_se), "Ea_ci95_high": float(Ea + q * Ea_se),
        })

    glob, table = _global_fit(template, exps_by_T, T_ref, two_step)
    return ArrheniusResult(
        structure_to_str(template.structure(), species), votes, per_T, two_step, glob, table
    )


def _global_fit(
    template: RateModel, exps_by_T: dict[float, list[Experiment]], T_ref: float, two_step: list[dict]
) -> tuple[ArrheniusRateModel, list[dict]]:
    """One NLS over all temperatures with (k_ref, Ea) for every non-zero numerator coefficient."""
    all_exps = [e for T in sorted(exps_by_T) for e in exps_by_T[T]]
    scale = Scaling.from_experiments(all_exps).c
    idx = list(zip(*np.nonzero(template.N)))
    Ea0 = {d["parameter"]: d["Ea_kJ_mol"] for d in two_step}
    from .fitting import _param_name

    names = [_param_name(template, "N", a, i) for a, i in idx]
    # initial k_ref from the two-step estimates (fallback: template values)
    kref0 = {d["parameter"]: d["k_ref"] for d in two_step}
    x0 = np.array([kref0.get(n, template.N[a, i]) for n, (a, i) in zip(names, idx)]
                  + [max(Ea0.get(n, 50.0), 1.0) for n in names])
    nk = len(idx)

    def build(x: np.ndarray) -> ArrheniusRateModel:
        N = np.zeros_like(template.N)
        Ea = np.zeros_like(template.N)
        for v, e, (a, i) in zip(x[:nk], x[nk:], idx):
            N[a, i], Ea[a, i] = v, e
        base = RateModel(template.species, template.monos, N, template.D)
        Ea_D = None if template.D is None else np.zeros_like(template.D)
        return ArrheniusRateModel(base, Ea, T_ref, Ea_D)

    def fun(x: np.ndarray) -> np.ndarray:
        m = build(x)
        res = []
        for T in sorted(exps_by_T):
            mt = m.at(T)
            for e in exps_by_T[T]:
                sim = mt.simulate(e.c0, e.t)
                res.append(np.full(e.C.size, 10.0) if sim is None else ((sim - e.C) / scale).ravel())
        return np.concatenate(res)

    sol = least_squares(fun, x0, x_scale=np.maximum(np.abs(x0), 1e-6), max_nfev=400)
    r = sol.fun
    dof = max(r.size - len(sol.x), 1)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * float(r @ r) / dof
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    q = stats.t.ppf(0.975, dof)
    table = []
    for j, n in enumerate(names):
        table.append({
            "parameter": n,
            "k_ref": sol.x[j], "k_ref_ci95": (sol.x[j] - q * se[j], sol.x[j] + q * se[j]),
            "Ea_kJ_mol": sol.x[nk + j], "Ea_ci95": (sol.x[nk + j] - q * se[nk + j], sol.x[nk + j] + q * se[nk + j]),
        })
    return build(sol.x), table
