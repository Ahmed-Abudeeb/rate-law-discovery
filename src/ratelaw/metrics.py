"""Evaluation metrics: structure recovery, parameter error, prediction error."""

from __future__ import annotations

import numpy as np

from .data import Experiment
from .library import Structure, structure_items
from .model import RateModel


def structure_match(found: Structure, true: Structure) -> bool:
    """Exact recovery: every species has exactly the true numerator & denominator terms."""
    return structure_items(found) == structure_items(true)


def term_scores(found: Structure, true: Structure) -> dict[str, float]:
    """Term-level precision, recall and F1 over (species, num/den, monomial) items."""
    f, t = structure_items(found), structure_items(true)
    tp = len(f & t)
    precision = tp / len(f) if f else 0.0
    recall = tp / len(t) if t else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "n_false_terms": len(f - t), "n_missed_terms": len(t - f)}


def parameter_error(found: RateModel, true: RateModel) -> float:
    """Median relative error of the coefficients, *only* if the structure is exact.

    Coefficients are compared in the common rational representation
    (numerator and denominator entries). Returns ``nan`` for a wrong structure,
    because parameters of different models are not comparable.
    """
    if not structure_match(found.structure(), true.structure()):
        return float("nan")
    cf, ct = found.coefficients(), true.coefficients()
    errs = [abs(cf[k] - v) / abs(v) for k, v in ct.items()]
    return float(np.median(errs))


def prediction_nrmse(model, exps: list[Experiment], scale: np.ndarray | None = None) -> float:
    """Normalised RMSE of simulated vs true trajectories (``inf`` if simulation fails).

    Each species' error is divided by its range in ``exps`` so species with
    small concentrations count equally.
    """
    if scale is None:
        scale = np.max(np.abs(np.concatenate([e.C_true if e.C_true is not None else e.C for e in exps])), axis=0)
        scale = np.where(scale > 0, scale, 1.0)
    sq, n = 0.0, 0
    for e in exps:
        ref = e.C_true if e.C_true is not None else e.C
        sim = model.simulate(e.c0, e.t)
        if sim is None:
            return float("inf")
        sq += float(np.sum(((sim - ref) / scale) ** 2))
        n += ref.size
    return float(np.sqrt(sq / n))
