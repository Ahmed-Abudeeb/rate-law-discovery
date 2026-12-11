"""Candidate-term libraries built from chemically meaningful monomials.

Why monomials (and nothing else)?
    Mass-action kinetics says that the rate of an elementary step is
    ``k * prod_j c_j**nu_j``. Elementary steps are almost always uni- or
    bimolecular, so the polynomial library of total order 1..2 *without a
    constant term* covers every mass-action network of interest:

    * no constant: in a closed batch reactor a rate cannot be non-zero when
      all concentrations are zero (no feed term);
    * order <= 2: termolecular elementary steps are rare and including
      cubic terms roughly doubles the library and the false-positive rate.

    Non-polynomial (saturating) kinetics are handled by a rational extension
    (see :mod:`ratelaw.sindy`), not by adding ad-hoc functions here.

A *structure* is the chemically interpretable sparsity pattern of a model:
for every species, the set of monomials in the numerator of its rate and the
set of monomials in its denominator. This representation is shared by SINDy,
the enumeration baseline and PySR, so all methods are scored identically.
"""

from __future__ import annotations

import itertools
import re
from typing import Iterable

import numpy as np

Monomial = tuple[int, ...]
"""Exponent vector of a monomial, e.g. ``(1, 1, 0)`` is ``A*B`` for species A,B,C."""

Structure = dict[str, tuple[frozenset[Monomial], frozenset[Monomial]]]
"""species -> (numerator monomials, denominator monomials excluding the constant 1)."""


def monomials(n_species: int, max_order: int = 2, min_order: int = 1) -> list[Monomial]:
    """All exponent vectors with ``min_order <= total degree <= max_order``.

    Ordered by degree, then lexicographically (A, B, C, A^2, A*B, ...).
    """
    out: list[Monomial] = []
    for degree in range(min_order, max_order + 1):
        for combo in itertools.combinations_with_replacement(range(n_species), degree):
            exps = [0] * n_species
            for idx in combo:
                exps[idx] += 1
            out.append(tuple(exps))
    return out


def monomial_name(mono: Monomial, species: list[str]) -> str:
    """Human readable name, e.g. ``(2, 0) -> 'A^2'`` and ``(1, 1) -> 'A*B'``."""
    parts = []
    for sp, p in zip(species, mono):
        if p == 1:
            parts.append(sp)
        elif p > 1:
            parts.append(f"{sp}^{p}")
    return "*".join(parts) if parts else "1"


def parse_monomial(name: str, species: list[str]) -> Monomial:
    """Inverse of :func:`monomial_name` (accepts ``^`` or ``**``)."""
    exps = [0] * len(species)
    if name.strip() == "1":
        return tuple(exps)
    for factor in name.replace("**", "^").split("*"):
        factor = factor.strip()
        m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)(?:\^(\d+))?", factor)
        if m is None or m.group(1) not in species:
            raise ValueError(f"Cannot parse factor {factor!r} of monomial {name!r}")
        exps[species.index(m.group(1))] += int(m.group(2) or 1)
    return tuple(exps)


def eval_monomials(C: np.ndarray, monos: np.ndarray) -> np.ndarray:
    """Evaluate monomials on concentration samples.

    Args:
        C: concentrations, shape ``(n_samples, n_species)`` (or ``(n_species,)``).
        monos: integer exponents, shape ``(n_terms, n_species)``.

    Returns:
        Array of shape ``(n_samples, n_terms)`` (or ``(n_terms,)``).
    """
    C = np.asarray(C, dtype=float)
    monos = np.asarray(monos, dtype=int)
    if C.ndim == 1:
        return np.prod(C[None, :] ** monos, axis=1)
    return np.prod(C[:, None, :] ** monos[None, :, :], axis=2)


def structure_items(structure: Structure) -> set[tuple[str, str, Monomial]]:
    """Flatten a structure into a set of ``(species, 'num'|'den', monomial)`` items."""
    items: set[tuple[str, str, Monomial]] = set()
    for sp, (num, den) in structure.items():
        items.update((sp, "num", m) for m in num)
        items.update((sp, "den", m) for m in den)
    return items


def structure_to_str(structure: Structure, species: Iterable[str]) -> str:
    """Compact text form, e.g. ``dA: {A} | dB: {A}/(1+{A})``."""
    species = list(species)
    parts = []
    for sp in species:
        num, den = structure.get(sp, (frozenset(), frozenset()))
        s = "{" + ",".join(sorted(monomial_name(m, species) for m in num)) + "}"
        if den:
            s += "/(1+{" + ",".join(sorted(monomial_name(m, species) for m in den)) + "})"
        parts.append(f"d{sp}: {s}")
    return " | ".join(parts)
