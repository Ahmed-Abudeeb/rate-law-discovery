"""Benchmark reaction systems with known ground truth.

Units throughout: concentration in mol/L, time in min, Ea in kJ/mol, T in K.

Each :class:`ReactionSystem` carries

* the true :class:`~ratelaw.model.RateModel` (used to simulate the data and,
  *only* for scoring, to check the discovered structure),
* the ranges of feed concentrations used to design training experiments, and
* the horizon of an experiment.

Design notes (the choices that make the benchmark meaningful):

* Feeds are randomised *and not stoichiometric*. With ``A0 == B0`` in
  ``A + B -> C`` we would have ``A == B`` at all times and ``k*A*B`` would be
  indistinguishable from ``k*A^2``: no algorithm could recover the structure.
* Some product is sometimes present at t=0 (e.g. B in ``A <=> B``); this is what
  makes the reverse rate constant identifiable from short experiments.
* The Michaelis-Menten feed range spans ``S0`` from ``0.4*Km`` to ``6*Km`` so
  that both the first-order and the zero-order regime are observed; data from
  only one regime cannot identify ``Km``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import ArrheniusRateModel, RateModel


@dataclass
class ReactionSystem:
    """A benchmark system: truth + experimental design ranges."""

    name: str
    description: str
    model: RateModel
    c0_ranges: list[tuple[float, float]]
    t_end: float
    params: dict[str, float] = field(default_factory=dict)

    @property
    def species(self) -> list[str]:
        return self.model.species

    def sample_c0(self, rng: np.random.Generator, n: int, scale: float = 1.0) -> np.ndarray:
        """Draw ``n`` feed compositions uniformly within the (scaled) design ranges."""
        lo = np.array([r[0] for r in self.c0_ranges]) * scale
        hi = np.array([r[1] for r in self.c0_ranges]) * scale
        return rng.uniform(lo, hi, size=(n, len(lo)))

    def sample_c0_extrapolation(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Feeds *outside* the training range: each species in ``[hi, 2*hi]``."""
        hi = np.array([r[1] for r in self.c0_ranges])
        return rng.uniform(hi, 2 * hi, size=(n, len(hi)))


def first_order(k: float = 0.5) -> ReactionSystem:
    m = RateModel.from_terms(["A", "B"], {"A": {"A": -k}, "B": {"A": k}})
    return ReactionSystem("first_order", "A -> B, r = k*A", m, [(0.5, 2.0), (0.0, 0.5)], 8.0, {"k": k})


def second_order(k: float = 0.8) -> ReactionSystem:
    m = RateModel.from_terms(["A", "B"], {"A": {"A^2": -k}, "B": {"A^2": k}})
    return ReactionSystem("second_order", "A -> B, r = k*A^2", m, [(0.5, 2.0), (0.0, 0.5)], 10.0, {"k": k})


def reversible(kf: float = 0.6, kr: float = 0.25) -> ReactionSystem:
    m = RateModel.from_terms(["A", "B"], {"A": {"A": -kf, "B": kr}, "B": {"A": kf, "B": -kr}})
    return ReactionSystem(
        "reversible", "A <=> B, r = kf*A - kr*B", m, [(0.5, 2.0), (0.0, 1.0)], 8.0, {"kf": kf, "kr": kr}
    )


def consecutive(k1: float = 0.8, k2: float = 0.3) -> ReactionSystem:
    m = RateModel.from_terms(
        ["A", "B", "C"], {"A": {"A": -k1}, "B": {"A": k1, "B": -k2}, "C": {"B": k2}}
    )
    return ReactionSystem(
        "consecutive", "A -> B -> C (both 1st order)", m, [(0.5, 2.0), (0.0, 0.5), (0.0, 0.5)], 15.0,
        {"k1": k1, "k2": k2},
    )


def parallel(k1: float = 0.3, k2: float = 0.5) -> ReactionSystem:
    m = RateModel.from_terms(
        ["A", "B", "C"], {"A": {"A": -k1, "A^2": -k2}, "B": {"A": k1}, "C": {"A^2": k2}}
    )
    return ReactionSystem(
        "parallel", "A -> B (r1 = k1*A), A -> C (r2 = k2*A^2)", m,
        [(0.5, 2.5), (0.0, 0.3), (0.0, 0.3)], 10.0, {"k1": k1, "k2": k2},
    )


def bimolecular(k: float = 0.6) -> ReactionSystem:
    m = RateModel.from_terms(
        ["A", "B", "C"], {"A": {"A*B": -k}, "B": {"A*B": -k}, "C": {"A*B": k}}
    )
    return ReactionSystem(
        "bimolecular", "A + B -> C, r = k*A*B", m, [(0.5, 2.0), (0.5, 2.0), (0.0, 0.3)], 10.0, {"k": k}
    )


def michaelis_menten(vmax: float = 0.4, km: float = 0.5) -> ReactionSystem:
    """``S -> P`` with ``r = Vmax*S/(Km + S)`` (= LH single-site surface reaction)."""
    m = RateModel.from_terms(
        ["S", "P"],
        {"S": {"S": -vmax / km}, "P": {"S": vmax / km}},
        {"S": {"S": 1 / km}, "P": {"S": 1 / km}},
    )
    return ReactionSystem(
        "michaelis_menten", "S -> P, r = Vmax*S/(Km+S)", m, [(0.2, 3.0), (0.0, 0.3)], 12.0,
        {"Vmax": vmax, "Km": km},
    )


@dataclass
class ArrheniusSystem:
    """Consecutive ``A -> B -> C`` with Arrhenius rate constants."""

    name: str
    description: str
    model: ArrheniusRateModel
    c0_ranges: list[tuple[float, float]]
    t_end: float
    T_train: list[float]
    T_test: float
    params: dict[str, float] = field(default_factory=dict)

    @property
    def species(self) -> list[str]:
        return self.model.base.species

    def at(self, T: float) -> ReactionSystem:
        return ReactionSystem(f"{self.name}@{T:g}K", self.description, self.model.at(T), self.c0_ranges, self.t_end)


def arrhenius_consecutive(
    k1_ref: float = 0.5, k2_ref: float = 0.15, Ea1: float = 60.0, Ea2: float = 90.0, T_ref: float = 345.0
) -> ArrheniusSystem:
    base = consecutive(k1_ref, k2_ref).model
    # Each N entry inherits the activation energy of the reaction it belongs to.
    Ea_N = np.zeros_like(base.N)
    for t, mono in enumerate(base.monos):
        Ea_N[t] = Ea1 if tuple(mono) == (1, 0, 0) else Ea2
    model = ArrheniusRateModel(base, Ea_N * (base.N != 0), T_ref)
    return ArrheniusSystem(
        "arrhenius", "A -> B -> C with k_i(T) = k_i,ref*exp(-Ea_i/R*(1/T-1/Tref))", model,
        [(0.5, 2.0), (0.0, 0.5), (0.0, 0.5)], 20.0, T_train=[330.0, 340.0, 350.0, 360.0], T_test=370.0,
        params={"k1_ref": k1_ref, "k2_ref": k2_ref, "Ea1": Ea1, "Ea2": Ea2, "T_ref": T_ref},
    )


ISOTHERMAL_SYSTEMS = {
    f.__name__: f
    for f in (first_order, second_order, reversible, consecutive, parallel, bimolecular, michaelis_menten)
}


def get_system(name: str) -> ReactionSystem:
    """Look up an isothermal benchmark system by name."""
    return ISOTHERMAL_SYSTEMS[name]()
