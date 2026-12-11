"""The common model class: a (possibly rational) polynomial rate law.

Every model in this project -- the ground-truth benchmark systems, the models
found by SINDy, the mass-action networks of the enumeration baseline -- is a
:class:`RateModel`::

    dc_i/dt = ( sum_t N[t, i] * m_t(c) ) / ( 1 + sum_j D[j, i] * c_j )

where ``m_t`` are monomials of the concentrations. With ``D = 0`` this is plain
mass-action kinetics; with a non-zero ``D`` it covers saturating
Michaelis-Menten / Langmuir-Hinshelwood (single-site) kinetics, e.g.
``r = Vmax*S/(Km+S) = (Vmax/Km) S / (1 + S/Km)``.

Using a single representation for truth and discovered models means the
structure-recovery metric compares like with like.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
from scipy.integrate import odeint, solve_ivp

from .library import Monomial, Structure, eval_monomials, monomial_name, parse_monomial

R_GAS = 8.314462618e-3  # kJ / (mol K)


class _SimulationAborted(Exception):
    """Raised inside the RHS to stop hopeless integrations early."""


def _blowup_event(limit: float) -> Callable[[float, np.ndarray], float]:
    def event(t: float, c: np.ndarray) -> float:  # noqa: ARG001
        return limit - float(np.max(np.abs(c)))

    event.terminal = True  # type: ignore[attr-defined]
    return event


@dataclass
class RateModel:
    """Polynomial / rational rate law ``dc/dt = (theta(c) @ N) / (1 + c @ D)``.

    Attributes:
        species: species names, e.g. ``["A", "B"]``.
        monos: integer monomial exponents, shape ``(n_terms, n_species)``.
        N: numerator coefficients, shape ``(n_terms, n_species)``; column ``i``
            is the rate of species ``i``.
        D: denominator coefficients, shape ``(n_species, n_species)``;
            ``D[j, i]`` multiplies ``c_j`` in the denominator of species ``i``.
            ``None`` means no denominator (pure mass action).
    """

    species: list[str]
    monos: np.ndarray
    N: np.ndarray
    D: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.monos = np.asarray(self.monos, dtype=int)
        self.N = np.asarray(self.N, dtype=float)
        if self.D is not None:
            self.D = np.asarray(self.D, dtype=float)
            if not np.any(self.D):
                self.D = None

    # ------------------------------------------------------------------ build
    @classmethod
    def from_terms(
        cls,
        species: list[str],
        num: Mapping[str, Mapping[str, float]],
        den: Mapping[str, Mapping[str, float]] | None = None,
    ) -> "RateModel":
        """Build a model from readable dictionaries.

        Example:
            >>> RateModel.from_terms(["A", "B"], {"A": {"A": -0.5}, "B": {"A": 0.5}})
        """
        names: list[Monomial] = []
        for terms in num.values():
            for name in terms:
                mono = parse_monomial(name, species)
                if mono not in names:
                    names.append(mono)
        names.sort(key=lambda m: (sum(m), [-x for x in m]))
        n = len(species)
        N = np.zeros((len(names), n))
        for sp, terms in num.items():
            for name, val in terms.items():
                N[names.index(parse_monomial(name, species)), species.index(sp)] = val
        D = None
        if den:
            D = np.zeros((n, n))
            for sp, terms in den.items():
                for name, val in terms.items():
                    mono = parse_monomial(name, species)
                    if sum(mono) != 1:
                        raise ValueError("Denominator terms must be linear in one species")
                    D[int(np.argmax(mono)), species.index(sp)] = val
        return cls(list(species), np.array(names, dtype=int).reshape(-1, n), N, D)

    # --------------------------------------------------------------- dynamics
    @property
    def n_species(self) -> int:
        return len(self.species)

    def rhs(self, t: float, c: np.ndarray) -> np.ndarray:  # noqa: ARG002
        """Right-hand side ``dc/dt`` at concentrations ``c`` (shape ``(n_species,)``)."""
        num = eval_monomials(c, self.monos) @ self.N if len(self.monos) else np.zeros(len(c))
        if self.D is None:
            return num
        return num / (1.0 + c @ self.D)

    def rates(self, C: np.ndarray) -> np.ndarray:
        """Vectorised ``dc/dt`` for many samples, shape ``(n_samples, n_species)``."""
        C = np.atleast_2d(C)
        num = eval_monomials(C, self.monos) @ self.N
        if self.D is None:
            return num
        return num / (1.0 + C @ self.D)

    def simulate(
        self,
        c0: np.ndarray,
        t_eval: np.ndarray,
        rtol: float = 1e-7,
        atol: float = 1e-10,
        blowup: float = 1e3,
        max_evals: int = 20_000,
    ) -> np.ndarray | None:
        """Integrate the model from ``c0`` and return concentrations at ``t_eval``.

        Uses LSODA (``scipy.integrate.odeint``: automatic stiff/non-stiff
        switching, ~3x less overhead than ``solve_ivp`` for these tiny systems,
        which matters because model selection runs ~10^4 simulations).

        Returns ``None`` if the integration fails or diverges (common for bad
        candidate models during model selection), so callers can penalise it.
        """
        t_eval = np.asarray(t_eval, dtype=float)
        c0 = np.asarray(c0, dtype=float)
        limit = blowup * max(1.0, float(np.max(np.abs(c0))))
        counter = [0]
        D = self.D
        monos, N = self.monos, self.N

        def guarded_rhs(c: np.ndarray, t: float) -> np.ndarray:  # noqa: ARG001
            # Candidate models produced during model selection can be
            # pathological (denominators crossing zero, stiff blow-ups). A
            # physical rate law has a strictly positive denominator, and a
            # simple batch model never needs >20k RHS calls, so abort early.
            counter[0] += 1
            if counter[0] > max_evals or not np.all(np.abs(c) < limit):
                raise _SimulationAborted
            num = np.prod(c ** monos, axis=1) @ N
            if D is None:
                return num
            den = 1.0 + c @ D
            if np.any(den <= 1e-3):
                raise _SimulationAborted
            return num / den

        try:
            with np.errstate(all="raise"):
                y, info = odeint(
                    guarded_rhs, c0, t_eval, rtol=rtol, atol=atol, mxstep=5000, full_output=True
                )
        except (_SimulationAborted, FloatingPointError, ValueError, ZeroDivisionError):
            return None
        if info["message"] != "Integration successful." or not np.all(np.isfinite(y)):
            return None
        return y

    # --------------------------------------------------------- introspection
    def structure(self, tol: float = 0.0) -> Structure:
        """Sparsity pattern: numerator / denominator monomials of each species."""
        out: Structure = {}
        n = self.n_species
        for i, sp in enumerate(self.species):
            num = frozenset(
                tuple(int(x) for x in self.monos[t]) for t in range(len(self.monos)) if abs(self.N[t, i]) > tol
            )
            den: frozenset[Monomial] = frozenset()
            if self.D is not None:
                den = frozenset(
                    tuple(int(k == j) for k in range(n)) for j in range(n) if abs(self.D[j, i]) > tol
                )
            out[sp] = (num, den)
        return out

    def coefficients(self) -> dict[tuple[str, str, Monomial], float]:
        """All non-zero coefficients keyed like :func:`ratelaw.library.structure_items`."""
        out: dict[tuple[str, str, Monomial], float] = {}
        n = self.n_species
        for i, sp in enumerate(self.species):
            for t in range(len(self.monos)):
                if self.N[t, i] != 0:
                    out[(sp, "num", tuple(int(x) for x in self.monos[t]))] = float(self.N[t, i])
            if self.D is not None:
                for j in range(n):
                    if self.D[j, i] != 0:
                        out[(sp, "den", tuple(int(k == j) for k in range(n)))] = float(self.D[j, i])
        return out

    def n_params(self) -> int:
        return int(np.count_nonzero(self.N) + (0 if self.D is None else np.count_nonzero(self.D)))

    def equations(self, digits: int = 4) -> list[str]:
        """Pretty-printed rate equations, one per species."""
        lines = []
        for i, sp in enumerate(self.species):
            terms = []
            for t in range(len(self.monos)):
                v = self.N[t, i]
                if v != 0:
                    terms.append(f"{v:+.{digits}g}*{monomial_name(tuple(self.monos[t]), self.species)}")
            num = " ".join(terms) if terms else "0"
            den_terms = []
            if self.D is not None:
                for j, spj in enumerate(self.species):
                    if self.D[j, i] != 0:
                        den_terms.append(f"{self.D[j, i]:+.{digits}g}*{spj}")
            if den_terms:
                lines.append(f"d{sp}/dt = ({num}) / (1 {' '.join(den_terms)})")
            else:
                lines.append(f"d{sp}/dt = {num}")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.equations())


@dataclass
class ArrheniusRateModel:
    """A :class:`RateModel` whose every coefficient follows Arrhenius' law.

    ``coef(T) = coef_ref * exp(-Ea/R * (1/T - 1/T_ref))``

    The *reference-temperature* parametrisation (instead of ``A*exp(-Ea/RT)``)
    is deliberate: ``A`` and ``Ea`` are almost perfectly correlated when fitted
    over a narrow temperature window, while ``k_ref`` and ``Ea`` are nearly
    independent when ``T_ref`` is centred in the data, giving well-conditioned
    fits and honest confidence intervals.

    Attributes:
        base: model holding the coefficients at ``T_ref``.
        Ea_N: activation energy (kJ/mol) for each entry of ``base.N``.
        Ea_D: activation energy (kJ/mol) for each entry of ``base.D`` (or ``None``).
        T_ref: reference temperature (K).
    """

    base: RateModel
    Ea_N: np.ndarray
    T_ref: float
    Ea_D: np.ndarray | None = None

    def at(self, T: float) -> RateModel:
        """Isothermal model at temperature ``T``."""
        f = lambda Ea: np.exp(-np.asarray(Ea) / R_GAS * (1.0 / T - 1.0 / self.T_ref))  # noqa: E731
        N = self.base.N * f(self.Ea_N)
        D = None if self.base.D is None else self.base.D * f(self.Ea_D if self.Ea_D is not None else 0.0)
        return RateModel(self.base.species, self.base.monos, N, D)

    def simulate(
        self, c0: np.ndarray, t_eval: np.ndarray, T: float | Callable[[float], float]
    ) -> np.ndarray | None:
        """Simulate isothermally (``T`` a float) or non-isothermally (``T(t)``)."""
        if not callable(T):
            return self.at(float(T)).simulate(c0, t_eval)
        T_fun = T

        def rhs(t: float, c: np.ndarray) -> np.ndarray:
            return self.at(T_fun(t)).rhs(t, c)

        sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), c0, t_eval=t_eval, method="LSODA", rtol=1e-7, atol=1e-10)
        return sol.y.T if sol.status == 0 else None
