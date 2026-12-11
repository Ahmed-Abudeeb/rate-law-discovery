"""High-level discovery pipeline: data -> sparse candidates -> AICc -> NLS refit.

The pipeline never sees the true model. All decisions (which terms, mass-action
vs rational library) are taken by information criteria::

    1. scale the data (c/c_max, t/t_max) and build the regression problem
       (derivative or integral form) with the *rational* library, which
       contains the mass-action library as a subset
    2. per species equation, candidate supports =
           all subsets of up to ``max_terms`` library columns (best-subset)
         + every support on the PySINDy STLSQ threshold path
       pre-filtered by AICc of the least-squares regression residual
    3. the ``n_prefilter`` best supports per equation are refitted by
       *decoupled* simulation (that species integrated, the others replaced
       by their smoothed profiles) and re-ranked by an information criterion
       (IC; BIC by default)
    4. combine the ``top_per_eq`` best supports of every equation, simulate
       each combination from the known feeds and rank by simulation IC
    5. refit the ``n_refit`` best by nonlinear least squares (ODE simulation)
       and keep the lowest IC
    6. swap search: for each equation, substitute each of its candidate
       supports, refit the *coupled* model, keep improvements
    7. backward pruning (delete a term, NLS refit, keep if the IC improves);
       report the model with parameter confidence intervals

Design notes
    * Along a single decay curve the monomials ``A``, ``A^2``, ``A*B`` ... are
      strongly collinear, so a single STLSQ threshold rarely isolates the true
      terms in every equation at once. Exhaustive best-subset search over a
      small chemical library is cheap (~10^3 tiny least-squares problems per
      equation) and has no threshold to tune; STLSQ supplies larger supports.
    * In the regression form the species equations are independent, so they
      can be selected one at a time; coupling (and the effect of errors in
      one equation on the others) is checked afterwards by simulation.
    * The regression residual is a poor basis for AICc: rows of the integral
      form are cumulative (strongly autocorrelated) and smoothed derivatives
      are correlated too, so the effective sample size is far below the row
      count and AICc over-fits. The regression only *pre-filters*; supports
      are ranked by decoupled simulation, whose residuals are ~independent
      measurement errors.
    * The decoupled ranking is itself biased (the smoothed profiles of the
      other species are errors-in-variables), so it only *proposes*; the
      final choice, by swap search and pruning, is judged by the fully
      coupled simulation fit, which uses no smoothing at all.
    * Regression coefficients are biased by derivative / integral errors, so
      every reported parameter comes from the coupled NLS fit.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .conservation import Invariants, detect_invariants
from .data import Experiment
from scipy.optimize import least_squares

from .derivatives import fit_splines
from .fitting import FitResult, aicc, bic, evaluate, refit
from .library import eval_monomials, structure_to_str
from .model import RateModel
from .sindy import Scaling, build_problem, threshold_path, to_physical

SINDY_METHODS: dict[str, tuple[str, str]] = {
    "sindy-fd": ("derivative", "fd"),
    "sindy-sg": ("derivative", "sg"),
    "sindy-spline": ("derivative", "spline"),
    "sindy-integral": ("integral", "spline"),
}


@dataclass
class DiscoveryResult:
    """Selected model, its refit statistics and the ranked candidate list."""

    model: RateModel
    fit: FitResult
    method: str
    candidates: list[dict] = field(default_factory=list)
    invariants: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"method: {self.method}"]
        if self.invariants:
            lines.append("imposed conservation laws: " + "; ".join(self.invariants))
        lines += self.model.equations()
        lines.append(f"BIC = {self.fit.bic:.2f}, AICc = {self.fit.aicc:.2f}, scaled RSS = {self.fit.rss:.4g}, n_params = {self.fit.k}")
        for row in self.fit.table():
            lines.append(
                f"  {row['parameter']:<14s} {row['value']:+.4g}  "
                f"(95% CI {row['ci95_low']:+.4g} .. {row['ci95_high']:+.4g})"
            )
        return "\n".join(lines)


def _structure_key(m: RateModel) -> tuple:
    return tuple(sorted((sp, tuple(sorted(n)), tuple(sorted(d))) for sp, (n, d) in m.structure().items()))


@dataclass
class _EqCandidate:
    mask: np.ndarray
    coef: np.ndarray
    aicc: float


def equation_candidates(
    Theta: np.ndarray,
    y: np.ndarray,
    stlsq_masks: list[np.ndarray],
    max_terms: int = 4,
    top: int = 3,
    n_offset: int = 0,
    n_mono: int | None = None,
) -> list[_EqCandidate]:
    """Rank supports for one species equation by regression AICc.

    Args:
        Theta: regression matrix (rows x library columns).
        y: target (derivative or integrated concentration).
        stlsq_masks: extra supports from the STLSQ path.
        max_terms: exhaustive search over all supports with up to this many terms.
        top: number of supports returned *per support size*.
        n_offset: extra parameters per model (profiled intercepts of the integral form).
        n_mono: number of numerator (monomial) columns; the remaining columns
            are denominator coefficients ``a_ij``.

    Physical constraints on rational (denominator) candidates:
        * ``a_ij >= 0`` -- they are adsorption / binding constants, so the
          denominator ``1 + sum a_ij c_j`` is >= 1. Without this, conservation
          laws (e.g. ``A + C = const`` in ``A + B -> C``) admit the degenerate
          exact solution ``1 + sum a_ij c_j = 0`` with a zero numerator.
        * at least one numerator term.
    """
    if n_mono is None:
        n_mono = Theta.shape[1]
    p = Theta.shape[1]
    n = len(y)
    masks = {}
    for size in range(1, min(max_terms, p) + 1):
        for combo in itertools.combinations(range(p), size):
            m = np.zeros(p, bool)
            m[list(combo)] = True
            masks[m.tobytes()] = m
    for m in stlsq_masks:
        if m.any():
            masks[m.tobytes()] = m.copy()
    out = []
    for m in masks.values():
        if not m[:n_mono].any():
            continue
        A = Theta[:, m]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if np.any(coef[np.flatnonzero(m) >= n_mono] < 0):
            continue
        r = y - A @ coef
        full = np.zeros(p)
        full[m] = coef
        out.append(_EqCandidate(m, full, aicc(float(r @ r), n, int(m.sum()) + n_offset)))
    # Stratify by support size: the regression AICc over-fits (correlated rows),
    # so a plain top-k list fills up with large supersets of the true support.
    out.sort(key=lambda c: c.aicc)
    picked: list[_EqCandidate] = []
    for size in sorted({int(c.mask.sum()) for c in out}):
        picked += [c for c in out if int(c.mask.sum()) == size][:top]
    return picked


def _without(model: RateModel, kind: str, a: int, i: int) -> RateModel:
    N = model.N.copy()
    D = None if model.D is None else model.D.copy()
    if kind == "N":
        N[a, i] = 0.0
    else:
        D[a, i] = 0.0  # type: ignore[index]
    return RateModel(model.species, model.monos, N, D)


def prune(
    start: FitResult,
    exps: list[Experiment],
    scale: np.ndarray,
    criterion: str = "bic",
    max_steps: int = 20,
    inv: Invariants | None = None,
    tie: float = 0.5,
) -> FitResult:
    """Backward elimination with full NLS refits (warm-started), guided by ``criterion``.

    Each step tries deleting every active coefficient (of the independent
    species, if conservation laws are imposed), refits the reduced model by
    simulation and keeps the best deletion if it lowers the criterion.
    """
    W = _balance(inv)
    current = start
    for _ in range(max_steps):
        m = current.model
        slots = [("N", a, i) for a, i in zip(*np.nonzero(m.N))]
        if m.D is not None:
            slots += [("D", a, i) for a, i in zip(*np.nonzero(m.D))]
        if len(slots) <= 1:
            break
        trials = []
        for slot in slots:
            reduced = _without(m, *slot)
            if any(not reduced.N[:, i].any() and m.N[:, i].any() for i in range(m.n_species)):
                continue  # never delete the last rate term of a reacting species
            trials.append(refit(reduced, exps, scale, max_nfev=50, balance=W))
        if not trials:
            break
        best = min(trials, key=lambda f: getattr(f, criterion))
        # Occam tie-break: accept a deletion that worsens the criterion by
        # less than ``tie`` (0.5 units: "not worth more than a bare mention"
        # on the Kass & Raftery BIC scale). Under a conservation hypothesis a
        # term forced to ~0 by the balance costs no effective parameter, so
        # its deletion is an exact tie up to optimiser noise.
        if getattr(best, criterion) <= getattr(current, criterion) + tie:
            current = best
        else:
            break
    if current is not start:  # polish the final parameters and CIs
        current = refit(current.model, exps, scale, balance=W)
    return current


def _balance(inv: Invariants | None) -> np.ndarray | None:
    return None if inv is None or inv.k == 0 else inv.W


def swap_search(
    start: FitResult,
    per_eq: list[tuple[int, list[tuple[float, np.ndarray, np.ndarray]]]],
    exps: list[Experiment],
    scale: np.ndarray,
    criterion: str = "bic",
    n_screen: int = 3,
    n_pair: int = 4,
    max_sweeps: int = 3,
    inv: Invariants | None = None,
) -> FitResult:
    """Local search over per-equation candidate supports, judged by coupled NLS.

    Moves:
        * single swaps -- replace the support of one equation by any of its
          candidates;
        * pair swaps -- replace two equations at once by any combination of
          their ``n_pair`` best candidates. Needed because a wrong term in one
          equation is often *compensated* by a wrong term in another (e.g.
          ``dA ~ A*B`` with a matching error in ``dB``), so no single swap
          improves the fit.

    Every move is first *screened* by one coupled simulation (decoupled-fit
    coefficients, no refit); the ``n_screen`` most promising moves are
    refitted by coupled NLS and the best is kept if it lowers the criterion.
    """
    W = _balance(inv)
    current = start

    def substitute(m: RateModel, cols: list[tuple[int, np.ndarray, np.ndarray]]) -> RateModel:
        N = m.N.copy()
        D = np.zeros((m.n_species, m.n_species)) if m.D is None else m.D.copy()
        for i, n_col, d_col in cols:
            N[:, i] = n_col
            D[:, i] = d_col
        return RateModel(m.species, m.monos, N, D)

    def key_of(m: RateModel, i: int) -> tuple:
        Dm = np.zeros((m.n_species, m.n_species)) if m.D is None else m.D
        return (tuple(m.N[:, i] != 0), tuple(Dm[:, i] != 0))

    def try_moves(moves: list[list[tuple[int, np.ndarray, np.ndarray]]]) -> bool:
        nonlocal current
        m = current.model
        screened = [evaluate(substitute(m, mv), exps, scale) for mv in moves]
        screened.sort(key=lambda f: getattr(f, criterion))
        improved = False
        for f in screened[:n_screen]:
            trial = refit(f.model, exps, scale, max_nfev=60, balance=W)
            if getattr(trial, criterion) < getattr(current, criterion) - 1e-9:
                current, improved = trial, True
        return improved

    for _ in range(max_sweeps):
        changed = False
        for i, cands in per_eq:
            k = key_of(current.model, i)
            moves = [[(i, n, d)] for _, n, d in cands if (tuple(n != 0), tuple(d != 0)) != k]
            changed |= bool(moves) and try_moves(moves)
        if not changed and len(per_eq) > 1:
            for (i, ci), (j, cj) in itertools.combinations(per_eq, 2):
                ki, kj = key_of(current.model, i), key_of(current.model, j)
                moves = [
                    [(i, ni, di), (j, nj, dj)]
                    for _, ni, di in ci[:n_pair]
                    for _, nj, dj in cj[:n_pair]
                    if (tuple(ni != 0), tuple(di != 0)) != ki and (tuple(nj != 0), tuple(dj != 0)) != kj
                ]
                changed |= bool(moves) and try_moves(moves)
        if not changed:
            break
    return current


class _Decoupled:
    """Decoupled simulation of one species at a time.

    Species ``i`` is integrated with every *other* species replaced by its
    smoothing spline, and compared with the raw data of species ``i``. The
    residuals are then (approximately) independent measurement errors, so the
    information criterion is well specified -- unlike the regression residual
    of the integral form, whose rows are cumulative and strongly autocorrelated.

    Speed trick: with the other species known, every monomial factors as
    ``c_i**p * g(t)``, so the rate is a small polynomial in ``c_i`` whose
    time-dependent coefficients are precomputed on a grid (vectorised). The
    scalar ODE is then integrated with fixed-step RK4 in plain floats.
    """

    def __init__(self, exps: list[Experiment], scaling: Scaling, n_sub: int = 12):
        self.exps = exps
        self.scaling = scaling
        self.grids = []
        for e in exps:
            spl = fit_splines(e.t, e.C)
            pieces = [np.linspace(e.t[k], e.t[k + 1], 2 * n_sub + 1)[:-1] for k in range(len(e.t) - 1)]
            g = np.concatenate(pieces + [e.t[-1:]])
            Cg = np.column_stack([s_(g) for s_ in spl])
            self.grids.append((g, Cg, np.arange(len(e.t)) * 2 * n_sub))

    def _simulate_one(
        self, e: Experiment, g: np.ndarray, Cg: np.ndarray, idx: np.ndarray, i: int,
        monos: np.ndarray, n_col: np.ndarray, d_col: np.ndarray,
    ) -> np.ndarray | None:
        p_i = monos[:, i]
        other = monos.copy()
        other[:, i] = 0
        Mo = eval_monomials(Cg, other) * n_col[None, :]  # (grid, terms)
        P = int(p_i.max()) if len(p_i) else 0
        coef = [Mo[:, p_i == p].sum(axis=1).tolist() for p in range(P + 1)]
        d0 = (1.0 + Cg @ d_col - Cg[:, i] * d_col[i]).tolist()
        d1 = float(d_col[i])
        limit = 1e3 * max(1.0, float(np.max(np.abs(e.C))))

        def f(j: int, y: float) -> float:
            num = 0.0
            for p in range(P, -1, -1):
                num = num * y + coef[p][j]
            den = d0[j] + d1 * y
            if den <= 1e-3:
                raise FloatingPointError
            return num / den

        y = float(e.c0[i])
        out = [y]
        gl = g.tolist()
        try:
            for s_ in range(0, len(gl) - 1, 2):
                h = gl[s_ + 2] - gl[s_]
                k1 = f(s_, y)
                k2 = f(s_ + 1, y + 0.5 * h * k1)
                k3 = f(s_ + 1, y + 0.5 * h * k2)
                k4 = f(s_ + 2, y + h * k3)
                y += h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
                if not abs(y) < limit:
                    return None
                out.append(y)
        except (FloatingPointError, OverflowError, ZeroDivisionError):
            return None
        return np.asarray(out)[idx // 2]

    def residuals(self, i: int, monos: np.ndarray, n_col: np.ndarray, d_col: np.ndarray) -> np.ndarray:
        out = []
        for e, (g, Cg, idx) in zip(self.exps, self.grids):
            y = self._simulate_one(e, g, Cg, idx, i, monos, n_col, d_col)
            if y is None:
                out.append(np.full(len(e.t), 10.0))
            else:
                out.append((y - e.C[:, i]) / self.scaling.c[i])
        return np.concatenate(out)

    def fit(
        self, i: int, monos: np.ndarray, n_col: np.ndarray, d_col: np.ndarray, criterion: str = "bic"
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """NLS refit of the active coefficients of equation ``i``; returns (score, N_i, D_i)."""
        n_act = np.flatnonzero(n_col)
        d_act = np.flatnonzero(d_col)
        x0 = np.concatenate([n_col[n_act], d_col[d_act]])

        def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            nc = np.zeros_like(n_col)
            dc = np.zeros_like(d_col)
            nc[n_act] = x[: len(n_act)]
            dc[d_act] = x[len(n_act):]
            return nc, dc

        fun = lambda x: self.residuals(i, monos, *unpack(x))  # noqa: E731
        lb = np.concatenate([np.full(len(n_act), -np.inf), np.zeros(len(d_act))])  # a_ij >= 0
        x0 = np.maximum(x0, lb + 1e-12)
        try:
            sol = least_squares(fun, x0, x_scale=np.maximum(np.abs(x0), 1e-8), bounds=(lb, np.inf), max_nfev=30)
            x = sol.x
        except (ValueError, np.linalg.LinAlgError):
            x = x0
        r = fun(x)
        ic = bic if criterion == "bic" else aicc
        return ic(float(r @ r), r.size, len(x)), *unpack(x)


def discover_sindy(
    exps: list[Experiment],
    method: str = "sindy-integral",
    rational: bool | Literal["auto"] = "auto",
    thresholds: np.ndarray | None = None,
    max_terms: int = 4,
    n_prefilter: int = 4,
    top_per_eq: int = 3,
    n_refit: int = 3,
    do_prune: bool = True,
    criterion: Literal["bic", "aicc"] = "bic",
    max_order: int = 2,
    conservation: Literal["auto", "off"] = "auto",
) -> DiscoveryResult:
    """Discover a rate law from experiments with SINDy-style sparse regression + BIC.

    Args:
        exps: training experiments (same species in every experiment).
        method: one of :data:`SINDY_METHODS`.
        rational: ``False`` = mass-action library only; ``"auto"``/``True`` =
            rational library (a superset: the algorithm is not told whether
            the kinetics saturate, AICc decides).
        thresholds: STLSQ thresholds in scaled units (default ``logspace(-3, 1.3, 40)``).
        max_terms: exhaustive best-subset search up to this many terms per equation.
        n_prefilter: supports per equation *and per support size* passed from
            the regression ranking to the decoupled-simulation ranking.
        top_per_eq: best decoupled supports per equation combined exhaustively
            for the initial joint model (all are screened in the swap search).
        n_refit: joint candidates refitted by nonlinear least squares.
        do_prune: backward-prune the winner with NLS refits (removes terms
            that only compensate errors in the smoothed profiles).
        max_order: maximum order of the mass-action monomials.
        criterion: information criterion for the simulation-based stages.
            BIC (default) is *consistent* -- it recovers the true structure
            with probability -> 1 as data grow -- which is the goal here;
            AICc optimises prediction and admits each irrelevant term with
            ~16% probability (P(chi2_1 > 2)) versus ~3% for BIC at n ~ 100.
        conservation: ``"auto"`` detects conservation laws in the data
            (:mod:`ratelaw.conservation`) and treats them as hypotheses: the
            search runs with and without them (imposed as soft mass-balance
            constraints) and the criterion decides, so a falsely detected
            invariant is rejected by the fit. ``"off"`` disables this (pure
            data-driven SINDy).
    """
    form, diff = SINDY_METHODS[method]
    if conservation == "off":
        hypotheses: list[Invariants | None] = [None]
    else:
        detected = detect_invariants(exps)
        hypotheses = [None]
        if detected.k:
            hypotheses.append(detected)
            if detected.k > 1:  # also test the single most convincing invariant
                hypotheses.append(_single(detected))
    per_eq, monos, scaling = _propose(
        exps, form, diff, rational, thresholds, max_terms, n_prefilter, criterion, max_order
    )
    results = [
        _discover_core(exps, method, per_eq, monos, scaling, top_per_eq, n_refit, do_prune, criterion, inv)
        for inv in hypotheses
    ]
    best = min(results, key=lambda r: getattr(r.fit, criterion))
    for r in results:
        best.candidates.append(
            {"hypothesis": "; ".join(r.invariants) or "no conservation law",
             "structure": structure_to_str(r.model.structure(), exps[0].species),
             "bic": r.fit.bic, "aicc": r.fit.aicc}
        )
    return best


def _single(inv: Invariants) -> Invariants:
    w = inv.W[:1]
    dep = [inv.dependent[0]]
    return Invariants(w, dep, [j for j in range(w.shape[1]) if j not in dep])


def _propose(
    exps: list[Experiment], form: str, diff: str, rational, thresholds, max_terms: int,
    n_prefilter: int, criterion: str, max_order: int,
):
    """Stages (a)-(b): per-equation candidate supports with decoupled-fit coefficients.

    Independent of any conservation hypothesis, so computed once per dataset.
    """
    species = exps[0].species
    n_sp = len(species)
    scaling = Scaling.from_experiments(exps)
    lib = rational in ("auto", True)
    problem = build_problem(exps, scaling, form=form, diff=diff, rational=lib, max_order=max_order)

    # (a) per equation: best-subset + STLSQ supports ranked by regression AICc (cheap pre-filter)
    path = threshold_path(problem, thresholds)
    n_mono = len(problem.monos)
    offset = len(exps) if form == "integral" else 0
    dec = _Decoupled(exps, scaling)
    per_eq: list[tuple[int, list[tuple[float, np.ndarray, np.ndarray]]]] = []
    for i in range(n_sp):
        stlsq_masks = []
        for _, N_s, D_s in path:
            c = N_s[:, i] if D_s is None else np.concatenate([N_s[:, i], D_s[:, i]])
            stlsq_masks.append(c != 0)
        cands = equation_candidates(
            problem.Theta[i], problem.y[i], stlsq_masks, max_terms, n_prefilter, offset, n_mono
        )
        # (b) decoupled NLS refit of the pre-filtered supports -> well-specified IC
        scored = []
        for c in cands:
            N_s = np.zeros((n_mono, n_sp))
            N_s[:, i] = c.coef[:n_mono]
            D_s = None
            if lib:
                D_s = np.zeros((n_sp, n_sp))
                D_s[:, i] = c.coef[n_mono:]
            m = to_physical(N_s, D_s, problem.monos, scaling, species)
            d_col = np.zeros(n_sp) if m.D is None else m.D[:, i]
            scored.append(dec.fit(i, problem.monos, m.N[:, i], d_col, criterion))
        scored.sort(key=lambda x: x[0])
        per_eq.append((i, scored))
    return per_eq, problem.monos, scaling


def _discover_core(
    exps: list[Experiment], method: str, per_eq, monos: np.ndarray, scaling: Scaling,
    top_per_eq: int, n_refit: int, do_prune: bool, criterion: str, inv: Invariants | None,
) -> DiscoveryResult:
    """Stages (c)-(e) under a fixed conservation-law hypothesis ``inv``.

    The hypothesis enters every coupled NLS fit as a soft mass-balance
    constraint ``W . rate(c) = 0`` (see :func:`ratelaw.fitting.refit`), so a
    term that appears in only one species cannot be balanced and is driven
    to zero -- and then removed by pruning.
    """
    species = exps[0].species
    n_sp = len(species)
    n_mono = len(monos)
    W = _balance(inv)
    # (c) joint combinations (decoupled coefficients) -> full simulation IC
    combos = list(itertools.product(*[c[:top_per_eq] for _, c in per_eq]))
    joint: list[FitResult] = []
    for combo in combos:
        N = np.zeros((n_mono, n_sp))
        D = np.zeros((n_sp, n_sp))
        for (i, _), c in zip(per_eq, combo):
            N[:, i] = c[1]
            D[:, i] = c[2]
        model = RateModel(list(species), monos.copy(), N, D)
        joint.append(evaluate(model, exps, scaling.c))
    joint.sort(key=lambda f: getattr(f, criterion))
    refits = sorted(
        (refit(f.model, exps, scaling.c, balance=W) for f in joint[:n_refit]),
        key=lambda f: getattr(f, criterion),
    )
    best = refits[0]

    # (d) coordinate-wise swaps judged by the *coupled* NLS fit: the decoupled
    #     ranking is biased by spline smoothing, so every per-equation
    #     alternative gets a chance against the full model
    best = swap_search(best, per_eq, exps, scaling.c, criterion, inv=inv)
    # (e) backward pruning
    if do_prune:
        best = prune(best, exps, scaling.c, criterion, inv=inv)
    refits.append(best)

    table = [
        {
            "structure": structure_to_str(f.model.structure(), species),
            "rational": f.model.D is not None,
            "n_params": f.k,
            "aicc": f.aicc,
            "bic": f.bic,
        }
        for f in refits
    ]
    invs = [] if inv is None else inv.describe(species)
    return DiscoveryResult(best.model, best, method, table, invs)
