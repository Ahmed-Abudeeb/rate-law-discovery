"""Integration tests: discovery recovers easy cases; conservation & fitting helpers behave."""

import numpy as np
import pytest

from ratelaw.conservation import detect_invariants, von_neumann_ratio
from ratelaw.data import DATA_LEVELS, make_dataset
from ratelaw.discover import discover_sindy
from ratelaw.enumeration import enumerate_networks
from ratelaw.fitting import effective_params, refit
from ratelaw.metrics import structure_match
from ratelaw.realdata import load_4nip
from ratelaw.sindy import Scaling
from ratelaw.systems import get_system


@pytest.mark.parametrize("name", ["first_order", "reversible"])
def test_sindy_recovers_simple_systems_at_low_noise(name):
    s = get_system(name)
    exps = make_dataset(s, DATA_LEVELS["medium"], 0.01, seed=0)
    res = discover_sindy(exps, "sindy-integral")
    assert structure_match(res.model.structure(), s.model.structure())
    assert np.all(res.fit.ci_low <= res.fit.values) and np.all(res.fit.values <= res.fit.ci_high)


def test_ci_coverage_first_order():
    """95% Wald intervals should cover the true k in roughly 95% of replicates."""
    s = get_system("first_order")
    k = s.params["k"]
    hits = 0
    for seed in range(40):
        exps = make_dataset(s, DATA_LEVELS["medium"], 0.05, seed=seed)
        fit = refit(s.model, exps, Scaling.from_experiments(exps).c)
        i = fit.param_names.index("dA: A")
        hits += fit.ci_low[i] <= -k <= fit.ci_high[i]
    assert hits / 40 >= 0.85


def test_enumeration_finds_consecutive_network():
    s = get_system("consecutive")
    exps = make_dataset(s, DATA_LEVELS["medium"], 0.02, seed=0)
    res = enumerate_networks(exps)
    assert structure_match(res.model.structure(), s.model.structure())
    assert all(r.label.split(" [")[0] in ("A -> B", "B -> C") for r in res.best.reactions)


def test_conservation_detection():
    s = get_system("bimolecular")
    inv = detect_invariants(make_dataset(s, DATA_LEVELS["rich"], 0.01, seed=0))
    # A + C and B + C (or an equivalent basis) span the true invariant space
    W_true = np.array([[1.0, 0, 1], [0, 1, 1]])
    assert inv.k == 2
    assert np.linalg.matrix_rank(np.vstack([inv.W, W_true])) == 2


def test_von_neumann_ratio_separates_constant_from_trend():
    rng = np.random.default_rng(0)
    const = [rng.normal(size=30)]
    trend = [np.linspace(0, 5, 30) + 0.1 * rng.normal(size=30)]
    assert von_neumann_ratio(const) > 0.6 and von_neumann_ratio(trend) < 0.2


def test_unbalanceable_terms_are_dropped():
    from ratelaw.fitting import drop_unbalanceable
    from ratelaw.model import RateModel

    m = RateModel.from_terms(["A", "B"], {"A": {"A": -0.5, "B^2": 0.01}, "B": {"A": 0.5}})
    out = drop_unbalanceable(m, np.array([[1.0, 1.0]]))
    assert structure_match(out.structure(), get_system("first_order").model.structure())


def test_effective_params_under_balance():
    W = np.array([[1.0, 1.0]])
    assert effective_params(get_system("reversible").model, W) == 2  # kf, kr
    assert effective_params(get_system("michaelis_menten").model, W) == 2  # Vmax, Km


def test_real_data_loader_uses_minutes():
    curves = load_4nip("A")
    e = next(iter(curves.values()))
    assert e.t[-1] == 30.0 and e.C.shape == (8, 1) and e.c0[0] == 1.0
