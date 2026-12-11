import numpy as np
import pytest

from ratelaw.data import Experiment, experiments_to_frame, frame_to_experiments
from ratelaw.enumeration import candidate_reactions, network_model
from ratelaw.fitting import aicc, bic
from ratelaw.library import eval_monomials, monomial_name, monomials, parse_monomial
from ratelaw.metrics import parameter_error, prediction_nrmse, structure_match, term_scores
from ratelaw.model import RateModel
from ratelaw.sindy import Scaling, to_physical
from ratelaw.systems import get_system


def test_monomial_library_size_and_names():
    m = monomials(3, 2)
    assert len(m) == 3 + 6
    names = [monomial_name(x, ["A", "B", "C"]) for x in m]
    assert names[:4] == ["A", "B", "C", "A^2"] and "A*B" in names
    for x in m:
        assert parse_monomial(monomial_name(x, ["A", "B", "C"]), ["A", "B", "C"]) == x


def test_eval_monomials():
    C = np.array([[2.0, 3.0]])
    out = eval_monomials(C, np.array([[1, 0], [1, 1], [0, 2]]))
    np.testing.assert_allclose(out, [[2.0, 6.0, 9.0]])


def test_structure_metrics():
    true = get_system("consecutive").model
    assert structure_match(true.structure(), true.structure())
    extra = RateModel.from_terms(
        ["A", "B", "C"], {"A": {"A": -0.8, "A*B": -0.01}, "B": {"A": 0.8, "B": -0.3}, "C": {"B": 0.3}}
    )
    assert not structure_match(extra.structure(), true.structure())
    sc = term_scores(extra.structure(), true.structure())
    assert sc["recall"] == 1.0 and sc["n_false_terms"] == 1 and sc["precision"] == pytest.approx(4 / 5)


def test_parameter_error():
    true = get_system("first_order").model
    found = RateModel.from_terms(["A", "B"], {"A": {"A": -0.55}, "B": {"A": 0.45}})
    assert parameter_error(found, true) == pytest.approx(0.1)
    wrong = RateModel.from_terms(["A", "B"], {"A": {"A^2": -0.5}, "B": {"A^2": 0.5}})
    assert np.isnan(parameter_error(wrong, true))


def test_rational_structure_for_michaelis_menten():
    s = get_system("michaelis_menten").model.structure()
    assert s["S"] == (frozenset({(1, 0)}), frozenset({(1, 0)}))


def test_prediction_nrmse_zero_for_truth():
    s = get_system("reversible")
    t = np.linspace(0, 8, 20)
    y = s.model.simulate(np.array([1.0, 0.2]), t)
    e = Experiment(t, y, np.array([1.0, 0.2]), s.species, C_true=y)
    assert prediction_nrmse(s.model, [e]) < 1e-6


def test_scaling_roundtrip():
    """A model expressed in scaled variables converts back exactly."""
    true = get_system("bimolecular").model
    sc = Scaling(np.array([2.0, 0.5, 4.0]), 10.0)
    monos = np.array(true.monos)
    mono_scale = np.prod(sc.c[None, :] ** monos, axis=1)
    N_s = true.N * sc.t * mono_scale[:, None] / sc.c[None, :]
    back = to_physical(N_s, None, monos, sc, true.species)
    np.testing.assert_allclose(back.N, true.N)


def test_information_criteria_penalise_parameters():
    assert aicc(1.0, 100, 3) > aicc(1.0, 100, 2)
    assert bic(1.0, 100, 3) - bic(1.0, 100, 2) == pytest.approx(np.log(100))


def test_enumeration_templates_and_network():
    rx = candidate_reactions(["A", "B", "C"])
    assert len(rx) == 6 * 3 + 3
    ab = next(r for r in rx if r.label.startswith("A -> B [k*A]"))
    m = network_model([ab], np.array([0.5]), ["A", "B", "C"])
    assert structure_match(m.structure(), get_system("consecutive").model.structure()) is False
    np.testing.assert_allclose(m.rhs(0, np.array([1.0, 0, 0])), [-0.5, 0.5, 0.0])


def test_csv_roundtrip():
    t = np.linspace(0, 1, 5)
    exps = [Experiment(t, np.random.rand(5, 2), np.zeros(2), ["A", "B"], T=350.0) for _ in range(2)]
    back = frame_to_experiments(experiments_to_frame(exps))
    assert len(back) == 2 and back[1].T == 350.0
    np.testing.assert_allclose(back[1].C, exps[1].C)
