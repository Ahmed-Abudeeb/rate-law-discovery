"""The simulator is validated against closed-form solutions of classic kinetics."""

import numpy as np
import pytest
from scipy.special import lambertw

from ratelaw.data import DATA_LEVELS, make_dataset
from ratelaw.model import R_GAS, RateModel
from ratelaw.systems import ISOTHERMAL_SYSTEMS, arrhenius_consecutive, get_system

T = np.linspace(0.0, 10.0, 41)


def test_first_order_analytic():
    s = get_system("first_order")
    k = s.params["k"]
    y = s.model.simulate(np.array([1.5, 0.2]), T)
    np.testing.assert_allclose(y[:, 0], 1.5 * np.exp(-k * T), rtol=1e-5)


def test_second_order_analytic():
    s = get_system("second_order")
    k = s.params["k"]
    y = s.model.simulate(np.array([2.0, 0.0]), T)
    np.testing.assert_allclose(y[:, 0], 2.0 / (1 + k * 2.0 * T), rtol=1e-5)


def test_reversible_analytic():
    s = get_system("reversible")
    kf, kr = s.params["kf"], s.params["kr"]
    a0, b0 = 1.2, 0.4
    a_eq = kr * (a0 + b0) / (kf + kr)
    y = s.model.simulate(np.array([a0, b0]), T)
    np.testing.assert_allclose(y[:, 0], a_eq + (a0 - a_eq) * np.exp(-(kf + kr) * T), rtol=1e-5)


def test_consecutive_bateman():
    s = get_system("consecutive")
    k1, k2 = s.params["k1"], s.params["k2"]
    a0, b0 = 1.0, 0.3
    y = s.model.simulate(np.array([a0, b0, 0.0]), T)
    b = a0 * k1 / (k2 - k1) * (np.exp(-k1 * T) - np.exp(-k2 * T)) + b0 * np.exp(-k2 * T)
    np.testing.assert_allclose(y[:, 1], b, rtol=1e-5, atol=1e-9)


def test_bimolecular_integrated_rate_law():
    s = get_system("bimolecular")
    k = s.params["k"]
    a0, b0 = 1.5, 0.8
    y = s.model.simulate(np.array([a0, b0, 0.0]), T)
    lhs = np.log(b0 * y[:, 0] / (a0 * y[:, 1]))
    np.testing.assert_allclose(lhs, (a0 - b0) * k * T, rtol=1e-4, atol=1e-6)


def test_michaelis_menten_lambert_w():
    s = get_system("michaelis_menten")
    vmax, km = s.params["Vmax"], s.params["Km"]
    s0 = 2.0
    y = s.model.simulate(np.array([s0, 0.0]), T)
    exact = km * lambertw(s0 / km * np.exp((s0 - vmax * T) / km)).real
    np.testing.assert_allclose(y[:, 0], exact, rtol=1e-5)


@pytest.mark.parametrize("name", list(ISOTHERMAL_SYSTEMS))
def test_mass_balance(name):
    """Total moles are conserved for all systems whose stoichiometry is 1:1."""
    s = get_system(name)
    c0 = np.array([r[1] for r in s.c0_ranges])
    y = s.model.simulate(c0, T)
    total = y.sum(axis=1)
    if name == "bimolecular":  # A + B -> C loses one mole per event: A + C is conserved
        total = y[:, 0] + y[:, 2]
    np.testing.assert_allclose(total, total[0], rtol=1e-6)


def test_arrhenius_reference_and_ratio():
    a = arrhenius_consecutive()
    np.testing.assert_allclose(a.model.at(a.model.T_ref).N, a.model.base.N)
    T1, T2 = 330.0, 360.0
    ratio = a.model.at(T2).N[0, 0] / a.model.at(T1).N[0, 0]
    expected = np.exp(-a.params["Ea1"] / R_GAS * (1 / T2 - 1 / T1))
    assert ratio == pytest.approx(expected, rel=1e-10)


def test_nonisothermal_ramp_brackets_isothermal():
    a = arrhenius_consecutive()
    t = np.linspace(0, 20, 21)
    c0 = np.array([1.0, 0.0, 0.0])
    cold = a.model.simulate(c0, t, 330.0)
    hot = a.model.simulate(c0, t, 360.0)
    ramp = a.model.simulate(c0, t, lambda tt: 330.0 + 1.5 * tt)
    assert np.all(ramp[1:, 0] <= cold[1:, 0] + 1e-9) and np.all(ramp[1:, 0] >= hot[1:, 0] - 1e-9)


def test_diverging_candidate_returns_none():
    m = RateModel.from_terms(["A"], {"A": {"A^2": 1.0}})  # finite-time blow-up
    assert m.simulate(np.array([1.0]), np.linspace(0, 5, 10)) is None


def test_noise_level_and_reproducibility():
    s = get_system("first_order")
    d1 = make_dataset(s, DATA_LEVELS["rich"], 0.05, seed=3)
    d2 = make_dataset(s, DATA_LEVELS["rich"], 0.05, seed=3)
    np.testing.assert_array_equal(d1[0].C, d2[0].C)
    resid = np.concatenate([e.C - e.C_true for e in d1])
    scale = np.max(np.concatenate([e.C_true for e in d1]), axis=0)
    np.testing.assert_allclose(resid.std(axis=0) / scale, 0.05, rtol=0.3)
    assert len(d1) == 6 and d1[0].t.size == 30
