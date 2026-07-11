import numpy as np

from besserluft.model import I_C, I_TA, I_WA, derivs, linear_step_matrices, step_euler
from besserluft.params import Theta, default_priors, sample_truth


def median_theta():
    return Theta.prior_median()


def test_co2_rise_sanity():
    """One person in 40 m^3, sealed: ~400-500 ppm/h (plan section 2.5)."""
    th = median_theta()
    x = np.array([24.0, 24.0, 10.0, 10.0, 420.0])
    dx = derivs(x, 0, 0, 0, 0, To=24.0, wo=10.0, N=1, steam=0, theta=th, V=40.0)
    rise_sealed = dx[I_C] + th.lam0 * 0  # at C = outdoor, ventilation term is 0
    assert 350 < rise_sealed < 550


def test_ventilation_decays_co2():
    th = median_theta()
    x = np.array([24.0, 24.0, 10.0, 10.0, 1500.0])
    dx_closed = derivs(x, 0, 0, 0, 0, 24.0, 10.0, 0, 0, th, 40.0)
    dx_open = derivs(x, 1, 0, 0, 0, 24.0, 10.0, 0, 0, th, 40.0)
    assert dx_open[I_C] < dx_closed[I_C] < 0


def test_ac_cools_and_dries():
    th = median_theta()
    x = np.array([28.0, 27.0, 15.0, 15.0, 800.0])
    dx_off = derivs(x, 0, 0, 0, 0, 30.0, 16.0, 0, 0, th, 40.0)
    dx_on = derivs(x, 0, 1, 1, 0, 30.0, 16.0, 0, 0, th, 40.0)
    assert dx_on[I_TA] < dx_off[I_TA]
    assert dx_on[I_WA] < dx_off[I_WA]


def test_dehumidifier_heats_and_dries():
    th = median_theta()
    x = np.array([24.0, 24.0, 14.0, 14.0, 800.0])
    dx = derivs(x, 0, 0, 0, 1, 24.0, 14.0, 0, 0, th, 40.0)
    assert dx[I_TA] > 0  # heat dump
    assert dx[I_WA] < 0


def test_euler_matches_linear_matrices():
    """The KF's A, b must agree with the nonlinear stepper (gamma = 0)."""
    rng = np.random.default_rng(0)
    th = sample_truth(rng)
    x = np.array([25.0, 24.0, 12.0, 11.0, 900.0])
    args = dict(window=1, fan=1, d=1, h=0)
    ex = dict(To=29.0, wo=17.0, N=2, steam=0)
    dt = 1 / 60.0
    x1 = step_euler(x, args["window"], args["fan"], args["d"], args["h"],
                    ex["To"], ex["wo"], ex["N"], ex["steam"], th, 40.0, dt)
    A, b = linear_step_matrices(th, args["window"], args["fan"], args["d"],
                                args["h"], ex["To"], ex["wo"], ex["N"],
                                ex["steam"], 40.0, dt)
    assert np.allclose(A @ x + b, x1, atol=1e-12)


def test_broadcasting_rollout():
    th = median_theta()
    P = 7
    x = np.tile(np.array([25.0, 24.0, 12.0, 11.0, 900.0]), (P, 1))
    window = np.zeros(P)
    window[3] = 1
    x1 = step_euler(x, window, 0, 0, 0, 30.0, 18.0, 1, 0, th, 40.0, 1 / 12.0)
    assert x1.shape == (P, 5)
    # the windowed candidate moves faster toward outdoor conditions
    assert x1[3, I_TA] > x1[0, I_TA]
