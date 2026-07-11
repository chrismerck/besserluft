"""Single-zone physical model: states, dynamics, and Euler integration.

State vector x = [Ta, Tm, wa, wm, C]:
  Ta  indoor air temperature (degC)
  Tm  lumped thermal-mass temperature (degC), latent
  wa  indoor absolute humidity (g/m^3)
  wm  moisture buffer level (g/m^3-equivalent), latent
  C   indoor CO2 (ppm)

Controlled inputs u: window (0/1), fan (0/1, AC fan => fresh-air intake),
d (0/1 AC compressor duty), h (0/1 dehumidifier duty).
Exogenous ex: To (degC), wo (g/m^3), N (occupants), steam (0/1).

All functions broadcast over leading axes so the planner can roll out many
candidate trajectories at once.
"""

import numpy as np

from .constants import CO2_OUTDOOR_PPM, KAPPA_CO2

STATE_NAMES = ["Ta", "Tm", "wa", "wm", "C"]
I_TA, I_TM, I_WA, I_WM, I_C = range(5)

W_MIN = 0.2  # g/m^3 floor to keep humidity physical


def ventilation_ach(theta, window, fan, Ta=None, To=None):
    """Air-exchange rate lambda(t) in 1/h. gamma (stack effect) is 0 in v1;
    the |Ta - To| term is included for completeness."""
    lam = theta.lam0 + theta.lam_w * np.asarray(window, dtype=float) + \
        theta.lam_ac * np.asarray(fan, dtype=float)
    if theta.gamma != 0.0 and Ta is not None and To is not None:
        lam = theta.lam0 + theta.lam_w * window * (
            1.0 + theta.gamma * np.sqrt(np.abs(Ta - To))) + theta.lam_ac * fan
    return lam


def derivs(x, window, fan, d, h, To, wo, N, steam, theta, V):
    """Continuous-time dx/dt. x has shape (..., 5); inputs broadcast."""
    Ta = x[..., I_TA]
    Tm = x[..., I_TM]
    wa = x[..., I_WA]
    wm = x[..., I_WM]
    C = x[..., I_C]

    lam = ventilation_ach(theta, window, fan, Ta, To)

    dTa = (lam * (To - Ta) + theta.ke * (To - Ta) + theta.km * (Tm - Ta)
           + theta.q_int + theta.q_p * N + theta.q_h * steam
           - theta.q_ac * d + theta.q_dh * h)
    dTm = (Ta - Tm) / theta.tau_m
    dwa = (lam * (wo - wa) + theta.kw * (wm - wa)
           + (theta.g_p * N + theta.g0 - theta.m_ac * d - theta.m_dh * h) / V)
    dwm = (wa - wm) / theta.tau_w
    dC = lam * (CO2_OUTDOOR_PPM - C) + theta.G_p * N * KAPPA_CO2 / V

    return np.stack([dTa, dTm, dwa, dwm, dC], axis=-1)


def step_euler(x, window, fan, d, h, To, wo, N, steam, theta, V, dt_h):
    """One forward-Euler step of dt_h hours; clamps humidity/CO2 to physical range."""
    x_new = x + dt_h * derivs(x, window, fan, d, h, To, wo, N, steam, theta, V)
    x_new[..., I_WA] = np.maximum(x_new[..., I_WA], W_MIN)
    x_new[..., I_WM] = np.maximum(x_new[..., I_WM], W_MIN)
    x_new[..., I_C] = np.maximum(x_new[..., I_C], 0.0)
    return x_new


def linear_step_matrices(theta, window, fan, d, h, To, wo, N, steam, V, dt_h):
    """Discrete-time x_{k+1} = A x_k + b for the Kalman filter.

    Inputs are scalars for one step. The dynamics are linear in the state
    given the inputs (gamma = 0), so this is exact modulo Euler discretization.
    """
    lam = theta.lam0 + theta.lam_w * window + theta.lam_ac * fan
    J = np.zeros((5, 5))
    c = np.zeros(5)

    J[I_TA, I_TA] = -(lam + theta.ke + theta.km)
    J[I_TA, I_TM] = theta.km
    c[I_TA] = ((lam + theta.ke) * To + theta.q_int + theta.q_p * N
               + theta.q_h * steam - theta.q_ac * d + theta.q_dh * h)

    J[I_TM, I_TA] = 1.0 / theta.tau_m
    J[I_TM, I_TM] = -1.0 / theta.tau_m

    J[I_WA, I_WA] = -(lam + theta.kw)
    J[I_WA, I_WM] = theta.kw
    c[I_WA] = (lam * wo
               + (theta.g_p * N + theta.g0 - theta.m_ac * d - theta.m_dh * h) / V)

    J[I_WM, I_WA] = 1.0 / theta.tau_w
    J[I_WM, I_WM] = -1.0 / theta.tau_w

    J[I_C, I_C] = -lam
    c[I_C] = lam * CO2_OUTDOOR_PPM + theta.G_p * N * KAPPA_CO2 / V

    A = np.eye(5) + dt_h * J
    b = dt_h * c
    return A, b
