"""Parameter learning: Kalman-filter likelihood + MAP over log(theta).

The dynamics are linear in the state given the inputs (gamma = 0) and the
appliance duties d, h are *observed* via smart-plug power draw, so a plain
time-varying Kalman filter gives p(y | theta) exactly (modulo Euler
discretization). RH observations are converted to absolute humidity using the
observed temperature, so the observation model stays linear.

MAP optimization runs over log(theta) with the lognormal priors from
params.default_priors(). Batch mode: re-fit over accumulated history.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import psychro
from .model import linear_step_matrices
from .params import PARAM_NAMES, Theta, default_priors

OBS_IDX = np.array([0, 2, 4])  # Ta, wa, C observed; Tm, wm latent


@dataclass
class KFConfig:
    dt_min: float = 10.0  # KF step (decimated from 1-min data)
    sigma_Ta: float = 0.2
    sigma_wa: float = 0.5  # abs-humidity noise implied by 2% RH sensor noise
    sigma_C: float = 30.0
    q_stds: tuple = (0.08, 0.04, 0.15, 0.08, 12.0)  # per-sqrt-hour process noise
    p0: tuple = (0.3, 2.0, 0.6, 2.0, 40.0)  # initial state std


INPUT_KEYS = ["window", "fan", "d", "h", "N", "steam", "To", "wo"]


def build_kf_data(minute: dict, cfg: KFConfig) -> dict:
    """Decimate minute-resolution agent observations to the KF grid.

    `minute` holds equal-length arrays: t, Ta, RH, C, To, wo, window, fan, d,
    h, N, steam. Inputs are averaged over each KF interval (duty becomes a
    fraction, which the linear dynamics handle correctly); observations are
    sampled at interval ends.
    """
    if len(minute["t"]) < 2:
        raise ValueError("not enough data for KF")
    step = max(int(round(cfg.dt_min / ((minute["t"][1] - minute["t"][0]) * 60.0))), 1)
    K = (len(minute["t"]) - 1) // step
    if K < 2:
        raise ValueError("not enough data for KF")
    idx = np.arange(K + 1) * step

    data = {"dt_h": cfg.dt_min / 60.0, "t": minute["t"][idx]}
    for key in ["Ta", "RH", "C"]:
        data[key] = minute[key][idx]
    data["wa"] = psychro.abs_from_rh(data["RH"], data["Ta"])
    # inputs acting between sample k and k+1 (length K)
    for key in INPUT_KEYS:
        arr = np.asarray(minute[key], dtype=float)
        data[key] = np.array([arr[idx[k]:idx[k + 1]].mean() for k in range(K)])
    return data


def kalman_filter(theta: Theta, data: dict, V: float, cfg: KFConfig,
                  return_states: bool = False):
    """Run the KF; return (nll, xs, Ps) — xs/Ps only if return_states."""
    dt = data["dt_h"]
    K = len(data["window"])
    R = np.diag([cfg.sigma_Ta ** 2, cfg.sigma_wa ** 2, cfg.sigma_C ** 2])
    Q = np.diag(np.array(cfg.q_stds) ** 2) * dt

    x = np.array([data["Ta"][0], data["Ta"][0], data["wa"][0], data["wa"][0],
                  data["C"][0]])
    P = np.diag(np.array(cfg.p0) ** 2)

    nll = 0.0
    xs = np.empty((K + 1, 5)) if return_states else None
    Ps = np.empty((K + 1, 5, 5)) if return_states else None
    if return_states:
        xs[0], Ps[0] = x, P

    for k in range(K):
        A, b = linear_step_matrices(
            theta, data["window"][k], data["fan"][k], data["d"][k], data["h"][k],
            data["To"][k], data["wo"][k], data["N"][k], data["steam"][k], V, dt)
        x = A @ x + b
        P = A @ P @ A.T + Q

        y = np.array([data["Ta"][k + 1], data["wa"][k + 1], data["C"][k + 1]])
        e = y - x[OBS_IDX]
        S = P[np.ix_(OBS_IDX, OBS_IDX)] + R
        Sinv = np.linalg.inv(S)
        nll += 0.5 * (np.log(np.linalg.det(S)) + e @ Sinv @ e)
        Kg = P[:, OBS_IDX] @ Sinv
        x = x + Kg @ e
        P = P - Kg @ P[OBS_IDX, :]
        P = 0.5 * (P + P.T)
        if return_states:
            xs[k + 1], Ps[k + 1] = x, P

    return (float(nll), xs, Ps) if return_states else (float(nll), None, None)


@dataclass
class FitResult:
    theta: Theta
    nll: float
    converged: bool
    n_iter: int


def fit_map(data: dict, V: float, cfg: KFConfig | None = None,
            theta_init: Theta | None = None, priors: dict | None = None,
            maxiter: int = 40) -> FitResult:
    """MAP estimate of theta from KF data. Warm-startable via theta_init."""
    cfg = cfg or KFConfig()
    priors = priors or default_priors()
    theta_init = theta_init or Theta.prior_median(priors)

    mu = np.array([priors[k].mu_log for k in PARAM_NAMES])
    sig = np.array([priors[k].sigma_log for k in PARAM_NAMES])

    def neg_log_post(logv):
        theta = Theta.from_log_vector(logv)
        try:
            nll, _, _ = kalman_filter(theta, data, V, cfg)
        except (np.linalg.LinAlgError, FloatingPointError):
            return 1e12
        if not np.isfinite(nll):
            return 1e12
        z = (logv - mu) / sig
        return nll + 0.5 * float(z @ z)

    bounds = list(zip(mu - 4 * sig, mu + 4 * sig))
    res = minimize(neg_log_post, theta_init.to_log_vector(), method="L-BFGS-B",
                   bounds=bounds, options={"maxiter": maxiter})
    return FitResult(theta=Theta.from_log_vector(res.x), nll=float(res.fun),
                     converged=bool(res.success), n_iter=int(res.nit))


def estimate_state(theta: Theta, data: dict, V: float, cfg: KFConfig | None = None):
    """Filtered state estimate (mean, cov) at the end of the data window."""
    cfg = cfg or KFConfig()
    _, xs, Ps = kalman_filter(theta, data, V, cfg, return_states=True)
    return xs[-1], Ps[-1]


def prediction_skill(theta: Theta, data: dict, V: float, horizons_h=(12.0, 48.0),
                     cfg: KFConfig | None = None, n_segments: int = 8) -> dict:
    """Open-loop multi-hour prediction RMSE on held-out segments.

    From each of n_segments start points: filter up to the start, then predict
    forward with the *recorded inputs* but no observation updates, and compare
    to the observed Ta / RH / CO2 at each horizon. This is the success metric
    (plan section 6) — prediction skill, not parameter recovery per se.
    """
    cfg = cfg or KFConfig()
    dt = data["dt_h"]
    K = len(data["window"])
    max_h = max(horizons_h)
    max_steps = int(round(max_h / dt))
    if K <= max_steps + 10:
        raise ValueError("data too short for requested horizons")

    _, xs, _ = kalman_filter(theta, data, V, cfg, return_states=True)
    starts = np.linspace(5, K - max_steps - 1, n_segments).astype(int)

    err = {h: {"Ta": [], "RH": [], "C": []} for h in horizons_h}
    for s in starts:
        x = xs[s].copy()
        for j in range(max_steps):
            k = s + j
            A, b = linear_step_matrices(
                theta, data["window"][k], data["fan"][k], data["d"][k],
                data["h"][k], data["To"][k], data["wo"][k], data["N"][k],
                data["steam"][k], V, dt)
            x = A @ x + b
            t_ahead = (j + 1) * dt
            for h in horizons_h:
                if abs(t_ahead - h) < dt / 2:
                    kk = k + 1
                    err[h]["Ta"].append(x[0] - data["Ta"][kk])
                    rh_pred = float(psychro.rh_from_abs(x[2], x[0]))
                    err[h]["RH"].append(rh_pred - data["RH"][kk])
                    err[h]["C"].append(x[4] - data["C"][kk])

    return {h: {ch: float(np.sqrt(np.mean(np.square(v)))) for ch, v in chans.items()}
            for h, chans in err.items()}
