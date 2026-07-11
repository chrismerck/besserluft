"""Synthetic weather: ground-truth generator and imperfect-forecast model.

Truth (plan section 4.1): mean + slow seasonal component + diurnal sinusoid +
AR(1) noise for outdoor temperature; dew point generated the same way with
slower/smaller dynamics and the constraint Tdp <= To; absolute humidity
derived from dew point.

Forecasts (plan section 4.2): issued hourly with an error field that has
lead-time-growing std sigma(l) = sigma_inf * sqrt(1 - exp(-l/L)), AR(1)
correlation across lead times within an issue, and AR(1) correlation across
successive issues. Forecasts converge to truth as lead -> 0.
"""

from dataclasses import dataclass, field

import numpy as np

from .psychro import abs_from_dewpoint


def ar1_series(rng, n, dt_h, tau_h, sigma):
    """Stationary AR(1) with correlation time tau_h and marginal std sigma."""
    a = np.exp(-dt_h / tau_h)
    x = np.empty(n)
    x[0] = sigma * rng.standard_normal()
    innov = sigma * np.sqrt(1 - a * a) * rng.standard_normal(n - 1)
    for k in range(1, n):
        x[k] = a * x[k - 1] + innov[k - 1]
    return x


@dataclass
class SeasonalSpec:
    """Slow multi-day component added to the daily cycle."""
    kind: str = "sine"  # "sine" | "ramp" | "none"
    amplitude: float = 2.0  # degC
    period_days: float = 5.0  # for "sine"
    phase_days: float = 0.0
    ramp_day: float = 3.0  # for "ramp": center of the rise
    ramp_width_days: float = 0.7

    def eval(self, t_h):
        t_d = np.asarray(t_h, dtype=float) / 24.0
        if self.kind == "sine":
            return self.amplitude * np.sin(2 * np.pi * (t_d - self.phase_days) / self.period_days)
        if self.kind == "ramp":
            return self.amplitude / (1.0 + np.exp(-(t_d - self.ramp_day) / self.ramp_width_days))
        return np.zeros_like(t_d)


@dataclass
class WeatherConfig:
    T_mean: float = 26.0
    T_diurnal_amp: float = 5.0
    t_peak_h: float = 15.0
    T_noise_sigma: float = 1.0
    T_noise_tau_h: float = 3.0
    T_seasonal: SeasonalSpec = field(default_factory=SeasonalSpec)
    dp_mean: float = 18.0
    dp_diurnal_amp: float = 1.0
    dp_noise_sigma: float = 0.8
    dp_noise_tau_h: float = 8.0
    dp_seasonal: SeasonalSpec = field(default_factory=lambda: SeasonalSpec(kind="none"))


class WeatherTruth:
    """Minute-resolution ground-truth weather over the run plus a margin for forecasts."""

    def __init__(self, cfg: WeatherConfig, n_days: float, rng: np.random.Generator,
                 margin_h: float = 50.0, dt_min: float = 1.0):
        self.cfg = cfg
        self.dt_h = dt_min / 60.0
        n = int(round((n_days * 24.0 + margin_h) / self.dt_h)) + 1
        self.t = np.arange(n) * self.dt_h

        diurnal = cfg.T_diurnal_amp * np.sin(2 * np.pi * (self.t - cfg.t_peak_h + 6.0) / 24.0)
        # sin peaks when (t - t_peak + 6) = 6 (mod 24), i.e. at t = t_peak
        self.To = (cfg.T_mean + cfg.T_seasonal.eval(self.t) + diurnal
                   + ar1_series(rng, n, self.dt_h, cfg.T_noise_tau_h, cfg.T_noise_sigma))

        dp_diurnal = cfg.dp_diurnal_amp * np.sin(2 * np.pi * (self.t - cfg.t_peak_h + 6.0) / 24.0)
        dp = (cfg.dp_mean + cfg.dp_seasonal.eval(self.t) + dp_diurnal
              + ar1_series(rng, n, self.dt_h, cfg.dp_noise_tau_h, cfg.dp_noise_sigma))
        self.Tdp = np.minimum(dp, self.To - 0.5)
        self.wo = abs_from_dewpoint(self.Tdp, self.To)

    def _idx(self, t_h):
        return np.clip(np.round(np.asarray(t_h, dtype=float) / self.dt_h).astype(int),
                       0, len(self.t) - 1)

    def To_at(self, t_h):
        return self.To[self._idx(t_h)]

    def wo_at(self, t_h):
        return self.wo[self._idx(t_h)]

    def Tdp_at(self, t_h):
        return self.Tdp[self._idx(t_h)]


@dataclass
class ForecastConfig:
    sigma_inf_T: float = 2.5  # asymptotic temperature error std (degC)
    sigma_inf_dp: float = 1.8  # asymptotic dew-point error std (degC)
    L_h: float = 24.0  # lead-time scale of error growth
    lead_corr_h: float = 8.0  # error smoothness across lead times
    issue_corr_h: float = 9.0  # error persistence across successive issues
    bias_T: float = 0.0
    bias_dp: float = 0.0
    max_lead_h: float = 48.0
    issue_interval_h: float = 1.0
    lead_step_h: float = 1.0


class Forecast:
    """One issued forecast: values on a lead-time grid from issue time t0."""

    def __init__(self, t0, target_t, To_hat, Tdp_hat, wo_hat, sigma_T, sigma_dp):
        self.t0 = t0
        self.target_t = target_t
        self.To_hat = To_hat
        self.Tdp_hat = Tdp_hat
        self.wo_hat = wo_hat
        self.sigma_T = sigma_T
        self.sigma_dp = sigma_dp

    def To_at(self, t_h):
        return np.interp(t_h, self.target_t, self.To_hat)

    def wo_at(self, t_h):
        return np.interp(t_h, self.target_t, self.wo_hat)

    def sigma_T_at(self, t_h):
        return np.interp(t_h, self.target_t, self.sigma_T)


class ForecastSet:
    """All forecasts issued over a run, generated from truth + correlated errors.

    The error field z[i0, il] is a separable AR(1) x AR(1) standard-normal
    field (across issues i0 and lead indices il); the forecast error is
    sigma(l) * z + bias, which is zero at lead 0 by construction.
    """

    def __init__(self, truth: WeatherTruth, cfg: ForecastConfig,
                 n_days: float, rng: np.random.Generator):
        self.cfg = cfg
        self.issue_times = np.arange(0.0, n_days * 24.0 + 1e-9, cfg.issue_interval_h)
        self.leads = np.arange(0.0, cfg.max_lead_h + 1e-9, cfg.lead_step_h)
        n_issue, n_lead = len(self.issue_times), len(self.leads)

        a_issue = np.exp(-cfg.issue_interval_h / cfg.issue_corr_h)

        def lead_ar1():
            return ar1_series(rng, n_lead, cfg.lead_step_h, cfg.lead_corr_h, 1.0)

        z_T = np.empty((n_issue, n_lead))
        z_dp = np.empty((n_issue, n_lead))
        z_T[0] = lead_ar1()
        z_dp[0] = lead_ar1()
        w = np.sqrt(1 - a_issue * a_issue)
        for i in range(1, n_issue):
            z_T[i] = a_issue * z_T[i - 1] + w * lead_ar1()
            z_dp[i] = a_issue * z_dp[i - 1] + w * lead_ar1()

        self.sigma_T = cfg.sigma_inf_T * np.sqrt(1 - np.exp(-self.leads / cfg.L_h))
        self.sigma_dp = cfg.sigma_inf_dp * np.sqrt(1 - np.exp(-self.leads / cfg.L_h))

        self._forecasts = []
        for i, t0 in enumerate(self.issue_times):
            target = t0 + self.leads
            To_hat = truth.To_at(target) + self.sigma_T * z_T[i] + cfg.bias_T
            Tdp_hat = truth.Tdp_at(target) + self.sigma_dp * z_dp[i] + cfg.bias_dp
            Tdp_hat = np.minimum(Tdp_hat, To_hat - 0.5)
            wo_hat = abs_from_dewpoint(Tdp_hat, To_hat)
            self._forecasts.append(Forecast(t0, target, To_hat, Tdp_hat, wo_hat,
                                            self.sigma_T, self.sigma_dp))

    def latest(self, t_h) -> Forecast:
        """The most recent forecast issued at or before time t_h.

        This is the agent's only view of future weather — never future truth.
        """
        i = int(np.searchsorted(self.issue_times, t_h + 1e-9) - 1)
        return self._forecasts[max(i, 0)]
