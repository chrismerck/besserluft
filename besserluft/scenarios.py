"""Scenario matrix (plan section 9): summer weather scenarios x forecast quality."""

from .weather import ForecastConfig, SeasonalSpec, WeatherConfig


def weather_config(name: str) -> WeatherConfig:
    if name == "hot_humid":
        return WeatherConfig(
            T_mean=27.0, T_diurnal_amp=5.0, dp_mean=20.5, dp_diurnal_amp=1.0,
            T_seasonal=SeasonalSpec(kind="sine", amplitude=1.5, period_days=6.0))
    if name == "hot_dry":
        return WeatherConfig(
            T_mean=28.0, T_diurnal_amp=7.0, dp_mean=11.0, dp_diurnal_amp=1.0,
            T_seasonal=SeasonalSpec(kind="sine", amplitude=1.5, period_days=6.0))
    if name == "mild_cool_nights":
        # free-cooling opportunity: cool dry nights
        return WeatherConfig(
            T_mean=21.5, T_diurnal_amp=6.0, dp_mean=12.0, dp_diurnal_amp=1.0,
            T_seasonal=SeasonalSpec(kind="sine", amplitude=1.0, period_days=7.0))
    if name == "heatwave_midweek":
        # mild start, heat wave (and humidity) arrives around Thursday (day 3)
        return WeatherConfig(
            T_mean=23.0, T_diurnal_amp=5.0, dp_mean=15.0, dp_diurnal_amp=1.0,
            T_seasonal=SeasonalSpec(kind="ramp", amplitude=8.0, ramp_day=3.0,
                                    ramp_width_days=0.5),
            dp_seasonal=SeasonalSpec(kind="ramp", amplitude=5.0, ramp_day=3.0,
                                     ramp_width_days=0.5))
    raise ValueError(f"unknown scenario: {name}")


def forecast_config(quality: str) -> ForecastConfig:
    if quality == "good":
        return ForecastConfig(sigma_inf_T=1.2, sigma_inf_dp=0.9)
    if quality == "mediocre":
        return ForecastConfig(sigma_inf_T=2.5, sigma_inf_dp=1.8)
    if quality == "perfect":  # debugging aid, not part of the matrix
        return ForecastConfig(sigma_inf_T=1e-6, sigma_inf_dp=1e-6)
    raise ValueError(f"unknown forecast quality: {quality}")


SCENARIOS = ["hot_humid", "hot_dry", "mild_cool_nights", "heatwave_midweek"]
FORECAST_QUALITIES = ["good", "mediocre"]
