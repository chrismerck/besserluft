import numpy as np

from besserluft.scenarios import forecast_config, weather_config
from besserluft.weather import ForecastSet, WeatherTruth


def make_pair(seed=0, quality="mediocre", days=3.0):
    rng = np.random.default_rng(seed)
    truth = WeatherTruth(weather_config("hot_humid"), days, rng)
    fset = ForecastSet(truth, forecast_config(quality), days,
                       np.random.default_rng(seed + 1))
    return truth, fset


def test_forecast_converges_to_truth_at_lead_zero():
    truth, fset = make_pair()
    for t0 in [0.0, 12.0, 30.0]:
        fc = fset.latest(t0)
        assert abs(fc.To_hat[0] - truth.To_at(fc.t0)) < 1e-9


def test_forecast_error_grows_with_lead():
    """Empirical error std at long leads exceeds short leads across issues."""
    truth, fset = make_pair(days=7.0)
    short, long_ = [], []
    for fc in fset._forecasts:
        target = fc.target_t
        err = fc.To_hat - truth.To_at(target)
        short.append(err[2])   # 2 h lead
        long_.append(err[30])  # 30 h lead
    assert np.std(long_) > 1.5 * np.std(short)
    assert np.std(long_) < 6.0  # sane magnitude


def test_dewpoint_below_temperature():
    truth, fset = make_pair()
    assert np.all(truth.Tdp <= truth.To - 0.49)
    for fc in fset._forecasts[::7]:
        assert np.all(fc.Tdp_hat <= fc.To_hat - 0.49)


def test_latest_never_looks_into_future():
    _, fset = make_pair()
    fc = fset.latest(5.7)
    assert fc.t0 <= 5.7


def test_diurnal_peak_afternoon():
    rng = np.random.default_rng(42)
    cfg = weather_config("hot_dry")
    cfg.T_noise_sigma = 1e-6
    truth = WeatherTruth(cfg, 2.0, rng)
    day0 = truth.To[: 24 * 60]
    peak_h = truth.t[np.argmax(day0)]
    assert 13.0 < peak_h < 17.0
