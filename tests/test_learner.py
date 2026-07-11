import numpy as np

from besserluft.learner import KFConfig, build_kf_data, kalman_filter
from besserluft.occupancy import Schedule
from besserluft.params import Theta, sample_truth
from besserluft.scenarios import weather_config
from besserluft.simulator import Command, GroundTruthSim
from besserluft.weather import WeatherTruth


def scripted_day(seed=0, hours=30):
    """Simulate with excitation (window, AC, dehumidifier probes) and collect
    the agent-side minute record."""
    rng = np.random.default_rng(seed)
    theta = sample_truth(rng)
    weather = WeatherTruth(weather_config("hot_humid"), hours / 24 + 1,
                           np.random.default_rng(seed + 1))
    sim = GroundTruthSim(theta, weather, Schedule(), rng, 40.0)
    minute = {k: [] for k in ["t", "Ta", "RH", "C", "To", "wo", "window",
                              "fan", "d", "h", "N", "steam"]}
    for k in range(hours * 60):
        hod = (k / 60.0) % 24
        cmd = Command()
        if 19 <= hod < 20:
            cmd.window_desired = 1
        if 12 <= hod < 16:
            cmd.ac_on, cmd.ac_setpoint = True, 18.0
        if 2 <= hod < 6:
            cmd.dh_on, cmd.dh_setpoint = True, 35.0
        obs = sim.step(cmd)
        for key in minute:
            minute[key].append(getattr(obs, key))
    return theta, {k: np.asarray(v, dtype=float) for k, v in minute.items()}


def test_kf_prefers_true_parameters():
    theta_true, minute = scripted_day()
    cfg = KFConfig(dt_min=10.0)
    data = build_kf_data(minute, cfg)
    nll_true, _, _ = kalman_filter(theta_true, data, 40.0, cfg)

    # strongly perturbed ventilation/moisture parameters should fit worse
    bad = theta_true.as_dict()
    bad["lam0"] *= 5.0
    bad["lam_w"] *= 0.2
    bad["g0"] *= 6.0
    nll_bad, _, _ = kalman_filter(Theta(bad), data, 40.0, cfg)
    assert nll_true < nll_bad


def test_kf_runs_and_is_finite():
    theta_true, minute = scripted_day(seed=5, hours=12)
    cfg = KFConfig(dt_min=5.0)
    data = build_kf_data(minute, cfg)
    nll, xs, Ps = kalman_filter(theta_true, data, 40.0, cfg, return_states=True)
    assert np.isfinite(nll)
    assert xs.shape[1] == 5
    # filtered Ta tracks observed Ta
    assert np.abs(xs[1:, 0] - data["Ta"][1:]).mean() < 0.5
