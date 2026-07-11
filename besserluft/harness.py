"""Experiment harness: wires truth, agent, learning, and logging together.

Architectural invariant (plan section 9): the ground-truth simulator (true
theta, true weather, true states) is firewalled from the agent, which sees
only noisy observations, issued forecasts, and the occupancy schedule. This
module is the only place both sides exist, and it passes the agent nothing
but the Observation stream and ForecastSet.
"""

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .controllers import History, PlannerController, make_controller
from .learner import KFConfig, build_kf_data, fit_map
from .metrics import compute_metrics
from .occupancy import OccupancyConfig, Schedule
from .params import Theta, sample_truth
from .scenarios import forecast_config, weather_config
from .simulator import Command, GroundTruthSim
from .weather import ForecastSet, WeatherTruth


@dataclass
class RunConfig:
    scenario: str = "hot_humid"
    forecast_quality: str = "good"
    controller: str = "planner"
    days: float = 7.0
    seed: int = 1
    volume_m3: float = 40.0
    truth_spread: float = 0.3
    learn: bool = True  # nightly-style batch refits (planner only)
    learn_at_days: tuple = (1, 3)  # refit when these day boundaries pass
    learn_maxiter: int = 40
    learn_kf_dt_min: float = 10.0
    occupancy: OccupancyConfig = field(default_factory=OccupancyConfig)


def run_experiment(cfg: RunConfig, verbose: bool = True,
                   controller=None) -> dict:
    """Run one experiment. `controller` overrides cfg.controller with a
    custom Controller instance (e.g. scripted identifiability probes)."""
    rng_truth = np.random.default_rng(cfg.seed)
    rng_weather = np.random.default_rng(cfg.seed + 1000)
    rng_forecast = np.random.default_rng(cfg.seed + 2000)
    rng_agent = np.random.default_rng(cfg.seed + 3000)

    theta_true = sample_truth(rng_truth, spread=cfg.truth_spread)
    schedule = Schedule(cfg.occupancy)
    weather = WeatherTruth(weather_config(cfg.scenario), cfg.days, rng_weather)
    forecasts = ForecastSet(weather, forecast_config(cfg.forecast_quality),
                            cfg.days, rng_forecast)
    sim = GroundTruthSim(theta_true, weather, schedule, rng_truth, cfg.volume_m3)
    if controller is None:
        controller = make_controller(cfg.controller, schedule, cfg.volume_m3,
                                     rng_agent)

    history = History()
    n_steps = int(round(cfg.days * 24 * 60))
    rec = {k: np.zeros(n_steps) for k in
           ["t", "Ta_obs", "RH_obs", "C_obs", "To_true", "wo_true", "Tdp_true",
            "window", "fan", "d", "h", "N", "home", "meditation", "steam"]}
    rec["x_true"] = np.zeros((n_steps, 5))

    theta_hat_history = []
    learn_days = sorted(cfg.learn_at_days)
    next_learn = learn_days.pop(0) if (cfg.learn and learn_days) else None
    theta_hat = Theta.prior_median()
    kf_cfg = KFConfig(dt_min=cfg.learn_kf_dt_min)

    obs = sim.step(Command())  # initial sensor read (one warm-up minute, all off)
    history.append(obs)
    t_start = time.time()

    for k in range(n_steps):
        t = obs.t

        # nightly batch refit (agent-side: uses only observed history)
        if (next_learn is not None and t >= next_learn * 24.0
                and hasattr(controller, "set_theta")
                and isinstance(controller, PlannerController)):
            data = build_kf_data(history.arrays(), kf_cfg)
            fit = fit_map(data, cfg.volume_m3, kf_cfg,
                          theta_init=theta_hat, maxiter=cfg.learn_maxiter)
            theta_hat = fit.theta
            controller.set_theta(theta_hat)
            theta_hat_history.append(
                {"t": t, "theta": theta_hat.as_dict(), "nll": fit.nll,
                 "converged": fit.converged})
            if verbose:
                print(f"  [t={t:6.1f} h] refit theta-hat (nll={fit.nll:.1f}, "
                      f"iter={fit.n_iter})")
            next_learn = learn_days.pop(0) if learn_days else None

        cmd = controller.decide(t, history, forecasts.latest(t))
        obs = sim.step(cmd)
        history.append(obs)

        rec["t"][k] = obs.t
        rec["x_true"][k] = sim.true_state()
        rec["Ta_obs"][k], rec["RH_obs"][k], rec["C_obs"][k] = obs.Ta, obs.RH, obs.C
        rec["To_true"][k] = weather.To_at(obs.t)
        rec["wo_true"][k] = weather.wo_at(obs.t)
        rec["Tdp_true"][k] = weather.Tdp_at(obs.t)
        rec["window"][k], rec["fan"][k] = obs.window, obs.fan
        rec["d"][k], rec["h"][k] = obs.d, obs.h
        rec["N"][k] = obs.N
        rec["home"][k] = float(schedule.is_home(obs.t))
        rec["meditation"][k] = float(schedule.in_meditation(obs.t))
        rec["steam"][k] = obs.steam

        if verbose and (k + 1) % (24 * 60) == 0:
            print(f"  day {int((k + 1) / (24 * 60))}/{cfg.days:g} simulated "
                  f"({time.time() - t_start:.0f}s wall)")

    log = dict(rec)
    log["cfg"] = cfg
    log["theta_true"] = theta_true.as_dict()
    log["theta_hat_history"] = theta_hat_history
    log["plans"] = getattr(controller, "plans", [])
    log["forecasts"] = forecasts
    log["metrics"] = compute_metrics(log)
    log["history_minute"] = history.arrays()
    return log


def save_log(log: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(log, f)


def load_log(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
