"""Controllers: the two required baselines and the planner-backed controller.

All controllers implement decide(t, history, forecast) -> Command and see only
agent-side information: the noisy observation history, the latest issued
forecast, the occupancy schedule, and (for the planner) the learned theta-hat.
Ground truth never crosses this boundary.
"""

import numpy as np

from . import psychro
from .learner import KFConfig, build_kf_data, estimate_state
from .params import Theta
from .planner import A_D, A_FAN, A_H, A_WIN, Planner, PlannerConfig
from .simulator import Command


class History:
    """Agent-side minute-resolution observation buffer."""

    FIELDS = ["t", "Ta", "RH", "C", "To", "Tdp", "wo", "window", "fan", "d",
              "h", "N", "steam"]

    def __init__(self):
        self._rows = {f: [] for f in self.FIELDS}

    def append(self, obs):
        for f in self.FIELDS:
            self._rows[f].append(getattr(obs, f))

    def __len__(self):
        return len(self._rows["t"])

    def arrays(self, last_hours: float | None = None) -> dict:
        out = {f: np.asarray(v, dtype=float) for f, v in self._rows.items()}
        if last_hours is not None and len(out["t"]) > 1:
            t_end = out["t"][-1]
            i0 = int(np.searchsorted(out["t"], t_end - last_hours))
            out = {f: v[i0:] for f, v in out.items()}
        return out

    def latest(self):
        return {f: self._rows[f][-1] for f in self.FIELDS}


class Controller:
    name = "base"

    def decide(self, t: float, history: History, forecast) -> Command:
        raise NotImplementedError

    def set_theta(self, theta: Theta):
        pass


class NaiveThermostat(Controller):
    """Baseline 1: AC at 24 C and dehumidifier at 50% RH always on, windows shut."""
    name = "naive"

    def __init__(self, ac_setpoint=24.0, dh_setpoint=50.0):
        self.ac_setpoint = ac_setpoint
        self.dh_setpoint = dh_setpoint

    def decide(self, t, history, forecast):
        return Command(window_desired=0, ac_on=True, ac_setpoint=self.ac_setpoint,
                       dh_on=True, dh_setpoint=self.dh_setpoint)


class ReactiveRules(Controller):
    """Baseline 2: appliances only while away (quiet when home); simple window rule."""
    name = "reactive"

    def __init__(self, schedule, ac_setpoint=24.0, dh_setpoint=50.0):
        self.schedule = schedule
        self.ac_setpoint = ac_setpoint
        self.dh_setpoint = dh_setpoint

    def decide(self, t, history, forecast):
        obs = history.latest()
        home = bool(self.schedule.is_home(t))
        med = bool(self.schedule.in_meditation(t))
        window = 0
        if home and not med:
            wa = float(psychro.abs_from_rh(obs["RH"], obs["Ta"]))
            cooler = obs["To"] < obs["Ta"] - 1.0
            drier = obs["wo"] < wa - 0.5
            window = int(cooler and drier)
        if home:
            return Command(window_desired=window, ac_on=False, dh_on=False)
        return Command(window_desired=0, ac_on=True, ac_setpoint=self.ac_setpoint,
                       dh_on=True, dh_setpoint=self.dh_setpoint)


class PlannerController(Controller):
    """Baseline 3: receding-horizon planner on the learned model + forecast."""
    name = "planner"

    def __init__(self, schedule, volume_m3: float, rng: np.random.Generator,
                 theta_init: Theta | None = None,
                 planner_cfg: PlannerConfig | None = None,
                 kf_cfg: KFConfig | None = None,
                 estimate_window_h: float = 48.0):
        self.cfg = planner_cfg or PlannerConfig()
        self.planner = Planner(self.cfg, schedule, volume_m3, rng)
        self.schedule = schedule
        self.V = volume_m3
        self.theta = theta_init or Theta.prior_median()
        self.kf_cfg = kf_cfg or KFConfig(dt_min=5.0)
        self.estimate_window_h = estimate_window_h
        self._next_replan = -np.inf
        self.plan = None
        self.plans = []  # (kept by reference in the run log for replay viz)

    def set_theta(self, theta: Theta):
        self.theta = theta

    def _state_estimate(self, history: History) -> np.ndarray:
        minute = history.arrays(last_hours=self.estimate_window_h)
        try:
            data = build_kf_data(minute, self.kf_cfg)
            x, _ = estimate_state(self.theta, data, self.V, self.kf_cfg)
            return x
        except ValueError:  # too little history yet
            obs = history.latest()
            wa = float(psychro.abs_from_rh(obs["RH"], obs["Ta"]))
            return np.array([obs["Ta"], obs["Ta"], wa, wa, obs["C"]])

    def decide(self, t, history, forecast):
        if t >= self._next_replan:
            x0 = self._state_estimate(history)
            self.plan = self.planner.plan(t, x0, self.theta, forecast)
            self.plans.append(self.plan)
            self._next_replan = t + self.cfg.replan_min / 60.0

        a = self.plan.action_at(t)
        obs = history.latest()
        # Translate commanded duties into appliance modes (plan section 2.7):
        # d=1 -> cooling with a low setpoint so the compressor engages;
        # fan without d -> explicit fan-only mode (ventilation, no compressor).
        ac_on = bool(a[A_FAN] or a[A_D])
        fan_only = not bool(a[A_D])
        ac_sp = obs["Ta"] - 2.0 if a[A_D] else 30.0
        dh_on = bool(a[A_H])
        window = int(a[A_WIN])
        # Hard section-5.2 enforcement, independent of plan slot alignment:
        # meditation means no compressors, windows shut, fan only if quiet.
        if bool(self.schedule.in_meditation(t)):
            window, dh_on, fan_only = 0, False, True
            ac_on = bool(a[A_FAN]) and self.schedule.cfg.fan_quiet_enough
        return Command(window_desired=window, ac_on=ac_on,
                       ac_setpoint=float(ac_sp), ac_fan_only=fan_only,
                       dh_on=dh_on, dh_setpoint=40.0)


def make_controller(name: str, schedule, volume_m3: float,
                    rng: np.random.Generator, **kwargs) -> Controller:
    if name == "naive":
        return NaiveThermostat()
    if name == "reactive":
        return ReactiveRules(schedule)
    if name == "planner":
        return PlannerController(schedule, volume_m3, rng, **kwargs)
    raise ValueError(f"unknown controller: {name}")
