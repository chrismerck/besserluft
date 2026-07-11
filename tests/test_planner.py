import numpy as np

from besserluft.occupancy import OccupancyConfig, Schedule
from besserluft.params import Theta
from besserluft.planner import A_D, A_FAN, A_H, A_WIN, Planner, PlannerConfig


class StubForecast:
    """Constant hot-humid outdoor conditions."""

    def To_at(self, t):
        return np.full_like(np.asarray(t, dtype=float), 30.0)

    def wo_at(self, t):
        return np.full_like(np.asarray(t, dtype=float), 20.0)


def make_planner(fan_quiet=True, seed=0):
    cfg = PlannerConfig(population=48, iterations=3)
    sched = Schedule(OccupancyConfig(fan_quiet_enough=fan_quiet))
    return Planner(cfg, sched, 40.0, np.random.default_rng(seed)), sched


def hot_state():
    return np.array([27.0, 26.5, 14.0, 14.0, 700.0])


def test_meditation_slots_are_quiet_and_closed():
    planner, sched = make_planner()
    t0 = 3 * 24 + 18.0  # Thursday 18:00; meditation 19:00-21:30 in horizon
    plan = planner.plan(t0, hot_state(), Theta.prior_median(), StubForecast())
    slot_mid = plan.slot_times + 0.25
    med = sched.in_meditation(slot_mid)
    assert med.any()
    assert plan.actions[med][:, A_D].sum() == 0
    assert plan.actions[med][:, A_H].sum() == 0
    assert plan.actions[med][:, A_WIN].sum() == 0


def test_meditation_fan_blocked_when_audible():
    planner, sched = make_planner(fan_quiet=False)
    t0 = 3 * 24 + 18.0
    plan = planner.plan(t0, hot_state(), Theta.prior_median(), StubForecast())
    med = sched.in_meditation(plan.slot_times + 0.25)
    assert plan.actions[med][:, A_FAN].sum() == 0


def test_no_window_scheduled_while_away():
    planner, sched = make_planner()
    t0 = 2.0  # early Monday: departure at 06:00 inside horizon
    plan = planner.plan(t0, hot_state(), Theta.prior_median(), StubForecast())
    away = ~sched.is_home(plan.slot_times + 0.25)
    assert away.any()
    assert plan.actions[away][:, A_WIN].sum() == 0


def test_compressor_implies_fan():
    planner, _ = make_planner()
    plan = planner.plan(24.0, hot_state(), Theta.prior_median(), StubForecast())
    assert np.all(plan.actions[:, A_FAN] >= plan.actions[:, A_D])


def test_plan_beats_do_nothing_when_hot():
    planner, _ = make_planner()
    plan = planner.plan(24.0, hot_state(), Theta.prior_median(), StubForecast())
    assert plan.cost <= plan.cost_nothing + 1e-9
    assert plan.pred_plan.shape == plan.pred_nothing.shape
