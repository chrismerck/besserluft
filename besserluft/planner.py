"""Receding-horizon planner: cross-entropy search over binary action schedules.

Decision variables: per 30-min slot over a 24 h horizon, four binaries
[window, fan, d, h]. The planner treats compressor duties d/h as directly
commanded (plan section 2.7's simpler option — the controller translates the
plan into setpoints afterward); the tradeoff is that the internal model skips
hysteresis cycling, which slightly overestimates achievable duty precision.

Constraints are enforced by projection onto the feasible set:
  - windows closed whenever away (forced shut at departure), so window
    changes only happen while home;
  - meditation window (Thu 19:00-21:30): no compressors, window closed,
    fan-only allowed iff configured quiet enough;
  - AC compressor requires the fan (d => fan).

Rollouts are vectorized over the whole candidate population, using the
*learned* theta and the *latest forecast* only (never truth).
"""

from dataclasses import dataclass, field

import numpy as np

from . import psychro
from .constants import P_AC_COMP_KW, P_AC_FAN_KW, P_DH_KW
from .model import step_euler

A_WIN, A_FAN, A_D, A_H = range(4)


@dataclass
class CostConfig:
    # comfort bands (plan section 5.3)
    T_lo_home: float = 21.0
    T_hi_home: float = 25.0
    T_lo_away: float = 16.0
    T_hi_away: float = 29.0
    rh_soft: float = 50.0
    rh_hard: float = 60.0
    co2_soft: float = 800.0
    co2_hard: float = 1200.0
    # weights (per hour of violation, quadratic in normalized excess)
    c_T: float = 1.0  # per (degC)^2 h beyond band, home
    c_T_away: float = 0.1
    c_RH_soft: float = 0.008  # per (%RH)^2 h above 50
    c_RH_hard: float = 0.05  # additional per (%RH)^2 h above 60
    c_C: float = 1.0  # per ((C-800)/200)^2 h while occupied
    c_C_hard: float = 4.0  # additional per ((C-1200)/200)^2 h
    c_E: float = 0.5  # per kWh
    c_Q: float = 1.2  # per compressor-hour while home (noise, strong quiet preference)
    c_Q_meditation: float = 500.0  # effectively hard (also projected out)
    c_switch: float = 0.02  # per actuator toggle (anti-chattering)


@dataclass
class PlannerConfig:
    horizon_h: float = 24.0
    slot_min: float = 30.0
    replan_min: float = 30.0
    substep_min: float = 5.0
    population: int = 96
    elites: int = 12
    iterations: int = 5
    prob_smooth: float = 0.6
    cost: CostConfig = field(default_factory=CostConfig)


@dataclass
class Plan:
    t0: float
    slot_times: np.ndarray  # (S,) slot start times, hours
    actions: np.ndarray  # (S, 4) ints
    traj_times: np.ndarray  # (M+1,) substep times including t0
    pred_plan: np.ndarray  # (M+1, 5) predicted states under the plan
    pred_nothing: np.ndarray  # (M+1, 5) predicted states doing nothing
    cost: float
    cost_nothing: float

    def action_at(self, t: float) -> np.ndarray:
        i = int(np.clip((t - self.t0) // ((self.slot_times[1] - self.slot_times[0])
                                          if len(self.slot_times) > 1 else 0.5),
                        0, len(self.slot_times) - 1))
        return self.actions[i]


class Planner:
    def __init__(self, cfg: PlannerConfig, schedule, volume_m3: float,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.schedule = schedule
        self.V = volume_m3
        self.rng = rng
        self._prev_actions: np.ndarray | None = None
        self._prev_t0: float | None = None

    # -- feasibility projection ----------------------------------------------

    def _project(self, acts: np.ndarray, home_slot, med_slot) -> np.ndarray:
        """Project candidate action matrices (P, S, 4) onto the feasible set."""
        acts = acts.copy()
        away = ~home_slot
        acts[:, away, A_WIN] = 0
        acts[:, med_slot, A_D] = 0
        acts[:, med_slot, A_H] = 0
        acts[:, med_slot, A_WIN] = 0
        if not self.schedule.cfg.fan_quiet_enough:
            acts[:, med_slot, A_FAN] = 0
        acts[..., A_FAN] = np.maximum(acts[..., A_FAN], acts[..., A_D])  # d => fan
        return acts

    # -- cost ------------------------------------------------------------------

    def _trajectory_cost(self, xs, acts_sub, N_sub, home_sub, med_sub, dt_h):
        """xs: (P, M, 5) states after each substep; acts_sub: (P, M, 4)."""
        c = self.cfg.cost
        Ta = xs[..., 0]
        RH = psychro.rh_from_abs(xs[..., 2], Ta)
        C = xs[..., 4]

        lo = np.where(home_sub, c.T_lo_home, c.T_lo_away)
        hi = np.where(home_sub, c.T_hi_home, c.T_hi_away)
        w_T = np.where(home_sub, c.c_T, c.c_T_away)
        cost = w_T * (np.maximum(Ta - hi, 0) ** 2 + np.maximum(lo - Ta, 0) ** 2)

        cost += c.c_RH_soft * np.maximum(RH - c.rh_soft, 0) ** 2
        cost += c.c_RH_hard * np.maximum(RH - c.rh_hard, 0) ** 2

        occ = N_sub > 0
        cost += occ * c.c_C * ((np.maximum(C - c.co2_soft, 0) / 200.0) ** 2)
        cost += occ * c.c_C_hard * ((np.maximum(C - c.co2_hard, 0) / 200.0) ** 2)

        fan, d, h = acts_sub[..., A_FAN], acts_sub[..., A_D], acts_sub[..., A_H]
        P_kw = fan * P_AC_FAN_KW + d * P_AC_COMP_KW + h * P_DH_KW
        cost += c.c_E * P_kw
        noise = np.where(med_sub, c.c_Q_meditation, np.where(home_sub, c.c_Q, 0.0))
        cost += noise * (d + h)

        return cost.sum(axis=-1) * dt_h

    def _rollout(self, x0, acts, theta, forecast, t0, sub_t, N_sub, home_sub,
                 med_sub, dt_h):
        """Simulate (P, S, 4) action matrices; returns states (P, M, 5)."""
        P, S, _ = acts.shape
        m = int(round(self.cfg.slot_min / self.cfg.substep_min))
        acts_sub = np.repeat(acts, m, axis=1)  # (P, M, 4)
        M = acts_sub.shape[1]
        To = forecast.To_at(sub_t)
        wo = forecast.wo_at(sub_t)

        x = np.broadcast_to(x0, (P, 5)).copy()
        xs = np.empty((P, M, 5))
        for j in range(M):
            a = acts_sub[:, j, :]
            x = step_euler(x, a[:, A_WIN], a[:, A_FAN], a[:, A_D], a[:, A_H],
                           To[j], wo[j], N_sub[j], 0, theta, self.V, dt_h)
            xs[:, j, :] = x
        return xs, acts_sub

    # -- seeds -----------------------------------------------------------------

    def _seed_candidates(self, S, slot_mid, home_slot, x0, forecast):
        """Deterministic candidates injected into every CEM iteration."""
        seeds = [np.zeros((S, 4), dtype=int)]
        # reactive-rules-like: window open while home when outside is cooler & drier
        Ta0, wa0 = x0[0], x0[2]
        To = forecast.To_at(slot_mid)
        wo = forecast.wo_at(slot_mid)
        reac = np.zeros((S, 4), dtype=int)
        reac[:, A_WIN] = (home_slot & (To < Ta0 - 1.0) & (wo < wa0 - 0.5)).astype(int)
        seeds.append(reac)
        if self._prev_actions is not None and self._prev_t0 is not None:
            shift = int(round((slot_mid[0] - 0.25 - self._prev_t0)
                              / (self.cfg.slot_min / 60.0)))
            prev = np.roll(self._prev_actions, -shift, axis=0)
            if 0 < shift < S:
                prev[-shift:] = 0
            seeds.append(prev.astype(int))
        return seeds

    # -- main ------------------------------------------------------------------

    def plan(self, t0: float, x0: np.ndarray, theta, forecast) -> Plan:
        cfg = self.cfg
        S = int(round(cfg.horizon_h * 60.0 / cfg.slot_min))
        slot_h = cfg.slot_min / 60.0
        sub_h = cfg.substep_min / 60.0
        m = int(round(cfg.slot_min / cfg.substep_min))
        M = S * m

        slot_times = t0 + np.arange(S) * slot_h
        slot_mid = slot_times + slot_h / 2
        sub_t = t0 + np.arange(M) * sub_h  # substep start times
        # conservative slot flags: a slot straddling a boundary counts as
        # away/meditation so constraints hold over the whole slot
        probe = [slot_times + 1e-6, slot_mid, slot_times + slot_h - 1e-6]
        home_slot = np.all([self.schedule.is_home(p) for p in probe], axis=0)
        med_slot = np.any([self.schedule.in_meditation(p) for p in probe], axis=0)
        home_sub = self.schedule.is_home(sub_t)
        med_sub = self.schedule.in_meditation(sub_t)
        N_sub = self.schedule.occupants(sub_t)

        probs = np.full((S, 4), 0.2)
        seeds = self._seed_candidates(S, slot_mid, home_slot, x0, forecast)

        best_cost, best_acts = np.inf, seeds[0]
        for _ in range(cfg.iterations):
            cand = (self.rng.random((cfg.population, S, 4)) < probs).astype(int)
            for i, s in enumerate(seeds):
                cand[i] = s
            if np.isfinite(best_cost):
                cand[len(seeds)] = best_acts
            cand = self._project(cand, home_slot, med_slot)

            xs, acts_sub = self._rollout(x0, cand, theta, forecast, t0, sub_t,
                                         N_sub, home_sub, med_sub, sub_h)
            costs = self._trajectory_cost(xs, acts_sub, N_sub, home_sub,
                                          med_sub, sub_h)
            costs += cfg.cost.c_switch * np.abs(np.diff(cand, axis=1)).sum(axis=(1, 2))

            order = np.argsort(costs)
            if costs[order[0]] < best_cost:
                best_cost = float(costs[order[0]])
                best_acts = cand[order[0]].copy()
            elite = cand[order[:cfg.elites]]
            probs = (cfg.prob_smooth * probs
                     + (1 - cfg.prob_smooth) * elite.mean(axis=0))
            probs = np.clip(probs, 0.02, 0.98)

        # predicted trajectories for logging/viz: plan vs do-nothing
        both = self._project(np.stack([best_acts, np.zeros_like(best_acts)]),
                             home_slot, med_slot)
        xs2, acts_sub2 = self._rollout(x0, both, theta, forecast, t0, sub_t,
                                       N_sub, home_sub, med_sub, sub_h)
        costs2 = self._trajectory_cost(xs2, acts_sub2, N_sub, home_sub,
                                       med_sub, sub_h)
        traj_times = np.concatenate([[t0], sub_t + sub_h])
        pred_plan = np.vstack([x0[None, :], xs2[0]])
        pred_nothing = np.vstack([x0[None, :], xs2[1]])

        self._prev_actions = best_acts
        self._prev_t0 = t0
        return Plan(t0=t0, slot_times=slot_times, actions=best_acts,
                    traj_times=traj_times, pred_plan=pred_plan,
                    pred_nothing=pred_nothing, cost=best_cost,
                    cost_nothing=float(costs2[1]))
