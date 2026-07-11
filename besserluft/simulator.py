"""Ground-truth simulator: true physics + appliance hysteresis + noisy sensors.

This module is the "truth" side of the firewall. Controllers never see its
internals — the harness passes them only the Observation stream (and
forecasts). True latent states are logged for evaluation only.
"""

from dataclasses import dataclass

import numpy as np

from . import psychro
from .constants import AC_HYSTERESIS_C, DH_HYSTERESIS_RH
from .model import I_C, I_TA, I_WA, step_euler
from .occupancy import Schedule
from .weather import WeatherTruth


@dataclass
class Command:
    """What the controller can actually command each minute."""
    window_desired: int = 0  # occupant opens/closes only when home
    ac_on: bool = False  # AC powered: fan (and fresh-air intake) runs
    ac_setpoint: float = 24.0  # degC; compressor cycles on hysteresis
    ac_fan_only: bool = False  # explicit fan mode: ventilation, compressor locked out
    dh_on: bool = False  # dehumidifier powered
    dh_setpoint: float = 50.0  # %RH


@dataclass
class Observation:
    """What the agent sees each minute (sensors + smart-plug duty)."""
    t: float  # hours since start
    Ta: float  # degC, noisy
    RH: float  # %, noisy
    C: float  # ppm, noisy
    To: float  # outdoor temperature, noisy (weather station)
    Tdp: float  # outdoor dew point, noisy
    wo: float  # derived outdoor abs humidity (g/m^3)
    window: int  # contact sensor (exact)
    fan: int  # AC fan running (smart plug)
    d: int  # AC compressor duty (smart-plug power draw)
    h: int  # dehumidifier duty (smart-plug power draw)
    N: int  # occupancy (schedule/motion)
    steam: int  # steam-heat activity sensor


@dataclass
class SensorConfig:
    sigma_Ta: float = 0.2
    sigma_RH: float = 2.0
    sigma_C: float = 30.0
    sigma_To: float = 0.3
    sigma_Tdp: float = 0.3


@dataclass
class ProcessNoiseConfig:
    """Per-sqrt-hour std devs for [Ta, Tm, wa, wm, C]."""
    stds: tuple = (0.08, 0.04, 0.15, 0.08, 12.0)


class GroundTruthSim:
    def __init__(self, theta_true, weather: WeatherTruth, schedule: Schedule,
                 rng: np.random.Generator, volume_m3: float,
                 sensors: SensorConfig | None = None,
                 process_noise: ProcessNoiseConfig | None = None,
                 dt_min: float = 1.0, x0=None, steam_fn=None):
        self.theta = theta_true
        self.weather = weather
        self.schedule = schedule
        self.rng = rng
        self.V = volume_m3
        self.sensors = sensors or SensorConfig()
        self.q_stds = np.array((process_noise or ProcessNoiseConfig()).stds)
        self.dt_h = dt_min / 60.0
        self.steam_fn = steam_fn or (lambda t: 0)

        self.t = 0.0
        if x0 is None:
            wa0 = psychro.abs_from_rh(60.0, 24.0)
            x0 = np.array([24.0, 24.0, wa0, wa0, 500.0])
        self.x = np.asarray(x0, dtype=float).copy()

        self.window = 0
        self.ac_comp = False  # hysteresis latch
        self.dh_comp = False

    # -- appliance hysteresis ------------------------------------------------

    def _update_ac(self, cmd: Command):
        if not cmd.ac_on or cmd.ac_fan_only:
            self.ac_comp = False
            return
        Ta = self.x[I_TA]
        if Ta > cmd.ac_setpoint + AC_HYSTERESIS_C:
            self.ac_comp = True
        elif Ta < cmd.ac_setpoint - AC_HYSTERESIS_C:
            self.ac_comp = False

    def _update_dh(self, cmd: Command):
        if not cmd.dh_on:
            self.dh_comp = False
            return
        rh = float(psychro.rh_from_abs(self.x[I_WA], self.x[I_TA]))
        if rh > cmd.dh_setpoint + DH_HYSTERESIS_RH:
            self.dh_comp = True
        elif rh < cmd.dh_setpoint - DH_HYSTERESIS_RH:
            self.dh_comp = False

    # -- main step -----------------------------------------------------------

    def step(self, cmd: Command) -> Observation:
        """Advance one physics step and return the observation at the new time."""
        home = bool(self.schedule.is_home(self.t))

        # Window state changes only while someone is home; the "leaving" event
        # forces windows closed at departure (reminder assumed heeded).
        if home:
            self.window = int(cmd.window_desired)
        if bool(self.schedule.is_departure(self.t, self.dt_h)):
            self.window = 0

        self._update_ac(cmd)
        self._update_dh(cmd)

        fan = 1 if cmd.ac_on else 0
        d = 1 if self.ac_comp else 0
        h = 1 if self.dh_comp else 0
        N = int(self.schedule.occupants(self.t))
        steam = int(self.steam_fn(self.t))
        To = float(self.weather.To_at(self.t))
        wo = float(self.weather.wo_at(self.t))

        self.x = step_euler(self.x, self.window, fan, d, h, To, wo, N, steam,
                            self.theta, self.V, self.dt_h)
        self.x = self.x + self.q_stds * np.sqrt(self.dt_h) * self.rng.standard_normal(5)
        self.x[I_WA] = max(self.x[I_WA], 0.2)
        self.x[3] = max(self.x[3], 0.2)
        self.x[I_C] = max(self.x[I_C], 0.0)

        self.t += self.dt_h

        s = self.sensors
        Ta_obs = self.x[I_TA] + s.sigma_Ta * self.rng.standard_normal()
        rh_true = float(psychro.rh_from_abs(self.x[I_WA], self.x[I_TA]))
        RH_obs = float(np.clip(rh_true + s.sigma_RH * self.rng.standard_normal(), 1.0, 100.0))
        C_obs = self.x[I_C] + s.sigma_C * self.rng.standard_normal()
        To_obs = float(self.weather.To_at(self.t)) + s.sigma_To * self.rng.standard_normal()
        Tdp_obs = float(self.weather.Tdp_at(self.t)) + s.sigma_Tdp * self.rng.standard_normal()
        Tdp_obs = min(Tdp_obs, To_obs - 0.1)

        return Observation(
            t=self.t, Ta=float(Ta_obs), RH=RH_obs, C=float(C_obs),
            To=To_obs, Tdp=Tdp_obs,
            wo=float(psychro.abs_from_dewpoint(Tdp_obs, To_obs)),
            window=self.window, fan=fan, d=d, h=h,
            N=int(self.schedule.occupants(self.t)), steam=steam,
        )

    def true_state(self) -> np.ndarray:
        """For evaluation/logging only — never passed to controllers."""
        return self.x.copy()
