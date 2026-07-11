"""Deterministic v1 occupancy schedule (swappable; see plan section 5).

Time is measured in hours from simulation start; day 0 is a Monday.

- Home 18:00-06:00 every day; away 06:00-18:00 on weekdays; home all day on
  weekends.
- Meditation group: Thursdays 19:00-21:30, N = 6 (configurable).
- Otherwise N = 1 when home, 0 when away.
"""

from dataclasses import dataclass

import numpy as np

THURSDAY = 3  # day 0 = Monday
MEDITATION_START_H = 19.0
MEDITATION_END_H = 21.5


@dataclass
class OccupancyConfig:
    meditation_occupants: int = 6
    fan_quiet_enough: bool = True  # AC fan-only allowed during meditation


class Schedule:
    """Vectorized deterministic schedule. All methods accept scalar or array t (hours)."""

    def __init__(self, cfg: OccupancyConfig | None = None):
        self.cfg = cfg or OccupancyConfig()

    def day_of_week(self, t):
        return (np.asarray(t, dtype=float) // 24.0).astype(int) % 7

    def hour_of_day(self, t):
        return np.asarray(t, dtype=float) % 24.0

    def is_home(self, t):
        hod = self.hour_of_day(t)
        dow = self.day_of_week(t)
        weekend = dow >= 5
        return weekend | (hod < 6.0) | (hod >= 18.0)

    def in_meditation(self, t):
        hod = self.hour_of_day(t)
        dow = self.day_of_week(t)
        return (dow == THURSDAY) & (hod >= MEDITATION_START_H) & (hod < MEDITATION_END_H)

    def occupants(self, t):
        home = self.is_home(t)
        med = self.in_meditation(t)
        n = np.where(med, self.cfg.meditation_occupants, np.where(home, 1, 0))
        return n if np.ndim(t) else int(n)

    def is_departure(self, t, dt_h):
        """True if a home -> away transition occurs in (t, t + dt_h]."""
        return self.is_home(t) & ~self.is_home(np.asarray(t, dtype=float) + dt_h)
