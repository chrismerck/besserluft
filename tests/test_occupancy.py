import numpy as np

from besserluft.occupancy import Schedule


def test_schedule_basics():
    s = Schedule()
    assert not s.is_home(12.0)  # Monday noon: away
    assert s.is_home(19.0)  # Monday evening
    assert s.is_home(3.0)  # Monday early morning
    assert s.is_home(5 * 24 + 12.0)  # Saturday noon: home (weekend)
    assert s.occupants(12.0) == 0
    assert s.occupants(19.0) == 1


def test_meditation_thursday():
    s = Schedule()
    thu = 3 * 24
    assert s.in_meditation(thu + 20.0)
    assert not s.in_meditation(thu + 18.5)
    assert not s.in_meditation(thu + 21.6)
    assert not s.in_meditation(4 * 24 + 20.0)  # Friday
    assert s.occupants(thu + 20.0) == 6


def test_departure_detection():
    s = Schedule()
    dt = 1 / 60.0
    assert s.is_departure(6.0 - dt / 2, dt)  # Monday 06:00 departure
    assert not s.is_departure(12.0, dt)
    # weekend: no departure at 06:00
    assert not s.is_departure(5 * 24 + 6.0 - dt / 2, dt)


def test_vectorized():
    s = Schedule()
    t = np.arange(0, 7 * 24, 0.5)
    n = s.occupants(t)
    assert n.max() == 6 and n.min() == 0
    assert s.is_home(t).dtype == bool
