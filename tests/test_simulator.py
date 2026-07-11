import numpy as np

from besserluft.occupancy import Schedule
from besserluft.params import sample_truth
from besserluft.scenarios import weather_config
from besserluft.simulator import Command, GroundTruthSim, SensorConfig
from besserluft.weather import WeatherTruth


def make_sim(seed=0, t0_offset_steps=0):
    rng = np.random.default_rng(seed)
    theta = sample_truth(rng)
    weather = WeatherTruth(weather_config("hot_humid"), 3.0, np.random.default_rng(1))
    sim = GroundTruthSim(theta, weather, Schedule(), rng, 40.0)
    for _ in range(t0_offset_steps):
        sim.step(Command())
    return sim


def test_window_only_changes_while_home():
    sim = make_sim()
    # advance to Monday noon (away)
    for _ in range(12 * 60):
        sim.step(Command())
    obs = sim.step(Command(window_desired=1))
    assert obs.window == 0  # nobody home to open it
    # advance to evening (home)
    for _ in range(7 * 60):
        sim.step(Command())
    obs = sim.step(Command(window_desired=1))
    assert obs.window == 1


def test_window_forced_closed_at_departure():
    sim = make_sim()
    # home until 06:00; open the window at 05:00
    for _ in range(5 * 60):
        sim.step(Command(window_desired=1))
    assert sim.window == 1
    # cross the 06:00 departure while still desiring open
    for _ in range(90):
        obs = sim.step(Command(window_desired=1))
    assert obs.window == 0


def test_ac_hysteresis_cycles():
    sim = make_sim()
    sim.x[0] = sim.x[1] = 28.0  # start hot so the compressor engages
    duties, temps = [], []
    for _ in range(6 * 60):
        obs = sim.step(Command(ac_on=True, ac_setpoint=25.0))
        duties.append(obs.d)
        temps.append(sim.x[0])
    duties = np.array(duties)
    assert duties.max() == 1  # compressor engaged while hot
    assert duties.min() == 0  # and shut off after reaching the band
    # once cooled below sp - delta the compressor stays off until re-warming
    assert min(temps) < 25.0 - 0.4
    assert temps[-1] < 26.5  # regulated near/below the setpoint


def test_fan_only_never_runs_compressor():
    """Regression: fan-only mode keeps the compressor off even in a hot room
    (the old setpoint-30 emulation engaged it above 30.5 C — e.g. heat waves,
    violating the meditation quiet rule)."""
    sim = make_sim()
    sim.x[0] = sim.x[1] = 32.0
    for _ in range(120):
        obs = sim.step(Command(ac_on=True, ac_fan_only=True, ac_setpoint=24.0))
        assert obs.d == 0
        assert obs.fan == 1


def test_duty_zero_when_powered_off():
    sim = make_sim()
    for _ in range(60):
        obs = sim.step(Command(ac_on=False, dh_on=False))
        assert obs.d == 0 and obs.h == 0 and obs.fan == 0


def test_observation_noise_present():
    sim = make_sim()
    tas = [sim.step(Command()).Ta for _ in range(120)]
    # noisy: minute-to-minute jitter should reflect the 0.2 C sensor sigma
    assert 0.05 < np.std(np.diff(tas)) < 1.0
