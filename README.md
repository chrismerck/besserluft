# besserluft

Physics-based simulation environment for single-zone home climate modeling,
learning, and forecast-aware control — **phase 1** of the home climate
modeling & control project (see the plan document). Pure simulation: no Home
Assistant, hardware, or real weather APIs; the weather/forecast interface is
designed so a real provider can slot in later.

The setting: a basement apartment with manually operated windows, a window AC
whose fresh-air intake is always open (fan ⇒ ventilation), a dehumidifier,
uncontrolled steam heat (exogenous sensor input), and a strong preference for
**quiet** while home — especially during the Thursday 19:00–21:30 meditation
group (windows closed, no compressors).

## What's here

| Piece | Module | Notes |
|---|---|---|
| Physical model | `besserluft/model.py` | 5 states (Ta, Tm, wa, wm, CO₂), ventilation coupling λ(t), forward Euler at 1 min |
| Parameters & priors | `besserluft/params.py` | 18 lognormal priors; ground truth drawn as seeded perturbation of medians |
| Weather truth + forecasts | `besserluft/weather.py` | diurnal + multi-day drift + AR(1); hourly forecast issues with lead-growing, issue- and lead-correlated errors |
| Occupancy | `besserluft/occupancy.py` | deterministic v1 schedule, meditation window, departure events |
| Ground-truth simulator | `besserluft/simulator.py` | true θ, process noise, AC/dehumidifier hysteresis, noisy sensors, duty observable via "smart plug" |
| Learner | `besserluft/learner.py` | time-varying Kalman filter likelihood + MAP over log θ; open-loop prediction-skill evaluation |
| Planner | `besserluft/planner.py` | receding-horizon CEM over binary schedules (window/fan/AC/dehumidifier), 24 h horizon, 30 min slots |
| Baselines | `besserluft/controllers.py` | naive thermostat; reactive rules (quiet-when-home + window rule) |
| Harness | `besserluft/harness.py` | 1-min loop, strict truth/belief firewall, nightly batch refits, full run logs |
| Metrics | `besserluft/metrics.py` | comfort-violation integrals, energy, compressor-minutes-while-home, meditation violations |
| Visualization | `besserluft/viz.py` | shared-axis panels: past obs, forecast ±σ band, predicted do-nothing vs plan, actuator strips, occupancy/meditation shading; HTML replay scrubber |

## Quickstart

```bash
pip install -e .          # numpy, scipy, matplotlib
python -m pytest tests/   # 34 tests, ~4 s

# one experiment (writes runlog.pkl, metrics.json, overview.png, midrun_view.png)
python -m besserluft.run --scenario hot_humid --controller planner --days 7 --seed 1

# add --replay to render the scrubbing replay (frames + index.html)
python -m besserluft.run --scenario heatwave_midweek --controller planner --days 7 --replay

# experiments
python experiments/identifiability.py --days 4 --seed 3   # probes + parameter recovery
python experiments/compare_baselines.py --scenario mild_cool_nights --days 7
python experiments/matrix.py --days 7 --seed 1            # full scenario matrix
```

A 7-day planner run takes ~2 min (including two batch refits); baselines take
seconds.

## Architecture invariant: the truth/belief firewall

`GroundTruthSim` (true θ, true weather, true latent states) is only touched by
the harness. Controllers receive exactly three things: the noisy
`Observation` stream (sensors + smart-plug duty), the latest *issued* forecast
(`ForecastSet.latest(t)` — never future truth), and the occupancy schedule.
The learner sees only the observation history. Metrics are computed on truth,
so controllers are compared on reality rather than on their own sensors.

Reproducibility: every run is fully determined by `RunConfig` (seed +
scenario); the run log carries everything needed for the replay, including
each plan the controller committed to and every forecast it saw.

## Model & implementation decisions

Deliberate choices the plan document left open (or that needed interpretation):

- **Effective air-node capacity.** The parameter table's q values (q_ac ≈ 7.5
  K/h, q_dh ≈ 3 K/h for 40 m³) imply an effective air-node heat capacity of
  ~10× bare air (fast-coupled surfaces lumped in; the slow mass node is
  separate via k_m/τ_m). We follow the table; `constants.C_EFF_FACTOR = 10`
  documents this and converts nameplate watts to K/h priors consistently.
  The bare-air appendix figure (100 W ≈ 7.5 K/h) would make hysteresis cycle
  on sub-minute timescales, which the 1-min clock can't represent.
- **Planner commands duty directly** (§2.7's simpler option). Plans are over
  binary d/h; the controller translates slot actions into setpoints (low
  setpoint ⇒ compressor forced on; setpoint 30 °C ⇒ fan-only ventilation).
  Tradeoff: the internal model ignores hysteresis cycling, so predicted duty
  is smoother than realized duty; realized comfort tracked predictions well in
  the experiments.
- **RH sensor → absolute humidity at the observation layer.** The KF stays
  linear by converting the (RH, T) reading to wa with a fixed equivalent noise
  (0.5 g/m³ for 2 %RH), rather than linearizing an RH observation model.
- **Hard §5.2 enforcement in two layers.** The CEM projection zeroes
  compressors/windows on any slot that *overlaps* the meditation window (and
  windows on any slot not fully home), and the command translation re-enforces
  the rules at 1-min resolution regardless of slot alignment. The simulator
  independently enforces physical availability (window changes only while
  home; forced closed at departure). Meditation violations are structurally
  zero for the planner and reactive baseline.
- **Appliance duty is an observed input to the learner** (as it will be via
  smart-plug power draw in deployment), so the KF never needs to model
  hysteresis.

## Results (seed-1 demo runs)

### Parameter learning & identifiability (`experiments/identifiability.py`)

4 days of scripted probes (window opening, AC-off cooldown, dehumidifier-off
RH rebound, fan-only block), then MAP over all 18 parameters:

- 16/18 parameters recovered within ~15% of truth; all within 0.5 prior σ.
- q_h (steam heat) stays at its prior — unidentifiable in summer, as expected.
- Open-loop prediction RMSE (the actual success metric), MAP vs prior-median
  model: **0.12 vs 1.21 °C** (Ta), **2.2 vs 12.5 %RH**, **26 vs 309 ppm** CO₂
  at 12 h; similar at 48 h.

### Baselines vs planner (7 days, `experiments/matrix.py`)

See `runs/matrix/summary.md` after running; the headline (mild week with cool
nights, good forecasts):

| metric | naive | reactive | planner |
|---|---|---|---|
| °C·h above band (home) | 0 | 5.5 | 4.6 |
| %RH·h above 60 | 0 | 1134 | 19 |
| ppm·h CO₂ > 800 (occupied) | 4083 | 21226 | 13223 |
| energy (kWh) | 42.4 | 15.7 | 30.4 |
| compressor-min while home | 2201 | 0 | 1843 |
| meditation violations (min) | 109 | 0 | **0** |

The planner holds RH (the basement's key comfort problem) at a fraction of the
reactive baseline's violations while using ~28% less energy than naive and
shifting compressor time toward away hours. Naive is comfortable but loud
(109 min of compressor noise *during meditation*) and expensive.

### Observed emergent behaviors

- **Pre-cooling/pre-drying during away hours** before the evening return, and
  ahead of forecast heat (visible in `midrun_view.png` action strips).
- **CO₂ pre-flush before meditation** (fan/window beforehand, ~700 ppm at
  19:00) and fan-only ventilation *during* it. Note the physics: 6 people in
  40 m³ generate ~2400 ppm/h; with windows shut and ~1.3 ACH total, steady
  state is ~2300 ppm — no admissible policy keeps meditation CO₂ under 1200.
  Pre-flushing only buys the first half hour. This is a real finding about
  the room, not a planner failure.
- **Free cooling via windows** on mild nights when home (window opens when
  outside is cooler and drier).

## Repo layout

```
besserluft/          the package (model, weather, learner, planner, harness, viz)
experiments/         scripted studies: identifiability, baseline comparison, matrix
tests/               unit + smoke tests
runs/                experiment outputs (gitignored)
```

## v2 / non-goals (per plan §10)

Not in phase 1: HA integration, multi-room, winter humidification, steam-heat
control, probabilistic occupancy. Noted v2 refinements: ground-coupling term
k_g(T_g − Ta), slowly-varying g₀ (rain), coil-temperature-dependent latent
removal, stack-effect γ, forecast-ensemble robust planning (CVaR), MCMC/Laplace
parameter uncertainty.
