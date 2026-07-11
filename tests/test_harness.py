import numpy as np

from besserluft.harness import RunConfig, run_experiment


def test_short_run_naive_smoke():
    cfg = RunConfig(scenario="hot_humid", controller="naive", days=0.3,
                    seed=7, learn=False)
    log = run_experiment(cfg, verbose=False)
    m = log["metrics"]
    assert m["energy_kwh"] > 0  # naive runs appliances continuously
    assert log["x_true"].shape[0] == round(0.3 * 24 * 60)
    assert np.all(np.isfinite(log["x_true"]))


def test_short_run_reactive_meditation_clean():
    # cover a Thursday: start-of-week run of 4.0 days includes meditation
    cfg = RunConfig(scenario="mild_cool_nights", controller="reactive",
                    days=4.0, seed=2, learn=False)
    log = run_experiment(cfg, verbose=False)
    assert log["metrics"]["meditation_violation_minutes"] == 0.0


def test_reproducibility():
    cfg = RunConfig(scenario="hot_dry", controller="naive", days=0.2, seed=11,
                    learn=False)
    a = run_experiment(cfg, verbose=False)
    b = run_experiment(cfg, verbose=False)
    assert np.allclose(a["x_true"], b["x_true"])
    assert a["metrics"] == b["metrics"]
