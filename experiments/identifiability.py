"""Identifiability probes (plan section 6): run scripted excitation
maneuvers, fit theta by MAP, and report recovery + prediction skill.

Probes exercised over the run:
  - overnight unoccupied CO2 decay (lambda_0) — happens during away hours
  - deliberate 1-hour window opening while home (lambda_w)
  - AC forced on for the afternoon, then off overnight cooldown (k_e, k_m, tau_m)
  - dehumidifier forced on then off -> RH rebound (k_w, tau_w, g_0)
  - fan-only ventilation block (lambda_ac)

    python experiments/identifiability.py --days 4 --seed 3
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from besserluft.controllers import Controller
from besserluft.harness import RunConfig, run_experiment, save_log
from besserluft.learner import KFConfig, build_kf_data, fit_map, prediction_skill
from besserluft.params import PARAM_NAMES, Theta, default_priors
from besserluft.simulator import Command
from besserluft.viz import plot_run


class ScriptedProbes(Controller):
    """Deterministic daily excitation schedule (repeats with a 2-day period)."""
    name = "probes"

    def decide(self, t, history, forecast):
        day = int(t // 24) % 2
        hod = t % 24.0
        cmd = Command()
        if day == 0:
            if 19.0 <= hod < 20.0:  # window probe while home
                cmd.window_desired = 1
            if 12.0 <= hod < 17.0:  # AC compressor probe (away), then cooldown
                cmd.ac_on, cmd.ac_setpoint = True, 16.0
        else:
            if 0.0 <= hod < 8.0:  # dehumidifier probe, then RH rebound
                cmd.dh_on, cmd.dh_setpoint = True, 35.0
            if 19.0 <= hod < 21.0:  # fan-only ventilation probe while home
                cmd.ac_on, cmd.ac_fan_only = True, True
        return cmd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="hot_humid")
    ap.add_argument("--days", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--maxiter", type=int, default=80)
    ap.add_argument("--out", default="runs/identifiability")
    args = ap.parse_args(argv)

    out = Path(args.out) / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    cfg = RunConfig(scenario=args.scenario, days=args.days, seed=args.seed,
                    learn=False, controller="probes")
    log = run_experiment(cfg, controller=ScriptedProbes())
    save_log(log, out / "runlog.pkl")
    plot_run(log, save=out / "overview.png", title="identifiability probes")

    kf_cfg = KFConfig(dt_min=10.0)
    data = build_kf_data(log["history_minute"], kf_cfg)
    print("\nfitting MAP (this takes a minute or two)...")
    fit = fit_map(data, cfg.volume_m3, kf_cfg, maxiter=args.maxiter)

    priors = default_priors(cfg.volume_m3)
    truth, est = log["theta_true"], fit.theta.as_dict()
    print(f"\n{'param':8s}{'prior med':>11s}{'true':>11s}{'MAP':>11s}"
          f"{'MAP/true':>10s}{'|log err| / sigma':>19s}")
    print("-" * 70)
    rows = []
    for name in PARAM_NAMES:
        ratio = est[name] / truth[name]
        z = abs(np.log(ratio)) / priors[name].sigma_log
        rows.append(f"{name:8s}{priors[name].median:11.3g}{truth[name]:11.3g}"
                    f"{est[name]:11.3g}{ratio:10.2f}{z:19.2f}")
        print(rows[-1])

    horizons = (12.0, 48.0)
    skill_map = prediction_skill(fit.theta, data, cfg.volume_m3, horizons, kf_cfg)
    skill_prior = prediction_skill(Theta.prior_median(), data, cfg.volume_m3,
                                   horizons, kf_cfg)
    print("\nopen-loop prediction RMSE on held-out segments "
          "(MAP vs prior-median model):")
    lines = []
    for h in horizons:
        for ch, unit in [("Ta", "degC"), ("RH", "%"), ("C", "ppm")]:
            lines.append(f"  {h:4.0f} h  {ch:3s}: {skill_map[h][ch]:8.2f} "
                         f"vs {skill_prior[h][ch]:8.2f} {unit}")
            print(lines[-1])

    (out / "report.txt").write_text("\n".join(rows + [""] + lines) + "\n")
    print(f"\noutputs in {out}/")


if __name__ == "__main__":
    main()
