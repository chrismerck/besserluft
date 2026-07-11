"""CLI: run one simulation experiment and write log, metrics, and plots.

    python -m besserluft.run --scenario hot_humid --controller planner \
        --days 7 --seed 1 --out runs/demo [--replay]
"""

import argparse
import json
from pathlib import Path

from .harness import RunConfig, run_experiment, save_log
from .scenarios import FORECAST_QUALITIES, SCENARIOS
from .viz import plot_run, render_replay


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", default="hot_humid", choices=SCENARIOS)
    ap.add_argument("--forecast", default="good",
                    choices=FORECAST_QUALITIES + ["perfect"])
    ap.add_argument("--controller", default="planner",
                    choices=["naive", "reactive", "planner"])
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-learn", action="store_true",
                    help="skip batch refits (use prior medians)")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--replay", action="store_true",
                    help="render the HTML replay (slow: one frame per 2 h)")
    args = ap.parse_args(argv)

    cfg = RunConfig(scenario=args.scenario, forecast_quality=args.forecast,
                    controller=args.controller, days=args.days, seed=args.seed,
                    learn=not args.no_learn)
    out = Path(args.out or
               f"runs/{cfg.scenario}_{cfg.forecast_quality}_{cfg.controller}_s{cfg.seed}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"running: {cfg.scenario} / {cfg.forecast_quality} / {cfg.controller} "
          f"/ {cfg.days:g} days / seed {cfg.seed}")
    log = run_experiment(cfg)

    save_log(log, out / "runlog.pkl")
    (out / "metrics.json").write_text(json.dumps(log["metrics"], indent=2))
    plot_run(log, save=out / "overview.png")
    if log["plans"]:
        mid = log["t"][-1] / 2
        plot_run(log, now=float(mid), save=out / "midrun_view.png")
    if args.replay:
        page = render_replay(log, out / "replay")
        print(f"replay: {page}")

    print(json.dumps(log["metrics"], indent=2))
    print(f"outputs in {out}/")


if __name__ == "__main__":
    main()
