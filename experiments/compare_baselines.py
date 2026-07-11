"""Run the three controllers on one scenario and print the required metric table.

    python experiments/compare_baselines.py --scenario mild_cool_nights --days 7
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from besserluft.harness import RunConfig, run_experiment, save_log
from besserluft.scenarios import SCENARIOS
from besserluft.viz import plot_run

METRIC_KEYS = [
    "degC_hours_above_band_home",
    "rh_pct_hours_above_60",
    "co2_ppm_hours_above_800_occupied",
    "energy_kwh",
    "compressor_minutes_while_home",
    "meditation_violation_minutes",
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="mild_cool_nights", choices=SCENARIOS)
    ap.add_argument("--forecast", default="good")
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/compare")
    args = ap.parse_args(argv)

    out = Path(args.out) / f"{args.scenario}_{args.forecast}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for controller in ["naive", "reactive", "planner"]:
        print(f"\n=== {controller} ===")
        cfg = RunConfig(scenario=args.scenario, forecast_quality=args.forecast,
                        controller=controller, days=args.days, seed=args.seed)
        log = run_experiment(cfg)
        results[controller] = log["metrics"]
        save_log(log, out / f"{controller}.pkl")
        plot_run(log, save=out / f"{controller}.png")

    header = f"{'metric':42s}" + "".join(f"{c:>12s}" for c in results)
    lines = [header, "-" * len(header)]
    for key in METRIC_KEYS:
        lines.append(f"{key:42s}" + "".join(
            f"{results[c][key]:12g}" for c in results))
    table = "\n".join(lines)
    print("\n" + table)
    (out / "comparison.txt").write_text(table + "\n")
    (out / "comparison.json").write_text(json.dumps(results, indent=2))
    print(f"\noutputs in {out}/")


if __name__ == "__main__":
    main()
