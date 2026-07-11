"""Run the initial scenario matrix (plan section 9):
{4 summer scenarios} x {good, mediocre forecasts} x {3 controllers}.

The baselines don't consume forecasts, so they run once per scenario; the
planner runs once per forecast quality. Writes a markdown summary table.

    python experiments/matrix.py --days 7 --seed 1
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from besserluft.harness import RunConfig, run_experiment, save_log
from besserluft.scenarios import FORECAST_QUALITIES, SCENARIOS

METRIC_KEYS = [
    ("degC_hours_above_band_home", "°C·h > band (home)"),
    ("rh_pct_hours_above_60", "%RH·h > 60"),
    ("co2_ppm_hours_above_800_occupied", "ppm·h > 800 (occ.)"),
    ("energy_kwh", "energy kWh"),
    ("compressor_minutes_while_home", "compressor min (home)"),
    ("meditation_violation_minutes", "meditation viol. min"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="runs/matrix")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for scenario in SCENARIOS:
        for label, controller, quality in (
                [("naive", "naive", "good"), ("reactive", "reactive", "good")]
                + [(f"planner/{q}", "planner", q) for q in FORECAST_QUALITIES]):
            print(f"\n=== {scenario} / {label} ===")
            cfg = RunConfig(scenario=scenario, forecast_quality=quality,
                            controller=controller, days=args.days,
                            seed=args.seed)
            log = run_experiment(cfg, verbose=False)
            results[(scenario, label)] = log["metrics"]
            save_log(log, out / f"{scenario}__{label.replace('/', '_')}.pkl")
            print(json.dumps(log["metrics"], indent=2))

    cols = ["naive", "reactive"] + [f"planner/{q}" for q in FORECAST_QUALITIES]
    lines = []
    for scenario in SCENARIOS:
        lines.append(f"\n### {scenario} ({args.days:g} days, seed {args.seed})\n")
        lines.append("| metric | " + " | ".join(cols) + " |")
        lines.append("|---" * (len(cols) + 1) + "|")
        for key, pretty in METRIC_KEYS:
            row = [f"{results[(scenario, c)][key]:g}" for c in cols]
            lines.append(f"| {pretty} | " + " | ".join(row) + " |")
    md = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(md)
    (out / "summary.json").write_text(
        json.dumps({f"{s}::{c}": m for (s, c), m in results.items()}, indent=2))
    print(md)
    print(f"outputs in {out}/")


if __name__ == "__main__":
    main()
