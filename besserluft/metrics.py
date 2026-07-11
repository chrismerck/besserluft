"""Per-run evaluation metrics (plan section 7), computed on ground truth."""

import numpy as np

from . import psychro
from .constants import P_AC_COMP_KW, P_AC_FAN_KW, P_DH_KW


def compute_metrics(log: dict) -> dict:
    """Comfort-violation integrals, energy, quietness, meditation violations.

    Computed from the *true* states so controllers are compared on reality,
    not on their own sensors.
    """
    t = log["t"]
    dt_h = float(t[1] - t[0])
    Ta = log["x_true"][:, 0]
    RH = psychro.rh_from_abs(log["x_true"][:, 2], Ta)
    C = log["x_true"][:, 4]
    home = log["home"].astype(bool)
    med = log["meditation"].astype(bool)
    occupied = log["N"] > 0
    fan, d, h = log["fan"], log["d"], log["h"]
    window = log["window"]

    degC_h_above = float(np.sum(np.maximum(Ta - 25.0, 0) * home) * dt_h)
    degC_h_below = float(np.sum(np.maximum(21.0 - Ta, 0) * home) * dt_h)
    rh_h_above_60 = float(np.sum(np.maximum(RH - 60.0, 0)) * dt_h)
    rh_h_above_50 = float(np.sum(np.maximum(RH - 50.0, 0)) * dt_h)
    co2_h_above_800 = float(np.sum(np.maximum(C - 800.0, 0) * occupied) * dt_h)
    co2_h_above_1200 = float(np.sum(np.maximum(C - 1200.0, 0) * occupied) * dt_h)

    energy_kwh = float(np.sum(fan * P_AC_FAN_KW + d * P_AC_COMP_KW + h * P_DH_KW) * dt_h)
    compressor_min_home = float(np.sum(((d + h) > 0) & home) * dt_h * 60.0)
    med_violation_min = float(np.sum(((d > 0) | (h > 0) | (window > 0)) & med)
                              * dt_h * 60.0)

    return {
        "degC_hours_above_band_home": round(degC_h_above, 2),
        "degC_hours_below_band_home": round(degC_h_below, 2),
        "rh_pct_hours_above_60": round(rh_h_above_60, 1),
        "rh_pct_hours_above_50": round(rh_h_above_50, 1),
        "co2_ppm_hours_above_800_occupied": round(co2_h_above_800, 0),
        "co2_ppm_hours_above_1200_occupied": round(co2_h_above_1200, 0),
        "energy_kwh": round(energy_kwh, 2),
        "compressor_minutes_while_home": round(compressor_min_home, 0),
        "meditation_violation_minutes": round(med_violation_min, 1),
        "mean_Ta_home": round(float(Ta[home].mean()), 2) if home.any() else None,
        "mean_RH": round(float(RH.mean()), 1),
        "max_co2_occupied": round(float(C[occupied].max()), 0) if occupied.any() else None,
    }
