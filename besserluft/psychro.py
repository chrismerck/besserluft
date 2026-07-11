"""Psychrometric conversions between absolute humidity (g/m^3), RH, and dew point.

All functions are numpy-vectorized.
"""

import numpy as np

from .constants import R_V


def p_sat(T_c):
    """Saturation vapor pressure in Pa (Magnus formula), T in degC."""
    T_c = np.asarray(T_c, dtype=float)
    return 610.94 * np.exp(17.625 * T_c / (T_c + 243.04))


def abs_humidity_at_saturation(T_c):
    """Saturation absolute humidity in g/m^3 at temperature T (degC)."""
    T_k = np.asarray(T_c, dtype=float) + 273.15
    return p_sat(T_c) / (R_V * T_k) * 1000.0  # kg/m^3 -> g/m^3


def rh_from_abs(w_g_m3, T_c):
    """RH in percent from absolute humidity (g/m^3) and temperature (degC)."""
    w_kg = np.asarray(w_g_m3, dtype=float) / 1000.0
    T_k = np.asarray(T_c, dtype=float) + 273.15
    return w_kg * R_V * T_k / p_sat(T_c) * 100.0


def abs_from_rh(rh_pct, T_c):
    """Absolute humidity (g/m^3) from RH (%) and temperature (degC)."""
    rh = np.asarray(rh_pct, dtype=float)
    T_k = np.asarray(T_c, dtype=float) + 273.15
    return rh / 100.0 * p_sat(T_c) / (R_V * T_k) * 1000.0


def abs_from_dewpoint(T_dp_c, T_air_c):
    """Absolute humidity (g/m^3) from dew point (degC) at air temperature T (degC).

    Vapor pressure equals saturation pressure at the dew point; density uses
    the actual air temperature.
    """
    T_k = np.asarray(T_air_c, dtype=float) + 273.15
    return p_sat(T_dp_c) / (R_V * T_k) * 1000.0


def dewpoint_from_abs(w_g_m3, T_air_c):
    """Dew point (degC) from absolute humidity (g/m^3) at air temperature T (degC).

    Inverts the Magnus formula.
    """
    w_kg = np.asarray(w_g_m3, dtype=float) / 1000.0
    T_k = np.asarray(T_air_c, dtype=float) + 273.15
    e = np.maximum(w_kg * R_V * T_k, 1e-6)  # vapor pressure, Pa
    ln = np.log(e / 610.94)
    return 243.04 * ln / (17.625 - ln)
