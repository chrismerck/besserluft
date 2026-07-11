import numpy as np

from besserluft import psychro


def test_psat_magnus_reference():
    # ~2.34 kPa at 20 C, ~1.23 kPa at 10 C
    assert abs(psychro.p_sat(20.0) - 2340) < 30
    assert abs(psychro.p_sat(10.0) - 1230) < 20


def test_rh_abs_roundtrip():
    for T in [10.0, 20.0, 26.0, 32.0]:
        for rh in [20.0, 50.0, 80.0]:
            w = psychro.abs_from_rh(rh, T)
            assert abs(float(psychro.rh_from_abs(w, T)) - rh) < 1e-9


def test_dewpoint_roundtrip():
    T = 25.0
    for tdp in [5.0, 15.0, 22.0]:
        w = psychro.abs_from_dewpoint(tdp, T)
        assert abs(float(psychro.dewpoint_from_abs(w, T)) - tdp) < 1e-6


def test_saturation_magnitude():
    # ~17.3 g/m^3 at 20 C, ~30.4 g/m^3 at 30 C (standard tables)
    assert abs(float(psychro.abs_humidity_at_saturation(20.0)) - 17.3) < 0.5
    assert abs(float(psychro.abs_humidity_at_saturation(30.0)) - 30.4) < 0.8
