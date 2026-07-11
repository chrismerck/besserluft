"""Physical constants, unit conventions, and shared configuration defaults.

Unit conventions used throughout the dynamics:
  - time: hours (the 1-minute physics step is dt = 1/60 h)
  - temperature: degC
  - absolute humidity w: g/m^3  (converted to kg/m^3 only inside the RH formula)
  - CO2: ppm
  - rate constants: 1/h;  heat terms q_*: K/h
"""

# Room
V_DEFAULT = 40.0  # m^3, nominal room volume (configurable)

# Air properties
RHO_CP_AIR = 1.2  # kJ/(m^3 K), volumetric heat capacity of air
R_V = 461.5  # J/(kg K), gas constant of water vapor

# Effective heat capacity of the "air node".
#
# The plan document's parameter table gives q_ac ~ 7-8 K/h and q_dh ~ 2-4 K/h
# for a 40 m^3 room; heating a bare 40 m^3 of air with ~1 kW sensible would be
# ~75 K/h, so the table's q values imply an effective air-node capacity of
# roughly 10x the pure-air value (fast-coupled surfaces lumped into the air
# node, with the slow mass node handled separately via k_m / tau_m). We follow
# the table and use this factor when converting nameplate watts to K/h priors.
C_EFF_FACTOR = 10.0


def air_node_capacity_kj_per_k(volume_m3: float) -> float:
    """Effective heat capacity of the air node in kJ/K."""
    return RHO_CP_AIR * volume_m3 * C_EFF_FACTOR


def watts_to_k_per_h(watts: float, volume_m3: float) -> float:
    """Convert a sensible heat flow in W to an air-node rate in K/h."""
    return watts * 3.6 / air_node_capacity_kj_per_k(volume_m3)


# CO2
CO2_OUTDOOR_PPM = 420.0
# G_p is in L/h of pure CO2 per person; 1 L of gas per m^3 of room = 1000 ppm,
# so dC/dt [ppm/h] = G_p * N / V * KAPPA_CO2. Sanity check: 16 L/h in 40 m^3
# sealed -> 16/40*1000 = 400 ppm/h.
KAPPA_CO2 = 1000.0

# Latent heat of vaporization (for documentation / q_dh prior derivation)
LATENT_HEAT_KJ_PER_G = 2.45

# Electrical power draw model (kW) used for the energy metric and planner cost
P_AC_FAN_KW = 0.075  # AC fan only (ventilation mode)
P_AC_COMP_KW = 0.55  # AC compressor (in addition to fan)
P_DH_KW = 0.50  # dehumidifier (compressor + fan, single unit)

# Appliance hysteresis (ground-truth simulator)
AC_HYSTERESIS_C = 0.5  # on above sp+0.5, off below sp-0.5
DH_HYSTERESIS_RH = 3.0  # on above sp+3 %RH, off below sp-3
