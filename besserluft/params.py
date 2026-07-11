"""Model parameters theta: prior specification, sampling of ground truth, vector I/O.

All parameters are positive; priors are independent lognormals specified by
(median, sigma_log). Inference works in log space.
"""

from dataclasses import dataclass

import numpy as np

from .constants import V_DEFAULT, watts_to_k_per_h


@dataclass(frozen=True)
class Prior:
    median: float
    sigma_log: float
    description: str = ""

    @property
    def mu_log(self) -> float:
        return float(np.log(self.median))


def default_priors(volume_m3: float = V_DEFAULT) -> dict:
    """Priors from the plan document (section 3)."""
    # Nameplate-derived medians
    q_ac_med = 7.5  # K/h: 5000 BTU/h * SHR 0.7 on the effective air node
    q_dh_med = 3.0  # K/h: ~500 W electrical + ~400 W latent heat dump
    q_p_med = watts_to_k_per_h(75.0, volume_m3)  # per-person sensible
    return {
        "lam0": Prior(0.3, 0.5, "infiltration ACH"),
        "lam_w": Prior(3.0, 0.5, "window ACH"),
        "lam_ac": Prior(0.7, 0.4, "AC fresh-air intake ACH"),
        "ke": Prior(0.1, 0.5, "envelope loss (1/h)"),
        "km": Prior(0.3, 0.6, "air<->mass thermal coupling (1/h)"),
        "tau_m": Prior(8.0, 0.5, "thermal mass time constant (h)"),
        "q_ac": Prior(q_ac_med, 0.15, "AC sensible cooling (K/h)"),
        "q_dh": Prior(q_dh_med, 0.3, "dehumidifier heat dump (K/h)"),
        "q_h": Prior(2.0, 0.7, "steam heat input (K/h)"),
        "q_int": Prior(0.3, 0.7, "baseline internal gains (K/h)"),
        "q_p": Prior(q_p_med, 0.15, "per-person sensible gain (K/h)"),
        "g_p": Prior(50.0, 0.15, "per-person moisture (g/h)"),
        "g0": Prior(30.0, 0.8, "basement moisture intrusion (g/h) - key unknown"),
        "m_ac": Prior(300.0, 0.6, "AC latent removal (g/h)"),
        "m_dh": Prior(470.0, 0.4, "dehumidifier removal (g/h), derated from 30 pt/day"),
        "kw": Prior(0.2, 0.7, "air<->buffer moisture coupling (1/h)"),
        "tau_w": Prior(12.0, 0.6, "moisture buffer time constant (h)"),
        "G_p": Prior(16.0, 0.1, "per-person CO2 (L/h)"),
    }


PARAM_NAMES = list(default_priors().keys())


class Theta:
    """A concrete parameter set. Access values as attributes (theta.lam0)."""

    def __init__(self, values: dict):
        missing = set(PARAM_NAMES) - set(values)
        if missing:
            raise ValueError(f"missing parameters: {missing}")
        self._values = {k: float(values[k]) for k in PARAM_NAMES}
        # gamma (stack effect) is fixed to 0 in v1
        self.gamma = 0.0

    def __getattr__(self, name):
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raise AttributeError(name)

    def as_dict(self) -> dict:
        return dict(self._values)

    def to_vector(self) -> np.ndarray:
        return np.array([self._values[k] for k in PARAM_NAMES])

    def to_log_vector(self) -> np.ndarray:
        return np.log(self.to_vector())

    @classmethod
    def from_vector(cls, vec) -> "Theta":
        return cls(dict(zip(PARAM_NAMES, np.asarray(vec, dtype=float))))

    @classmethod
    def from_log_vector(cls, logvec) -> "Theta":
        return cls.from_vector(np.exp(np.asarray(logvec, dtype=float)))

    @classmethod
    def prior_median(cls, priors: dict | None = None) -> "Theta":
        priors = priors or default_priors()
        return cls({k: p.median for k, p in priors.items()})

    def __repr__(self):
        body = ", ".join(f"{k}={v:.4g}" for k, v in self._values.items())
        return f"Theta({body})"


def sample_truth(rng: np.random.Generator, priors: dict | None = None,
                 spread: float = 0.3) -> Theta:
    """Draw ground-truth parameters as a fixed perturbation of prior medians.

    Each true value = median * exp(s * z) with z ~ N(0,1) and
    s = min(spread, prior sigma_log), so tightly-known parameters (nameplate
    values) are not perturbed more than their prior allows.
    """
    priors = priors or default_priors()
    values = {}
    for name, p in priors.items():
        s = min(spread, p.sigma_log)
        values[name] = p.median * float(np.exp(s * rng.standard_normal()))
    return Theta(values)


def prior_neg_log_pdf(log_theta_vec: np.ndarray, priors: dict | None = None) -> float:
    """Negative log prior density over log(theta), up to a constant."""
    priors = priors or default_priors()
    mu = np.array([priors[k].mu_log for k in PARAM_NAMES])
    sig = np.array([priors[k].sigma_log for k in PARAM_NAMES])
    z = (np.asarray(log_theta_vec) - mu) / sig
    return float(0.5 * np.sum(z * z))
