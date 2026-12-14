"""A toy physical model of a solar active region (AR) and the flares it makes.

The goal is not a faithful MHD simulation, but a generator whose *causal
structure* matches what solar physicists believe drives flares, so that the
forecasting problem has the same shape as the real one:

1. Magnetic flux emerges from below the photosphere (a logistic rise over
   ~1 day), then slowly decays (days to weeks). Big ARs have more flux.
2. Shearing and twisting motions (and new flux emerging next to old flux of
   the opposite polarity, a "delta spot") store *free magnetic energy*, the
   energy above that of the potential (current-free) field.
3. Flares are a stochastic release of that free energy. The flare rate grows
   with the stored energy and with ongoing flux emergence (new flux pushes
   against old field and triggers reconnection), and flare energies follow
   the observed power law dN/dE ~ E^-1.8 (Aschwanden et al. 2017), truncated
   by the energy actually available.
4. A flare's GOES 1-8 A peak X-ray flux scales with its energy. M1 (1e-5 W/m^2)
   needs ~1e31 erg, X1 ~1e32 erg (order of magnitude, Emslie et al. 2012).
5. HMI does not see free energy or currents directly. It sees the photospheric
   vector field, from which the SHARP pipeline (Bobra et al. 2014) computes
   proxies: total unsigned flux (USFLUX), current helicity (TOTUSJH), vertical
   current (TOTUSJZ), photospheric excess magnetic energy (TOTPOT, MEANPOT),
   shear angle (MEANSHR, SHRGT45), current near the polarity inversion line
   (SAVNCPP, ABSNJZH) and Schrijver's R (flux near strong-gradient polarity
   inversion lines, R_VALUE). We model each as a noisy monotone function of
   the hidden state, with a projection effect that degrades the measurement
   as the AR rotates towards the limb, and an AR-to-AR systematic scatter.
6. Some of what makes a region flare is not visible in photospheric
   magnetograms at all (coronal topology, the trigger). Each AR gets a hidden
   "activity" factor on its flare rate, so even a perfect model cannot reach
   TSS = 1. That irreducible randomness is real: flares are a stochastic
   process, and forecasts are probabilities.

Time is in hours; the observation cadence is 12 minutes, as in SHARP/SWAN-SF.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

CADENCE_H = 0.2            # 12 min
M_CLASS = 1e-5             # GOES 1-8 A peak flux of an M1.0 flare, W/m^2
X_CLASS = 1e-4
SYNTH_FEATURES = ["USFLUX", "TOTUSJH", "TOTUSJZ", "TOTPOT", "MEANPOT", "MEANSHR",
                  "SHRGT45", "R_VALUE", "SAVNCPP", "ABSNJZH"]


@dataclass
class ARConfig:
    phi_min: float = 3e20          # Mx, peak unsigned flux range (log-uniform)
    phi_max: float = 8e22
    e_flare_min: float = 1e30      # erg, smallest flare counted (about C1)
    flare_slope: float = 1.8       # dN/dE ~ E^-slope
    rate0: float = 2.0             # flares/day >= e_flare_min at E_free = 1e31 erg
    rate_gamma: float = 1.0        # rate ~ E_free^gamma
    emergence_boost: float = 4.0   # extra rate per unit dlnPhi/dt (per day)
    noise: float = 0.08            # multiplicative measurement noise per 12 min step (1 sigma, log-normal)
    ar_scatter: float = 0.3        # per-AR, per-parameter systematic offset (1 sigma, natural log)
    hidden_activity: float = 0.7   # per-AR flare-rate factor that no observable reveals (1 sigma, ln)
    lifetime_days: tuple = (5.0, 12.0)  # time on the visible disk

    def to_dict(self):
        return asdict(self)


def goes_flux(energy_erg: np.ndarray | float) -> np.ndarray:
    """Peak GOES 1-8 A flux (W/m^2) of a flare with bolometric-ish energy E."""
    return M_CLASS * (np.asarray(energy_erg) / 1e31)


def goes_class(flux: float) -> str:
    for letter, base in (("X", 1e-4), ("M", 1e-5), ("C", 1e-6), ("B", 1e-7)):
        if flux >= base:
            return f"{letter}{flux / base:.1f}"
    return f"A{flux / 1e-8:.1f}"


def _bump(t, centre, width):
    return np.exp(-0.5 * ((t - centre) / width) ** 2)


def simulate_ar(rng: np.random.Generator, cfg: ARConfig = ARConfig()):
    """Simulate one AR's passage across the disk.

    Returns (t_hours, hidden, flares) where hidden is a dict of hidden state
    arrays (flux, free energy, complexity, longitude) and flares is a list of
    (time_h, energy_erg, goes_flux).
    """
    days = rng.uniform(*cfg.lifetime_days)
    n = int(days * 24 / CADENCE_H)
    t = np.arange(n) * CADENCE_H
    td = t / 24.0

    # 1. flux emergence and decay
    phi_peak = np.exp(rng.uniform(np.log(cfg.phi_min), np.log(cfg.phi_max)))
    t0 = rng.uniform(-4.0, 0.6 * days)          # emergence time (days); <0: already emerged at east limb
    tau_e = rng.uniform(0.4, 1.5)
    tau_d = rng.uniform(5.0, 20.0)
    rise = 1 / (1 + np.exp(-(td - t0) / tau_e))
    decay = np.exp(-np.clip(td - t0 - 2 * tau_e, 0, None) / tau_d)
    phi = phi_peak * (0.02 + 0.98 * rise * decay)
    dlnphi = np.gradient(np.log(phi), td)        # per day

    # 2. complexity (delta-spot episode) and shear injection
    lp = np.log10(phi_peak / 1e21)
    p_delta = np.clip(0.08 + 0.35 * lp, 0.03, 0.85)
    complexity = np.full(n, 0.05)
    inject = np.full(n, 0.01)                    # baseline shearing by differential rotation (q per day)
    if rng.random() < p_delta:
        td_c = rng.uniform(max(t0, -1.0), days)
        w = rng.uniform(0.3, 1.5)
        amp = rng.uniform(0.4, 1.0)
        complexity = complexity + amp * (1 / (1 + np.exp(-(td - td_c) / (0.5 * w))))
        inject = inject + 0.35 * amp * _bump(td, td_c + 0.5 * w, w)
    # emerging flux brings currents with it
    inject = inject + 0.08 * np.clip(dlnphi, 0, None)

    # 3. free energy and flares (sequential: flares drain the reservoir)
    e_pot = 1e32 * (phi / 1e22) ** 1.5           # erg, potential-field energy scale
    q = np.zeros(n)                              # free energy fraction E_free / E_pot
    q_now = rng.uniform(0.0, 0.05)
    tau_relax = rng.uniform(2.0, 5.0)            # days, slow non-flaring dissipation
    a = cfg.flare_slope - 1
    activity = np.exp(rng.normal(0, cfg.hidden_activity))   # unobservable "trigger" susceptibility
    flares = []
    u = rng.random(n)
    for i in range(n):
        q_now += (inject[i] - q_now / tau_relax) * CADENCE_H / 24
        q_now = min(q_now, 0.6)
        e_free = q_now * e_pot[i]
        avail = 0.5 * e_free
        if avail > cfg.e_flare_min:
            rate = cfg.rate0 * (e_free / 1e31) ** cfg.rate_gamma
            rate *= activity * (1 + cfg.emergence_boost * max(dlnphi[i], 0.0))
            # fraction of power-law flares that fit in the reservoir
            p_fit = 1 - (avail / cfg.e_flare_min) ** (-a)
            if u[i] < 1 - np.exp(-rate * p_fit * CADENCE_H / 24):
                # draw E from the truncated power law on [e_min, avail]
                v = rng.random() * p_fit
                e = cfg.e_flare_min * (1 - v) ** (-1 / a)
                flares.append((t[i], e, float(goes_flux(e))))
                q_now -= e / e_pot[i]
        q[i] = q_now

    # 4. position on the disk: rotates at ~13.2 deg/day from a random start
    lon0 = rng.uniform(-80, 80 - 13.2 * days) if days * 13.2 < 160 else -80
    lon = lon0 + 13.2 * td
    hidden = dict(phi=phi, q=q, e_free=q * e_pot, complexity=complexity, lon=lon, dlnphi=dlnphi)
    return t, hidden, flares


def observe(hidden: dict, rng: np.random.Generator, cfg: ARConfig = ARConfig()) -> np.ndarray:
    """SHARP-like observables, shape (n_steps, len(SYNTH_FEATURES)), physical units."""
    phi, q, c, lon = hidden["phi"], hidden["q"], hidden["complexity"], hidden["lon"]
    p = phi / 1e22
    mu = np.cos(np.deg2rad(np.clip(lon, -89, 89)))        # projection factor
    proj = 0.6 + 0.4 * mu                                   # foreshortening underestimates extensive params
    sig = cfg.noise * (1 + 1.5 * (1 - mu))                  # noisier towards the limb
    shear = 12 + 65 * q / (q + 0.15)                        # deg
    twist_sign = 1.0 if rng.random() < 0.6 else -1.0        # hemispheric helicity rule (loosely)
    cols = {
        "USFLUX": phi * proj,
        "TOTUSJH": 900 * p * (0.15 + 4 * q) * proj,         # G^2/m
        "TOTUSJZ": 1.2e13 * p * (0.3 + 2.5 * q) * proj,     # A
        "TOTPOT": 2e23 * p ** 1.5 * (0.05 + q) * proj,      # erg/cm
        "MEANPOT": 4e3 * p ** 0.5 * (0.05 + q),             # erg/cm^3
        "MEANSHR": shear,
        "SHRGT45": 100 / (1 + np.exp(-(shear - 45) / 7)),   # % of pixels with shear > 45 deg
        "R_VALUE": np.log10(1 + 2e3 * p * c),               # log Mx (Schrijver 2007)
        "SAVNCPP": 3e12 * p * (0.05 + 1.5 * q * c + 0.5 * q),  # A
        "ABSNJZH": 80 * p * q * (0.2 + c) * twist_sign,     # G^2/m (signed here, |.| in SHARP)
    }
    x = np.stack([cols[k] for k in SYNTH_FEATURES], 1)
    offset = rng.normal(0, cfg.ar_scatter, x.shape[1])      # AR-to-AR scatter unrelated to flaring
    x = x * np.exp(offset[None, :] + rng.normal(0, 1, x.shape) * sig[:, None])
    x[:, SYNTH_FEATURES.index("ABSNJZH")] = np.abs(x[:, SYNTH_FEATURES.index("ABSNJZH")])
    return x


def signed_log(x: np.ndarray) -> np.ndarray:
    """sign(x) log10(1+|x|): squashes SHARP quantities that span ~20 decades."""
    return np.sign(x) * np.log10(1 + np.abs(x))
