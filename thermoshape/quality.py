"""Cooling diagnostics of the cumulative forming region (plant side, never used by the controller).

The simulated sheet is thin: its temperature is uniform across the thickness. When the cooling
rate and the absorbed flux change slowly with respect to the through-thickness diffusion time
t_z = h^2 / (pi^2 a), a = kappa / (rho c), the through-thickness profile is quasi-steady and
quadratic, T(z) = T + b_1 z + b_2 (z^2 - h^2 / 12), and the energy balance of the thin sheet gives

    dT_sym  = rho c |dT/dt| h^2 / (8 kappa)      centre-surface difference (symmetric, from cooling)   (S2.5)
    dT_asym = q h / (2 kappa)                     top-bottom difference (heat flux q on the top face)    (S2.5)

In the instant-freezing approximation of quench stresses (Struik 1978; So and Broutman 1976), the
profile at vitrification (the mean temperature crosses T_g downward) is frozen in:

    sigma_q   = 2/3 E_g alpha_g dT_sym / (1 - nu_g)    surface compression of the parabolic part       (S2.6)
    kappa_res = alpha_g dT_asym / h                     residual curvature of the linear part           (S2.6)

These are estimates from the simulated cooling history, not simulated stresses. They compare the
cooling schedules of Sec. IV-A (Fig. S3, Table S3): a slower rate through T_g lowers dT_sym, while
a one-sided heat source that slows the cooling adds dT_asym.
"""
from __future__ import annotations

import numpy as np

from .materials import Thermoplastic


class CoolingRecorder:
    """Per node: the last downward crossing of T_g by the temperature averaged over t_z, after the
    node was above T_g + `armed`. Faster fluctuations (the passes of the scanning jet) are averaged
    over the through-thickness diffusion time, as the quasi-steady profile requires."""

    def __init__(self, n: int, material: Thermoplastic, thickness: float, armed: float = 2.0):
        self.mat, self.h = material, float(thickness)
        a = material.kappa / (material.rho * material.c)
        self.t_z = self.h ** 2 / (np.pi ** 2 * a)                 # through-thickness diffusion time [s]
        self.armed = armed
        self.T_s = None                                            # temperature averaged over t_z [C]
        self.rate = np.zeros(n)                                    # dT_s/dt [C/s]
        self.q = np.zeros(n)                                       # absorbed flux averaged over t_z [W/m^2]
        self.hot = np.zeros(n, bool)
        self.t_vit = np.full(n, np.nan)
        self.rate_vit = np.full(n, np.nan)                         # cooling rate -dT/dt at vitrification [C/s]
        self.q_vit = np.full(n, np.nan)

    def update(self, t: float, dt: float, T: np.ndarray, q_in: np.ndarray) -> None:
        if self.T_s is None:
            self.T_s = T.copy()
        a = 1.0 - np.exp(-dt / max(self.t_z, dt))
        T_prev = self.T_s.copy()
        self.T_s += a * (T - self.T_s)
        self.rate += a * ((self.T_s - T_prev) / dt - self.rate)
        self.q += a * (q_in - self.q)
        Tg = self.mat.T_g
        self.hot |= self.T_s > Tg + self.armed
        cross = self.hot & (T_prev >= Tg) & (self.T_s < Tg)
        if cross.any():
            self.t_vit[cross] = t
            self.rate_vit[cross] = -self.rate[cross]
            self.q_vit[cross] = self.q[cross]
            self.hot[cross] = False                                # re-armed if heated above T_g again

    # ------------------------------------------------------------------ estimates
    def through_thickness(self) -> tuple[np.ndarray, np.ndarray]:
        m = self.mat
        dT_sym = m.rho * m.c * np.abs(self.rate_vit) * self.h ** 2 / (8.0 * m.kappa)
        dT_asym = np.abs(self.q_vit) * self.h / (2.0 * m.kappa)
        return dT_sym, dT_asym

    def metrics(self, mask: np.ndarray) -> dict:
        """Medians (and spreads) over the nodes of `mask` that vitrified."""
        m = self.mat
        ok = np.asarray(mask, bool) & np.isfinite(self.t_vit)
        if not ok.any():
            return {"vitrified_share": 0.0}
        dT_sym, dT_asym = self.through_thickness()
        E_g = m.glassy_modulus(m.T_g)
        nu = m.nu_glassy
        sigma = 2.0 / 3.0 * E_g * m.alpha_glassy * dT_sym / (1.0 - nu)
        kappa = m.alpha_glassy * dT_asym / self.h
        t = self.t_vit[ok]
        return {
            "vitrified_share": float(ok.sum() / max(np.sum(mask), 1)),
            "t_vit_spread_s": float(np.percentile(t, 90) - np.percentile(t, 10)),
            "rate_vit_Cps": float(np.median(self.rate_vit[ok])),
            "q_vit_Wm2": float(np.median(self.q_vit[ok])),
            "dT_sym_C": float(np.median(dT_sym[ok])),
            "dT_asym_C": float(np.median(dT_asym[ok])),
            "sigma_q_MPa": float(np.median(sigma[ok]) / 1e6),
            "kappa_res_1pm": float(np.median(kappa[ok])),
        }
