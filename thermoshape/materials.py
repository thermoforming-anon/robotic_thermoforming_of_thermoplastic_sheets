"""Temperature-dependent constitutive data of amorphous thermoplastics (plant, supplementary material S2).

They define the simulated material (parameters of Table S1):

    E(T, chi)    = E_r(chi) + (E_g(T) - E_r(chi)) S((T_g - T) / dT_g)      glass transition   (S2.2)
    E_r(chi)     = E_rubbery max(1 + a_chi chi, 0.05)                        overheating effect (S2.2)
    tau(T)       = tau_fl 10^(-(T - T_fl) / D_fl)                            flow relaxation    (S2.3)
    eps_y(T)     = eps_y,r + (eps_y,g - eps_y,r) S((T_g - T) / dT_g)         yield strain       (S2.3)
    dchi/dt      = r(T) (1 - chi)                                            irreversible state

with S the logistic function; tau(T) and eps_y(T) enter the flow and yield laws of (S2.3), and
supplementary material S2 gives the rate r(T). chi is the crystallinity created by cold
crystallization (PLA: a_chi > 0, the hot material stiffens and stops being formable) or a thermal
degradation index (PETG, PMMA, PC, PVC: a_chi < 0, bubbles and discoloration).
The controller reads only datasheet values: the process window [T_lo, T_hi], the forming
temperature T_f, T_g, and the curves E(T) (chi = 0) and nu(T) of the temperature-dependent
priors (Secs. IV-A and IV-C).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def logistic(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


@dataclass(frozen=True)
class Thermoplastic:
    key: str
    label: str
    rho: float                 # density [kg/m^3]
    c: float                   # specific heat [J/(kg K)]
    kappa: float               # conductivity [W/(m K)]
    E_glassy: float            # [Pa] at 23 C
    E_rubbery: float           # [Pa], rubbery plateau
    nu_glassy: float
    nu_rubbery: float
    T_g: float                 # glass transition [C]
    dT_g: float                # width of the transition [C]
    T_form: float              # forming temperature T_f, the setpoint T_c in FORM and HOLD [C]
    window: tuple              # process window (T_lo, T_hi) [C]
    eps_yield: float           # glassy yield strain
    T_flow: float              # tau(T_flow) = tau_flow [C]
    tau_flow: float            # [s]
    flow_decade: float         # [C per decade of tau]
    overheat: str              # "crystallize" or "degrade"
    T_over: float              # onset (degrade) or peak (crystallize) [C]
    over_width: float          # [C]
    over_rate: float           # [1/s]
    a_chi: float               # change of the rubbery modulus per unit chi
    color: str                 # display colour of the sheet
    T_src: float = 350.0       # heat-gun air temperature used with this material [C]
    alpha_glassy: float = 7e-5 # linear thermal expansion below T_g [1/K] (cooling diagnostics only, quality.py)

    # ------------------------------------------------------------------ constitutive laws
    def glassy_modulus(self, T):
        return self.E_glassy * np.maximum(0.5, 1.0 - 0.003 * (np.asarray(T) - 23.0))

    def modulus(self, T, chi=0.0):
        """E(T, chi), (S2.2)."""
        T = np.asarray(T, float)
        Er = self.E_rubbery * np.maximum(1.0 + self.a_chi * np.asarray(chi, float), 0.05)
        return Er + (self.glassy_modulus(T) - Er) * logistic((self.T_g - T) / self.dT_g)

    def poisson(self, T):
        return self.nu_rubbery + (self.nu_glassy - self.nu_rubbery) * logistic((self.T_g - np.asarray(T, float)) / self.dT_g)

    def relaxation_time(self, T, chi=0.0):
        """tau(T) of the flow law (S2.3); crystallized material does not flow."""
        T = np.asarray(T, float)
        tau = self.tau_flow * 10.0 ** (-(T - self.T_flow) / self.flow_decade)
        if self.overheat == "crystallize":
            tau = tau * (1.0 + 200.0 * np.asarray(chi, float))
        return np.clip(tau, 1e-2, 1e12)

    def yield_strain(self, T):
        """eps_y(T) of the yield law (S2.3): small in the glassy state, large (rubber-like) above T_g."""
        return 0.30 + (self.eps_yield - 0.30) * logistic((self.T_g - np.asarray(T, float)) / self.dT_g)

    def overheat_rate(self, T):
        """r(T) of dchi/dt = r(T) (1 - chi) (supplementary material S2)."""
        T = np.asarray(T, float)
        if self.overheat == "crystallize":
            return self.over_rate * np.exp(-((T - self.T_over) / self.over_width) ** 2)
        return self.over_rate * np.exp(np.clip((T - self.T_over) / self.over_width, -40.0, 3.0))

    def heat_capacity(self, h: float) -> float:
        """rho c h = C_v h_s of (1), heat capacity per unit area of a sheet of thickness h [J/(m^2 K)]."""
        return self.rho * self.c * h

    @property
    def T_lo(self) -> float:
        return self.window[0]

    @property
    def T_hi(self) -> float:
        return self.window[1]


# Literature-range values (datasheets of extruded / cast sheet, Table S1); forming windows for line bending.
MATERIALS = {
    "PETG": Thermoplastic("PETG", "PETG", 1270.0, 1250.0, 0.21, 2.1e9, 4.0e6, 0.38, 0.49, 80.0, 3.5,
                          115.0, (105.0, 128.0), 0.035, 165.0, 20.0, 18.0,
                          "degrade", 150.0, 6.0, 0.02, -0.85, "#8fd3c9", 350.0, 6.8e-5),
    "PMMA": Thermoplastic("PMMA", "PMMA (acrylic)", 1190.0, 1470.0, 0.19, 3.2e9, 7.0e6, 0.37, 0.49, 106.0, 4.0,
                          158.0, (146.0, 170.0), 0.025, 215.0, 20.0, 18.0,
                          "degrade", 182.0, 6.0, 0.02, -0.85, "#cfe6f2", 450.0, 7.0e-5),
    "PC": Thermoplastic("PC", "polycarbonate", 1200.0, 1250.0, 0.20, 2.35e9, 8.0e6, 0.38, 0.49, 147.0, 3.0,
                        182.0, (172.0, 194.0), 0.06, 240.0, 20.0, 18.0,
                        "degrade", 204.0, 6.0, 0.02, -0.85, "#e8edf2", 450.0, 6.8e-5),
    "PVC": Thermoplastic("PVC", "rigid PVC", 1400.0, 1000.0, 0.16, 3.0e9, 5.0e6, 0.38, 0.49, 82.0, 4.0,
                         118.0, (108.0, 130.0), 0.03, 175.0, 20.0, 18.0,
                         "degrade", 140.0, 6.0, 0.02, -0.85, "#9fb6c8", 350.0, 7.0e-5),
    "PLA": Thermoplastic("PLA", "PLA (amorphous)", 1240.0, 1800.0, 0.13, 3.5e9, 3.0e6, 0.36, 0.49, 60.0, 3.0,
                         76.0, (68.0, 85.0), 0.03, 150.0, 20.0, 18.0,
                         "crystallize", 102.0, 9.0, 0.03, 80.0, "#f2e6c9", 300.0, 6.8e-5),
}


def material(key: str) -> Thermoplastic:
    return MATERIALS[key]
