"""Heat equation on the deforming sheet and the heat-gun actuation (plant only, Sec. III-B, (S2.4)).

Lagrangian form on the material domain Omega (thin sheet, temperature uniform through
the thickness, near-isometric deformation so that the rest metric is used):

    rho c h dT/dt = div(kappa h grad T) + q_in - h_c (T - T_amb) - q_grip            (1)
    q_in(X, t)   = P eta(z) K(rho; sigma(z)) |n . a| (T_src - T) / (T_src - T_amb)   (S2.4)

with z the axial distance from the nozzle to the deformed point x(X, t) along the jet
axis a, rho its distance from the axis, and K the normalized Gaussian footprint
(integral 1 over a plane normal to the jet). eta(z) decreases and sigma(z) increases
with z, as in the actuation model of EHCC; for a flat surface at the nozzle-to-surface
distance d, z = d. In (1), rho c = C_v and h = h_s; q_grip is the heat sink of the jaws.

P1 finite elements with lumped capacity and explicit Euler steps; the jaws of the
grippers are heat sinks at T_amb.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .materials import Thermoplastic
from .mesh import SheetMesh


@dataclass
class HeaterConfig:
    """Heat gun, actuation model (S2.4)."""
    P: float = 300.0            # nominal absorbed power [W] (P eta(d) reaches the surface)
    eta_max: float = 0.9        # eta(d_min)
    eta_min: float = 0.0        # eta(d_max): the source does not heat
    sigma_min: float = 0.006    # footprint width at d_min [m] (concentrator nozzle)
    sigma_max: float = 0.015    # footprint width at d_max [m]
    d_min: float = 0.04         # [m]
    d_max: float = 0.22         # [m]
    T_src: float = 350.0        # air temperature [C]; absorption vanishes at T = T_src


def ratio(z, d_min, d_max):
    return np.clip((np.asarray(z) - d_min) / (d_max - d_min), 0.0, 1.0)


def efficiency(z, heater: HeaterConfig):
    """eta(z), linear and decreasing between d_min and d_max."""
    return heater.eta_max + (heater.eta_min - heater.eta_max) * ratio(z, heater.d_min, heater.d_max)


def kernel_width(z, heater: HeaterConfig):
    """sigma(z), increasing with the distance."""
    return heater.sigma_min + (heater.sigma_max - heater.sigma_min) * ratio(z, heater.d_min, heater.d_max)


def gun_flux(x: np.ndarray, normals: np.ndarray, nozzle: np.ndarray, axis: np.ndarray, T: np.ndarray,
             heater: HeaterConfig, T_amb: float, on: bool = True) -> np.ndarray:
    """q_in at the deformed points x [W/m^2], (S2.4)."""
    if not on:
        return np.zeros(len(x))
    rel = x - nozzle
    z = rel @ axis
    rho2 = np.maximum(np.sum(rel * rel, axis=1) - z * z, 0.0)
    sigma = kernel_width(z, heater)
    K = np.exp(-rho2 / (2.0 * sigma ** 2)) / (2.0 * np.pi * sigma ** 2)
    incidence = np.abs(normals @ axis)
    absorbed = np.maximum(heater.T_src - T, 0.0) / (heater.T_src - T_amb)
    q = heater.P * efficiency(z, heater) * K * incidence * absorbed
    return np.where(z > 1e-4, q, 0.0)


class ThermalModel:
    """Explicit-Euler integrator of (1) on a SheetMesh."""

    def __init__(self, mesh: SheetMesh, material: Thermoplastic, thickness: float,
                 h_conv: float = 30.0, h_grip: float = 300.0, T_amb: float = 23.0):
        self.mesh, self.mat, self.h = mesh, material, thickness
        self.T_amb = T_amb
        self.C = material.heat_capacity(thickness) * mesh.node_area        # [J/K]
        self.K = (material.kappa * thickness) * mesh.L                     # [W/K]
        self.H = h_conv * mesh.node_area                                   # [W/K], both faces
        self.h_grip = h_grip
        self.G = np.zeros(mesh.n)
        self.T = np.full(mesh.n, T_amb)
        self.chi = np.zeros(mesh.n)                                        # degradation/crystallization variable
        # largest stable explicit step
        diag = np.asarray(self.K.diagonal()).ravel() + self.H
        self.dt_max = float(np.min(2.0 * self.C / np.maximum(diag + 1e-12, 1e-12)))

    def set_grasped(self, nodes: np.ndarray) -> None:
        self.G = np.zeros(self.mesh.n)
        self.G[nodes] = self.h_grip * self.mesh.node_area[nodes]

    def step(self, dt: float, q_in: np.ndarray, extra_flux: np.ndarray | None = None) -> np.ndarray:
        """One explicit step with the absorbed flux q_in [W/m^2] at every node; returns the nodal power [W]."""
        A = self.mesh.node_area
        Q = q_in * A
        if extra_flux is not None:
            Q = Q + extra_flux * A
        T = self.T
        n_sub = max(1, int(np.ceil(dt / (0.5 * self.dt_max))))
        h = dt / n_sub
        for _ in range(n_sub):
            dT = (-(self.K @ T) + Q - (self.H + self.G) * (T - self.T_amb)) / self.C
            T = T + h * dT
        self.T = np.maximum(T, self.T_amb - 5.0)
        # irreversible state: crystallinity or degradation, dchi/dt = r(T) (1 - chi)
        r = self.mat.overheat_rate(self.T)
        self.chi = np.minimum(1.0, self.chi + dt * r * (1.0 - self.chi))
        return Q
