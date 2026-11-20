"""The simulated thermoplastic sheet: heat equation + thermo-visco-elasto-plastic shell (Fig. S2).

One plant step of length dt, with the nozzle pose and the gripper poses of the arms
(supplementary material S2):
  1. absorbed flux of the heat gun on the deformed sheet (S2.4) and heat equation (1),
     irreversible state chi, cooling diagnostics at vitrification (quality.py),
  2. stiffness at the new temperatures, with the setting rule of (S2.3),
  3. quasi-static equilibrium for the new gripper poses (S2.1),
  4. viscous flow and yield of the rest state (S2.3).
"""
from __future__ import annotations

import numpy as np

from .geometry import vertex_normals
from .materials import Thermoplastic
from .mesh import SheetMesh
from .quality import CoolingRecorder
from .shell import Shell
from .thermal import HeaterConfig, ThermalModel, gun_flux


class Plant:
    def __init__(self, mesh: SheetMesh, material: Thermoplastic, thickness: float, heater: HeaterConfig,
                 T_amb: float = 23.0, h_conv: float = 30.0, pad_stiffness: float = 2.0e5, dt: float = 0.2):
        self.mesh, self.mat, self.h, self.heater = mesh, material, thickness, heater
        self.T_amb = T_amb
        self.shell = Shell(mesh, material, thickness)
        self.shell.dt = dt
        self.thermal = ThermalModel(mesh, material, thickness, h_conv=h_conv, T_amb=T_amb)
        self.pad_stiffness = pad_stiffness
        self.q_in = np.zeros(mesh.n)
        self.power = 0.0
        self.t = 0.0
        self.cooling = CoolingRecorder(mesh.n, material, thickness)
        self.shell.update_material(self.thermal.T, self.thermal.chi)

    # -------------------------------------------------------------- set-up
    def place(self, origin: np.ndarray) -> None:
        """Flat sheet in the world: x = (X - centroid, 0) + origin."""
        X = self.mesh.X - self.mesh.X.mean(axis=0)
        self.shell.x = np.column_stack([X, np.zeros(self.mesh.n)]) + origin

    def grasp(self, nodes_per_gripper, poses) -> None:
        for nodes, P in zip(nodes_per_gripper, poses):
            self.shell.attach(nodes, P, self.pad_stiffness)
        self.thermal.set_grasped(np.concatenate(nodes_per_gripper))

    # -------------------------------------------------------------- state
    @property
    def x(self) -> np.ndarray:
        return self.shell.x

    @property
    def T(self) -> np.ndarray:
        return self.thermal.T

    @property
    def chi(self) -> np.ndarray:
        return self.thermal.chi

    def wrenches(self) -> np.ndarray:
        return np.concatenate([self.shell.wrench(g) for g in range(len(self.shell.grasps))])

    # -------------------------------------------------------------- one step
    def step(self, dt: float, nozzle: np.ndarray, gun_on: bool, gripper_poses) -> None:
        x = self.shell.x
        normals = vertex_normals(x, self.mesh.F)
        self.q_in = gun_flux(x, normals, nozzle[:3, 3], nozzle[:3, 2], self.thermal.T, self.heater, self.T_amb, gun_on)
        Q = self.thermal.step(dt, self.q_in)
        self.power = float(Q.sum())
        self.t += dt
        self.cooling.update(self.t, dt, self.thermal.T, self.q_in)
        self.shell.update_material(self.thermal.T, self.thermal.chi)
        for g, P in enumerate(gripper_poses):
            self.shell.grasps[g]["pose"] = P
        self.shell.equilibrium()
        self.shell.flow(dt, self.thermal.T, self.thermal.chi)

    def settle(self, iterations: int = 200) -> None:
        self.shell.equilibrium(max_iter=iterations)

    def release(self, gripper: int = 1, gravity: bool = False) -> np.ndarray:
        """Open one gripper and compute the unloaded shape (springback), without gravity by default."""
        self.shell.grasps[gripper]["active"] = False
        self.shell.gravity = gravity
        self.shell.prox_scale = 0.0
        self.shell.equilibrium(max_iter=400)
        return self.shell.x.copy()
