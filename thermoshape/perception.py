"""Simulated sensing: 3D camera, thermal camera, and wrist force/torque sensors (Sec. III-A).

The controller receives only these measurements (noise levels: supplementary material S2):
    3D camera       x_m + N(0, sigma_x^2) for the visible nodes; the nodes inside the jaws are
                    hidden and filled with the rigid motion of the gripper (known kinematics)
    thermal camera  T at the visible nodes + N(0, sigma_T^2), mapped to the material nodes
                    through the same correspondences as the 3D mesh (in practice, time-consistent
                    surface mapping, Sec. III-A)
    F/T sensors     w_g + N(0, diag(sigma_f^2, sigma_m^2))
Correspondences are given (node indices), so the simulation costs one Gaussian draw per channel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SensingConfig:
    sigma_x: float = 0.0005     # [m] per coordinate (meshed depth)
    sigma_T: float = 0.4        # [C]
    sigma_f: float = 0.15       # [N]
    sigma_m: float = 0.004      # [N m]
    seed: int = 0


class Sensors:
    def __init__(self, cfg: SensingConfig, hidden: np.ndarray):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.hidden = np.asarray(hidden, bool)

    def depth(self, x: np.ndarray, hidden_fill: np.ndarray) -> np.ndarray:
        out = x + self.cfg.sigma_x * self.rng.standard_normal(x.shape)
        out[self.hidden] = hidden_fill[self.hidden]
        return out

    def thermal(self, T: np.ndarray, T_fill: float) -> np.ndarray:
        out = T + self.cfg.sigma_T * self.rng.standard_normal(T.shape)
        out[self.hidden] = T_fill
        return out

    def ft(self, w: np.ndarray) -> np.ndarray:
        noise = self.rng.standard_normal(w.shape)
        scale = np.tile(np.r_[[self.cfg.sigma_f] * 3, [self.cfg.sigma_m] * 3], len(w) // 6)
        return w + scale * noise
