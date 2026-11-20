"""Strain demand between the current and the target shape, and the temperature target T* (Sec. IV-A).

From the perceived mesh x (n, 3) and the target Y, both on the same material nodes:

    eps_b(X_i) = c_d (h / 2) sum_{e ~ i} |theta_e(Y) - theta_e(x)| |e| / A_i      bending demand   (S1.1)
    eps_m(X_i) = avg_{f ~ i} max_k |1/2 log lambda_k(G_f(x)^{-1} G_f(Y))|         membrane demand  (S1.1)
    eps(X_i)   = S^2 (eps_b + eps_m)                                              strain demand

(S1.1) evaluates (4) on the mesh, and S is the one-ring average (Sec. IV-A, supplementary
material S1). The demand is a surface strain, dimensionless: the strain that the material still
has to undergo, in bending (curvature change times half the thickness) and in the membrane.
The forming region Omega_F is latched with hysteresis, and T* follows the cumulative forming
region Omega_FD, the union of Omega_F(tau), tau <= t, at a bounded rate:

    Omega_F(t) = {eps > eps_on} U (Omega_F(t^-) n {eps > eps_off}),  minus the grasp margin    (5)
    T*_raw     = T_amb + (T_c(t) - T_amb) clip(c S^k 1_FD, 0, 1)                               (6), (S1.2)
    dT*/dt     = sat_rho((T*_raw - T*) / dt)                                                   (6)

with 1_FD the indicator of Omega_FD grown by `dilate` rings and k = `grade` passes of S, so that
|dT*/dt| <= rho_* and T* in [T_amb, T_f] for any shape trajectory (Sec. V). Omega_ROI =
{T* > T_amb + delta_T} is the region of interest of EHCC. The graded edges of (6) keep the target
reachable by diffusion (the floor of the zero-mean error in the EHCC analysis) while the flat top
over Omega_FD is held at the setpoint T_c(t):

    FORM   1_FD of Omega_FD(t): the demand decides where heating starts, and nothing that was
           strained hot cools before the scheduled cooling;   T_c = T_f
    HOLD   1_FD of Omega_FD (latched),  T_c = T_f
    COOL   1_FD of Omega_FD,  T_c(t) = cooling schedule (Sec. IV-A, (S1.3)):
             natural   T_c = T_amb at once: the source retreats and the sheet cools freely
             ramp      T_f -> T_g + delta_+ at rho_1, then T_g + delta_+ -> T_g - delta_- at rho_c
                       (annealing ramp through the glass transition), then T_amb
             equalize  the transition hold: T_f -> T_g + delta_+ at rho_1, hold t_eq (uniform
                       temperature just above T_g), then T_amb (Omega_FD crosses T_g together,
                       by symmetric convection)

Every schedule moves T_c at most at max(rho_1, rho_c) <= rho_*, and the rate limiter of (6) bounds
the final step to T_amb, so the rate bound holds in all phases (supplementary material S1).
EHCC can only add heat: a schedule slower than natural cooling is tracked, a faster one is not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .geometry import dihedral, triangle_metrics
from .mesh import SheetMesh


@dataclass
class DemandConfig:
    eps_on: float = 0.03         # enter Omega_F [-]: about the glassy yield strain (datasheet)
    eps_off: float = 0.018       # leave Omega_F [-]
    smoothing: int = 2           # passes of the one-ring average S
    taubin: int = 12             # Taubin passes on the perceived mesh (and on the target)
    tau_x: float = 2.0           # time constant of the position filter used for the demand [s]
    dilate: int = 1              # rings added around Omega_FD in the target T*
    grade: int = 2               # smoothing passes that grade the edges of T* (reachability)
    top: float = 1.3             # c of (6), flat top of the graded indicator: clip(c S^grade 1_FD, 0, 1)
    grasp_margin: float = 0.015  # no heating closer than this to a grasp [m]
    rate: float = 4.0            # rho_*, bound on |dT*/dt| [C/s]


def taubin(x: np.ndarray, S: sp.csr_matrix, passes: int, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Low-pass filter of a noisy perceived mesh without shrinkage (Taubin 1995)."""
    for _ in range(passes):
        x = x + lam * (S @ x - x)
        x = x + mu * (S @ x - x)
    return x


class StrainDemand:
    """eps(X) of (S1.1) and Sec. IV-A for a fixed target Y."""

    def __init__(self, mesh: SheetMesh, thickness: float, Y: np.ndarray, cfg: DemandConfig):
        self.mesh, self.h, self.cfg = mesh, thickness, cfg
        self.S = mesh.smoother()
        H, F, n = mesh.hinges, mesh.F, mesh.n
        rest_len = mesh.hinge_len
        # hinge -> node: sum over the two edge nodes of |dtheta| |e| / A_i
        rows = np.concatenate([H[:, 0], H[:, 1]])
        cols = np.concatenate([np.arange(len(H))] * 2)
        vals = np.concatenate([rest_len, rest_len])
        self.Mh = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(H)))
        self.Mh = sp.diags(1.0 / mesh.node_area) @ self.Mh
        # triangle -> node: area-weighted average
        rows = F.ravel()
        cols = np.repeat(np.arange(len(F)), 3)
        vals = np.repeat(mesh.tri_area, 3)
        Mt = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(F)))
        self.Mt = sp.diags(1.0 / np.asarray(Mt.sum(axis=1)).ravel()) @ Mt
        self.c_d = 1.0
        self.c_d = self._calibrate()
        self.set_target(Y)

    def set_target(self, Y: np.ndarray) -> None:
        """The same low-pass filter is applied to the target, so that its bias cancels in (S1.1)."""
        self.Y = np.asarray(Y, float)
        Yf = taubin(self.Y, self.S, self.cfg.taubin)
        self.theta_Y = dihedral(Yf, self.mesh.hinges)
        self.G_Y = triangle_metrics(Yf, self.mesh.F)

    def _calibrate(self) -> float:
        """c_d such that a cylinder of curvature kappa has bending demand kappa h / 2 inside the mesh."""
        X = self.mesh.X
        R = 0.5 * float(np.max(np.ptp(X, axis=0)))
        flat = np.column_stack([X, np.zeros(len(X))])
        vals = []
        for axis in (0, 1):
            u = X[:, axis] - X[:, axis].mean()
            Y = np.zeros_like(flat)
            Y[:, axis] = R * np.sin(u / R)
            Y[:, 1 - axis] = X[:, 1 - axis]
            Y[:, 2] = R * (1.0 - np.cos(u / R))
            dth = np.abs(dihedral(taubin(Y, self.S, self.cfg.taubin), self.mesh.hinges)
                         - dihedral(taubin(flat, self.S, self.cfg.taubin), self.mesh.hinges))
            raw = self.Mh @ dth
            interior = np.setdiff1d(np.arange(self.mesh.n), self.mesh.boundary)
            vals.append((1.0 / R) / np.median(raw[interior]))
        return float(np.mean(vals))

    def bending(self, x: np.ndarray) -> np.ndarray:
        dth = np.abs(self.theta_Y - dihedral(x, self.mesh.hinges))
        return self.c_d * 0.5 * self.h * (self.Mh @ dth)

    def membrane(self, x: np.ndarray) -> np.ndarray:
        G = triangle_metrics(x, self.mesh.F)
        lam = np.linalg.eigvals(np.linalg.solve(G, self.G_Y)).real
        eps = 0.5 * np.max(np.abs(np.log(np.maximum(lam, 1e-12))), axis=1)
        return self.Mt @ eps

    def __call__(self, x_perceived: np.ndarray) -> np.ndarray:
        x = taubin(x_perceived, self.S, self.cfg.taubin)
        eps = self.bending(x) + self.membrane(x)
        for _ in range(self.cfg.smoothing):
            eps = self.S @ eps
        return eps


class HeatingTarget:
    """Omega_F with hysteresis (5), the raw target and the rate limiter of (6).

    mode "form":    Omega_F from the demand (5); the target holds its union Omega_FD at T_f
    mode "latched": the cumulative forming region Omega_FD at the setpoint T_c (HOLD and COOL)
    mode "off":     T*_raw = T_amb
    """

    def __init__(self, mesh: SheetMesh, cfg: DemandConfig, T_amb: float, T_form: float, excluded: np.ndarray):
        self.mesh, self.cfg = mesh, cfg
        self.T_amb, self.T_form = T_amb, T_form
        self.excluded = np.asarray(excluded, bool)
        self.A = (mesh.adjacency(weighted=False) + sp.eye(mesh.n)).tocsr()
        self.S = mesh.smoother()
        self.forming = np.zeros(mesh.n, bool)
        self.formed = np.zeros(mesh.n, bool)
        self.T_star = np.full(mesh.n, T_amb)
        self.T_c = T_form

    def _level(self, F: np.ndarray, extra: int = 0) -> np.ndarray:
        """Graded indicator of F dilated by `dilate` (+ `extra`) rings: 1 on the flat top, graded edges."""
        c = self.cfg
        heated = F.copy()
        for _ in range(c.dilate + extra):
            heated = (self.A @ heated.astype(float)) > 0
        heated &= ~self.excluded
        # graded edges (reachable by diffusion): smoothed indicator with a flat top
        level = heated.astype(float)
        for _ in range(c.grade):
            level = self.S @ level
        return np.where(self.excluded, 0.0, np.clip(c.top * level, 0.0, 1.0))

    def update(self, eps: np.ndarray, dt: float, mode: str = "form", T_core: float | None = None) -> np.ndarray:
        c = self.cfg
        if mode == "form":
            Fd = (eps > c.eps_on) | (self.forming & (eps > c.eps_off))
            Fd &= ~self.excluded
            self.forming = Fd                                  # Omega_F(t): where the sheet still has to bend
            self.formed |= Fd                                  # Omega_FD(t): everything strained so far
            F = self.formed.copy()                             # heated until it is set together (HOLD, COOL)
            self.T_c = self.T_form
        elif mode == "latched":
            F = self.formed.copy()
            self.forming = F
            self.T_c = self.T_form if T_core is None else float(T_core)
        else:
            F = np.zeros(self.mesh.n, bool)
            self.T_c = self.T_amb
        # the flat top of the graded indicator covers F itself: Omega_FD is held (and cooled) uniformly
        raw = self.T_amb + (self.T_c - self.T_amb) * self._level(F) if F.any() else np.full(self.mesh.n, self.T_amb)
        self.T_star = self.T_star + np.clip(raw - self.T_star, -c.rate * dt, c.rate * dt)
        return self.T_star

    @property
    def roi(self) -> np.ndarray:
        return self.T_star > self.T_amb + 0.01


@dataclass
class CoolingConfig:
    """Cooling schedule (S1.3) of the cumulative forming region after HOLD (Sec. IV-A)."""
    schedule: str = "ramp"       # natural | ramp | equalize
    rate_fast: float = 0.3       # rho_1: T_f -> T_g + delta_+ [C/s]
    rate_slow: float = 0.1       # rho_c: through the glass transition (ramp) [C/s]
    above: float = 12.0          # delta_+ [C]: covers the steady offset of Omega_FD below the target
    below: float = 8.0           # delta_- [C]
    equalize: float = 15.0       # t_eq: hold at T_g + delta_+ (equalize: the transition hold) [s]
    end_margin: float = 12.0     # release once Omega_FD is below T_g - end_margin [C]


class CoolingSchedule:
    """The setpoint T_c(t) of (6) during COOL, (S1.3); None once the heat is switched off."""

    def __init__(self, cfg: CoolingConfig, T_form: float, T_g: float):
        self.cfg, self.T_form, self.T_g = cfg, T_form, T_g
        top = T_g + cfg.above
        self.t1 = max(T_form - top, 0.0) / cfg.rate_fast                   # end of the fast descent
        self.t2 = self.t1 + (cfg.above + cfg.below) / cfg.rate_slow         # end of the ramp
        self.t_eq = self.t1 + cfg.equalize                                   # end of the equalization

    def core(self, t: float) -> float | None:
        c = self.cfg
        if c.schedule == "natural":
            return None
        if t <= self.t1:
            return self.T_form - c.rate_fast * t
        top = self.T_g + c.above
        if c.schedule == "equalize":
            return top if t <= self.t_eq else None
        if t <= self.t2:
            return top - c.rate_slow * (t - self.t1)
        return None

    @property
    def duration(self) -> float:
        return {"natural": 0.0, "equalize": self.t_eq, "ramp": self.t2}[self.cfg.schedule]
