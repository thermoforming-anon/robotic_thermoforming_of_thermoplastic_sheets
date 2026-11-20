"""Ergodic Heat Coverage Control on the material domain of a deforming sheet (Sec. IV-B).

The laws of EHCC are written on the material coordinates X of Omega, where heat diffuses
(Lagrangian frame); only the pose of the heat gun depends on the deformation:

    Phi(X, t)  = e_+(X, t) / int e_+                                               coverage density
    Psi_k(X)   = cos(k1 pi (X1 - a1) / L1) cos(k2 pi (X2 - a2) / L2)               cosine basis
    phi_k      = int Phi Psi_k,   c_k = (1/W) int_0^t e^{-(t - tau)/tau_c} Psi_k(p(tau)) dtau
    E          = sum_k Lambda_k (c_k - phi_k)^2,  Lambda_k = (1 + |k~|^2)^(-s)     ergodic metric
    dp/dt      = -K_g sum_k Lambda_k (c_k - phi_k) grad Psi_k(p),  |dp/dt| <= u_max   ergodic law
    d(t)       = d_max - (d_max - d_lb) min(e_p / e_max, 1),  e_p = e_+(p)         (7)
                 (e_max: the target range max(T*) - min(T*) of (7), as in EHCC: the source approaches
                  the sheet gently near the target, which avoids hot spots of the concentrated jet.
                  "adaptive" normalizes by the largest current deficit: more authority near the target,
                  but hot spots above the window with a concentrated source.)
    dd_lb/dt   = -k_I ebar  on [d_min, d_max],    zeta = (d_max - d_lb)/(d_max - d_min) (7)
    r(t)       = x(p, t) + d(t) n(p, t),   R = [t1, t2, n],  jet along -n           nozzle pose

Sec. IV-B states the coverage laws (the first five lines) in words; (7) is the law of the
nozzle-to-surface distance d, and zeta in [0, 1] is the heat-input authority (`Standoff.gate`).
The coverage domain is the rectangle [a, a + L] that bounds Omega_ROI, dilated by the
footprint of the source (a narrow fold band does not need modes along the whole sheet);
it is re-initialized only when Omega_ROI changes its extent. k~ = k L_max / L, so that
Lambda_k weighs physical wavenumbers equally in both directions. With tau_c = inf, the c_k
are the time averages of EHCC; a finite tau_c (fading memory) lets the coverage follow a
region of interest that changes with the shape. Gains are given in normalized units
(lengths divided by L_max), as in EHCC; p stays 2 % of L inside the rectangle,
where the normal derivative of the cosine basis does not vanish.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import frame_from_z
from .mesh import SheetMesh


@dataclass
class EHCCConfig:
    K: int = 15                 # modes along the longest side
    s: float = 1.05             # Sobolev exponent
    K_g: float = 0.4            # gain of the ergodic law [normalized]
    u_max: float = 0.03         # speed limit of the focal point on Omega [m/s]
    tau_c: float = 40.0         # fading memory of the coverage [s]; inf for EHCC
    k_I: float = 0.006          # integral gain of d_lb in (7) [m / (s C)]
    d_lb0: float = 0.15         # d_lb(0) [m]
    e_max: float | str | None = None         # normalization of the local deficit in (7) [C]:
                                # "adaptive": the largest current deficit on Omega_ROI (at least e_floor);
                                # None: the target range max(T*) - min(T*) of (7), as in EHCC; or a constant
    e_floor: float = 15.0       # lower bound of the adaptive normalization [C]
    max_tilt: float = 15.0      # largest tilt of the jet from the vertical toward the grippers [deg]
    max_tilt_across: float = 35.0   # ... and across the line of the grippers [deg]
    footprint: float = 0.0      # > 0: the local deficit e_p of (7) is the signed error averaged over a disc of
                                # this radius around p [m]; 0: the deficit at p, as in EHCC


class ErgodicCoverage:
    """The coverage laws of EHCC (Sec. IV-B) on the nodes of the rest mesh (lumped-area quadrature)."""

    def __init__(self, mesh: SheetMesh, cfg: EHCCConfig, dt: float):
        self.mesh, self.cfg, self.dt = mesh, cfg, dt
        self.set_domain(*mesh.bbox)

    def set_domain(self, lo: np.ndarray, hi: np.ndarray) -> None:
        """Coverage rectangle [lo, hi] of Omega; the statistics restart."""
        cfg = self.cfg
        self.lo, self.hi = np.asarray(lo, float).copy(), np.asarray(hi, float).copy()
        self.Ls = np.maximum(self.hi - self.lo, 1e-9)
        self.L_max = float(self.Ls.max())
        K1 = max(4, int(round(cfg.K * self.Ls[0] / self.L_max)))
        K2 = max(4, int(round(cfg.K * self.Ls[1] / self.L_max)))
        k1, k2 = np.meshgrid(np.arange(K1), np.arange(K2), indexing="ij")
        self.k1, self.k2 = k1.ravel().astype(float), k2.ravel().astype(float)
        kt1, kt2 = self.k1 * self.L_max / self.Ls[0], self.k2 * self.L_max / self.Ls[1]
        self.Lambda = (1.0 + kt1 ** 2 + kt2 ** 2) ** (-cfg.s)
        self.w1, self.w2 = np.pi * self.k1 / self.Ls[0], np.pi * self.k2 / self.Ls[1]
        U = self.mesh.X - self.lo
        self.basis = np.cos(np.outer(U[:, 0], self.w1)) * np.cos(np.outer(U[:, 1], self.w2))   # (n, K)
        self.phi = np.zeros(len(self.k1))
        self.reset()

    def clip(self, p: np.ndarray) -> np.ndarray:
        m = 0.02 * self.Ls
        return np.clip(p, self.lo + m, self.hi - m)

    def reset(self) -> None:
        self.S = np.zeros(len(self.k1))
        self.W = 0.0
        self.c = np.zeros(len(self.k1))

    def psi(self, p) -> np.ndarray:
        u = np.asarray(p) - self.lo
        return np.cos(self.w1 * u[0]) * np.cos(self.w2 * u[1])

    def grad_psi(self, p):
        u = np.asarray(p) - self.lo
        c1, s1 = np.cos(self.w1 * u[0]), np.sin(self.w1 * u[0])
        c2, s2 = np.cos(self.w2 * u[1]), np.sin(self.w2 * u[1])
        return -self.w1 * s1 * c2, -self.w2 * c1 * s2

    def set_density(self, e_plus: np.ndarray) -> np.ndarray:
        """Coverage density Phi on the nodes and its coefficients phi_k; uniform on Omega if there is no deficit."""
        A = self.mesh.node_area
        mass = e_plus * A
        total = mass.sum()
        Phi = mass / total if total > 0 else A / A.sum()
        self.phi = Phi @ self.basis
        return Phi

    def metric(self) -> float:
        return float(np.sum(self.Lambda * (self.c - self.phi) ** 2))

    def step(self, p) -> tuple[np.ndarray, float]:
        """Add p(t) to the fading-memory coefficients c_k and return (dp/dt, E) of the ergodic law."""
        decay = np.exp(-self.dt / self.cfg.tau_c) if np.isfinite(self.cfg.tau_c) else 1.0
        self.S = decay * self.S + self.psi(p) * self.dt
        self.W = decay * self.W + self.dt
        self.c = self.S / self.W
        w = self.Lambda * (self.c - self.phi)
        g1, g2 = self.grad_psi(p)
        # ergodic law in normalized coordinates p / L_max (grad_norm = L_max grad), then back to metres
        u = -self.cfg.K_g * self.L_max ** 2 * np.array([np.sum(w * g1), np.sum(w * g2)])
        vmax = self.cfg.u_max
        norm = float(np.linalg.norm(u))
        if norm > vmax:
            u *= vmax / norm
        return u, self.metric()


class Standoff:
    """(7): the local deficit sets the nozzle-to-surface distance d between d_max and the adaptive
    lower bound d_lb; `gate` is the heat-input authority zeta."""

    def __init__(self, cfg: EHCCConfig, d_min: float, d_max: float):
        self.cfg, self.d_min, self.d_max = cfg, d_min, d_max
        self.d_lb = float(np.clip(cfg.d_lb0, d_min, d_max))
        self.d, self.e_p = d_max, 0.0

    @property
    def gate(self) -> float:
        return (self.d_max - self.d_lb) / (self.d_max - self.d_min)

    def update(self, e_mean: float, e_p: float, e_max: float, dt: float) -> float:
        self.d_lb = float(np.clip(self.d_lb - self.cfg.k_I * e_mean * dt, self.d_min, self.d_max))
        self.e_p = max(e_p, 0.0)
        self.d = self.d_max - (self.d_max - self.d_lb) * min(self.e_p / max(e_max, 1e-9), 1.0)
        return self.d


class EHCC:
    """The two decoupled channels of EHCC and the pose of the heat gun on the perceived surface (Sec. IV-B)."""

    def __init__(self, mesh: SheetMesh, cfg: EHCCConfig, dt: float, d_min: float, d_max: float, p0,
                 margin: float = 0.015):
        self.mesh, self.cfg, self.dt = mesh, cfg, dt
        self.coverage = ErgodicCoverage(mesh, cfg, dt)
        self.standoff = Standoff(cfg, d_min, d_max)
        self.locator = mesh.locator()
        self.p = np.asarray(p0, float).copy()
        self.margin = margin                     # dilation of the ROI box (footprint of the source) [m]
        self.domain = mesh.bbox.copy()
        self.n_prev = np.array([0.0, 0.0, 1.0])
        self.grip_axis = np.array([1.0, 0.0])          # horizontal line of the grippers (set by the simulation)
        self.E = 0.0
        self.e_mean = 0.0

    def update_domain(self, roi: np.ndarray, tol: float = 0.004) -> None:
        """Coverage rectangle = box of Omega_ROI dilated by the footprint, inside the sheet's box."""
        lo_s, hi_s = self.mesh.bbox
        if roi.any():
            P = self.mesh.X[roi]
            lo = np.maximum(P.min(axis=0) - self.margin, lo_s)
            hi = np.minimum(P.max(axis=0) + self.margin, hi_s)
        else:
            lo, hi = lo_s, hi_s
        if np.max(np.abs(lo - self.domain[0])) > tol or np.max(np.abs(hi - self.domain[1])) > tol:
            self.domain = np.array([lo, hi])
            self.coverage.set_domain(lo, hi)

    def step(self, T_meas: np.ndarray, T_star: np.ndarray, roi: np.ndarray, x_meas: np.ndarray,
             open_loop: bool = False):
        """One control step; returns (focal point on the surface, unit normal, nozzle-to-surface distance d).

        open_loop (ablation): uniform coverage of Omega_ROI at full power (d = d_min on it),
        without temperature feedback, as a heat gun used by hand.
        """
        mesh = self.mesh
        self.update_domain(roi)
        e = T_star - T_meas
        e_plus = np.where(roi, np.maximum(e, 0.0), 0.0)
        A = mesh.node_area
        self.e_mean = float(np.sum((e * A)[roi]) / np.sum(A[roi])) if roi.any() else float(np.min(e))
        if self.cfg.e_max == "adaptive":
            e_max = max(self.cfg.e_floor, float(np.max(e_plus))) if roi.any() else self.cfg.e_floor
        elif self.cfg.e_max is None:
            e_max = max(float(np.max(T_star) - np.min(T_star)), 1.0)
        else:
            e_max = float(self.cfg.e_max)
        f, w = self.locator.locate(self.p)
        tri = mesh.F[f]
        if self.cfg.footprint > 0.0:
            # the deficit seen by the footprint of the source: the signed error averaged over a disc of
            # radius `footprint` around p, so that the source backs off when its footprint covers material
            # that is already above its target (the edges of Omega_ROI, or a hot spot)
            r2 = np.sum((mesh.X - self.p) ** 2, axis=1)
            k = A * np.exp(-0.5 * r2 / self.cfg.footprint ** 2)
            e_p = max(float(k @ e / np.sum(k)), 0.0) if roi[tri].all() else 0.0
        else:
            e_p = float(w @ e_plus[tri]) if roi[tri].all() else 0.0
        if open_loop:
            e_plus = roi.astype(float)
            self.standoff.d = self.standoff.d_min if roi[tri].all() else self.standoff.d_max
            d = self.standoff.d
        else:
            d = self.standoff.update(self.e_mean, e_p, e_max, self.dt)
        # pose on the perceived surface (Sec. IV-B)
        xs = w @ x_meas[tri]
        n = np.cross(x_meas[tri[1]] - x_meas[tri[0]], x_meas[tri[2]] - x_meas[tri[0]])
        n /= max(np.linalg.norm(n), 1e-12)
        if n @ self.n_prev < 0.0:
            n = -n
        self.n_prev = n
        # ergodic coverage (Sec. IV-B): the next focal point
        self.coverage.set_density(e_plus)
        u, self.E = self.coverage.step(self.p)
        self.p = self.coverage.clip(self.p + u * self.dt)
        return xs, n, d

    def gun_pose(self, xs: np.ndarray, n: np.ndarray, d: float, x_hint=np.array([1.0, 0.0, 0.0])) -> np.ndarray:
        """Nozzle pose: at x(p) + d n with the jet (TCP z axis) along -n. The normal is tilted from the vertical
        at most `max_tilt` toward the grippers (along `grip_axis`) and `max_tilt_across` across, so that the gun
        works from above and its body stays clear of the gripper arms; the flux model accounts for the
        incidence of the jet."""
        up = np.array([0.0, 0.0, 1.0])
        a = np.array([self.grip_axis[0], self.grip_axis[1], 0.0])
        a /= max(np.linalg.norm(a), 1e-12)
        b = np.cross(up, a)
        nz = max(float(n @ up), 1e-3)
        ta = np.clip((n @ a) / nz, -np.tan(np.deg2rad(self.cfg.max_tilt)), np.tan(np.deg2rad(self.cfg.max_tilt)))
        tb = np.clip((n @ b) / nz, -np.tan(np.deg2rad(self.cfg.max_tilt_across)),
                     np.tan(np.deg2rad(self.cfg.max_tilt_across)))
        n = up + ta * a + tb * b
        n /= np.linalg.norm(n)
        T = np.eye(4)
        T[:3, :3] = frame_from_z(-n, x_hint)
        T[:3, 3] = xs + d * n
        return T
