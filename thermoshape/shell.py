"""Thermo-visco-elasto-plastic discrete shell (plant only, supplementary material S2, (S2.1)-(S2.3)).

The quasi-static mid-surface x (n, 3) minimizes, for the gripper poses H_g and the
inelastic state Z = (Gbar, thetabar),

    E(x) = sum_f A_f h psi_NH(Gbar_f^{-1} G_f(x))                   membrane        (S2.1)
         + sum_e 1/2 k_e(T) (theta_e(x) - thetabar_e)^2             bending         (S2.1)
         + sum_{i in grasps} 1/2 k_i |x_i - H_g xtilde_i|^2         compliant pads
         - sum_i m_i g . x_i                                         gravity

    psi_NH = mu/2 (tr C - 2) - mu ln J + lam/2 (ln J)^2,   C = Gbar^{-1} G,  J^2 = det C,
    k_e    = c_cal D(T) 3 |e|^2 / (A_A + A_B),             D = E h^3 / (12 (1 - nu^2)),

with E(T, chi) of materials.py. Between equilibria, the rest state evolves by
  - viscous flow    thetabar += (theta - thetabar)(1 - exp(-dt / tau(T)))          (S2.3)
  - glassy yield    |theta - thetabar| <= eps_y(T) 2 l_e / h  (return mapping)     (S2.3)
  - setting         when the stiffness rises (cooling), the elastic strain is
                    frozen so that the moment is continuous:
                    thetabar <- theta - (k_old / k_new)(theta - thetabar)          (S2.3)
and the same three laws for the rest metric Gbar of the membrane.

Newton's method with a backtracking line search; element Hessians are projected onto
the positive semi-definite cone (membrane) or replaced by Gauss-Newton (bending).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.linalg import splu

from .geometry import dihedral, dihedral_and_gradient, triangle_metrics
from .materials import Thermoplastic
from .mesh import SheetMesh

GRAVITY = np.array([0.0, 0.0, -9.81])


# ----------------------------------------------------------------------------- kernels
@njit(cache=True)
def _membrane(x, F, Binv, lndetGbar, A0h, mu, lam, mode):
    """mode 0: energy (and gradient, which is cheap); mode 2: also the PSD Hessian blocks."""
    need_hess = mode >= 2
    m = F.shape[0]
    E = 0.0
    grad = np.zeros_like(x)
    H = np.zeros((m if need_hess else 1, 9, 9))
    H6 = np.zeros((6, 6))
    for f in range(m):
        i0, i1, i2 = F[f, 0], F[f, 1], F[f, 2]
        a = x[i1] - x[i0]
        b = x[i2] - x[i0]
        G00, G01, G11 = a @ a, a @ b, b @ b
        detG = G00 * G11 - G01 * G01
        if detG <= 1e-40:
            return np.inf, grad, H
        Gi00, Gi01, Gi11 = G11 / detG, -G01 / detG, G00 / detG
        ell = np.log(detG) - lndetGbar[f]
        B00, B01, B11 = Binv[f, 0, 0], Binv[f, 0, 1], Binv[f, 1, 1]
        trBG = B00 * G00 + 2.0 * B01 * G01 + B11 * G11
        mu_f, lam_f, w = mu[f], lam[f], A0h[f]
        E += w * (0.5 * mu_f * (trBG - 2.0) - 0.5 * mu_f * ell + 0.125 * lam_f * ell * ell)
        c1 = -0.5 * mu_f + 0.25 * lam_f * ell
        S00 = w * (0.5 * mu_f * B00 + c1 * Gi00)
        S01 = w * (0.5 * mu_f * B01 + c1 * Gi01)
        S11 = w * (0.5 * mu_f * B11 + c1 * Gi11)
        P0 = 2.0 * (a * S00 + b * S01)
        P1 = 2.0 * (a * S01 + b * S11)
        grad[i1] += P0
        grad[i2] += P1
        grad[i0] -= P0 + P1
        if not need_hess:
            continue
        # Hessian = geometric part 2 (S kron I3) + material part; both made PSD analytically:
        # S -> S_+ (closed-form 2x2 eigenprojection), c2 = mu/2 - lam ell / 4 -> max(c2, 0).
        Sp00, Sp01, Sp11 = S00, S01, S11
        tr, dif = 0.5 * (S00 + S11), 0.5 * (S00 - S11)
        rad = np.sqrt(dif * dif + S01 * S01)
        l1, l2 = tr + rad, tr - rad
        if l2 < 0.0:
            if l1 <= 0.0:
                Sp00 = Sp01 = Sp11 = 0.0
            else:                                    # keep the positive eigenpair only
                if rad > 1e-300:
                    v0, v1 = (S01, l1 - S00) if abs(S01) > 1e-300 else ((1.0, 0.0) if S00 >= S11 else (0.0, 1.0))
                    nv = np.sqrt(v0 * v0 + v1 * v1)
                    v0, v1 = v0 / nv, v1 / nv
                else:
                    v0, v1 = 1.0, 0.0
                Sp00, Sp01, Sp11 = l1 * v0 * v0, l1 * v0 * v1, l1 * v1 * v1
        c2 = max(0.5 * mu_f - 0.25 * lam_f * ell, 0.0)
        for j in range(2):
            for c in range(3):
                if j == 0:
                    d00, d01, d11 = 2.0 * a[c], b[c], 0.0
                else:
                    d00, d01, d11 = 0.0, a[c], 2.0 * b[c]
                tr_d = Gi00 * d00 + 2.0 * Gi01 * d01 + Gi11 * d11
                N00 = d00 * Gi00 + d01 * Gi01
                N01 = d00 * Gi01 + d01 * Gi11
                N10 = d01 * Gi00 + d11 * Gi01
                N11 = d01 * Gi01 + d11 * Gi11
                M00 = Gi00 * N00 + Gi01 * N10
                M01 = Gi00 * N01 + Gi01 * N11
                M11 = Gi01 * N01 + Gi11 * N11
                q = 0.25 * lam_f * tr_d
                dS00 = w * (q * Gi00 + c2 * M00)
                dS01 = w * (q * Gi01 + c2 * M01)
                dS11 = w * (q * Gi11 + c2 * M11)
                col = 3 * j + c
                for r in range(3):
                    H6[r, col] = 2.0 * (a[r] * dS00 + b[r] * dS01)
                    H6[3 + r, col] = 2.0 * (a[r] * dS01 + b[r] * dS11)
                spj0 = Sp00 if j == 0 else Sp01
                spj1 = Sp01 if j == 0 else Sp11
                H6[c, col] += 2.0 * spj0
                H6[3 + c, col] += 2.0 * spj1
        Hp = 0.5 * (H6 + H6.T)
        # dofs (x0, x1, x2); a = x1 - x0, b = x2 - x0
        for p in range(3):
            for q in range(3):
                aa, ab, ba, bb = Hp[p, q], Hp[p, 3 + q], Hp[3 + p, q], Hp[3 + p, 3 + q]
                H[f, 3 + p, 3 + q] = aa
                H[f, 3 + p, 6 + q] = ab
                H[f, 6 + p, 3 + q] = ba
                H[f, 6 + p, 6 + q] = bb
                H[f, p, q] = aa + ab + ba + bb
                H[f, p, 3 + q] = -(aa + ba)
                H[f, p, 6 + q] = -(ab + bb)
                H[f, 3 + p, q] = -(aa + ab)
                H[f, 6 + p, q] = -(ba + bb)
    return E, grad, H


@njit(cache=True)
def _bending(x, hinges, theta_bar, k, mode):
    """mode 0: energy; mode 1: energy and gradient; mode 2: also the Gauss-Newton Hessian blocks."""
    need_hess = mode >= 2
    if mode == 0:                                      # energy only (line search)
        theta = dihedral(x, hinges)
        d = theta - theta_bar
        return 0.5 * np.sum(k * d * d), np.zeros_like(x), np.zeros((1, 12, 12))
    theta, g = dihedral_and_gradient(x, hinges)
    nh = hinges.shape[0]
    E = 0.0
    grad = np.zeros_like(x)
    H = np.zeros((nh if need_hess else 1, 12, 12))
    for h in range(nh):
        d = theta[h] - theta_bar[h]
        E += 0.5 * k[h] * d * d
        for v in range(4):
            grad[hinges[h, v]] += k[h] * d * g[h, v]
        if need_hess:
            gv = g[h].ravel()
            for p in range(12):
                for q in range(12):
                    H[h, p, q] = k[h] * gv[p] * gv[q]
    return E, grad, H


# ----------------------------------------------------------------------------- calibration
def bending_calibration(mesh: SheetMesh) -> float:
    """c_cal such that sum_e 1/2 k_e theta_e^2 = 1/2 D kappa^2 |Omega| for cylinders bent about both axes."""
    geo = 3.0 * mesh.hinge_len ** 2 / mesh.hinge_area
    extent = float(np.max(np.ptp(mesh.X, axis=0)))
    R = 4.0 * extent
    ratios = []
    for axis in (0, 1):
        u = mesh.X[:, axis] - mesh.X[:, axis].mean()
        x = np.zeros((mesh.n, 3))
        x[:, axis] = R * np.sin(u / R)
        x[:, 1 - axis] = mesh.X[:, 1 - axis]
        x[:, 2] = R * (1.0 - np.cos(u / R))
        theta = dihedral(x, mesh.hinges)
        discrete = 0.5 * np.sum(geo * theta ** 2)
        ratios.append(0.5 * mesh.tri_area.sum() / R ** 2 / discrete)
    return float(np.mean(ratios))


# ----------------------------------------------------------------------------- the shell
class Shell:
    """Quasi-static thermo-visco-elasto-plastic sheet held by compliant grasps."""

    def __init__(self, mesh: SheetMesh, material: Thermoplastic, thickness: float, gravity: bool = True):
        self.mesh, self.mat, self.h = mesh, material, float(thickness)
        self.gravity = gravity
        n = mesh.n
        self.mass = material.rho * self.h * mesh.node_area
        self.hinge_factor = bending_calibration(mesh) * 3.0 * mesh.hinge_len ** 2 / mesh.hinge_area
        self.A0h = mesh.tri_area * self.h
        # inelastic state
        self.G_bar = mesh.G_rest.copy()
        self.theta_bar = np.zeros(len(mesh.hinges))
        self.x = np.column_stack([mesh.X, np.zeros(n)])
        # current stiffness (set by update_material)
        self.mu = self.lam = self.k_hinge = None
        # grasps: concatenated node indices, stiffness and local coordinates per gripper
        self.grasps: list[dict] = []
        self.prox_scale = 1.0
        self.dt = 0.2
        self.iterations = 0
        self._build_pattern()

    # -------------------------------------------------------------- sparse pattern
    def _build_pattern(self) -> None:
        mesh, n = self.mesh, self.mesh.n
        dof3 = lambda idx: (3 * idx[..., None] + np.arange(3)).reshape(idx.shape[0], -1)   # noqa: E731
        tri = dof3(mesh.F)                         # (m, 9)
        hin = dof3(mesh.hinges)                    # (nh, 12)
        rows = [np.repeat(tri, 9, axis=1).ravel(), np.repeat(hin, 12, axis=1).ravel(), np.arange(3 * n)]
        cols = [np.tile(tri, (1, 9)).ravel(), np.tile(hin, (1, 12)).ravel(), np.arange(3 * n)]
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        N = 3 * n
        lin = rows.astype(np.int64) * N + cols
        uniq, self._inverse = np.unique(lin, return_inverse=True)
        self._indices = (uniq % N).astype(np.int32)
        counts = np.bincount((uniq // N).astype(np.int64), minlength=N)
        self._indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        self._nnz = len(uniq)

    # -------------------------------------------------------------- material state
    def element_temperatures(self, T: np.ndarray, chi: np.ndarray):
        F, H = self.mesh.F, self.mesh.hinges
        return T[F].mean(axis=1), chi[F].mean(axis=1), T[H[:, :2]].mean(axis=1), chi[H[:, :2]].mean(axis=1)

    def update_material(self, T: np.ndarray, chi: np.ndarray) -> None:
        """Stiffness of every element at the nodal temperatures T and states chi, with the setting rule of (S2.3)."""
        T_f, chi_f, T_e, chi_e = self.element_temperatures(T, chi)
        E_f, nu_f = self.mat.modulus(T_f, chi_f), self.mat.poisson(T_f)
        mu = E_f / (2.0 * (1.0 + nu_f))
        lam = E_f * nu_f / (1.0 - nu_f ** 2)                    # plane-stress Lame constant
        E_e, nu_e = self.mat.modulus(T_e, chi_e), self.mat.poisson(T_e)
        k = E_e * self.h ** 3 / (12.0 * (1.0 - nu_e ** 2)) * self.hinge_factor
        if self.k_hinge is not None:
            theta = dihedral(self.x, self.mesh.hinges)
            up = k > self.k_hinge
            r = self.k_hinge[up] / k[up]
            self.theta_bar[up] = theta[up] - r * (theta[up] - self.theta_bar[up])
            G = triangle_metrics(self.x, self.mesh.F)
            up = mu > self.mu
            r = (self.mu[up] / mu[up])[:, None, None]
            self.G_bar[up] = G[up] + r * (self.G_bar[up] - G[up])
        self.mu, self.lam, self.k_hinge = mu, lam, k

    def flow(self, dt: float, T: np.ndarray, chi: np.ndarray) -> None:
        """Viscous relaxation and glassy yield (S2.3) of the rest state at the current shape."""
        T_f, chi_f, T_e, chi_e = self.element_temperatures(T, chi)
        theta = dihedral(self.x, self.mesh.hinges)
        a = 1.0 - np.exp(-dt / self.mat.relaxation_time(T_e, chi_e))
        self.theta_bar += a * (theta - self.theta_bar)
        limit = self.mat.yield_strain(T_e) * 2.0 * self.mesh.hinge_width / self.h
        over = np.abs(theta - self.theta_bar) > limit
        self.theta_bar[over] = theta[over] - np.sign(theta[over] - self.theta_bar[over]) * limit[over]
        G = triangle_metrics(self.x, self.mesh.F)
        a = 1.0 - np.exp(-dt / self.mat.relaxation_time(T_f, chi_f))
        self.G_bar += a[:, None, None] * (G - self.G_bar)
        # membrane yield: clamp the principal elastic log-strains of Gbar^{-1} G to +- eps_y
        L = np.linalg.cholesky(self.G_bar)
        Li = np.linalg.inv(L)
        M = Li @ G @ np.transpose(Li, (0, 2, 1))
        lam_, Q = np.linalg.eigh(M)
        eps = self.mat.yield_strain(T_f)[:, None]
        lam_c = np.clip(lam_, np.exp(-2.0 * eps), np.exp(2.0 * eps))
        if np.any(np.abs(lam_c - lam_) > 1e-12):
            D = lam_ / lam_c
            self.G_bar = L @ (Q * D[:, None, :]) @ np.transpose(Q, (0, 2, 1)) @ np.transpose(L, (0, 2, 1))

    # -------------------------------------------------------------- grasps
    def attach(self, nodes: np.ndarray, pose: np.ndarray, stiffness: float) -> int:
        """Clamp `nodes` to a gripper at `pose` (4 x 4) with total pad stiffness [N/m]; returns g."""
        nodes = np.asarray(nodes, np.int64)
        R, c = pose[:3, :3], pose[:3, 3]
        local = (self.x[nodes] - c) @ R
        self.grasps.append({"nodes": nodes, "local": local, "k": stiffness / len(nodes), "pose": pose.copy(), "active": True})
        return len(self.grasps) - 1

    def anchors(self, g: int, pose: np.ndarray | None = None) -> np.ndarray:
        gr = self.grasps[g]
        P = gr["pose"] if pose is None else pose
        return gr["local"] @ P[:3, :3].T + P[:3, 3]

    def wrench(self, g: int) -> np.ndarray:
        """[f; m]: force and moment (about the gripper centre) that the object exerts on gripper g."""
        gr = self.grasps[g]
        if not gr["active"]:
            return np.zeros(6)
        a = self.anchors(g)
        f_i = gr["k"] * (self.x[gr["nodes"]] - a)
        c = gr["pose"][:3, 3]
        return np.concatenate([f_i.sum(axis=0), np.cross(a - c, f_i).sum(axis=0)])

    # -------------------------------------------------------------- energy
    def _springs(self):
        nodes, k, a = [], [], []
        for g, gr in enumerate(self.grasps):
            if gr["active"]:
                nodes.append(gr["nodes"])
                k.append(np.full(len(gr["nodes"]), gr["k"]))
                a.append(self.anchors(g))
        if not nodes:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 3))
        return np.concatenate(nodes), np.concatenate(k), np.vstack(a)

    def _energy(self, x, springs, x_prev, w_prox, mode, rest=None):
        """Total energy; mode 0: energy, 1: and gradient, 2: and Hessian blocks."""
        mesh = self.mesh
        Binv, lndet = self._rest_metric() if rest is None else rest
        Em, gm, Hm = _membrane(x, mesh.F, Binv, lndet, self.A0h, self.mu, self.lam, mode)
        Eb, gb, Hb = _bending(x, mesh.hinges, self.theta_bar, self.k_hinge, mode)
        nodes, k, a = springs
        d = x[nodes] - a
        E = Em + Eb + 0.5 * np.sum(k * np.sum(d * d, axis=1))
        grad = gm + gb
        np.add.at(grad, nodes, k[:, None] * d)
        diag = np.zeros((len(x), 3))
        np.add.at(diag, nodes, np.repeat(k[:, None], 3, axis=1))
        if self.gravity:
            E -= np.sum(self.mass * (x @ GRAVITY))
            grad -= self.mass[:, None] * GRAVITY
        dp = x - x_prev
        E += 0.5 * np.sum(w_prox * np.sum(dp * dp, axis=1))
        grad += w_prox[:, None] * dp
        diag += w_prox[:, None]
        return E, grad, Hm, Hb, diag

    def _rest_metric(self):
        return np.ascontiguousarray(np.linalg.inv(self.G_bar)), np.log(np.linalg.det(self.G_bar))

    def _matrix(self, Hm, Hb, diag) -> sp.csr_matrix:
        vals = np.concatenate([Hm.ravel(), Hb.ravel(), diag.ravel()])
        data = np.bincount(self._inverse, weights=vals, minlength=self._nnz)
        N = 3 * self.mesh.n
        return sp.csr_matrix((data, self._indices, self._indptr), shape=(N, N))

    def equilibrium(self, tol: float = 2e-7, max_iter: int = 60) -> int:
        """Quasi-static equilibrium from the current x with the current grasp poses; returns iterations.

        Modified Newton: the (PSD) Hessian is factorized at the first iteration and again only
        when the steps stop contracting; the other iterations reuse the factorization.
        """
        springs = self._springs()
        x_prev = self.x.copy()
        w_prox = self.prox_scale * self.mass / self.dt ** 2
        x = self.x.copy()
        rest = self._rest_metric()
        lu, last_step, it, factorizations = None, np.inf, 0, 0
        for it in range(1, max_iter + 1):
            refactor = lu is None
            E, g, Hm, Hb, diag = self._energy(x, springs, x_prev, w_prox, 2 if refactor else 1, rest)
            if refactor:
                lu = splu(self._matrix(Hm, Hb, diag).tocsc(), permc_spec="MMD_AT_PLUS_A")
                factorizations += 1
            dx = -lu.solve(g.ravel()).reshape(-1, 3)
            slope = float(g.ravel() @ dx.ravel())
            if not np.all(np.isfinite(dx)) or slope >= 0.0:
                dx = -g / np.maximum(diag, 1e-9)
                slope = float(g.ravel() @ dx.ravel())
            alpha = 1.0
            while True:
                x_new = x + alpha * dx
                E_new = self._energy(x_new, springs, x_prev, w_prox, 0, rest)[0]
                if E_new <= E + 1e-4 * alpha * slope or alpha < 1e-5:
                    break
                alpha *= 0.5
            x = x_new
            step = float(np.max(np.abs(alpha * dx)))
            if step < tol:
                break
            if step > 0.3 * last_step or alpha < 1.0:      # slow contraction: new Hessian
                lu = None
            last_step = step
        self.x = x
        self.iterations = it
        self.factorizations = factorizations
        return it

    # -------------------------------------------------------------- diagnostics
    def elastic_energy(self) -> float:
        Binv, lndet = self._rest_metric()
        Em = _membrane(self.x, self.mesh.F, Binv, lndet, self.A0h, self.mu, self.lam, 0)[0]
        Eb = _bending(self.x, self.mesh.hinges, self.theta_bar, self.k_hinge, 0)[0]
        return float(Em + Eb)
