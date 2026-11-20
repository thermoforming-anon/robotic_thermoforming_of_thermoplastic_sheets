"""Temperature-dependent Jacobian priors J_0(t) of the secant estimator (Sec. IV-C).

The controller decides where the sheet is soft (it heats it) and measures its temperature, so
the priors toward which (8.4) leaks are recomputed from the thermal image, the datasheet curves
E(T) and nu(T) of the material class, and the perceived shape (supplementary material S1). No
deformation model is identified: an uncalibrated, reduced-order elastic model of the span between
the grasps only tells the estimator where, and how much, the sheet is compliant.

Thermo-elastic frame. The span between the grasps is a chain of N_b frame elements along the
perceived centreline (nodes p_0..p_N at the material abscissae u_j between the inner grasp edges),
element j with the measured modulus E_j = mean_{X in bin j} E(T(X)) (parallel across the width),
width b_j and thickness h:

    EA = E b h,  EI_b = E b h^3 / 12 (out of plane),  EI_n = E h b^3 / 12 (in plane),
    GJ = G 4 b h^3 / 3 (warping restraint of the clamps)                                  (S1.4)

Assembled in the world frame (local axes: centreline, in-plane normal, sheet normal) and
linearized about the current shape, the end nodes are tied by rigid arms A_g to the grasped
regions, which the grasp compliance K_g (pads and wrist, a calibrated property of the grippers,
6 x 6 at the TCP) joins to the gripper twists t. Static condensation of all internal dofs z gives

    K_t = K_g - K_zg^T K_zz^{-1} K_zg,      z = -K_zz^{-1} K_zg t                           (S1.5)

    J_w0 = -K_t                              (wrench on the grippers)                      (S1.5)
    J_s0 rows of x_m = (1 - l) U_j + l U_{j+1} + [theta] x r_m   (plane cross-sections)     (S1.5)

A hot band makes the frame a mechanism of stiffer parts joined by a temperature-dependent
compliant hinge, a local-rigidity model whose rigid scale is set by the temperature; cold, rigid
clamps make it an upper bound of the stiffness. The thermal local-rigidity (LRB) weights
(compliance-weighted geodesic distance) are kept as a lighter, geometric alternative
(`compliance_distance`, `thermal_lrb_weights`; not used in the paper).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from .geometry import skew, vertex_normals
from .materials import Thermoplastic, logistic
from .mesh import SheetMesh


# ----------------------------------------------------------------------------- thermal LRB (alternative)
def compliance_distance(mesh: SheetMesh, E_nodes: np.ndarray, sources) -> np.ndarray:
    """min over paths of int ds / E(T(s)) from each source set, shape (n, len(sources))."""
    e = mesh.edges
    length = np.linalg.norm(mesh.X[e[:, 1]] - mesh.X[e[:, 0]], axis=1)
    E_edge = 2.0 / (1.0 / E_nodes[e[:, 0]] + 1.0 / E_nodes[e[:, 1]])
    A = sp.coo_matrix((length / E_edge, (e[:, 0], e[:, 1])), shape=(mesh.n, mesh.n)).tocsr()
    A = A + A.T
    return np.column_stack([dijkstra(A, directed=False, indices=np.asarray(s), min_only=True) for s in sources])


def thermal_lrb_weights(C: np.ndarray, k_w: float = 3.0) -> np.ndarray:
    """w_mg = S(k_w log(C_g' / C_g)): a point follows the gripper it is more rigidly joined to."""
    C = np.maximum(C, 1e-300)
    w1 = logistic(k_w * np.log(C[:, 1] / C[:, 0]))
    return np.column_stack([w1, 1.0 - w1])


# ----------------------------------------------------------------------------- frame elements
def frame_element(L: float, EA: float, GJ: float, EIb: float, EIn: float) -> np.ndarray:
    """12 x 12 stiffness of a 3D Euler-Bernoulli frame element in local axes (x along it, y in the
    plane of the sheet, z normal); dofs (u, v, w, rx, ry, rz) per node."""
    k = np.zeros((12, 12))
    a, t = EA / L, GJ / L
    for i, j, s in ((0, 0, a), (0, 6, -a), (6, 6, a), (3, 3, t), (3, 9, -t), (9, 9, t)):
        k[i, j] = k[j, i] = s
    c = EIn / L ** 3                                           # in-plane bending: v, rz
    idx = [1, 5, 7, 11]
    k[np.ix_(idx, idx)] += c * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                         [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
    c = EIb / L ** 3                                           # out-of-plane bending: w, ry
    idx = [2, 4, 8, 10]
    k[np.ix_(idx, idx)] += c * np.array([[12, -6 * L, -12, -6 * L], [-6 * L, 4 * L * L, 6 * L, 2 * L * L],
                                         [-12, 6 * L, 12, 6 * L], [-6 * L, 2 * L * L, 6 * L, 4 * L * L]])
    return k


class ThermoElasticFrame:
    """(S1.4)-(S1.5) along the perceived centreline between the two grasps."""

    def __init__(self, mesh: SheetMesh, material: Thermoplastic, thickness: float, grasp_nodes,
                 features: np.ndarray, segments: int = 20, l_c: float = 0.1, scale: float = 1.0,
                 grasp_stiffness: float = 2.0e5):
        self.mesh, self.mat, self.h = mesh, material, thickness
        self.l_c, self.scale, self.N = l_c, scale, segments
        self.grasp_nodes = [np.asarray(g) for g in grasp_nodes]
        self.k_grasp = grasp_stiffness
        X = mesh.X
        g1, g2 = (X[n].mean(axis=0) for n in grasp_nodes)
        self.axis = (g2 - g1) / np.linalg.norm(g2 - g1)
        self.across = np.array([-self.axis[1], self.axis[0]])
        u = (X - g1) @ self.axis
        v = (X - g1) @ self.across
        u0, u1 = float(np.max(u[grasp_nodes[0]])), float(np.min(u[grasp_nodes[1]]))
        self.uj = np.linspace(u0, u1, segments + 1)                   # node abscissae
        du = self.uj[1] - self.uj[0]
        self.u, self.du = u, du
        # nodes of the sheet that define each frame node (a slab around u_j) and each element (bin)
        self.slab = [np.flatnonzero(np.abs(u - uj) <= 0.5 * du + 1e-12) for uj in self.uj]
        self.bins = [np.flatnonzero((u >= self.uj[j] - 1e-12) & (u <= self.uj[j + 1] + 1e-12)) for j in range(segments)]
        self.width = np.array([max(float(np.ptp(v[b])) if len(b) > 1 else 0.0, 4.0 * thickness) for b in self.bins])
        # features: element index and interpolation weight; outside the span they follow their gripper
        uf = u[features]
        self.f_elem = np.clip(np.searchsorted(self.uj, uf) - 1, 0, segments - 1)
        self.f_lam = np.clip((uf - self.uj[self.f_elem]) / du, 0.0, 1.0)
        self.f_side = np.where(uf < u0, 0, np.where(uf > u1, 1, -1))
        self.features = np.asarray(features)

    def priors(self, T: np.ndarray, x: np.ndarray, poses) -> tuple[np.ndarray, np.ndarray]:
        """(J_s0, J_w0) at the measured temperatures T and the perceived shape x (scaled twists)."""
        mesh, N = self.mesh, self.N
        E = self.scale * self.mat.modulus(T)
        nu = float(np.mean(self.mat.poisson(T)))
        normals = vertex_normals(x, mesh.F)
        ref = poses[0][:3, 0] + poses[1][:3, 0]                        # sheet normals at the grasps (TCP x)
        P = np.array([x[s].mean(axis=0) for s in self.slab])          # centreline nodes
        K = np.zeros((6 * (N + 1), 6 * (N + 1)))
        for j in range(N):
            b = self.bins[j]
            ex = P[j + 1] - P[j]
            L = float(np.linalg.norm(ex))
            if L < 1e-9:
                continue
            ex /= L
            n = normals[b].mean(axis=0)
            if n @ ref < 0.0:
                n = -n
            ez = n - (n @ ex) * ex
            ez = ez / np.linalg.norm(ez) if np.linalg.norm(ez) > 1e-9 else np.array([0.0, 0.0, 1.0])
            ey = np.cross(ez, ex)
            R = np.column_stack([ex, ey, ez])
            Ej = float(np.mean(E[b]))
            bw, h = self.width[j], self.h
            G = Ej / (2.0 * (1.0 + nu))
            kl = frame_element(L, Ej * bw * h, G * 4.0 * bw * h ** 3 / 3.0, Ej * bw * h ** 3 / 12.0, Ej * h * bw ** 3 / 12.0)
            T12 = np.kron(np.eye(4), R)
            K[6 * j:6 * j + 12, 6 * j:6 * j + 12] += T12 @ kl @ T12.T
        # rigid arms: the end nodes follow the grasped regions a_g (at the TCPs): u_end = A_g u_a
        nf = 6 * (N + 1)
        Tz = np.zeros((nf, nf))                                        # [u_a1, inner, u_a2] -> frame dofs
        inner = np.arange(6, 6 * N)
        Tz[np.ix_(inner, inner)] = np.eye(len(inner))
        for g, (pose, p, sl) in enumerate(((poses[0], P[0], slice(0, 6)), (poses[1], P[N], slice(6 * N, 6 * N + 6)))):
            Ag = np.eye(6)
            Ag[:3, 3:] = -skew(p - pose[:3, 3])
            Tz[sl, sl] = Ag
        Kz = Tz.T @ K @ Tz
        # grasp compliance at each TCP: distributed pad springs (translation and rotation)
        Kg = np.zeros((12, 12))
        for g, pose in enumerate(poses):
            nodes = self.grasp_nodes[g]
            k_i = self.k_grasp / len(nodes)
            r = x[nodes] - pose[:3, 3]
            Kr = k_i * sum(skew(ri).T @ skew(ri) for ri in r)
            Kg[6 * g:6 * g + 3, 6 * g:6 * g + 3] = self.k_grasp * np.eye(3)
            Kg[6 * g + 3:6 * g + 6, 6 * g + 3:6 * g + 6] = Kr
        a_dofs = np.r_[np.arange(6), np.arange(6 * N, 6 * N + 6)]
        Kz[np.ix_(a_dofs, a_dofs)] += Kg
        Kzt = np.zeros((nf, 12))
        Kzt[a_dofs] = -Kg
        Z = -np.linalg.solve(Kz + 1e-12 * np.trace(Kz) / nf * np.eye(nf), Kzt)
        J_w = -(Kg + Kzt.T @ Z)
        # all node motions per unit gripper twist, then the features with plane cross-sections
        U = Tz @ Z
        J_s = np.zeros((3 * len(self.features), 12))
        for k, m in enumerate(self.features):
            if self.f_side[k] >= 0:                                    # inside a grasp region: rigid with it
                g = self.f_side[k]
                Ag = np.zeros((3, 12))
                Ag[:, 6 * g:6 * g + 3] = np.eye(3)
                Ag[:, 6 * g + 3:6 * g + 6] = -skew(x[m] - poses[g][:3, 3])
                J_s[3 * k:3 * k + 3] = Ag
                continue
            j, lam = self.f_elem[k], self.f_lam[k]
            d = (1.0 - lam) * U[6 * j:6 * j + 3] + lam * U[6 * (j + 1):6 * (j + 1) + 3]
            th = (1.0 - lam) * U[6 * j + 3:6 * j + 6] + lam * U[6 * (j + 1) + 3:6 * (j + 1) + 6]
            r = x[m] - ((1.0 - lam) * P[j] + lam * P[j + 1])
            J_s[3 * k:3 * k + 3] = d - skew(r) @ th
        for J in (J_w, J_s):
            J[:, 3:6] /= self.l_c
            J[:, 9:12] /= self.l_c
        return J_s, J_w
