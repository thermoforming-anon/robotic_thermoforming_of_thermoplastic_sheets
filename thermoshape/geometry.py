"""Rigid-body and discrete-surface geometry.

    skew, exp_so3, log_so3          SO(3) maps
    procrustes(X, Y)                (T, d_P) = P(X, Y), the Procrustes transform that aligns
                                    the target to the initial shape (Sec. IV-C)
    dihedral(x, hinges)             signed dihedral angle theta_e of every interior edge
    dihedral_and_gradient           theta_e and d theta_e / d x of the four hinge vertices
    triangle_metrics(x, F)          G_f = D_s^T D_s, the metric of every triangle (S1.1)

A hinge is (i0, i1, i2, i3): the shared edge i0 -> i1, triangle A = (i0, i1, i2)
and triangle B = (i1, i0, i3), both counter-clockwise in the rest configuration.
theta_e = 0 when the two triangles are coplanar.
"""
from __future__ import annotations

import numpy as np
from numba import njit


# ----------------------------------------------------------------------------- SO(3) / SE(3)
def skew(v: np.ndarray) -> np.ndarray:
    """[v]_x with [v]_x y = v x y."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues: exp([w]_x)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * K @ K


def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation vector w with exp([w]_x) = R, |w| < pi."""
    c = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(c))
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-8:
        return v
    if np.pi - theta < 1e-6:                      # near pi: axis from the symmetric part
        B = 0.5 * (R + np.eye(3))
        axis = np.sqrt(np.maximum(np.diag(B), 0.0))
        k = int(np.argmax(axis))
        axis = B[k] / max(axis[k], 1e-12)
        return theta * axis / np.linalg.norm(axis)
    return theta / np.sin(theta) * v


def pose(R: np.ndarray, c: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, c
    return T


def frame_from_z(z: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    """Rotation with third column z and first column as close as possible to x_hint."""
    z = z / np.linalg.norm(z)
    x = x_hint - (x_hint @ z) * z
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


# ----------------------------------------------------------------------------- Procrustes
def procrustes(X: np.ndarray, Y: np.ndarray, weights: np.ndarray | None = None):
    """(T, d_P) = P(X, Y): the rigid T in SE(3) that maps X onto Y and the residual.

    X, Y: (M, 3) matched points. d_P = min_R ||R (X - xbar) - (Y - ybar)||_F.
    """
    w = np.ones(len(X)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    xb, yb = w @ X, w @ Y
    Xc, Yc = X - xb, Y - yb
    U, _, Vt = np.linalg.svd((Yc * w[:, None]).T @ Xc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    T = pose(R, yb - R @ xb)
    d = float(np.sqrt(np.sum(w[:, None] * (Xc @ R.T - Yc) ** 2) * len(X)))
    return T, d


def apply(T: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ T[:3, :3].T + T[:3, 3]


# ----------------------------------------------------------------------------- hinges
@njit(cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def dihedral(x: np.ndarray, hinges: np.ndarray) -> np.ndarray:
    """theta_e = atan2((nA x nB) . e, nA . nB) for every hinge."""
    out = np.zeros(hinges.shape[0])
    for h in range(hinges.shape[0]):
        i0, i1, i2, i3 = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
        e = x[i1] - x[i0]
        nA = _cross(e, x[i2] - x[i0])
        nB = _cross(x[i0] - x[i1], x[i3] - x[i1])
        le = np.sqrt(e @ e)
        lA = np.sqrt(nA @ nA)
        lB = np.sqrt(nB @ nB)
        if le < 1e-14 or lA < 1e-14 or lB < 1e-14:
            continue
        nA /= lA
        nB /= lB
        out[h] = np.arctan2(_cross(nA, nB) @ e / le, nA @ nB)
    return out


@njit(cache=True)
def dihedral_and_gradient(x: np.ndarray, hinges: np.ndarray):
    """theta_e and its gradient with respect to (x_i0, x_i1, x_i2, x_i3), shape (nh, 4, 3).

        d theta / d x2 = -nA / hA,   d theta / d x3 = -nB / hB,
        d theta / d x0 = -(1 - sA) g2 - (1 - sB) g3,   d theta / d x1 = -sA g2 - sB g3,
    with hA, hB the heights of the wing vertices over the edge and sA, sB the positions
    of their projections along the edge (translation and rotation invariance).
    """
    nh = hinges.shape[0]
    theta = np.zeros(nh)
    grad = np.zeros((nh, 4, 3))
    for h in range(nh):
        i0, i1, i2, i3 = hinges[h, 0], hinges[h, 1], hinges[h, 2], hinges[h, 3]
        e = x[i1] - x[i0]
        nA = _cross(e, x[i2] - x[i0])
        nB = _cross(x[i0] - x[i1], x[i3] - x[i1])
        le2 = e @ e
        le = np.sqrt(le2)
        lA = np.sqrt(nA @ nA)
        lB = np.sqrt(nB @ nB)
        if le < 1e-14 or lA < 1e-14 or lB < 1e-14:
            continue
        nA /= lA
        nB /= lB
        theta[h] = np.arctan2(_cross(nA, nB) @ e / le, nA @ nB)
        g2 = -nA * (le / lA)
        g3 = -nB * (le / lB)
        sA = (x[i2] - x[i0]) @ e / le2
        sB = (x[i3] - x[i0]) @ e / le2
        grad[h, 0] = -(1.0 - sA) * g2 - (1.0 - sB) * g3
        grad[h, 1] = -sA * g2 - sB * g3
        grad[h, 2] = g2
        grad[h, 3] = g3
    return theta, grad


@njit(cache=True)
def triangle_metrics(x: np.ndarray, F: np.ndarray) -> np.ndarray:
    """G_f = D_s^T D_s, with D_s = [x1 - x0, x2 - x0], for every triangle, (m, 2, 2)."""
    G = np.zeros((F.shape[0], 2, 2))
    for f in range(F.shape[0]):
        a = x[F[f, 1]] - x[F[f, 0]]
        b = x[F[f, 2]] - x[F[f, 0]]
        G[f, 0, 0] = a @ a
        G[f, 0, 1] = a @ b
        G[f, 1, 0] = a @ b
        G[f, 1, 1] = b @ b
    return G


def triangle_normals(x: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def vertex_normals(x: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals."""
    n = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
    out = np.zeros_like(x)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-15)
