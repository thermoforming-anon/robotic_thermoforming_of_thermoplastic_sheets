"""Target shapes Y(X) of the sheet, defined on the material coordinates X (Sec. III-C, Table S2).

    developable(X, origin, direction, kappa)   bends about lines normal to `direction` with the
                                               curvature profile kappa(u), u = (X - origin) . direction
                                               (isometric: folds, Z-folds, arcs)
    fold_profile(...), arc_profile(...)        smooth curvature profiles for one or several folds
    twist(X, origin, direction, angle, ...)    a twist about the `direction` axis over [u1, u2]

The targets are 3D point sets matched node-to-node to the sheet, as time-consistent surface
mapping provides for perceived meshes (Sec. III-A); the controller aligns them to the initial
shape with a Procrustes transform at t0 (Sec. IV-C).
"""
from __future__ import annotations

import numpy as np

from .materials import logistic


def box(u, a, b, edge):
    """Smooth indicator of [a, b] with logistic edges of width `edge`."""
    return logistic((u - a) / edge) * logistic((b - u) / edge)


def fold_profile(folds):
    """kappa(u) for folds [(u_f, angle, width), ...]: a curvature angle / width over each band."""
    def kappa(u):
        out = np.zeros_like(u)
        for u_f, angle, width in folds:
            out += angle / width * box(u, u_f - 0.5 * width, u_f + 0.5 * width, 0.08 * width)
        return out
    return kappa


def arc_profile(u1: float, u2: float, curvature: float):
    def kappa(u):
        return curvature * box(u, u1, u2, 0.004)
    return kappa


def developable(X: np.ndarray, origin, direction, kappa, step: float = 2e-5) -> np.ndarray:
    """Isometric bending of the flat sheet about the lines u = const (planar profile in the (d, z) plane)."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    perp = np.array([-d[1], d[0]])
    rel = X - np.asarray(origin, float)
    u, v = rel @ d, rel @ perp
    us = np.arange(u.min() - 2 * step, u.max() + 2 * step, step)
    k = kappa(us)
    angle = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * step)])
    cx = np.concatenate([[0.0], np.cumsum(0.5 * (np.cos(angle[1:]) + np.cos(angle[:-1])) * step)])
    cz = np.concatenate([[0.0], np.cumsum(0.5 * (np.sin(angle[1:]) + np.sin(angle[:-1])) * step)])
    i0 = int(np.argmin(np.abs(us)))                        # the line u = 0 stays in place
    cx, cz, angle = cx - cx[i0], cz - cz[i0], angle - angle[i0]
    Cu, Cz = np.interp(u, us, cx), np.interp(u, us, cz)
    o = np.asarray(origin, float)
    Y = np.zeros((len(X), 3))
    Y[:, :2] = o + Cu[:, None] * d + v[:, None] * perp
    Y[:, 2] = Cz
    return Y


def twist(X: np.ndarray, origin, direction, angle: float, u1: float, u2: float) -> np.ndarray:
    """Rotate the cross-sections about the axis through `origin` along `direction` by
    psi(u) = angle * smoothstep((u - u1) / (u2 - u1))."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    perp = np.array([-d[1], d[0]])
    rel = X - np.asarray(origin, float)
    u, v = rel @ d, rel @ perp
    s = np.clip((u - u1) / (u2 - u1), 0.0, 1.0)
    psi = angle * s * s * (3.0 - 2.0 * s)
    o = np.asarray(origin, float)
    Y = np.zeros((len(X), 3))
    Y[:, :2] = o + u[:, None] * d + (v * np.cos(psi))[:, None] * perp
    Y[:, 2] = v * np.sin(psi)
    return Y
