"""Online estimation of the time-varying response of the sheet (Sec. IV-C).

The measurement y = [s; w] stacks the feature points s (3K) and the gripper wrenches w (12).
Between two instants N periods apart (dT = N dt), with the scaled gripper displacement dq (12),
the increments of (2) are

    dy = J(t) dq + d(t) dT + r,       J = [J_s; J_w],  d = [d_s; d_w]

d is the thermal drift: the change of shape and wrench at fixed grippers (softening, sag,
relaxation, setting). J dq and d dT are not separable when the grippers move steadily
(dq proportional to dT), so they are corrected on different windows:

    |dq| <  delta_s  (standstill):  d_s <- d_s + gamma (ds - J_s dq - d_s dT) / dT           (8.1)
    |dq| >= delta_q  (motion):      J <- J + gamma (dy - J dq - d dT) dq^T / (eps + dq^T dq)  (8.3)
    always:                         J <- J_0(t) + (1 - ell) (J - J_0(t - dt)),               (8.4)
                                    d_s <- (1 - ell_d) d_s

(8.3) is Broyden's secant update on the drift-compensated response; feature pairs whose response
ratio |ds| / |dq| is implausible are rejected (measurement noise, buckling). J_0(t) is the
temperature-dependent Jacobian prior of priors.py, recomputed from the thermal image and the
perceived shape. In (8.4), the estimate inherits the change of the prior, so that only the
correction J - J_0 is learned and leaked: a plain leak toward a prior that moves (the stiffness
of a strip changes 20 times while it bends and softens) would lag it by 1 / ell steps.

The drift of the wrenches, which the barriers of barriers.py need while the grippers move slowly
(e.g. while a band crosses the glass transition and the loads redistribute), is the part of the
wrench rate measured over the last N_d steps that J_w does not explain:

    |d_d q| <  delta_q:   d_w <- (w(t) - w(t - N_d dt) - J_w d_d q) / (N_d dt)               (8.2)
    |d_d q| >= delta_q:   d_w <- 0,            d_d q = q(t) - q(t - N_d dt),

on the unfiltered wrenches (a time-delay estimate: J_w u~ + d_w is the last measured wrench rate
plus the predicted effect of the change of the command). On a fast window, the residual is due to
the error of J_w rather than to a drift, and attributing it to a drift would ask the QP for more
of the motion that caused it (a positive feedback); (8.3) corrects J_w there. The feature drift d_s
stays on the standstill windows (8.1): the feature rates are too noisy for (8.2).

Gripper twists are scaled, u~ = [v_1; l_c omega_1; v_2; l_c omega_2] (all in m/s).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import skew


@dataclass
class EstimatorConfig:
    gain: float = 0.4            # gamma in (0, 2)
    leak: float = 0.02           # ell per step, of the correction to the temperature-dependent prior
    drift_leak: float = 0.01     # ell_d per step (the feature drift is transient)
    window: int = 5              # N, periods between the secant pairs
    drift_window: int = 2        # N_d, steps of the wrench-rate measurement of (8.2)
    min_motion: float = 1.5e-3   # delta_q [m]: secant updates above this excitation, wrench drift below it
    standstill: float = 3e-4     # delta_s [m]: below this |dq| the window is a standstill (feature drift)
    max_ratio: float = 4.0       # reject feature pairs with |ds| / |dq| above this
    l_c: float = 0.10            # length scale of the rotations [m]
    drift: bool = True           # estimate d (False: classic Broyden on dq only)
    wrench_drift: bool = True    # estimate d_w by (8.2) (False: d_w = 0 in the barrier rows, an ablation)


def lrb_jacobian(points: np.ndarray, centers: np.ndarray, weights: np.ndarray, l_c: float) -> np.ndarray:
    """Local-rigidity Jacobian (3K x 12, scaled twists): x_m' = sum_g w_mg (v_g + omega_g x (x_m - c_g))."""
    K = len(points)
    J = np.zeros((3 * K, 12))
    for m, x in enumerate(points):
        for g in range(2):
            J[3 * m:3 * m + 3, 6 * g:6 * g + 3] = weights[m, g] * np.eye(3)
            J[3 * m:3 * m + 3, 6 * g + 3:6 * g + 6] = -weights[m, g] * skew(x - centers[g]) / l_c
    return J


class SecantEstimator:
    """(8.1)-(8.4) on windowed differences; rows [0, n_s) are features (ratio-gated), the rest wrenches."""

    def __init__(self, J0: np.ndarray, cfg: EstimatorConfig, dt: float, n_s: int | None = None):
        self.cfg, self.dt = cfg, dt
        self.J = np.array(J0, float)
        self.prior = self.J.copy()
        self.d = np.zeros(self.J.shape[0])
        self.n_s = self.J.shape[0] if n_s is None else n_s
        self.buffer: deque = deque(maxlen=cfg.window + 1)
        self.wrench_buffer: deque = deque(maxlen=cfg.drift_window + 1)
        self.residual = 0.0
        self.updates = 0
        self.rejected = 0

    def set_prior(self, J0: np.ndarray, rows: slice | None = None) -> None:
        """New prior J_0(t); the estimate inherits its change (first part of (8.4))."""
        rows = slice(None) if rows is None else rows
        J0 = np.asarray(J0, float)
        self.J[rows] += J0 - self.prior[rows]
        self.prior[rows] = J0

    def predict(self, dq: np.ndarray, dT: float) -> np.ndarray:
        return self.J @ dq + self.d * dT

    def update(self, y: np.ndarray, q: np.ndarray) -> None:
        """y: current (filtered) measurement; q: current integrated scaled gripper displacement."""
        cfg, n_s = self.cfg, self.n_s
        self.buffer.append((np.array(y, float), np.array(q, float)))
        if len(self.buffer) == self.buffer.maxlen:
            y0, q0 = self.buffer[0]
            dy, dq = y - y0, q - q0
            dT = cfg.window * self.dt
            nq = float(np.linalg.norm(dq))
            d = self.d if cfg.drift else np.zeros_like(self.d)
            r = dy - self.J @ dq - d * dT
            if nq >= cfg.min_motion:                           # (8.3) secant update of J
                rows = np.arange(len(dy))
                ds = dy[:n_s] - d[:n_s] * dT
                if np.linalg.norm(ds) > cfg.max_ratio * nq:    # implausible shape response: wrench rows only
                    rows = rows[n_s:]
                    self.rejected += 1
                self.J[rows] += cfg.gain * np.outer(r[rows], dq) / (1e-12 + dq @ dq)
                self.updates += 1
            elif nq < cfg.standstill and cfg.drift:            # (8.1) feature drift at standstill
                self.d[:n_s] += cfg.gain * r[:n_s] / dT
            self.residual = float(np.linalg.norm(r[:n_s]))
        self.J += cfg.leak * (self.prior - self.J)             # (8.4): leak of the correction J - J_0
        self.d[:n_s] *= 1.0 - cfg.drift_leak

    def update_wrench_drift(self, w: np.ndarray, q: np.ndarray) -> None:
        """(8.2); w: current unfiltered wrenches, q: current integrated scaled gripper displacement."""
        cfg = self.cfg
        self.wrench_buffer.append((np.array(w, float), np.array(q, float)))
        if cfg.drift and cfg.wrench_drift and len(self.wrench_buffer) == self.wrench_buffer.maxlen:
            w0, q0 = self.wrench_buffer[0]
            dq = q - q0
            if np.linalg.norm(dq) < cfg.min_motion:            # slow window: the residual is a drift
                self.d[self.n_s:] = (w - w0 - self.J[self.n_s:] @ dq) / (cfg.drift_window * self.dt)
            else:                                              # fast window: it is the error of J_w, see (8.3)
                self.d[self.n_s:] = 0.0
