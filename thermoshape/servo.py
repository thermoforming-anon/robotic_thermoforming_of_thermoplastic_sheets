"""Uncalibrated, load-limited shape servoing of the two grippers (Secs. IV-C and IV-D).

    e_s   = s* - s                                         feature error               (Sec. IV-C)
    v*    = lambda(t) e_s - d_s                            desired feature rate, with the
                                                           estimated drift                (10)
    u~*   = argmin 1/2 |J_s u~ - v*|^2 + beta/2 |l_w W^{-1} (J_w u~ + d_w + kappa w)|^2
                   + 1/2 mu^2 |u~|^2                       CBF-QP
            s.t.  rows (12),  |u~_i| <= v_max                                             (13)

With beta = 0, the cost equals 1/2 (u~ - ubar)^T H (u~ - ubar) up to a constant, with the metric
H = J_s^T J_s + mu^2 I and the nominal command ubar = H^{-1} J_s^T v* of (10): the program is (13),
and u~* = ubar when no constraint is active. The second term relieves the internal wrench of the
two grippers: it penalizes motions that load the sheet and lets the measured wrench decay at the
rate kappa (W = diag of the limits), an admittance-like behaviour built on the estimated J_w; the
barriers remain the hard limit (the term is off by default, beta = 0).

J_s, J_w, d_s, d_w come from the secant estimator (8); the scaled twists are mapped back
to u_g = [v_g; omega_g] and realized by the arms. The features and the wrenches are low-pass
filtered for the secant updates; the barrier rows (11)-(12) and the wrench drift (8.2) use the
unfiltered wrenches, whose lag would otherwise hide a fast rise of the loads. If the hard QP is
infeasible, the barrier rows are relaxed by slack variables with a heavy penalty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .barriers import BarrierConfig, Row, wrench_rows
from .estimation import EstimatorConfig, SecantEstimator
from .qp import solve_qp


@dataclass
class ServoConfig:
    gain: float = 0.25          # lambda_0 of (9) [1/s]
    mu: float = 0.05            # damping, relative to the scale of J_s
    u_max: float = 0.008        # v_max of (13): bound on every scaled twist component [m/s]
    tau_filter: float = 0.4     # low-pass of the features and wrenches [s]
    drift_ff: bool = True       # use the drift estimate in v* (10)
    relief: float = 0.0         # beta, weight of the internal-wrench relief term (0: off)
    relief_rate: float = 0.5    # kappa [1/s]
    relief_length: float = 0.01 # l_w [m]
    cbf: bool = True
    adapt: bool = True          # secant updates (8); False keeps the prior
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    barrier: BarrierConfig = field(default_factory=BarrierConfig)


@dataclass
class Command:
    u: np.ndarray               # [v1, w1, v2, w2] (physical)
    u_scaled: np.ndarray
    rows: list
    qp: bool
    relaxed: bool
    e: np.ndarray
    v_star: np.ndarray


class ShapeServo:
    def __init__(self, cfg: ServoConfig, s_star: np.ndarray, J_s0: np.ndarray, J_w0: np.ndarray, dt: float):
        self.cfg, self.dt = cfg, dt
        self.s_star = np.asarray(s_star, float)
        self.n_s = len(self.s_star)
        J0 = np.vstack([J_s0, J_w0])
        self.est = SecantEstimator(J0, cfg.estimator, dt, n_s=self.n_s)
        self.q = np.zeros(12)                 # integrated scaled displacement (regressor of (8.3))
        self.last_u = np.zeros(12)
        self.s_f = None
        self.w_f = None
        self.w = np.zeros(12)                 # last unfiltered wrenches (barriers, wrench drift)
        self.l_c = cfg.estimator.l_c

    # -------------------------------------------------------------- measurement filter
    def filter(self, s: np.ndarray, w: np.ndarray):
        a = 1.0 - np.exp(-self.dt / self.cfg.tau_filter)
        if self.s_f is None:
            self.s_f, self.w_f = s.copy(), w.copy()
        else:
            self.s_f += a * (s - self.s_f)
            self.w_f += a * (w - self.w_f)
        return self.s_f, self.w_f

    @property
    def J_s(self) -> np.ndarray:
        return self.est.J[:self.n_s]

    @property
    def J_w(self) -> np.ndarray:
        return self.est.J[self.n_s:]

    @property
    def d_s(self) -> np.ndarray:
        return self.est.d[:self.n_s]

    @property
    def d_w(self) -> np.ndarray:
        return self.est.d[self.n_s:]

    def unscale(self, u_s: np.ndarray) -> np.ndarray:
        u = u_s.copy()
        u[3:6] /= self.l_c
        u[9:12] /= self.l_c
        return u

    # -------------------------------------------------------------- one control step
    def observe(self, s: np.ndarray, w: np.ndarray, J_s_prior: np.ndarray | None = None,
                J_w_prior: np.ndarray | None = None) -> None:
        """Filter the new measurement and update the estimate (8.1)-(8.4) with the last windows.

        The priors of (8.4) follow the current geometry and temperatures (Sec. IV-C, (S1.5)): the
        thermo-elastic frame at the perceived shape, for the features and for the wrenches.
        """
        s_f, w_f = self.filter(s, w)
        self.w = np.array(w, float)
        if J_s_prior is not None:
            self.est.set_prior(J_s_prior, slice(0, self.n_s))
        if J_w_prior is not None:
            self.est.set_prior(J_w_prior, slice(self.n_s, None))
        if self.cfg.adapt:
            self.est.update(np.concatenate([s_f, w_f]), self.q)
            self.est.update_wrench_drift(self.w, self.q)

    def command(self, arm_jacobians=None, joint_limits=None, gain: float | None = None,
                feedforward: bool = True) -> Command:
        """One CBF-QP step (13). feedforward=False drops the drift from v* (outside FORM, Sec. IV-C), while
        the barriers keep the drift of the wrenches in their prediction (12)."""
        cfg = self.cfg
        lam = cfg.gain if gain is None else gain
        e = self.s_star - self.s_f
        v_star = lam * e - (self.d_s if (cfg.drift_ff and feedforward) else 0.0)
        J = self.J_s
        JtJ = J.T @ J
        mu2 = (cfg.mu ** 2) * max(float(np.mean(np.diag(JtJ))), 1e-9)
        H = JtJ + mu2 * np.eye(12)
        g = -J.T @ v_star
        if cfg.relief > 0.0:
            lim = np.tile(np.r_[[cfg.barrier.f_max] * 3, [cfg.barrier.m_max] * 3], 2)
            Wi = cfg.relief_length / lim
            Jr = Wi[:, None] * self.J_w
            r = Wi * (self.d_w + cfg.relief_rate * self.w_f)
            H = H + cfg.relief * Jr.T @ Jr
            g = g + cfg.relief * Jr.T @ r
        rows: list[Row] = []
        if cfg.cbf:
            rows = wrench_rows(self.w, self.J_w, self.d_w, cfg.barrier, arm_jacobians, joint_limits)
        G = np.array([r.grad for r in rows]).reshape(-1, 12)
        rhs = np.array([r.rhs for r in rows])
        A = np.vstack([G, np.eye(12), -np.eye(12)])
        box = np.full(24, -cfg.u_max)
        u_s = solve_qp(H, g, A, np.concatenate([rhs, box]))
        relaxed = False
        if u_s is None:
            # soft barriers: slacks s >= 0 with grad . u~ + s >= rhs and a heavy penalty on s
            relaxed = True
            m = len(rows)
            scale = np.maximum(np.abs(G).sum(axis=1), 1e-9) * cfg.u_max
            Gs = G / scale[:, None]
            H_aug = np.zeros((12 + m, 12 + m))
            H_aug[:12, :12] = H
            H_aug[12:, 12:] = cfg.barrier.slack_weight * float(np.trace(H)) / 12.0 * np.eye(m)
            A_aug = np.block([[Gs, np.eye(m)], [np.zeros((m, 12)), np.eye(m)],
                              [np.eye(12), np.zeros((12, m))], [-np.eye(12), np.zeros((12, m))]])
            b_aug = np.concatenate([rhs / scale, np.zeros(m), box])
            sol = solve_qp(H_aug, np.concatenate([g, np.zeros(m)]), A_aug, b_aug)
            u_s = np.zeros(12) if sol is None else sol[:12]
        u_s = np.clip(u_s, -cfg.u_max, cfg.u_max)
        return Command(self.unscale(u_s), u_s, rows, bool(rows), relaxed, e, v_star)

    def applied(self, u_s: np.ndarray) -> None:
        """The scaled twist actually applied during the next dt."""
        self.q = self.q + u_s * self.dt
        self.last_u = np.array(u_s, float)
