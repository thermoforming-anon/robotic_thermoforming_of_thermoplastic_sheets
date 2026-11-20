"""Load-limit barriers on the measured wrenches (Sec. IV-D), rows of the CBF-QP (13).

For gripper g with measured moment m_g and force f_g (wrist F/T sensor, world axes), and
optionally the joint torques tau_g = J_g(q_g)^T w_g of its arm, the barriers are the
magnitudes and, as a backup near zero load, every axis and sign:

    h^m_g = mbar_g - |m_g|,   h^f_g = fbar_g - |f_g|                                          (11)
    h^m_{g,i,+-} = mbar_g -+ m_{g,i},   h^f_{g,i,+-} = fbar_g -+ f_{g,i}                (per axis)
    h^tau_{g,j,+-} = taubar_{g,j} -+ tau_{g,j}                     (joint limits of (3), optional)

(11) are the norm barriers; the axis barriers act near zero load, where the gradient of a norm
is not defined, and the joint barriers are off by default (Sec. VI imposes only the gripper load
limits). None of their gradients vanishes (|grad_w h| = 1), so the CBF bounds the rate of the
wrench everywhere, e.g. d|m|/dt <= alpha (mbar - |m|), which matters for a stiff sheet held by
position-controlled arms (the quadratic barrier mbar^2 - |m|^2 would not see the first steps).

With the wrench rate dw/dt = J_w u~ + d_w of (2), estimated by (8), the predicted rate of a
barrier under the command u~ is

    p(u~) = grad_w h^T J_w u~ + min(0, grad_w h^T d_w),                                    (12)

in which only the drift that loads the barrier enters: the controller reacts to a drift that
raises a load (e.g. the redistribution of the loads while a band crosses the glass transition),
but it does not rely on a relaxation that it does not model. The robust CBF condition allows a
relative error eps_J of this prediction, evaluated at the command that is applied,

    p(u~) - eps_J |p(u~)| >= -alpha (h - eps_h hbar),                                       (12)

i.e. two linear rows (1 -+ eps_J) p(u~) >= -alpha (h - eps_h hbar) per barrier. The margin
eps_h hbar absorbs the remaining absolute error r_h of the prediction (Assumption 2(i)):
dh/dt >= -alpha (h - eps_h hbar) - r_h gives bound (i) of Theorem 1, h >= eps_h hbar - r_h / alpha
for a barrier that starts there, so the load stays within its limit while r_h <= alpha eps_h hbar.

Each Row stores h, the gradient of its left-hand side in u~, and the right-hand side of
grad . u~ >= rhs. The rows are evaluated on the unfiltered wrenches: a low-pass filter would
delay the barrier value by its time constant while a stiff, cold sheet is being loaded.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BarrierConfig:
    m_max: float = 1.0          # moment limit of each gripper [N m]
    f_max: float = 40.0         # force limit of each gripper [N]
    alpha: float = 1.0          # class-K rate [1/s]
    eps: float = 0.15           # margin eps_h, as a fraction of the limit
    eps_J: float = 0.2          # relative error of the predicted barrier rate
    slack_weight: float = 1e4   # penalty of the soft fallback when the hard QP is infeasible
    joint: bool = False         # also the joint torques of the arms (monitored in the paper, not imposed)
    joint_scale: float = 1.0    # fraction of the UR10 joint-torque limits imposed by the joint barriers


@dataclass
class Row:
    name: str
    kind: str                   # moment, force, joint
    h: float                    # barrier value, normalized by the limit (1 = no load, 0 = at the limit)
    grad: np.ndarray            # gradient of the left-hand side in u~ (physical units)
    rhs: float                  # grad . u~ >= rhs


def _row(name, kind, h, limit, dh_dw, J, d, cfg: BarrierConfig) -> list[Row]:
    """The two rows of (12): k (grad . u~ + d_load) >= -alpha (h - eps_h hbar), k = 1 -+ eps_J."""
    grad = dh_dw @ J
    d_load = min(float(dh_dw @ d), 0.0)
    bound = -cfg.alpha * (h - cfg.eps * limit)
    return [Row(f"{name}{tag}", kind, float(h / limit), k * grad, bound - k * d_load)
            for k, tag in ((1.0 - cfg.eps_J, "<"), (1.0 + cfg.eps_J, ">"))]


def _rows(name, kind, value, limit, dvalue_dw, J, d, cfg: BarrierConfig) -> list[Row]:
    rows: list[Row] = []
    for sign, tag in ((1.0, "+"), (-1.0, "-")):
        rows += _row(f"{name}{tag}", kind, limit - sign * value, limit, -sign * dvalue_dw, J, d, cfg)
    return rows


def _norm_row(name, kind, vec, sl, limit, J, d, cfg) -> list[Row]:
    """h = limit - |v|, gradient -v/|v| (skipped near zero load, where the axis rows act)."""
    n = float(np.linalg.norm(vec))
    if n < 0.05 * limit:
        return []
    dh_dw = np.zeros(12)
    dh_dw[sl] = -vec / n
    return _row(name, kind, limit - n, limit, dh_dw, J, d, cfg)


def wrench_rows(w: np.ndarray, J_w: np.ndarray, d_w: np.ndarray, cfg: BarrierConfig,
                arm_jacobians=None, joint_limits=None) -> list[Row]:
    """Rows (11)-(12) for both grippers; w, d_w: (12,), J_w: (12, 12)."""
    rows: list[Row] = []
    for g in range(2):
        sl_f, sl_m = slice(6 * g, 6 * g + 3), slice(6 * g + 3, 6 * g + 6)
        rows += _norm_row(f"|m{g + 1}|", "moment", w[sl_m], sl_m, cfg.m_max, J_w, d_w, cfg)
        rows += _norm_row(f"|f{g + 1}|", "force", w[sl_f], sl_f, cfg.f_max, J_w, d_w, cfg)
        for i, axis in enumerate("xyz"):
            e = np.zeros(12)
            e[6 * g + 3 + i] = 1.0
            rows += _rows(f"m{g + 1}{axis}", "moment", w[6 * g + 3 + i], cfg.m_max, e, J_w, d_w, cfg)
            e = np.zeros(12)
            e[6 * g + i] = 1.0
            rows += _rows(f"f{g + 1}{axis}", "force", w[6 * g + i], cfg.f_max, e, J_w, d_w, cfg)
        if cfg.joint and arm_jacobians is not None:
            # tau = J_r^T w; the term dJ_r^T/dt w of its rate is omitted (slow arm motion)
            Jr = arm_jacobians[g]
            tau = Jr.T @ w[6 * g:6 * g + 6]
            lim = cfg.joint_scale * np.asarray(joint_limits, float)
            for j in range(6):
                dtau_dw = np.zeros(12)
                dtau_dw[6 * g:6 * g + 6] = Jr[:, j]
                rows += _rows(f"tau{g + 1}.{j + 1}", "joint", tau[j], lim[j], dtau_dw, J_w, d_w, cfg)
    return rows
