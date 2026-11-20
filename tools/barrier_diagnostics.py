"""Diagnostics of the load barriers along a run: the true drift of the loads at fixed grippers and the error
of the predicted barrier rates (barriers of Sec. IV-D, Assumption 2(i); the errors are reported in Sec. VI).

    python tools/barrier_diagnostics.py fold_petg                 # FORM phase, seed 0
    python tools/barrier_diagnostics.py arc_pvc --seed 2 --jacobian 5

At every control step, before the plant step, a copy of the plant is stepped with the grippers at rest. For
each norm barrier h = 1 - |w| / limit (11), on the true (noise-free) wrenches, this gives

    drift      rate of h at fixed grippers (softening, relaxation, redistribution of the loads)  [limit / s]
    realized   rate of h over the control step that is applied
    predicted  p_h(u) of (12) with the estimates of the controller
    residual   predicted - eps_J |predicted| - realized: the absolute error r_h of Assumption 2(i), which the
               margin absorbs while r_h <= alpha eps_h

With --jacobian N, the true wrench Jacobian is also computed every N steps by central differences of the plant
(24 more plant steps), and the relative errors of the estimate and of the temperature-dependent prior J_0(t)
are reported.
"""
import argparse
import copy
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermoshape import Simulation  # noqa: E402
from thermoshape.robots import twist_step  # noqa: E402

BARRIERS = (("|m1|", slice(3, 6), "m"), ("|m2|", slice(9, 12), "m"), ("|f1|", slice(0, 3), "f"), ("|f2|", slice(6, 9), "f"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("key", nargs="?", default="fold_petg")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase", default="form", help="last phase that is analysed (form, hold, cool)")
    parser.add_argument("--jacobian", type=int, default=0, help="true wrench Jacobian every N steps (0: off)")
    args = parser.parse_args()

    sim = Simulation(args.key, seed=args.seed)
    servo, plant, dt = sim.servo, sim.plant, sim.cfg.dt
    bc = servo.cfg.barrier
    limits = {"m": sim.s.m_max, "f": sim.s.f_max}
    plant_step = type(plant).step
    rows, jac = [], []

    def step(dt_, nozzle, gun_on, poses):
        prev = [gr["pose"].copy() for gr in plant.shell.grasps]
        w = plant.wrenches()
        rest = copy.deepcopy(plant)
        plant_step(rest, dt_, nozzle, gun_on, prev)
        w_rest = rest.wrenches()
        if args.jacobian and sim.k % args.jacobian == 0 and sim.cmd is not None:
            J = np.zeros((12, 12))
            for j in range(12):
                du = np.zeros(12)
                du[j] = 1e-4
                dp = servo.unscale(du)
                ws = []
                for sign in (1.0, -1.0):
                    moved = copy.deepcopy(plant)
                    plant_step(moved, dt_, nozzle, gun_on,
                               [twist_step(prev[g], sign * dp[6 * g:6 * g + 6], 1.0) for g in range(2)])
                    ws.append(moved.wrenches())
                J[:, j] = (ws[0] - ws[1]) / 2e-4
            n = np.linalg.norm(J)
            jac.append((np.linalg.norm(servo.J_w - J) / n, np.linalg.norm(servo.est.prior[servo.n_s:] - J) / n))
        plant_step(plant, dt_, nozzle, gun_on, poses)
        w_next = plant.wrenches()
        if sim.cmd is None:
            return
        for name, sl, kind in BARRIERS:
            lim = limits[kind]
            n, n_meas = np.linalg.norm(w[sl]), np.linalg.norm(servo.w[sl])
            if n_meas < 0.05 * lim:
                continue
            g = -servo.w[sl] / n_meas                                      # gradient used by the controller
            pred = (g @ (servo.J_w[sl] @ sim.cmd.u_scaled) + min(0.0, g @ servo.d_w[sl])) / lim
            rows.append((sim.t, 1.0 - n / lim, -(np.linalg.norm(w_rest[sl]) - n) / dt_ / lim,
                         -(np.linalg.norm(w_next[sl]) - n) / dt_ / lim, pred))

    plant.step = step
    last = ("form", "hold", "cool").index(args.phase)
    while not sim.done and ("form", "hold", "cool", "released").index(sim.phase) <= last:
        sim.step()
    R = np.array(rows)
    t, h, drift, real, pred = R.T
    resid = pred - bc.eps_J * np.abs(pred) - real
    near = h <= 2.0 * bc.eps
    print(f"{args.key} (seed {args.seed}), {len(R)} barrier samples up to t = {sim.t:.1f} s, limits per second")
    print(f"  drift at fixed grippers: most adverse {drift.min():.3f} at t = {t[np.argmin(drift)]:.1f} s "
          f"(h = {h[np.argmin(drift)]:.2f}); 1st percentile {np.percentile(drift, 1):.3f}")
    print(f"  prediction error near the margin (h <= {2 * bc.eps:.2f}, {int(near.sum())} samples): "
          f"RMS {np.sqrt(np.mean((real - pred)[near] ** 2)):.3f}; residual r of Ass. 2(i): "
          f"95th percentile {np.percentile(resid[near], 95):.3f}, max {resid[near].max():.3f} "
          f"(alpha eps_h = {bc.alpha * bc.eps:.3f}); share with r <= alpha eps_h: "
          f"{100 * np.mean(resid[near] <= bc.alpha * bc.eps):.1f} %")
    print(f"  smallest barrier value: {h.min():.3f} (0: at the limit, {bc.eps:.2f}: at the margin)")
    if jac:
        e, p = np.array(jac).T
        print(f"  relative error of the wrench Jacobian: estimate median {np.median(e):.2f}, max {e.max():.2f}; "
              f"prior median {np.median(p):.2f}, max {p.max():.2f}")


if __name__ == "__main__":
    main()
