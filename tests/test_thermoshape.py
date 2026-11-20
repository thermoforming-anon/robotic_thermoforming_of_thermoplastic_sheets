"""Checks of the plant (supplementary material S2), the controller pieces (Sec. IV), and short closed loops.

    python -m unittest discover tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from thermoshape import Simulation, SimConfig  # noqa: E402
from thermoshape.barriers import BarrierConfig, wrench_rows  # noqa: E402
from thermoshape.demand import DemandConfig, StrainDemand  # noqa: E402
from thermoshape.estimation import EstimatorConfig, SecantEstimator  # noqa: E402
from thermoshape.geometry import apply, dihedral, dihedral_and_gradient, exp_so3, pose, procrustes  # noqa: E402
from thermoshape.materials import material  # noqa: E402
from thermoshape.mesh import rectangle  # noqa: E402
from thermoshape.qp import solve_qp  # noqa: E402
from thermoshape.robots import twist_step  # noqa: E402
from thermoshape.shell import Shell, _bending, _membrane  # noqa: E402
from thermoshape.targets import developable, fold_profile  # noqa: E402

RNG = np.random.default_rng(0)
MESH = rectangle(0.28, 0.06, 0.006)
PETG = material("PETG")


def bent_state(mesh, amp=0.03, noise=0.001):
    x = np.column_stack([mesh.X, np.zeros(mesh.n)])
    x[:, 2] = amp * np.sin(np.pi * mesh.X[:, 0] / np.ptp(mesh.X[:, 0])) + noise * RNG.standard_normal(mesh.n)
    return x


class Geometry(unittest.TestCase):
    def test_dihedral_gradient(self):
        x = bent_state(MESH)
        theta, grad = dihedral_and_gradient(x, MESH.hinges)
        d = RNG.standard_normal(x.shape)
        eps = 1e-7
        fd = (dihedral(x + eps * d, MESH.hinges) - dihedral(x - eps * d, MESH.hinges)) / (2 * eps)
        an = np.einsum("hvk,hvk->h", grad, d[MESH.hinges])
        self.assertLess(np.max(np.abs(fd - an)), 1e-5)

    def test_procrustes_recovers_rigid_motion(self):
        X = RNG.standard_normal((40, 3))
        T = pose(exp_so3(np.array([0.3, -0.2, 0.5])), np.array([0.1, -0.4, 0.2]))
        T_est, d = procrustes(X, apply(T, X))
        self.assertLess(np.abs(T_est - T).max(), 1e-10)
        self.assertLess(d, 1e-10)


class ShellModel(unittest.TestCase):
    def setUp(self):
        self.sh = Shell(MESH, PETG, 0.003, gravity=False)
        T = np.full(MESH.n, 23.0)
        self.sh.update_material(T, 0 * T)

    def test_energy_gradients(self):
        sh, x = self.sh, bent_state(MESH)
        Binv, lnd = sh._rest_metric()
        for fn in (lambda y, m: _membrane(y, MESH.F, Binv, lnd, sh.A0h, sh.mu, sh.lam, m),
                   lambda y, m: _bending(y, MESH.hinges, sh.theta_bar + 0.05, sh.k_hinge, m)):
            d = RNG.standard_normal(x.shape)
            g = fn(x, 2)[1]
            fd = (fn(x + 1e-7 * d, 0)[0] - fn(x - 1e-7 * d, 0)[0]) / 2e-7
            self.assertLess(abs(fd - np.sum(g * d)) / abs(fd), 1e-5)

    def test_membrane_hessian_in_tension(self):
        sh = self.sh
        x = np.column_stack([MESH.X * [1.02, 1.01], np.zeros(MESH.n)])
        Binv, lnd = sh._rest_metric()
        _, _, H = _membrane(x, MESH.F, Binv, lnd, sh.A0h, sh.mu, sh.lam, 2)
        A = sh._matrix(H, np.zeros((len(MESH.hinges), 12, 12)), np.zeros((MESH.n, 3)))
        d = RNG.standard_normal(x.shape)
        gp = _membrane(x + 1e-8 * d, MESH.F, Binv, lnd, sh.A0h, sh.mu, sh.lam, 0)[1]
        gm = _membrane(x - 1e-8 * d, MESH.F, Binv, lnd, sh.A0h, sh.mu, sh.lam, 0)[1]
        fd = ((gp - gm) / 2e-8).ravel()
        self.assertLess(np.linalg.norm(fd - A @ d.ravel()) / np.linalg.norm(fd), 1e-6)

    def test_clamped_strip_follows_beam_theory(self):
        """Rotating one clamp by phi: moment close to 4 EI phi / L in series with the pads."""
        sh = self.sh
        left = np.flatnonzero(MESH.X[:, 0] < 0.04 - 1e-9)
        right = np.flatnonzero(MESH.X[:, 0] > 0.24 + 1e-9)
        cl, cr = np.r_[MESH.X[left].mean(0), 0.0], np.r_[MESH.X[right].mean(0), 0.0]
        k_pad = 1e6
        sh.attach(left, pose(np.eye(3), cl), k_pad)
        g2 = sh.attach(right, pose(np.eye(3), cr), k_pad)
        phi = 0.01
        sh.grasps[g2]["pose"] = pose(exp_so3(np.array([0.0, -phi, 0.0])), cr)
        sh.equilibrium()
        m = abs(sh.wrench(g2)[4])
        EI = PETG.modulus(23.0) * 0.06 * 0.003 ** 3 / 12.0
        L = 0.20
        k_pad_rot = k_pad / len(right) * np.sum((MESH.X[right, 0] - cl[0] * 0 - MESH.X[right, 0].mean()) ** 2)
        # beam with elastically restrained ends (rotational springs k_pad_rot at both clamps)
        c = EI / L
        theta_L = -2 * c / (k_pad_rot + 4 * c)
        k_end = c * (4 + 2 * theta_L)
        expected = k_end * k_pad_rot / (k_pad_rot + k_end) * phi
        self.assertLess(abs(m - expected) / expected, 0.15)

    def test_setting_freezes_the_wrench(self):
        """Cooling at fixed grippers keeps the moment (setting rule of (S2.3)); heating releases part of it."""
        sh = Shell(MESH, PETG, 0.003, gravity=False)
        T = np.full(MESH.n, 115.0)
        sh.update_material(T, 0 * T)
        left = np.flatnonzero(MESH.X[:, 0] < 0.04 - 1e-9)
        right = np.flatnonzero(MESH.X[:, 0] > 0.24 + 1e-9)
        cl, cr = np.r_[MESH.X[left].mean(0), 0.0], np.r_[MESH.X[right].mean(0), 0.0]
        sh.attach(left, pose(np.eye(3), cl), 2e5)
        g2 = sh.attach(right, pose(np.eye(3), cr), 2e5)
        sh.grasps[g2]["pose"] = pose(exp_so3(np.array([0.0, -0.3, 0.0])), cr)
        sh.equilibrium()
        m_hot = sh.wrench(g2)[3:].copy()
        for Tk in np.linspace(110.0, 23.0, 12):
            T[:] = Tk
            sh.update_material(T, 0 * T)
            sh.equilibrium()
        self.assertLess(np.linalg.norm(sh.wrench(g2)[3:] - m_hot), 0.02 * np.linalg.norm(m_hot) + 1e-6)


class Demand(unittest.TestCase):
    def test_zero_at_target_and_localized(self):
        Y = developable(MESH.X, [0.14, 0.03], [1.0, 0.0], fold_profile([(0.0, np.pi / 2, 0.03)]))
        D = StrainDemand(MESH, 0.003, Y, DemandConfig())
        self.assertLess(np.max(D(Y)), 1e-9)
        flat = np.column_stack([MESH.X, np.zeros(MESH.n)])
        eps = D(flat)
        band = np.abs(MESH.X[:, 0] - 0.14) < 0.01
        far = np.abs(MESH.X[:, 0] - 0.14) > 0.05
        self.assertGreater(eps[band].mean(), 0.05)              # ~ kappa h / 2 = 7.8 %
        self.assertLess(eps[far].max(), 0.01)

    def test_rigid_motion_invariance(self):
        Y = developable(MESH.X, [0.14, 0.03], [1.0, 0.0], fold_profile([(0.0, np.pi / 3, 0.03)]))
        D = StrainDemand(MESH, 0.003, Y, DemandConfig())
        x = bent_state(MESH, noise=0.0)
        T = pose(exp_so3(np.array([0.4, 0.1, -0.7])), np.array([0.2, 0.1, 0.5]))
        self.assertLess(np.max(np.abs(D(x) - D(apply(T, x)))), 1e-9)


class HeatingAndCooling(unittest.TestCase):
    def test_cooling_schedules_respect_the_rate_bound(self):
        """(S1.3) keeps the rate bound: T_c changes at most at max(rho_1, rho_c), and the ramp ends below T_g."""
        from thermoshape.demand import CoolingConfig, CoolingSchedule
        for schedule in ("natural", "equalize", "ramp"):
            cfg = CoolingConfig(schedule=schedule)
            sch = CoolingSchedule(cfg, T_form=115.0, T_g=80.0)
            t = np.arange(0.0, 600.0, 0.2)
            Tc = [sch.core(tt) for tt in t]
            on = np.array([v is not None for v in Tc])
            if schedule == "natural":
                self.assertFalse(on.any())
                continue
            vals = np.array([v for v in Tc if v is not None])
            self.assertLessEqual(np.max(np.abs(np.diff(vals))) / 0.2, max(cfg.rate_fast, cfg.rate_slow) + 1e-9)
            self.assertTrue(np.all(on[:np.argmin(on)]))                 # on, then off for good
            if schedule == "ramp":
                self.assertAlmostEqual(vals[-1], 80.0 - cfg.below, delta=0.1)

    def test_formed_region_does_not_shrink_while_forming(self):
        """The target holds the union of the forming regions: a region whose demand is met stays hot."""
        from thermoshape.demand import HeatingTarget
        cfg = DemandConfig()
        ht = HeatingTarget(MESH, cfg, 23.0, 115.0, np.zeros(MESH.n, bool))
        eps = np.where(np.abs(MESH.X[:, 0] - 0.14) < 0.015, 0.06, 0.0)
        for _ in range(60):
            ht.update(eps, 0.2, "form")
        hot = ht.T_star > 100.0
        for _ in range(60):                                             # the demand is met
            ht.update(np.zeros(MESH.n), 0.2, "form")
        self.assertTrue(np.all(ht.T_star[hot] > 100.0))
        self.assertFalse(ht.forming.any())                              # Omega_F is empty, Omega_FD is not

    def test_cooling_recorder_quasi_steady_estimates(self):
        """A uniform linear cooling at 0.4 C/s gives dT_sym = rho c |dT/dt| h^2 / (8 kappa) at vitrification."""
        from thermoshape.quality import CoolingRecorder
        rec = CoolingRecorder(MESH.n, PETG, 0.003)
        T = np.full(MESH.n, 110.0)
        for k in range(550):                                            # 110 C down to 66 C
            rec.update(0.2 * k, 0.2, T, np.zeros(MESH.n))
            T = T - 0.4 * 0.2
        m = rec.metrics(np.ones(MESH.n, bool))
        expected = PETG.rho * PETG.c * 0.4 * 0.003 ** 2 / (8.0 * PETG.kappa)
        self.assertAlmostEqual(m["rate_vit_Cps"], 0.4, delta=0.02)
        self.assertAlmostEqual(m["dT_sym_C"], expected, delta=0.05 * expected)
        self.assertLess(m["dT_asym_C"], 1e-9)


class RobotVisuals(unittest.TestCase):
    def test_urdf_tool0_is_the_dh_flange(self):
        """The visual meshes are posed by the URDF chain; its tool0 must coincide with DH frame 6."""
        from thermoshape.meshes import ur10_frames
        from thermoshape.robots import UR10
        arm = UR10("t", np.eye(4), np.eye(4))
        for _ in range(10):
            q = RNG.uniform(-np.pi, np.pi, 6)
            self.assertLess(np.abs(arm.frames(q)[6] - ur10_frames(np.eye(4), q)["tool0"]).max(), 1e-9)

    def test_gripper_closes_on_the_sheet(self):
        from thermoshape.meshes import Robotiq2F85
        th = Robotiq2F85.theta_for_gap(0.003)
        self.assertTrue(0.6 < th < 0.8)
        self.assertAlmostEqual(Robotiq2F85.tcp_length(0.003), 0.155, delta=0.005)

    def test_placed_arms_are_collision_free(self):
        sim = Simulation("fold_petg")
        for arm in (*sim.arms, sim.gun):
            self.assertGreaterEqual(arm.clearance, 0.02)
        self.assertGreater(sim.clearance, 0.015)


class QPAndEstimator(unittest.TestCase):
    def test_qp(self):
        H, g = np.diag([2.0, 1.0]), np.array([-2.0, -1.0])           # unconstrained optimum (1, 1)
        A, b = np.array([[-1.0, -1.0]]), np.array([-1.0])              # x1 + x2 <= 1
        x = solve_qp(H, g, A, b)
        self.assertAlmostEqual(x.sum(), 1.0, places=8)
        self.assertLess(np.abs(x - np.array([2 / 3, 1 / 3])).max(), 1e-8)       # KKT: nu = 2/3
        self.assertIsNone(solve_qp(H, g, np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([1.0, -0.5])))

    def test_secant_recovers_map_and_drift(self):
        J_true = RNG.standard_normal((6, 3))
        d_true = np.array([0.01, -0.02, 0.0, 0.005, 0.0, 0.01])
        cfg = EstimatorConfig(gain=0.8, leak=0.0, drift_leak=0.0, window=1, min_motion=1e-3, standstill=1e-4)
        est = SecantEstimator(np.zeros((6, 3)), cfg, dt=1.0)
        y, q = np.zeros(6), np.zeros(3)
        est.update(y, q)
        for k in range(400):
            dq = 0.01 * RNG.standard_normal(3) if k % 4 else np.zeros(3)   # motion and standstill windows
            q = q + dq
            y = y + J_true @ dq + d_true
            est.update(y, q)
        self.assertLess(np.abs(est.d - d_true).max(), 1e-3)
        self.assertLess(np.abs(est.J - J_true).max(), 0.05)


    def test_estimate_inherits_the_change_of_the_prior(self):
        """(8.4): J <- J_0(t) + (1 - ell)(J - J_0(t - dt)); a moving prior is followed without lag."""
        cfg = EstimatorConfig(leak=0.1)
        J0 = RNG.standard_normal((6, 3))
        est = SecantEstimator(J0, cfg, dt=0.2)
        est.J += 0.5                                                   # a learned correction
        J1 = 3.0 * J0
        est.set_prior(J1)
        self.assertLess(np.abs(est.J - (J1 + 0.5)).max(), 1e-12)
        est.update(np.zeros(6), np.zeros(3))                           # no secant pair yet: only the leak
        self.assertLess(np.abs(est.J - (J1 + 0.9 * 0.5)).max(), 1e-12)

    def test_wrench_drift_is_the_unexplained_wrench_rate(self):
        """(8.2): with the true J_w, the drift of the wrenches is recovered while the grippers move slowly;
        on a fast window, the residual is not attributed to a drift."""
        J_true = RNG.standard_normal((12, 12))
        d_true = RNG.standard_normal(12)
        cfg = EstimatorConfig(drift_window=2)
        est = SecantEstimator(J_true, cfg, dt=0.2, n_s=0)
        w, q = np.zeros(12), np.zeros(12)
        for _ in range(4):
            est.update_wrench_drift(w, q)
            dq = 1e-4 * RNG.standard_normal(12)                        # |d_d q| < delta_q
            q, w = q + dq, w + J_true @ dq + 0.2 * d_true
        est.update_wrench_drift(w, q)
        self.assertLess(np.abs(est.d - d_true).max(), 1e-9)
        dq = 0.01 * RNG.standard_normal(12)                            # |d_d q| > delta_q
        est.update_wrench_drift(w + 1.3 * J_true @ dq, q + dq)
        self.assertEqual(float(np.abs(est.d).max()), 0.0)

    def test_barrier_rows_are_the_robust_condition(self):
        """(12): the two rows of a barrier hold iff p - eps_J |p| >= -alpha (h - eps_h hbar), with
        p = grad . u + min(0, grad_w h . d_w); a drift that unloads the barrier is not used."""
        cfg = BarrierConfig(m_max=1.0, f_max=40.0)
        for _ in range(50):
            w = np.r_[10.0 * RNG.standard_normal(3), 0.5 * RNG.standard_normal(3),
                      10.0 * RNG.standard_normal(3), 0.5 * RNG.standard_normal(3)]
            J = RNG.standard_normal((12, 12))
            d = RNG.standard_normal(12)
            u = 0.3 * RNG.standard_normal(12)
            rows = {r.name: r for r in wrench_rows(w, J, d, cfg)}
            m = w[3:6]
            g = np.zeros(12)
            g[3:6] = -m / np.linalg.norm(m)
            h = cfg.m_max - np.linalg.norm(m)
            pred = g @ J @ u + min(0.0, g @ d)
            expected = pred - cfg.eps_J * abs(pred) >= -cfg.alpha * (h - cfg.eps * cfg.m_max)
            both = all(rows[f"|m1|{tag}"].grad @ u >= rows[f"|m1|{tag}"].rhs for tag in "<>")
            self.assertEqual(bool(expected), both)
        # at rest and inside the safe set, the rows hold for any drift estimate that unloads the barriers
        w = np.r_[20.0, 0.0, 0.0, 0.5, 0.0, 0.0, -20.0, 0.0, 0.0, -0.5, 0.0, 0.0]
        rows = wrench_rows(w, RNG.standard_normal((12, 12)), -0.1 * w, cfg)
        self.assertTrue(all(r.rhs <= 0.0 for r in rows))


class ClosedLoop(unittest.TestCase):
    def test_frame_prior_matches_the_plant_when_cold(self):
        sim = Simulation("fold_petg")
        plant = sim.plant
        J_s, _ = sim._priors(plant.x.copy(), np.full(sim.mesh.n, 23.0))
        poses = [a.tcp() for a in sim.arms]
        base = plant.shell.x.copy()
        f = sim.features
        Jt = np.zeros_like(J_s)
        for j in range(12):
            du = np.zeros(12)
            du[j] = 3e-4
            dp = sim.servo.unscale(du)
            cols = []
            for sgn in (1, -1):
                plant.shell.x = base.copy()
                for g in range(2):
                    plant.shell.grasps[g]["pose"] = twist_step(poses[g], sgn * dp[6 * g:6 * g + 6], 1.0)
                plant.shell.equilibrium()
                cols.append(plant.x[f].ravel())
            Jt[:, j] = (cols[0] - cols[1]) / 6e-4
        self.assertLess(np.linalg.norm(Jt - J_s) / np.linalg.norm(Jt), 0.15)

    def test_short_runs(self):
        for key in ("fold_petg", "fold_petg-noheat"):
            sim = Simulation(key)
            for _ in range(40):
                sim.step()
            L = sim.logs()
            self.assertTrue(np.all(np.isfinite(L["e_feat"])))
            self.assertLess(L["e_feat"][-1], L["e_feat"][0])           # the error decreases
            self.assertLessEqual(max(L["m1"].max(), L["m2"].max()), sim.s.m_max)     # the load limits hold
            self.assertLessEqual(max(L["f1"].max(), L["f2"].max()), sim.s.f_max)


if __name__ == "__main__":
    unittest.main()
