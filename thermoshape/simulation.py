"""Closed loop of the method (Fig. 2, Sec. IV) on the simulated cell.

Every control period (dt = 0.2 s), using only measurements:
  1. sensing: perceived mesh x_m, temperatures T_m, wrenches w_m,
  2. strain demand eps ((4), (S1.1)), forming region (5), and temperature target T* (6),
  3. EHCC (Sec. IV-B, (7)): focal point p, nozzle-to-surface distance d, nozzle pose; the
     heat-gun arm tracks it,
  4. secant updates (8), gain schedule (9), and CBF-QP (10)-(13): gripper twists u_g; the
     gripper arms track them,
  5. plant step (supplementary material S2): heat equation, stiffness and setting, equilibrium, flow.

Supervisor (Sec. IV, Fig. 4; switching conditions in supplementary material S1). The controller
is never stopped when the reference is reached:
  FORM      heat the cumulative forming region Omega_FD (selected by the strain demand) and servo
            the shape, until the feature error stays below `tol` for `hold` seconds (or the
            forming time limit is reached);
  HOLD      steady state at the reference for `t_hold` seconds: Omega_FD (latched) is held
            at T_f by EHCC and the shape controller keeps regulating the shape;
  COOL      the setpoint T_c(t) follows the cooling schedule (natural, ramp, or equalize: the
            transition hold of Sec. IV-A) while the shape controller holds the shape, its gain
            scheduled by the area fraction of Omega_FD that is still above T_g; it ends when
            Omega_FD is below T_g - end_margin;
  RELEASED  one gripper opens (springback) and the unloaded part is observed for `t_post` seconds
            while it cools to ambient.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .demand import CoolingConfig, CoolingSchedule, DemandConfig, HeatingTarget, StrainDemand, taubin
from .ehcc import EHCC, EHCCConfig
from .estimation import lrb_jacobian
from .priors import ThermoElasticFrame, compliance_distance, thermal_lrb_weights
from .geometry import apply, pose, procrustes
from .materials import material
from .perception import SensingConfig, Sensors
from .plant import Plant
from .robots import (UR10_TORQUE_LIMITS, arm_bodies, cloud_clearance, gripper_tool, heatgun_tool, mutual_clearance,
                     place_arm, self_clearance, twist_step)
from .scenarios import Scenario, get
from .servo import ServoConfig, ShapeServo
from .thermal import HeaterConfig

PHASES = ("form", "hold", "cool", "released")


@dataclass
class SimConfig:
    dt: float = 0.2
    z0: float = 0.35                 # height of the sheet [m]
    T_amb: float = 23.0
    arm_distance: float = 0.78       # base of the gripper arms from their TCP [m]
    gun_distance: float = 0.75       # base of the heat-gun arm from the sheet centre [m]
    gun_height: float = 0.30         # the heat-gun arm stands on a taller pedestal and works from above [m]
    features: int = 24
    feature_margin: float = 0.012    # features at least this far from a grasp [m]
    prior: str = "thermal"           # temperature-dependent frame priors (Sec. IV-C); "cold" or "lrb" for ablations
    lrb_kw: float = 3.0              # k_w of the thermal local-rigidity weights (priors.py)
    hold: float = 5.0                # [s] within tolerance: the reference is reached, FORM -> HOLD
    t_hold: float = 90.0             # [s] steady state at the reference (HOLD)
    t_post: float = 60.0             # [s] observation of the released part
    readiness: bool = True           # gain schedule (9), lambda(t) = lambda_0 (xi_min + (1 - xi_min) xi(t)):
    readiness_min: float = 0.2       # xi_min; xi (readiness) is the process-window area fraction of Omega_F
    drift_hold: bool = False         # compensate the estimated drift also once the target is reached (ablation)
    frame_every: float = 0.2         # stored frames for the animation while forming [s]
    frame_every_slow: float = 0.4    # ... and in the long phases (HOLD, COOL, RELEASED) [s]
    sensing: SensingConfig = field(default_factory=SensingConfig)
    ehcc: EHCCConfig = field(default_factory=EHCCConfig)
    demand: DemandConfig = field(default_factory=DemandConfig)
    cooling: CoolingConfig = field(default_factory=CoolingConfig)
    servo: ServoConfig = field(default_factory=ServoConfig)


SCALARS = ("t", "phase", "e_feat", "e_feat_meas", "e_proc", "e_mean", "e_std", "e_rms", "in_window", "T_core",
           "T_core_std", "T_core_min", "T_core_max", "T_core_star", "T_c", "soft", "T_max_roi", "T_max", "chi_max", "chi_area",
           "roi_area", "gate", "d", "d_lb", "E", "power", "m1", "m2", "f1", "f2", "h_min", "relaxed", "n_active",
           "est_residual", "joint_util1", "joint_util2", "speed", "omega", "px", "py", "iters", "readiness", "gain",
           "eps_max", "clearance")


class Simulation:
    def __init__(self, scenario: Scenario | str, cfg: SimConfig | None = None, seed: int | None = None):
        self.s = s = get(scenario) if isinstance(scenario, str) else scenario
        self.cfg = cfg = copy.deepcopy(cfg) if cfg is not None else SimConfig()
        if seed is not None:
            cfg.sensing.seed = seed
        for key, value in s.extra.items():                   # scenario-level overrides (ablations)
            target, name = cfg, key
            while "." in name:                                # e.g. "cooling.schedule", "servo.estimator.drift"
                head, name = name.split(".", 1)
                target = getattr(target, head)
            if not hasattr(target, name):
                raise KeyError(f"unknown SimConfig field '{key}'")
            setattr(target, name, value)
        if s.heat in ("off", "open_loop"):
            cfg.cooling.schedule = "natural"                  # no heat, or a hand-held gun switched off
        self.mat = mat = material(s.material)
        self.mesh = mesh = s.make_mesh()
        self.heater = HeaterConfig(P=s.heater_P, T_src=mat.T_src)
        self.plant = plant = Plant(mesh, mat, s.thickness, self.heater, cfg.T_amb, dt=cfg.dt)
        origin = np.array([0.0, 0.0, cfg.z0])
        plant.place(origin)
        # grasps and the TCP frames of the grippers: x_tcp = sheet normal, z_tcp = approach
        masks = s.grasps(mesh.X)
        self.grasp_nodes = [np.flatnonzero(m) for m in masks]
        approach = [np.r_[a / np.linalg.norm(a), 0.0] for a in s.approach(mesh.X)]
        poses = []
        for nodes, a in zip(self.grasp_nodes, approach):
            x_axis = np.array([0.0, 0.0, 1.0])
            R = np.column_stack([x_axis, np.cross(a, x_axis), a])
            poses.append(pose(R, plant.x[nodes].mean(axis=0)))
        plant.grasp(self.grasp_nodes, poses)
        plant.settle()
        # the three arms
        # the arms are placed one after the other, without self-collision and clear of the arms already
        # placed and of the sheet (the visual meshes are the collision geometry)
        self.arms = []
        for g in range(2):
            others = [arm_bodies(a, a.q, "gripper") for a in self.arms]
            self.arms.append(place_arm(f"gripper {g + 1}", poses[g], approach[g], cfg.arm_distance, gripper_tool(),
                                       others=others, cloud=plant.x))
        self.T_cmd = [P.copy() for P in poses]
        side = np.r_[np.asarray(s.gun_side, float), 0.0]
        side /= np.linalg.norm(side)
        centre = plant.x.mean(axis=0)
        nozzle0 = np.eye(4)
        nozzle0[:3, :3] = np.column_stack([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        nozzle0[:3, 3] = centre + np.array([0.0, 0.0, self.heater.d_max])
        self.gun_park = nozzle0.copy()
        self.gun = place_arm("heat gun", nozzle0, -side, cfg.gun_distance, heatgun_tool(), tool_kind="gun",
                             height=cfg.gun_height,
                             others=[arm_bodies(a, a.q, "gripper") for a in self.arms], cloud=plant.x)
        # ------------------------------------------------------------ controller side (measurements only)
        hidden = np.zeros(mesh.n, bool)
        hidden[np.concatenate(self.grasp_nodes)] = True
        self.sensors = Sensors(cfg.sensing, hidden)
        x0 = np.mean([self.sensors.depth(plant.x, self._hidden_fill()) for _ in range(10)], axis=0)
        self.Y = s.target(mesh.X)
        T_al, _ = procrustes(self.Y, x0)                      # align the target to the initial shape (Sec. IV-C)
        self.Y_al = apply(T_al, self.Y)
        D_grasp = np.column_stack([mesh.geodesic_from(n) for n in self.grasp_nodes])
        self.D_grasp = D_grasp
        allowed = D_grasp.min(axis=1) > cfg.feature_margin
        self.features = mesh.farthest_points(cfg.features, allowed)
        servo_cfg = cfg.servo
        servo_cfg.cbf = s.cbf
        servo_cfg.drift_ff = s.drift
        servo_cfg.estimator.drift = s.drift
        servo_cfg.adapt = s.adapt
        servo_cfg.barrier.m_max = s.m_max
        servo_cfg.barrier.f_max = s.f_max
        # temperature-dependent priors (Sec. IV-C): datasheet E(T), measured temperatures, perceived geometry
        self.frame = ThermoElasticFrame(mesh, mat, s.thickness, self.grasp_nodes, self.features,
                                        l_c=servo_cfg.estimator.l_c, grasp_stiffness=plant.pad_stiffness)
        T0 = np.full(mesh.n, cfg.T_amb)
        J_s0, J_w0 = self._priors(x0, T0)
        self.servo = ShapeServo(servo_cfg, self.Y_al[self.features].ravel(), J_s0, J_w0, cfg.dt)
        self.demand = StrainDemand(mesh, s.thickness, self.Y, cfg.demand)
        excluded = D_grasp.min(axis=1) < cfg.demand.grasp_margin
        self.heating = HeatingTarget(mesh, cfg.demand, cfg.T_amb, mat.T_form, excluded)
        self.schedule = CoolingSchedule(cfg.cooling, mat.T_form, mat.T_g)
        ehcc_cfg = cfg.ehcc
        lo, hi = mesh.bbox
        p0 = lo + np.array([0.37, 0.45]) * (hi - lo)
        self.ehcc = EHCC(mesh, ehcc_cfg, cfg.dt, self.heater.d_min, self.heater.d_max, p0)
        self.ehcc.grip_axis = (poses[1][:3, 3] - poses[0][:3, 3])[:2]
        self.x_dem = x0.copy()
        # ------------------------------------------------------------ state and logs
        self.t, self.k, self.phase = 0.0, 0, "form"
        self.hold_time = 0.0
        self.t_reached = None                                 # FORM -> HOLD (reference reached)
        self.t_cool = None                                    # HOLD (or FORM) -> COOL
        self.t_release = None
        self.done = False
        self.log = {key: [] for key in SCALARS}
        self.u_log, self.qdot_log, self.tau_log, self.frames = [], [], [], []
        self.nozzle = self.gun.tcp()
        self.focal = centre
        self.cmd = None
        self.readiness = 0.0
        self.gain = 0.0
        self.T_c = cfg.T_amb
        self.gun_on = False
        self.qdot = np.zeros((3, 6))
        self.clearance = self._clearance()
        self.results = {}
        self.wall = 0.0

    # ---------------------------------------------------------------- helpers
    def _hidden_fill(self) -> np.ndarray:
        fill = self.plant.x.copy()
        for g, nodes in enumerate(self.grasp_nodes):
            fill[nodes] = self.plant.shell.anchors(g)
        return fill

    def _centres(self) -> np.ndarray:
        return np.array([arm.tcp()[:3, 3] for arm in self.arms])

    def _priors(self, x_m: np.ndarray, T_m: np.ndarray):
        """Priors J_0(t) of (8.4): the thermo-elastic frame (S1.4)-(S1.5) at the measured temperatures and
        the perceived shape. cfg.prior: "thermal" (default), "cold" (frame at T_amb: temperature-independent
        priors, Table III), or "lrb" (thermal local-rigidity weights for J_s, frame for J_w)."""
        mode = self.cfg.prior
        T = np.full_like(T_m, self.cfg.T_amb) if mode == "cold" else T_m
        poses = [arm.tcp() for arm in self.arms]
        J_s, J_w = self.frame.priors(T, x_m, poses)
        if mode == "lrb":
            C = compliance_distance(self.mesh, self.mat.modulus(T), self.grasp_nodes)
            w = thermal_lrb_weights(C[self.features], self.cfg.lrb_kw)
            J_s = lrb_jacobian(x_m[self.features], self._centres(), w, self.cfg.servo.estimator.l_c)
        return J_s, J_w

    def _clearance(self) -> float:
        """Smallest distance between the arms, within each arm, and between the arms and the sheet [m]
        (a diagnostic of the rendering geometry; the controller does not use it)."""
        bodies = [arm_bodies(a, a.q, "gripper", 0.012) for a in self.arms] + [arm_bodies(self.gun, self.gun.q, "gun", 0.012)]
        c = min(self_clearance(B) for B in bodies)
        for i in range(3):
            for j in range(i + 1, 3):
                c = min(c, mutual_clearance(bodies[i], bodies[j]))
        x = self.plant.x
        c = min(c, cloud_clearance(bodies[0], x), cloud_clearance(bodies[1], x), cloud_clearance(bodies[2], x, skip=()))
        return float(c)

    def _core(self) -> np.ndarray:
        """Region of the process-window area fraction xi of (9) (`readiness`): Omega_F, where the sheet still
        has to bend, while forming; the cumulative forming region Omega_FD afterwards."""
        return self.heating.forming if self.phase == "form" else self.heating.formed

    def _heated(self) -> np.ndarray:
        """Region whose temperature is logged: Omega_FD (held at the setpoint T_c), once it exists."""
        return self.heating.formed if self.heating.formed.any() else self.heating.forming

    # ---------------------------------------------------------------- one control step
    def step(self) -> None:
        cfg, s, mesh, plant, mat = self.cfg, self.s, self.mesh, self.plant, self.mat
        dt = cfg.dt
        # 1. sensing
        x_m = self.sensors.depth(plant.x, self._hidden_fill())
        T_m = self.sensors.thermal(plant.T, cfg.T_amb)
        w_m = self.sensors.ft(plant.wrenches())
        # 2. strain demand and temperature target (6), with the setpoint T_c of the current phase
        a = 1.0 - np.exp(-dt / cfg.demand.tau_x)
        self.x_dem += a * (x_m - self.x_dem)
        eps = self.demand(self.x_dem)
        if self.phase == "form":
            if s.heat == "uniform":
                eps = np.where(self.heating.excluded, 0.0, 1.0)
            T_star = self.heating.update(eps, dt, "form")
            self.gun_on = s.heat != "off"
        elif self.phase == "hold":
            T_star = self.heating.update(eps, dt, "latched", mat.T_form)
            self.gun_on = s.heat != "off"
        elif self.phase == "cool":
            T_c = self.schedule.core(self.t - self.t_cool)
            T_star = self.heating.update(eps, dt, "latched" if T_c is not None else "off", T_c)
            self.gun_on = s.heat != "off" and T_c is not None
        else:
            T_star = self.heating.update(eps, dt, "off")
            self.gun_on = False
        self.T_c = self.heating.T_c
        roi = self.heating.roi
        # 3. EHCC on the smoothed perceived surface, and the heat-gun arm
        x_pose = taubin(x_m, self.demand.S, 4)
        xs, n, d = self.ehcc.step(T_m, T_star, roi, x_pose, open_loop=(s.heat == "open_loop" and self.phase != "cool"))
        # with the source off (after the cooling schedule, released, or no heat), the heat-gun arm parks above
        # the sheet instead of following a focal point that no longer heats
        target = self.ehcc.gun_pose(xs, n, d) if self.gun_on else self.gun_park
        self.qdot[2] = self.gun.track(np.zeros(6), target, dt, gain=4.0, qdot_max=2.0)
        self.nozzle = self.gun.tcp()
        self.focal = xs
        # 4. shape controller: secant updates (8) with the priors at the current geometry, then the CBF-QP (13)
        s_meas = x_m[self.features].ravel()
        J_s_prior, J_w_prior = self._priors(x_m, T_m)
        self.servo.observe(s_meas, w_m, J_s_prior, J_w_prior)
        arm_J = [arm.jacobian() for arm in self.arms]
        core = self._core()
        if self.phase == "released":
            u_s = np.zeros(12)
            cmd = None
            self.gain = 0.0
        else:
            A_c = mesh.node_area[core] if core.any() else None
            if self.phase in ("form", "hold"):
                # readiness: the process-window area fraction xi of (9), on Omega_F (FORM) or Omega_FD (HOLD)
                if A_c is not None and s.heat != "off":
                    inside = (T_m[core] >= mat.T_lo) & (T_m[core] <= mat.T_hi)
                    self.readiness = float(np.sum(A_c[inside]) / np.sum(A_c))
                else:
                    self.readiness = 1.0 if s.heat == "off" else 0.0
            else:
                # while cooling: area fraction of Omega_FD that is still above T_g (still formable, Sec. IV-C)
                self.readiness = float(np.sum(A_c[T_m[core] >= mat.T_g]) / np.sum(A_c)) if A_c is not None else 0.0
            ready = cfg.readiness_min + (1.0 - cfg.readiness_min) * self.readiness
            self.gain = cfg.servo.gain * (ready if cfg.readiness else 1.0)
            # the estimated drift of the shape is compensated while forming; once the target is reached, the
            # error feedback alone holds the shape (the estimate is then mostly noise and slow setting)
            cmd = self.servo.command(arm_J, UR10_TORQUE_LIMITS, self.gain, feedforward=self.phase == "form" or cfg.drift_hold)
            u_s = cmd.u_scaled
        self.cmd = cmd
        u = self.servo.unscale(u_s)
        poses = []
        for g, arm in enumerate(self.arms):
            ug = u[6 * g:6 * g + 6]
            if self.phase == "released" and not plant.shell.grasps[g]["active"]:
                self.qdot[g] = 0.0
            else:
                self.qdot[g] = arm.track(ug, self.T_cmd[g], dt)      # feedforward twist + feedback on the reference
            self.T_cmd[g] = twist_step(self.T_cmd[g], ug, dt)
            poses.append(arm.tcp())
        self.servo.applied(u_s)
        # 5. plant
        plant.step(dt, self.nozzle, self.gun_on, poses)
        self.t += dt
        self.k += 1
        self._record(cmd, T_star, roi, u, u_s, eps)
        self._supervise(T_m)

    # ---------------------------------------------------------------- supervisor
    def _supervise(self, T_m: np.ndarray) -> None:
        cfg, s = self.cfg, self.s
        if self.phase == "form":
            err = self.log["e_feat_meas"][-1]
            self.hold_time = self.hold_time + cfg.dt if err < s.tol else 0.0
            if self.hold_time >= cfg.hold:
                self.phase, self.t_reached = "hold", self.t
            elif self.t >= s.t_form:                           # forming time limit, reference not reached
                self._start_cooling()
        elif self.phase == "hold":
            if self.t - self.t_reached >= cfg.t_hold:
                self._start_cooling()
        elif self.phase == "cool":
            formed = self.heating.formed if self.heating.formed.any() else np.ones(self.mesh.n, bool)
            heat_off = self.schedule.core(self.t - self.t_cool) is None
            cold = float(np.max(T_m[formed])) < self.mat.T_g - cfg.cooling.end_margin
            if (heat_off and cold) or self.t - self.t_cool >= s.t_set:
                self.release()
        elif self.phase == "released":
            if self.t - self.t_release >= cfg.t_post:
                self.done = True

    def _start_cooling(self) -> None:
        self.phase, self.t_cool = "cool", self.t

    def release(self) -> None:
        self.frames.append(self._frame("cool"))
        x_rel = self.plant.release(gripper=1)
        self.phase, self.t_release = "released", self.t
        _, d = procrustes(x_rel, self.Y)
        _, d_held = procrustes(self.frames[-1]["x"].astype(float), self.Y)
        # permanent set: rest curvature of the hinges, mapped to the nodes as the bending demand (S1.1)
        set_map = self.demand.c_d * (self.demand.Mh @ np.abs(self.plant.shell.theta_bar))
        self.results.update({
            "t_release": self.t,
            "e_released": d / np.sqrt(self.mesh.n),
            "e_held": d_held / np.sqrt(self.mesh.n),
            "x_released": x_rel,
            "set_map": set_map,
        })
        self.frames.append(self._frame("released"))

    # ---------------------------------------------------------------- logging
    def _record(self, cmd, T_star, roi, u, u_s, eps) -> None:
        plant, mesh, mat, L = self.plant, self.mesh, self.mat, self.log
        A = mesh.node_area
        x, T = plant.x, plant.T
        feat_true = x[self.features].ravel()
        e_feat = np.sqrt(np.mean(np.sum((self.servo.s_star - feat_true).reshape(-1, 3) ** 2, axis=1)))
        e_meas = np.sqrt(np.mean(np.sum((self.servo.s_star - self.servo.s_f).reshape(-1, 3) ** 2, axis=1)))
        _, d_proc = procrustes(x, self.Y)
        e = (T_star - T)
        if self.k % 25 == 0:                                  # every 5 s
            self.clearance = self._clearance()
        core = self._heated()
        w = plant.wrenches()
        arms_util, tau_util = [], []
        for g, arm in enumerate(self.arms):
            r = np.abs(arm.joint_torques(w[6 * g:6 * g + 6])) / UR10_TORQUE_LIMITS
            tau_util.append(r)
            arms_util.append(float(np.max(r)))
        n_active = 0
        if cmd is not None and cmd.rows:
            for r in cmd.rows:
                slack = float(r.grad @ u_s - r.rhs)
                if slack < 1e-3 * (np.linalg.norm(r.grad) * self.cfg.servo.u_max + abs(r.rhs) + 1e-12):
                    n_active += 1
        Tc = T[core] if core.any() else None
        Ac = A[core] if core.any() else None
        row = {
            "t": self.t, "phase": PHASES.index(self.phase),
            "e_feat": e_feat, "e_feat_meas": e_meas, "e_proc": d_proc / np.sqrt(mesh.n),
            "e_mean": float(np.sum((e * A)[roi]) / np.sum(A[roi])) if roi.any() else 0.0,
            "e_std": float(np.std(e[roi])) if roi.any() else 0.0,
            "e_rms": float(np.sqrt(np.sum((e ** 2 * A)[roi]) / np.sum(A[roi]))) if roi.any() else 0.0,
            "in_window": float(np.sum(Ac[(Tc >= mat.T_lo) & (Tc <= mat.T_hi)]) / np.sum(Ac)) if Tc is not None else np.nan,
            "T_core": float(np.sum(Tc * Ac) / np.sum(Ac)) if Tc is not None else np.nan,
            "T_core_std": float(np.std(Tc)) if Tc is not None else np.nan,
            "T_core_min": float(np.min(Tc)) if Tc is not None else np.nan,
            "T_core_max": float(np.max(Tc)) if Tc is not None else np.nan,
            "T_core_star": float(np.sum(T_star[core] * Ac) / np.sum(Ac)) if Tc is not None else np.nan,
            "T_c": self.T_c, "soft": float(np.sum(Ac[Tc >= mat.T_g]) / np.sum(Ac)) if Tc is not None else np.nan,
            "T_max_roi": float(np.max(T[roi])) if roi.any() else float(np.max(T)),
            "T_max": float(np.max(T)), "chi_max": float(np.max(plant.chi)),
            "chi_area": float(np.sum(A[plant.chi > 0.05])), "roi_area": float(np.sum(A[roi])),
            "gate": self.ehcc.standoff.gate, "d": self.ehcc.standoff.d, "d_lb": self.ehcc.standoff.d_lb,
            "E": self.ehcc.E, "power": plant.power,
            "m1": float(np.linalg.norm(w[3:6])), "m2": float(np.linalg.norm(w[9:12])),
            "f1": float(np.linalg.norm(w[0:3])), "f2": float(np.linalg.norm(w[6:9])),
            "h_min": float(min((r.h for r in cmd.rows), default=np.nan)) if cmd is not None else np.nan,
            "relaxed": float(cmd.relaxed) if cmd is not None else 0.0, "n_active": float(n_active),
            "est_residual": self.servo.est.residual,
            "joint_util1": arms_util[0], "joint_util2": arms_util[1],
            "speed": float(max(np.linalg.norm(u[0:3]), np.linalg.norm(u[6:9]))),
            "omega": float(max(np.linalg.norm(u[3:6]), np.linalg.norm(u[9:12]))),
            "px": float(self.ehcc.p[0]), "py": float(self.ehcc.p[1]), "iters": plant.shell.iterations,
            "readiness": self.readiness, "gain": self.gain, "eps_max": float(np.max(eps)),
            "clearance": self.clearance,
        }
        for key in SCALARS:
            L[key].append(row[key])
        self.u_log.append(u.copy())
        self.qdot_log.append(self.qdot.copy())
        self.tau_log.append(np.array(tau_util))
        every = self.cfg.frame_every if self.phase == "form" else self.cfg.frame_every_slow
        if self.k % max(1, int(round(every / self.cfg.dt))) == 0:
            self.frames.append(self._frame(self.phase, T_star, roi, eps))

    def _frame(self, phase: str, T_star=None, roi=None, eps=None) -> dict:
        plant = self.plant
        return {
            "t": self.t, "phase": phase,
            "x": plant.x.astype(np.float32), "T": plant.T.astype(np.float32),
            "T_star": (self.heating.T_star if T_star is None else T_star).astype(np.float32),
            "roi": (self.heating.roi if roi is None else roi).copy(),
            "eps": (np.zeros(self.mesh.n) if eps is None else eps).astype(np.float32),
            "chi": plant.chi.astype(np.float32),
            "grippers": np.array([arm.tcp() for arm in self.arms]),
            "nozzle": self.nozzle.copy(), "focal": np.asarray(self.focal, float).copy(),
            "q": np.array([self.arms[0].q, self.arms[1].q, self.gun.q]),
            "gun_on": bool(self.gun_on and self.s.heat != "off"),
            "d": self.ehcc.standoff.d, "p": self.ehcc.p.copy(),
            "wrench": plant.wrenches(),
            "active": [gr["active"] for gr in plant.shell.grasps],
        }

    # ---------------------------------------------------------------- run
    def run(self, progress: float = 20.0, max_time: float | None = None) -> dict:
        start = time.perf_counter()
        next_print = 0.0
        s, cfg = self.s, self.cfg
        limit = (s.t_form + cfg.t_hold + s.t_set + cfg.t_post + 10.0) if max_time is None else max_time
        while not self.done and self.t < limit:
            self.step()
            if progress and self.t >= next_print:
                L = self.log
                print(f"  t={self.t:6.1f}s {self.phase:8s} e_feat={1e3 * L['e_feat'][-1]:6.1f}mm "
                      f"T_core={L['T_core'][-1]:6.1f}C T_c={L['T_c'][-1]:6.1f}C win={L['in_window'][-1]:.2f} "
                      f"gate={L['gate'][-1]:.2f} |m|={max(L['m1'][-1], L['m2'][-1]):.2f}Nm "
                      f"|f|={max(L['f1'][-1], L['f2'][-1]):5.1f}N chi={L['chi_max'][-1]:.2f} it={L['iters'][-1]}",
                      flush=True)
                next_print += progress
        if self.phase != "released":
            self.release()
        self.wall = time.perf_counter() - start
        return self.logs()

    def logs(self) -> dict:
        out = {k: np.asarray(v, float) for k, v in self.log.items()}
        out["u"] = np.asarray(self.u_log)
        out["qdot"] = np.asarray(self.qdot_log)
        out["tau"] = np.asarray(self.tau_log)
        out.update({k: v for k, v in self.results.items()})
        return out

    def summary(self) -> dict:
        L = self.logs()
        ph = L["phase"]
        form, hold, cool, rel = (ph == k for k in range(4))
        held = ph < 3
        m_lim, f_lim = self.s.m_max, self.s.f_max
        m = np.maximum(L["m1"], L["m2"])[held]
        mat, dt = self.mat, self.cfg.dt
        # gripper loads as fractions of their limits, and the sampled barrier condition on the true wrenches:
        # h_{k+1} >= (1 - alpha dt) h_k for the four norm barriers (11), which keeps h >= 0 (Theorem 1(i))
        bc = self.cfg.servo.barrier
        load = np.maximum(m / m_lim, np.maximum(L["f1"], L["f2"])[held] / f_lim)
        H = np.column_stack([1.0 - L[k] / lim for k, lim in (("m1", m_lim), ("m2", m_lim), ("f1", f_lim), ("f2", f_lim))])
        steps = held[:-1] & held[1:]
        ok = H[1:][steps] >= (1.0 - bc.alpha * dt) * H[:-1][steps] - 1e-12
        out = {
            "scenario": self.s.key, "material": mat.label,
            "cooling": self.cfg.cooling.schedule if self.s.heat not in ("off", "open_loop") else "natural",
            "t_form": float(L["t"][form][-1]) if form.any() else 0.0,
            "reached": self.t_reached is not None,
            "e_feat_end_form_mm": 1e3 * float(L["e_feat"][form][-1]) if form.any() else np.nan,
            "e_held_mm": 1e3 * self.results.get("e_held", np.nan),
            "e_released_mm": 1e3 * self.results.get("e_released", np.nan),
            "e_final_mm": 1e3 * float(L["e_proc"][rel][-1]) if rel.any() else np.nan,
            "peak_moment_Nm": float(m.max()),
            "moment_limit_Nm": m_lim,
            "time_over_limit_s": float(np.sum(m > m_lim) * dt),
            "peak_force_N": float(max(L["f1"][held].max(), L["f2"][held].max())),
            "force_limit_N": f_lim,
            "peak_load": float(load.max()),
            "time_over_load_limit_s": float(np.sum(load > 1.0) * dt),
            "time_over_margin_s": float(np.sum(load > 1.0 - bc.eps) * dt),
            "barrier_condition_share": float(np.mean(ok.all(axis=1))) if len(ok) else np.nan,
            "relaxed_steps": int(np.sum(L["relaxed"])),
            "in_window_mean": float(np.nanmean(L["in_window"][form])) if form.any() else np.nan,
            "chi_max": float(L["chi_max"].max()),
            "T_max": float(L["T_max"].max()),
            "energy_kJ": float(np.sum(L["power"]) * dt / 1e3),
            "energy_cool_kJ": float(np.sum(L["power"][cool]) * dt / 1e3),
            "t_cool_s": float(np.sum(cool) * dt),
            "t_total_s": float(L["t"][-1]),
            "min_clearance_mm": 1e3 * float(np.nanmin(L["clearance"])) if len(L["clearance"]) else np.nan,
            "wall_s": self.wall,
        }
        if hold.any():                                          # steady state at the reference
            out.update({
                "hold_e_feat_mean_mm": 1e3 * float(np.mean(L["e_feat"][hold])),
                "hold_e_feat_max_mm": 1e3 * float(np.max(L["e_feat"][hold])),
                "hold_T_core_err_rms": float(np.sqrt(np.nanmean((L["T_core"][hold] - L["T_core_star"][hold]) ** 2))),
                "hold_T_core_mean": float(np.nanmean(L["T_core"][hold])),
                "hold_in_window": float(np.nanmean(L["in_window"][hold])),
                "hold_peak_moment": float(np.max(np.maximum(L["m1"], L["m2"])[hold])),
            })
        if cool.any():                                          # the cooling transient of Omega_FD
            Tm, Ts = L["T_core"], L["T_core_std"]
            k = np.flatnonzero(cool & (Tm < mat.T_g))
            out["T_std_at_Tg"] = float(Ts[k[0]]) if len(k) else np.nan
            out["e_feat_cool_max_mm"] = 1e3 * float(np.max(L["e_feat"][cool]))
        rec = self.plant.cooling.metrics(self.heating.formed)
        out.update({f"vit_{k}": v for k, v in rec.items()})
        return out
