"""The three UR10 arms of the simulated cell: two hold the sheet, the third carries the heat gun (Sec. III-A).

    UR10            standard Denavit-Hartenberg model, a base pose in the world, and a tool frame
                    (TCP) on the flange
    jacobian(q)     6 x 6 geometric Jacobian of the TCP, [J^v; J^omega], world frame
    track(...)      joint rates for a TCP twist command with pose feedback (damped least squares)
    joint_torques   tau = J^T w for a wrench w = [f; m] applied at the TCP (static, gravity compensated)

The robot kinematics are known to the controller; the object is not. The shape controller
commands TCP twists u_g = [v_g; omega_g]; each arm realizes them through its joints, so
joint limits and the joint-torque map tau_g = J_g^T w_g are part of the loop.
"""
from __future__ import annotations

import numpy as np

from .geometry import exp_so3, log_so3, pose, skew

UR10_DH = {
    "a": np.array([0.0, -0.612, -0.5723, 0.0, 0.0, 0.0]),
    "alpha": np.deg2rad([90.0, 0.0, 0.0, 90.0, -90.0, 0.0]),
    "d": np.array([0.1273, 0.0, 0.0, 0.163941, 0.1157, 0.0922]),
}
UR10_TORQUE_LIMITS = np.array([330.0, 330.0, 150.0, 56.0, 56.0, 56.0])      # [N m]
UR10_JOINT_LIMITS = np.deg2rad(np.array([[-360, 360], [-360, 360], [-180, 180], [-360, 360], [-360, 360], [-360, 360]], float))
LINK_RADIUS = (0.075, 0.062, 0.052, 0.045, 0.045, 0.045)                     # drawing only (scene3d.js)
FLOOR = -0.30                                   # floor of the cell [m]; the pedestals stand on it


def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class UR10:
    def __init__(self, name: str, base: np.ndarray, tool: np.ndarray, q: np.ndarray | None = None):
        self.name = name
        self.base = np.asarray(base, float)          # world pose of the base frame
        self.tool = np.asarray(tool, float)          # flange -> TCP
        self.q = np.zeros(6) if q is None else np.asarray(q, float).copy()
        self.clearance = np.inf                    # clearance of the placed configuration [m]

    # -------------------------------------------------------------- kinematics
    def frames(self, q: np.ndarray | None = None) -> list[np.ndarray]:
        """World poses of the DH frames 0..6 (frames[6] is the flange)."""
        q = self.q if q is None else q
        out = [self.base.copy()]
        for i in range(6):
            out.append(out[-1] @ dh_transform(UR10_DH["a"][i], UR10_DH["alpha"][i], UR10_DH["d"][i], q[i]))
        return out

    def tcp(self, q: np.ndarray | None = None) -> np.ndarray:
        return self.frames(q)[6] @ self.tool

    def jacobian(self, q: np.ndarray | None = None, frames: list | None = None) -> np.ndarray:
        """Geometric Jacobian of the TCP point and orientation, [J^v; J^omega] (6 x 6)."""
        F = self.frames(q) if frames is None else frames
        p = (F[6] @ self.tool)[:3, 3]
        J = np.zeros((6, 6))
        for j in range(6):
            z, o = F[j][:3, 2], F[j][:3, 3]
            J[:3, j] = np.cross(z, p - o)
            J[3:, j] = z
        return J

    def joint_torques(self, wrench: np.ndarray, q: np.ndarray | None = None) -> np.ndarray:
        """tau = J^T w, the joint torques that balance a wrench w = [f; m] exerted on the TCP."""
        return self.jacobian(q).T @ wrench

    # -------------------------------------------------------------- inverse kinematics
    @staticmethod
    def pose_error(T: np.ndarray, T_d: np.ndarray) -> np.ndarray:
        return np.concatenate([T_d[:3, 3] - T[:3, 3], log_so3(T_d[:3, :3] @ T[:3, :3].T)])

    def ik(self, T_d: np.ndarray, seeds=None, iterations: int = 300, damping: float = 0.02) -> tuple[np.ndarray, float]:
        """DLS inverse kinematics from several seeds; the solution closest to the first seed wins ties."""
        seeds = [self.q] if seeds is None else seeds
        best, best_err = None, np.inf
        for q0 in seeds:
            q = np.asarray(q0, float).copy()
            for _ in range(iterations):
                e = self.pose_error(self.tcp(q), T_d)
                if np.linalg.norm(e) < 1e-10:
                    break
                J = self.jacobian(q)
                q = q + J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            err = float(np.linalg.norm(self.pose_error(self.tcp(q), T_d)))
            if err < best_err - 1e-9:
                best, best_err = q, err
        q = (best + np.pi) % (2.0 * np.pi) - np.pi
        return q, best_err

    def track(self, twist: np.ndarray, T_d: np.ndarray, dt: float, gain: float = 2.0,
              damping: float = 0.01, qdot_max: float = 1.0) -> np.ndarray:
        """q <- q + dt qdot with qdot = J^+ (twist + gain e_pose): realizes a TCP twist with pose feedback."""
        J = self.jacobian()
        v = twist + gain * self.pose_error(self.tcp(), T_d)
        qdot = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), v)
        scale = max(1.0, float(np.max(np.abs(qdot))) / qdot_max)
        self.q = np.clip(self.q + dt * qdot / scale, UR10_JOINT_LIMITS[:, 0], UR10_JOINT_LIMITS[:, 1])
        return qdot / scale

    def manipulability(self) -> float:
        J = self.jacobian()
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


# ----------------------------------------------------------------------------- placement
def base_facing(target: np.ndarray, direction: np.ndarray, distance: float, height: float = 0.0) -> np.ndarray:
    """Base pose on the floor at `distance` from `target` along -direction (horizontal), x axis facing it."""
    d = np.array([direction[0], direction[1], 0.0])
    d /= np.linalg.norm(d)
    p = np.array([target[0], target[1], height]) - distance * d
    yaw = np.arctan2(d[1], d[0])
    return pose(rot_z(yaw), p)


def gripper_tool(length: float | None = None) -> np.ndarray:
    """Flange -> TCP at the centre of the pads of the Robotiq 2F-85 (closed on a 3 mm sheet)."""
    if length is None:
        from .meshes import Robotiq2F85, available
        length = Robotiq2F85.tcp_length(0.003) if available() else 0.155
    return pose(np.eye(3), np.array([0.0, 0.0, length]))


def heatgun_tool(length: float = 0.24) -> np.ndarray:
    """Flange -> nozzle of the heat gun; the jet leaves along the TCP z axis."""
    return pose(np.eye(3), np.array([0.0, 0.0, length]))


UR10_SEEDS = [np.deg2rad(s) for s in ([0, -60, 100, -130, -90, 0], [0, -90, 90, -90, -90, 0],
                                      [0, -100, -90, -80, 90, 0], [0, -45, 120, -165, -90, 0],
                                      [180, -120, -100, -50, 90, 0], [0, -30, 60, -120, 90, 0],
                                      [0, -120, -110, -40, 90, 0], [0, -70, -100, -100, 90, 0])]


# ----------------------------------------------------------------------------- collision bodies
def _cylinder_points(a: np.ndarray, b: np.ndarray, r: float, spacing: float = 0.02) -> np.ndarray:
    """Points on the surface of the cylinder of axis a-b and radius r."""
    d = b - a
    L = float(np.linalg.norm(d))
    z = d / max(L, 1e-9)
    x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    n_ax, n_ci = max(2, int(L / spacing) + 1), max(6, int(2 * np.pi * r / spacing))
    s = np.linspace(0.0, 1.0, n_ax)[:, None, None]
    ang = np.linspace(0.0, 2 * np.pi, n_ci, endpoint=False)[None, :, None]
    ring = r * (np.cos(ang) * x + np.sin(ang) * y)
    return (a + s * d + ring).reshape(-1, 3)


def arm_bodies(arm: "UR10", q: np.ndarray, tool: str, spacing: float = 0.02) -> dict:
    """World collision points of the bodies of an arm: its seven links (visual meshes), the pedestal, and
    the tool ("gripper": the closed 2F-85; "gun": the heat gun), keyed by body name."""
    from .meshes import UR10_LINKS, Robotiq2F85, body_points, transform, ur10_visual_poses
    P = ur10_visual_poses(arm.base, q)
    bodies = {link: transform(body_points("ur10", link, spacing), P[link]) for link in UR10_LINKS}
    o = arm.base[:3, 3]
    bodies["pedestal"] = _cylinder_points(np.array([o[0], o[1], FLOOR]), o - np.array([0.0, 0.0, 0.02]), 0.095, spacing)
    flange = arm.frames(q)[6]
    if tool == "gripper":
        G = Robotiq2F85.poses(flange, Robotiq2F85.theta_for_gap(0.003))
        bodies["tool"] = np.vstack([transform(body_points("robotiq_2f_85", k, spacing), G[k]) for k in Robotiq2F85.PARTS])
    else:
        z, p = flange[:3, 2], (flange @ arm.tool)[:3, 3]
        bodies["tool"] = np.vstack([_cylinder_points(p - 0.33 * z, p - 0.11 * z, 0.036, spacing),
                                    _cylinder_points(p - 0.11 * z, p - 0.02 * z, 0.019, spacing)])
    return bodies


ORDER = ("pedestal", "base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3", "tool")


def self_clearance(bodies: dict) -> float:
    """Smallest distance between bodies of one arm that are at least three links apart."""
    from .meshes import min_distance
    best = np.inf
    for i, a in enumerate(ORDER):
        for b in ORDER[i + 3:]:
            best = min(best, min_distance(bodies[a], bodies[b]))
    return best


def mutual_clearance(a: dict, b: dict) -> float:
    from .meshes import min_distance
    return min(min_distance(np.vstack(list(a.values())), np.vstack(list(b.values()))), np.inf)


def cloud_clearance(bodies: dict, cloud: np.ndarray, skip=("tool", "wrist3")) -> float:
    """Smallest distance between the bodies of an arm (except those that hold the sheet) and a point cloud."""
    from .meshes import min_distance
    pts = np.vstack([v for k, v in bodies.items() if k not in skip])
    return min_distance(pts, cloud)


def place_arm(name: str, tcp_target: np.ndarray, direction: np.ndarray, distance: float, tool: np.ndarray,
              rng: np.random.Generator | None = None, tool_kind: str = "gripper", others=(), cloud=None,
              clearance: float = 0.02, height: float = 0.0) -> UR10:
    """An arm whose base faces the TCP target along `direction` and that reaches it (IK from several seeds).

    Among the solutions, the arm keeps one without self-collision and clear of the arms already placed
    (`others`: their bodies) and of the sheet (`cloud`), and prefers a large clearance, a raised elbow, and
    a good manipulability; the visual meshes are the collision geometry (points every 2 cm).
    """
    arm = UR10(name, base_facing(tcp_target[:3, 3], direction, distance, height), tool)
    seeds = list(UR10_SEEDS)
    rng = rng or np.random.default_rng(0)
    seeds += [s + rng.normal(0.0, 0.4, 6) for s in UR10_SEEDS for _ in range(2)]
    from .meshes import available
    check = available()
    candidates = []
    for s in seeds:
        q, err = arm.ik(tcp_target, [s])
        if err > 1e-6 or any(np.allclose(q, c[0], atol=1e-3) for c in candidates):
            continue
        arm.q = q
        F = arm.frames(q)
        elbow_up = F[2][2, 3] - F[1][2, 3]                # prefer the elbow (DH frame 2) above the shoulder
        low = max(0.0, arm.base[2, 3] + 0.05 - min(F[k][2, 3] for k in range(2, 6)))   # joints near the plate
        wrist_up = F[5][2, 3] - F[6][2, 3] if tool_kind == "gun" else 0.0
        c = np.inf
        if check:
            B = arm_bodies(arm, q, tool_kind)
            c = self_clearance(B)
            for other in others:
                c = min(c, mutual_clearance(B, other))
            if cloud is not None:
                c = min(c, cloud_clearance(B, cloud, skip=("tool", "wrist3") if tool_kind == "gripper" else ()))
        score = arm.manipulability() + 0.5 * elbow_up + 0.3 * wrist_up + 2.0 * min(c, 0.10) - 4.0 * low
        candidates.append((q, c, score))
    if not candidates:
        raise RuntimeError(f"{name}: TCP target out of reach")
    free = [cand for cand in candidates if cand[1] >= clearance]
    pool = free if free else candidates
    q, c, _ = max(pool, key=lambda cand: (cand[2] if free else cand[1]))
    arm.q = q
    arm.clearance = c
    return arm


def twist_step(T: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
    """Pose after applying the twist [v; omega] (about the TCP origin, world axes) for dt."""
    out = T.copy()
    out[:3, 3] = T[:3, 3] + dt * twist[:3]
    out[:3, :3] = exp_so3(dt * twist[3:]) @ T[:3, :3]
    return out


__all__ = ["UR10", "UR10_DH", "UR10_TORQUE_LIMITS", "LINK_RADIUS", "place_arm", "base_facing", "gripper_tool",
           "heatgun_tool", "twist_step", "skew"]
