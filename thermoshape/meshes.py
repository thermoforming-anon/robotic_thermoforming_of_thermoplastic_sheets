"""Visual meshes of the UR10 and of the Robotiq 2F-85 gripper, their kinematics, and cheap collision checks.

Assets (thermoshape/assets/, converted by tools/convert_meshes.py from the BSD-3-Clause descriptions of
Universal Robots and PickNik Robotics): every part is a list of sub-meshes (vertices, triangles, colour).

    ur10_frames(base, q)          link frames of the URDF of the UR10 for the joint angles of the DH model:
                                  the URDF joint values are the DH angles, and its base_link_inertia frame is
                                  the DH base frame, so tool0 coincides with DH frame 6 (checked in the tests)
    ur10_visual_poses(base, q)    pose of every visual mesh (link frame times the mesh offset of the URDF)
    Robotiq2F85                   pose of every part for a finger angle, the angle that closes the pads on a
                                  sheet of a given thickness, and the TCP (centre of the pads)
    body_points(...)              surface points of a part (voxel-subsampled vertices) for collision checks

Collision checks compare these points between bodies that must not touch (non-adjacent links of an arm,
two arms, an arm and the sheet): two bodies are in collision when two of their points are closer than a
clearance of the order of the sampling step. They run when the arms are placed, never in the control loop.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
PI = np.pi


def rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis rotation Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def tf(xyz=(0.0, 0.0, 0.0), angles=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy(*angles)
    T[:3, 3] = xyz
    return T


def rot(axis, angle: float) -> np.ndarray:
    """Homogeneous rotation about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K
    return T


@lru_cache(maxsize=None)
def part(robot: str, name: str) -> tuple:
    """Sub-meshes ((vertices, triangles, rgb), ...) of an asset."""
    data = np.load(ASSETS / robot / f"{name}.npz")
    n = len([k for k in data.files if k.startswith("v")])
    return tuple((data[f"v{i}"].astype(float), data[f"f{i}"], data[f"c{i}"].astype(float)) for i in range(n))


def available() -> bool:
    return (ASSETS / "ur10" / "base.npz").exists() and (ASSETS / "robotiq_2f_85" / "robotiq_base.npz").exists()


# ----------------------------------------------------------------------------- UR10
# joint origins (default_kinematics.yaml of the UR10) and mesh offsets (visual_parameters.yaml)
UR10_JOINTS = (tf((0, 0, 0.1273)), tf(angles=(PI / 2, 0, 0)), tf((-0.612, 0, 0)), tf((-0.5723, 0, 0.163941)),
               tf((0, -0.1157, 0), (PI / 2, 0, 0)), tf((0, 0.0922, 0), (PI / 2, PI, PI)))
UR10_LINKS = ("base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3")
UR10_VISUAL = {"base": tf(angles=(0, 0, PI)), "shoulder": tf(angles=(0, 0, PI)),
               "upperarm": tf((0, 0, 0.220941), (PI / 2, 0, -PI / 2)), "forearm": tf((0, 0, 0.049042), (PI / 2, 0, -PI / 2)),
               "wrist1": tf((0, 0, -0.1149), (PI / 2, 0, 0)), "wrist2": tf((0, 0, -0.1158)),
               "wrist3": tf((0, 0.001, -0.0922), (PI / 2, 0, 0))}
FLANGE_TO_TOOL0 = tf(angles=(0, -PI / 2, -PI / 2)) @ tf(angles=(PI / 2, 0, PI / 2))


def ur10_frames(base: np.ndarray, q: np.ndarray) -> dict:
    """URDF link frames (base = base_link_inertia = DH base) and tool0 for joint angles q."""
    frames = {"base": np.asarray(base, float)}
    T = frames["base"]
    for name, J, qi in zip(UR10_LINKS[1:], UR10_JOINTS, q):
        T = T @ J @ rot((0, 0, 1), qi)
        frames[name] = T
    frames["tool0"] = T @ FLANGE_TO_TOOL0
    return frames


def ur10_visual_poses(base: np.ndarray, q: np.ndarray) -> dict:
    F = ur10_frames(base, q)
    return {name: F[name] @ UR10_VISUAL[name] for name in UR10_LINKS}


# ----------------------------------------------------------------------------- Robotiq 2F-85
class Robotiq2F85:
    """The 2F-85 on the tool flange (through the UR adapter); fingers close along x, approach along z."""

    ADAPTER = 0.011                       # thickness of the adapter between tool0 and the gripper base [m]
    PAD = (0.0, 0.0, 0.032)               # centre of the pad in the frame of a finger tip [m]
    PARTS = ("ur_to_robotiq_adapter", "robotiq_base", "left_knuckle", "right_knuckle", "left_finger",
             "right_finger", "left_inner_knuckle", "right_inner_knuckle", "left_finger_tip", "right_finger_tip")

    @classmethod
    def poses(cls, mount: np.ndarray, theta: float) -> dict:
        """Part poses for the flange (tool0) pose `mount` and the knuckle angle theta (0 open, 0.8 closed)."""
        y = (0.0, -1.0, 0.0)
        B = mount @ tf((0, 0, cls.ADAPTER))
        lk = B @ tf((0.03060114, 0, 0.05490452)) @ rot(y, theta)
        rk = B @ tf((-0.03060114, 0, 0.05490452)) @ rot(y, -theta)
        lf = lk @ tf((0.03152616, 0, -0.00376347))
        rf = rk @ tf((-0.03152616, 0, -0.00376347))
        return {"ur_to_robotiq_adapter": mount, "robotiq_base": B, "left_knuckle": lk, "right_knuckle": rk,
                "left_finger": lf, "right_finger": rf,
                "left_inner_knuckle": B @ tf((0.0127, 0, 0.06142)) @ rot(y, theta),
                "right_inner_knuckle": B @ tf((-0.0127, 0, 0.06142)) @ rot(y, -theta),
                "left_finger_tip": lf @ tf((0.00563134, 0, 0.04718515)) @ rot(y, -theta),
                "right_finger_tip": rf @ tf((-0.00563134, 0, 0.04718515)) @ rot(y, theta)}

    @classmethod
    def pads(cls, theta: float) -> tuple[np.ndarray, np.ndarray]:
        P = cls.poses(np.eye(4), theta)
        pad = np.r_[cls.PAD, 1.0]
        return (P["left_finger_tip"] @ pad)[:3], (P["right_finger_tip"] @ pad)[:3]

    @classmethod
    @lru_cache(maxsize=None)
    def theta_for_gap(cls, gap: float) -> float:
        """Knuckle angle at which the inner faces of the pads are `gap` apart (bisection on the meshes)."""
        def inner_gap(theta):
            P = cls.poses(np.eye(4), theta)
            xs = []
            for side, sign in (("left", 1.0), ("right", -1.0)):
                v = np.vstack([m[0] for m in part("robotiq_2f_85", f"{side}_finger_tip")])
                w = v @ P[f"{side}_finger_tip"][:3, :3].T + P[f"{side}_finger_tip"][:3, 3]
                band = w[:, 2] > np.percentile(w[:, 2], 40)
                xs.append(np.min(sign * w[band, 0]))
            return xs[0] + xs[1]
        lo, hi = 0.0, 0.8
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if inner_gap(mid) > gap:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @classmethod
    def tcp_length(cls, gap: float = 0.003) -> float:
        """Distance from tool0 to the centre of the pads, closed on a sheet of thickness `gap`."""
        left, right = cls.pads(cls.theta_for_gap(gap))
        return float(0.5 * (left[2] + right[2]))


# ----------------------------------------------------------------------------- collision points
@lru_cache(maxsize=None)
def body_points(robot: str, name: str, spacing: float = 0.02) -> np.ndarray:
    """Surface points of a part (its vertices subsampled on a voxel grid of the given spacing)."""
    v = np.vstack([m[0] for m in part(robot, name)])
    keys = np.floor(v / spacing).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return v[np.sort(idx)]


def transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def min_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Smallest distance between two point sets (k-d tree of the larger set)."""
    if len(a) == 0 or len(b) == 0:
        return np.inf
    from scipy.spatial import cKDTree
    if len(a) > len(b):
        a, b = b, a
    d, _ = cKDTree(b).query(a, k=1)
    return float(d.min())
