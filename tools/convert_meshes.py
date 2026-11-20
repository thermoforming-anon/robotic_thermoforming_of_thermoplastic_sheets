"""Convert the official visual meshes of the UR10 and of the Robotiq 2F-85 gripper into the compact assets of
thermoshape/assets/ (run once; needs open3d).

    python tools/convert_meshes.py <ur10_visual_dir> <robotiq_2f_85_visual_dir>

Sources (BSD-3-Clause, see the LICENSE files copied next to the assets):
    UR10:    github.com/UniversalRobots/Universal_Robots_ROS2_Description  meshes/ur10/visual/*.dae
    2F-85:   github.com/PickNikRobotics/ros2_robotiq_gripper              robotiq_description/meshes/visual/2f_85/*.dae

Every COLLADA file is Z-up in meters; Assimp (through open3d) returns it Y-up, which is undone here. Each
sub-mesh keeps its material colour and is simplified by quadric decimation (the arms are seen from about a
meter: a few thousand triangles per link are enough). Output: assets/<robot>/<part>.npz with the arrays
v<i> (vertices, float32), f<i> (triangles, int32), and c<i> (RGB colour) for every sub-mesh i.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "thermoshape" / "assets"
UR10_PARTS = ["base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"]
GRIPPER_PARTS = ["ur_to_robotiq_adapter", "robotiq_base", "left_knuckle", "right_knuckle", "left_finger",
                 "right_finger", "left_inner_knuckle", "right_inner_knuckle", "left_finger_tip", "right_finger_tip"]


def convert(src: Path, dst: Path, part: str, budget: int) -> int:
    model = o3d.io.read_triangle_model(str(src / f"{part}.dae"))
    total = sum(len(np.asarray(m.mesh.triangles)) for m in model.meshes)
    arrays, n_out = {}, 0
    for i, mi in enumerate(model.meshes):
        mesh = mi.mesh
        n = len(np.asarray(mesh.triangles))
        target = max(60, int(budget * n / max(total, 1)))
        if n > target:
            mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target)
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        v = np.asarray(mesh.vertices)
        v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])         # Assimp Y-up -> the Z-up of the file
        arrays[f"v{i}"] = v.astype(np.float32)
        arrays[f"f{i}"] = np.asarray(mesh.triangles).astype(np.int32)
        arrays[f"c{i}"] = np.asarray(model.materials[mi.material_idx].base_color[:3], np.float32)
        n_out += len(arrays[f"f{i}"])
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / f"{part}.npz", **arrays)
    return n_out


def main() -> None:
    ur_src, rq_src = Path(sys.argv[1]), Path(sys.argv[2])
    for part in UR10_PARTS:
        n = convert(ur_src, ASSETS / "ur10", part, budget=9000)
        print(f"ur10/{part}: {n} triangles")
    for part in GRIPPER_PARTS:
        n = convert(rq_src, ASSETS / "robotiq_2f_85", part, budget=2500 if part == "robotiq_base" else 700)
        print(f"robotiq_2f_85/{part}: {n} triangles")
    for src, dst in ((ur_src / "LICENSE", ASSETS / "ur10" / "LICENSE"), (rq_src / "LICENSE", ASSETS / "robotiq_2f_85" / "LICENSE")):
        if src.exists():
            shutil.copy(src, dst)


if __name__ == "__main__":
    main()
