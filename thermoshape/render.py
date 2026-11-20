"""Off-screen 3D rendering of the simulated cell (pyvista) for the videos and the figures.

    Scene(sim)                  the cell: floor, pedestals, the three UR10s (drawn from their DH frames
                                with the link offsets of the real arm), the parallel grippers, the heat
                                gun and its jet, the sheet coloured by temperature with the outline of
                                Omega_ROI, the target (ghost), the features, and the RGB-D/thermal sensor
                                head on its mast; studio lights and soft shadows
    Scene.render(frame, view)   updates the actors for a stored frame and returns an RGB image
    ThermalCamera(sim)          what the thermal camera measures: a radiometric image (a temperature per
                                pixel) rendered from the sensor head, with the robots, the jaws, and the
                                nozzle at their own temperatures; `thermal_rgb` colours it like an LWIR
                                camera (ironbow), with the spot and maximum readouts
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from .geometry import frame_from_z
from .robots import UR10

pv.OFF_SCREEN = True

PALETTE = {
    "bg_top": "#f2f4f7", "bg_bottom": "#c5ccd5", "floor": "#d9dde2", "floor_line": "#c3c9d0",
    "pedestal": "#b3b9c0", "plate": "#cdd2d8",
    "link": "#d6dadf", "housing": "#c9ced5", "cap": "#5f7d99", "dark": "#3c424a", "flange": "#9aa1a9",
    "gripper": "#2f343a", "finger": "#a9b0b8", "pad": "#1d2125",
    "gun": "#c4482f", "gun_dark": "#23272c", "nozzle": "#9aa3ab", "jet": "#ff9a3c", "jet_core": "#ffd27a",
    "target": "#3d7bd9", "roi": "#0f9d8f", "feature": "#ffffff", "focal": "#ff7a1a",
    "sensor": "#2b3036", "lens": "#14181c", "ir_lens": "#6b5d3f",
}


def sheet_cmap(T_amb: float, T_g: float, T_lo: float, T_f: float, T_hi: float, T_top: float,
               cold: str | None = None, mid: str | None = None) -> LinearSegmentedColormap:
    """Temperature on the sheet in the 3D view: a light, material-like colour at ambient that warms through
    T_g to a saturated red-orange at T_f and dark red above the window. `cold` and `mid` replace the colours
    at ambient and halfway to T_g (the paper figures use a darker sheet than the videos)."""
    span = T_top - T_amb
    pos = lambda T: float(np.clip((T - T_amb) / span, 0.0, 1.0))  # noqa: E731
    stops = [(0.0, cold or "#e9eef2"), (pos(0.5 * (T_amb + T_g)), mid or "#efe2c8"), (pos(T_g), "#f6c27c"),
             (pos(T_lo), "#f08a4b"), (pos(T_f), "#d9472b"), (pos(T_hi), "#9b1c20"), (1.0, "#5b0a1e")]
    clean = []
    for p, c in stops:
        if not clean or p > clean[-1][0] + 1e-6:
            clean.append((p, c))
    clean[-1] = (1.0, clean[-1][1])
    return LinearSegmentedColormap.from_list("sheet", clean)


IRONBOW = LinearSegmentedColormap.from_list("ironbow", [
    (0.00, "#000004"), (0.12, "#1b0c41"), (0.28, "#61136e"), (0.45, "#a52c60"), (0.60, "#dd513a"),
    (0.75, "#f98e09"), (0.88, "#f9cb35"), (1.00, "#fffbe6")])


# ----------------------------------------------------------------------------- primitives
def _unit_cylinder(resolution: int = 32, capping: bool = True) -> pv.PolyData:
    return pv.Cylinder(center=(0, 0, 0.5), direction=(0, 0, 1), radius=1.0, height=1.0, resolution=resolution,
                       capping=capping).triangulate().compute_normals(split_vertices=True, feature_angle=50)


def _between(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    """4 x 4 matrix mapping the unit cylinder (z in [0, 1], radius 1) onto the segment a-b."""
    d = b - a
    L = float(np.linalg.norm(d))
    M = np.eye(4)
    if L < 1e-9:
        M[:3, :3] *= 1e-6
        M[:3, 3] = a
        return M
    R = frame_from_z(d / L, np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 * L else np.array([0.0, 1.0, 0.0]))
    M[:3, :3] = R @ np.diag([radius, radius, L])
    M[:3, 3] = a
    return M


def _box_matrix(T: np.ndarray, center_local, size) -> np.ndarray:
    """Unit cube (centred, side 1) placed in pose T at a local centre with the given size."""
    M = np.eye(4)
    M[:3, :3] = T[:3, :3] @ np.diag(size)
    M[:3, 3] = T[:3, :3] @ np.asarray(center_local, float) + T[:3, 3]
    return M


def _material(kind: str) -> dict:
    """Shading of the actors (Phong, as PBR needs an environment texture)."""
    return {"painted": dict(smooth_shading=True, specular=0.35, specular_power=28, ambient=0.18, diffuse=0.85),
            "metal": dict(smooth_shading=True, specular=0.8, specular_power=60, ambient=0.15, diffuse=0.7),
            "matte": dict(smooth_shading=True, specular=0.08, specular_power=10, ambient=0.2, diffuse=0.9),
            "plastic": dict(smooth_shading=True, specular=0.45, specular_power=40, ambient=0.2, diffuse=0.8)}[kind]


# ----------------------------------------------------------------------------- robots and tools
class UR10Visual:
    """A UR10 drawn with its official visual meshes (assets/ur10, Universal Robots, BSD-3-Clause), posed by the
    URDF kinematics for the joint angles of the simulation, on a pedestal. `parts` lists (actor, kind) with
    kind in {"motor", "cap", "link"}, which the thermal camera uses to give each part its own temperature."""

    def __init__(self, plotter: pv.Plotter, arm: UR10, opacity: float = 1.0):
        from .meshes import UR10_LINKS, part
        self.arm = arm
        self.actors, self.parts = [], []
        for link in UR10_LINKS:
            for v, f, c in part("ur10", link):
                mesh = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())
                mesh = mesh.compute_normals(split_vertices=True, feature_angle=40.0)
                kind = "cap" if c[2] > c[0] + 0.12 else ("motor" if c.max() < 0.3 else "link")
                color = np.clip(np.asarray(c) * (1.15 if kind == "link" else 1.0), 0.0, 1.0)
                actor = plotter.add_mesh(mesh, color=tuple(color), opacity=opacity,
                                         **_material("plastic" if kind == "cap" else "painted"))
                self.actors.append((link, actor))
                self.parts.append((actor, kind))
        cyl = _unit_cylinder(48)
        self.pedestal = plotter.add_mesh(cyl.copy(), color=PALETTE["pedestal"], **_material("matte"))
        self.plate = plotter.add_mesh(cyl.copy(), color=PALETTE["plate"], **_material("metal"))
        self.parts += [(self.pedestal, "pedestal"), (self.plate, "pedestal")]

    def update(self, q: np.ndarray) -> None:
        from .meshes import ur10_visual_poses
        P = ur10_visual_poses(self.arm.base, q)
        for link, actor in self.actors:
            actor.user_matrix = P[link]
        o0 = self.arm.base[:3, 3]
        from .robots import FLOOR
        self.pedestal.user_matrix = _between(np.array([o0[0], o0[1], FLOOR]), o0 - np.array([0, 0, 0.012]), 0.095)
        self.plate.user_matrix = _between(o0 - np.array([0, 0, 0.012]), o0, 0.13)


class GripperVisual:
    """Robotiq 2F-85 on the flange (assets/robotiq_2f_85, PickNik Robotics, BSD-3-Clause): the fingers close
    along x of the TCP (the sheet normal), the approach is z; the pads close on the sheet thickness."""

    def __init__(self, plotter: pv.Plotter, thickness: float):
        from .meshes import Robotiq2F85, part
        self.tcp_length = Robotiq2F85.tcp_length(thickness)
        self.closed = Robotiq2F85.theta_for_gap(thickness)
        self.opened = 0.35
        self.actors, self.parts = [], []
        for name in Robotiq2F85.PARTS:
            for v, f, c in part("robotiq_2f_85", name):
                mesh = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())
                mesh = mesh.compute_normals(split_vertices=True, feature_angle=40.0)
                dark = c.max() < 0.3
                actor = plotter.add_mesh(mesh, color=tuple(np.clip(np.asarray(c) + (0.06 if dark else 0.0), 0, 1)),
                                         **_material("matte" if dark else "metal"))
                self.actors.append((name, actor))
                self.parts.append((actor, "gripper" if dark else "finger"))

    def update(self, T: np.ndarray, open_: bool = False) -> None:
        from .meshes import Robotiq2F85, tf
        P = Robotiq2F85.poses(T @ tf((0.0, 0.0, -self.tcp_length)), self.opened if open_ else self.closed)
        for name, actor in self.actors:
            actor.user_matrix = P[name]


class HeatGunVisual:
    """Heat gun on the third arm: body, handle, steel nozzle (its tip at the TCP), and the hot-air jet."""

    def __init__(self, plotter: pv.Plotter):
        cyl = _unit_cylinder(36)
        self.body = plotter.add_mesh(cyl.copy(), color=PALETTE["gun"], **_material("plastic"))
        self.rear = plotter.add_mesh(cyl.copy(), color=PALETTE["gun_dark"], **_material("matte"))
        self.handle = plotter.add_mesh(pv.Cube().triangulate(), color=PALETTE["gun_dark"], **_material("matte"))
        self.barrel = plotter.add_mesh(cyl.copy(), color=PALETTE["nozzle"], **_material("metal"))
        self.tip = plotter.add_mesh(cyl.copy(), color=PALETTE["nozzle"], **_material("metal"))
        cone = pv.Cone(center=(0, 0, 0.5), direction=(0, 0, -1), height=1.0, radius=1.0, resolution=48, capping=False)
        self.jet = plotter.add_mesh(cone.copy(), color=PALETTE["jet"], opacity=0.18, smooth_shading=True,
                                    ambient=0.75, diffuse=0.25, specular=0.0)

    def update(self, nozzle: np.ndarray, focal: np.ndarray, sigma: float, power: float, on: bool) -> None:
        z, x, p = nozzle[:3, 2], nozzle[:3, 0], nozzle[:3, 3]
        self.tip.user_matrix = _between(p - 0.035 * z, p, 0.011)
        self.barrel.user_matrix = _between(p - 0.11 * z, p - 0.035 * z, 0.019)
        self.body.user_matrix = _between(p - 0.30 * z, p - 0.11 * z, 0.036)
        self.rear.user_matrix = _between(p - 0.33 * z, p - 0.30 * z, 0.034)
        M = np.eye(4)
        M[:3, :3] = np.column_stack([x, np.cross(z, x), z]) @ np.diag([0.11, 0.032, 0.045])
        M[:3, 3] = p - 0.24 * z - 0.075 * x
        self.handle.user_matrix = M
        L = float(np.linalg.norm(focal - p))
        if on and L > 1e-3 and power > 0.02:
            M = np.eye(4)
            M[:3, :3] = frame_from_z((focal - p) / L, x) @ np.diag([1.6 * sigma, 1.6 * sigma, L])
            M[:3, 3] = p
            self.jet.user_matrix = M
            self.jet.prop.opacity = float(np.clip(0.08 + 0.30 * power, 0.0, 0.45))
            self.jet.visibility = True
        else:
            self.jet.visibility = False


class SensorHead:
    """RGB-D camera and thermal camera on a mast, looking at the sheet."""

    def __init__(self, plotter: pv.Plotter, position: np.ndarray, look_at: np.ndarray, floor: float = -0.30):
        z = (look_at - position) / np.linalg.norm(look_at - position)
        R = frame_from_z(z, np.array([1.0, 0.0, 0.0]))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, position
        self.pose = T
        cube, cyl = pv.Cube().triangulate(), _unit_cylinder(32)
        plotter.add_mesh(cube.copy(), color=PALETTE["sensor"], **_material("matte")).user_matrix = \
            _box_matrix(T, [0.0, 0.0, 0.0], [0.16, 0.05, 0.05])
        for dx, color, r in ((-0.045, PALETTE["lens"], 0.012), (0.0, PALETTE["lens"], 0.008), (0.05, PALETTE["ir_lens"], 0.016)):
            c = position + R @ np.array([dx, 0.0, 0.026])
            plotter.add_mesh(cyl.copy(), color=color, **_material("metal")).user_matrix = _between(c - 0.004 * z, c + 0.008 * z, r)
        top = position + np.array([0.0, 0.0, 0.03])
        plotter.add_mesh(cyl.copy(), color=PALETTE["pedestal"], **_material("matte")).user_matrix = \
            _between(np.array([position[0], position[1] - 0.12, floor]), np.array([position[0], position[1] - 0.12, top[2] + 0.05]), 0.018)
        plotter.add_mesh(cyl.copy(), color=PALETTE["pedestal"], **_material("matte")).user_matrix = \
            _between(np.array([position[0], position[1] - 0.12, top[2] + 0.05]), top + np.array([0, 0, 0.02]), 0.014)
        plotter.add_mesh(cyl.copy(), color=PALETTE["plate"], **_material("metal")).user_matrix = \
            _between(np.array([position[0], position[1] - 0.12, floor - 0.005]), np.array([position[0], position[1] - 0.12, floor + 0.012]), 0.16)


# ----------------------------------------------------------------------------- the cell
class Scene:
    def __init__(self, sim, size=(1150, 980), shadows: bool = True, ssaa: bool = True,
                 sheet_colors: dict | None = None):
        self.sim = sim
        mesh, mat = sim.mesh, sim.mat
        self.mesh = mesh
        p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        p.set_background(PALETTE["bg_bottom"], top=PALETTE["bg_top"])
        self.plotter = p
        self.T_range = (sim.cfg.T_amb, mat.T_hi + 20.0)
        self.cmap = sheet_cmap(sim.cfg.T_amb, mat.T_g, mat.T_lo, mat.T_form, mat.T_hi, self.T_range[1],
                               **(sheet_colors or {}))
        c = sim.plant.x.mean(axis=0)
        self.centre = c
        # floor with tiles, and the studio lights
        floor = pv.Plane(center=(c[0], c[1], -0.30), direction=(0, 0, 1), i_size=6.0, j_size=6.0,
                         i_resolution=24, j_resolution=24)
        tiles = (np.floor((floor.cell_centers().points[:, 0] - c[0]) / 0.25) + np.floor((floor.cell_centers().points[:, 1] - c[1]) / 0.25)) % 2
        floor.cell_data["tile"] = tiles
        p.add_mesh(floor, scalars="tile", cmap=[PALETTE["floor"], "#d1d6dc"], show_scalar_bar=False,
                   **_material("matte"))
        for pos, intensity, color in (((c[0] - 1.6, c[1] - 2.2, 3.2), 0.85, "#fff6ea"),
                                      ((c[0] + 2.4, c[1] - 0.8, 2.0), 0.35, "#e8f0ff"),
                                      ((c[0] + 0.4, c[1] + 2.6, 2.6), 0.45, "#ffffff")):
            light = pv.Light(position=pos, focal_point=tuple(c), color=color, intensity=intensity)
            light.positional = True
            light.cone_angle = 60.0
            p.add_light(light)
        p.add_light(pv.Light(light_type="headlight", intensity=0.18))
        # sheet, outline, target ghost, features
        faces = np.hstack([np.full((len(mesh.F), 1), 3), mesh.F]).ravel()
        self.sheet = pv.PolyData(sim.plant.x.copy(), faces)
        self.sheet["T"] = sim.plant.T.copy()
        p.add_mesh(self.sheet, scalars="T", cmap=self.cmap, clim=self.T_range, show_scalar_bar=False,
                   smooth_shading=True, specular=0.35, specular_power=30, ambient=0.25, diffuse=0.8)
        self.edges = self.sheet.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
        self.edge_actor = p.add_mesh(self.edges, color="#4b5563", line_width=1.6)
        self.target = pv.PolyData(sim.Y_al.copy(), faces)
        p.add_mesh(self.target, color=PALETTE["target"], opacity=0.13, smooth_shading=True)
        p.add_mesh(self.target.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False),
                   color=PALETTE["target"], line_width=2.0, opacity=0.75)
        self.roi_actor = None
        self.feat = pv.PolyData(sim.plant.x[sim.features].copy())
        self.feat_glyph = self.feat.glyph(geom=pv.Sphere(radius=0.0022), scale=False, orient=False)
        p.add_mesh(self.feat_glyph, color=PALETTE["feature"], **_material("plastic"))
        p.add_mesh(pv.PolyData(sim.Y_al[sim.features]).glyph(geom=pv.Sphere(radius=0.0018), scale=False, orient=False),
                   color=PALETTE["target"], **_material("plastic"))
        self.focal = p.add_mesh(pv.Sphere(radius=1.0), color=PALETTE["focal"], ambient=0.6)
        # robots, tools, sensors
        self.arms = [UR10Visual(p, sim.arms[0]), UR10Visual(p, sim.arms[1]), UR10Visual(p, sim.gun)]
        self.grippers = [GripperVisual(p, sim.s.thickness) for _ in range(2)]
        self.gun = HeatGunVisual(p)
        cam_pos = c + np.array([0.30, -0.36, 0.62])           # front-right, clear of the main views
        self.sensor = SensorHead(p, cam_pos, c)
        self.camera_pose = (cam_pos, c)
        if ssaa:
            p.enable_anti_aliasing("ssaa")
        if shadows:                                             # screen-space ambient occlusion (contact shading)
            try:
                p.enable_ssao(radius=0.08, bias=0.005, kernel_size=128, blur=True)
            except Exception:                                   # noqa: BLE001  (no SSAO support)
                pass

    # ------------------------------------------------------------------ cameras
    def set_view(self, azimuth: float = 0.0, elevation: float = 24.0, distance: float = 1.55,
                 target_offset=(0.0, 0.0, 0.02), view_angle: float = 30.0) -> None:
        """Camera on a sphere around the sheet: azimuth from the front (-y), elevation above the horizon."""
        c = self.centre + np.asarray(target_offset, float)
        az, el = np.deg2rad(azimuth - 90.0), np.deg2rad(elevation)
        eye = c + distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.plotter.camera_position = [tuple(eye), tuple(c), (0, 0, 1)]
        self.plotter.camera.view_angle = view_angle

    def update(self, fr: dict) -> None:
        sim, p = self.sim, self.plotter
        self.sheet.points = fr["x"].astype(float)
        self.sheet["T"] = fr["T"].astype(float)
        self.sheet.compute_normals(inplace=True, split_vertices=False)
        self.edge_actor.mapper.dataset.copy_from(self.sheet.extract_feature_edges(
            boundary_edges=True, feature_edges=False, manifold_edges=False))
        # outline of Omega_ROI on the deformed sheet: the iso-line of T* half-way to T_f, lifted along the normal
        if self.roi_actor is not None:
            p.remove_actor(self.roi_actor)
            self.roi_actor = None
        Ts = np.asarray(fr["T_star"], float)
        level = sim.cfg.T_amb + 0.5 * (sim.mat.T_form - sim.cfg.T_amb)
        if Ts.min() < level < Ts.max():
            self.sheet["Ts"] = Ts
            iso = self.sheet.contour([level], scalars="Ts")
            if iso.n_points:
                if "Normals" in iso.point_data:
                    iso.points = iso.points + 0.0018 * iso.point_data["Normals"]
                self.roi_actor = p.add_mesh(iso, color=PALETTE["roi"], line_width=4.0, render_lines_as_tubes=True)
        self.feat.points = fr["x"][sim.features].astype(float)
        self.feat_glyph.copy_from(self.feat.glyph(geom=pv.Sphere(radius=0.0022), scale=False, orient=False))
        for k in range(3):
            self.arms[k].update(fr["q"][k])
        for g in range(2):
            self.grippers[g].update(fr["grippers"][g], open_=not fr["active"][g])
        from .thermal import efficiency, kernel_width
        heater, d = sim.heater, float(fr["d"])
        on = bool(fr["gun_on"])
        self.gun.update(fr["nozzle"], fr["focal"], float(kernel_width(d, heater)), float(efficiency(d, heater) / heater.eta_max), on)
        M = np.eye(4)
        M[:3, :3] *= 0.0032 if on else 1e-6
        M[:3, 3] = fr["focal"]
        self.focal.user_matrix = M

    def render(self, fr: dict, **view) -> np.ndarray:
        self.update(fr)
        self.set_view(**view)
        self.plotter.render()                                   # the AA/SSAO passes otherwise lag one frame
        return self.plotter.screenshot(None, return_img=True)

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixel coordinates (column, row from the top) of world points in the last rendered view."""
        W, H = self.plotter.window_size
        cam = self.plotter.renderer.GetActiveCamera()
        M = cam.GetCompositeProjectionTransformMatrix(W / H, -1.0, 1.0)
        A = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])
        P = np.c_[np.atleast_2d(np.asarray(points, float)), np.ones(len(np.atleast_2d(points)))] @ A.T
        ndc = P[:, :2] / P[:, 3:4]
        return np.c_[(ndc[:, 0] + 1.0) * 0.5 * W, (1.0 - (ndc[:, 1] + 1.0) * 0.5) * H]

    def close(self) -> None:
        self.plotter.close()


# ----------------------------------------------------------------------------- thermal camera
class ThermalCamera:
    """Radiometric image of the thermal camera: the scene rendered without lighting through a linear grey
    map of temperature, read back as a temperature per pixel. The arms, the jaws, and the heat gun are drawn
    at their own (constant) temperatures; the hot air of the jet is transparent in the LWIR band."""

    def __init__(self, sim, camera_pose, size=(320, 240), T_range=None, view_angle: float = 30.0,
                 noise: float | None = None, seed: int = 3):
        mesh, mat = sim.mesh, sim.mat
        self.sim = sim
        self.T_lo, self.T_hi = T_range or (sim.cfg.T_amb - 4.0, mat.T_hi + 25.0)
        self.size = size
        self.noise = sim.cfg.sensing.sigma_T if noise is None else noise
        self.rng = np.random.default_rng(seed)
        p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        p.set_background("black")
        kw = dict(cmap="gray", clim=(self.T_lo, self.T_hi), show_scalar_bar=False, lighting=False,
                  interpolate_before_map=True)
        faces = np.hstack([np.full((len(mesh.F), 1), 3), mesh.F]).ravel()
        self.sheet = pv.PolyData(sim.plant.x.copy(), faces)
        self.sheet["T"] = sim.plant.T.copy()
        p.add_mesh(self.sheet, scalars="T", **kw)
        c = sim.plant.x.mean(axis=0)
        floor = pv.Plane(center=(c[0], c[1], -0.30), direction=(0, 0, 1), i_size=6, j_size=6)
        floor["T"] = np.full(floor.n_points, sim.cfg.T_amb - 1.5)
        p.add_mesh(floor, scalars="T", **kw)
        self.parts = []                                 # (actor, temperature) of the robots and tools
        self.arms = [UR10Visual(p, sim.arms[0]), UR10Visual(p, sim.arms[1]), UR10Visual(p, sim.gun)]
        self.grippers = [GripperVisual(p, sim.s.thickness) for _ in range(2)]
        self.gun = HeatGunVisual(p)
        temps = {"housing": sim.cfg.T_amb + 9.0, "cap": sim.cfg.T_amb + 6.0, "link": sim.cfg.T_amb + 2.0,
                 "base": sim.cfg.T_amb + 4.0, "flange": sim.cfg.T_amb + 3.0, "pedestal": sim.cfg.T_amb + 0.5,
                 "gripper": sim.cfg.T_amb + 5.0, "finger": sim.cfg.T_amb + 2.5, "pad": sim.cfg.T_amb + 3.0,
                 "gun": 48.0, "nozzle": 260.0, "tip": 330.0}
        kinds = {"motor": temps["housing"], "cap": temps["cap"], "link": temps["link"], "pedestal": temps["pedestal"],
                 "gripper": temps["gripper"], "finger": temps["finger"]}
        for visual in self.arms + self.grippers:
            for actor, kind in visual.parts:
                self._thermal(actor, kinds[kind])
        for a in (self.gun.body, self.gun.rear, self.gun.handle):
            self._thermal(a, temps["gun"])
        self._thermal(self.gun.barrel, temps["nozzle"])
        self._thermal(self.gun.tip, temps["tip"])
        self.gun.jet.visibility = False                   # hot air: invisible in the LWIR band (kept off in image())
        pos, focal = camera_pose
        p.camera_position = [tuple(pos), tuple(focal), (0, 0, 1)]
        p.camera.view_angle = view_angle
        self.plotter = p

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixel coordinates (column, row from the top) of world points in the thermal image."""
        W, H = self.size
        cam = self.plotter.renderer.GetActiveCamera()
        M = cam.GetCompositeProjectionTransformMatrix(W / H, -1.0, 1.0)
        A = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])
        P = np.c_[np.asarray(points, float), np.ones(len(points))] @ A.T
        ndc = P[:, :2] / P[:, 3:4]
        return np.c_[(ndc[:, 0] + 1.0) * 0.5 * W, (1.0 - (ndc[:, 1] + 1.0) * 0.5) * H]

    def _thermal(self, actor, T: float) -> None:
        g = float(np.clip((T - self.T_lo) / (self.T_hi - self.T_lo), 0.0, 1.0))
        actor.prop.color = (g, g, g)
        actor.prop.lighting = False
        actor.prop.ambient, actor.prop.diffuse, actor.prop.specular = 1.0, 0.0, 0.0
        actor.prop.opacity = 1.0

    def image(self, fr: dict) -> np.ndarray:
        """Temperature image [C] of the stored frame (rows top to bottom)."""
        sim = self.sim
        self.sheet.points = fr["x"].astype(float)
        self.sheet["T"] = fr["T"].astype(float)
        for k in range(3):
            self.arms[k].update(fr["q"][k])
        for g in range(2):
            self.grippers[g].update(fr["grippers"][g], open_=not fr["active"][g])
        from .thermal import kernel_width
        self.gun.update(fr["nozzle"], fr["focal"], float(kernel_width(float(fr["d"]), sim.heater)), 0.0, False)
        self.plotter.render()
        rgb = self.plotter.screenshot(None, return_img=True).astype(float)
        T = self.T_lo + (self.T_hi - self.T_lo) * rgb[..., 0] / 255.0
        return T + self.noise * self.rng.standard_normal(T.shape)

    def close(self) -> None:
        self.plotter.close()


def thermal_rgb(T: np.ndarray, T_min: float, T_max: float) -> np.ndarray:
    """LWIR-style colouring (ironbow) of a temperature image."""
    x = np.clip((T - T_min) / max(T_max - T_min, 1e-6), 0.0, 1.0)
    return (255 * IRONBOW(x)[..., :3]).astype(np.uint8)
