"""Clean 3D views of the cell for the paper figures (Figs. 1 and 2).

The robots, grippers, heat gun, and sensor head are the visuals of thermoshape.render (official UR10 and
Robotiq 2F-85 meshes), drawn here on a white background without the floor of the videos, so that the
renders sit on the pastel panels of the figures. The thin overlays (outline of Omega_ROI, outline of the
target, focal point, normal, frames) are not drawn in 3D: `Cell.overlay` returns their pixel coordinates
and whether each point is visible (depth test against the z-buffer), and matplotlib draws them as vector
lines in the style of the other figures (dotted teal outline of Omega_ROI, dashed target).

    cell = Cell(sim, size=(2000, 1500), parts=("arms", "grippers", "gun", "sensor"), sheet=cfg["sheet"])
    rgba = cell.render(frame, camera)             # RGBA image, transparent background
    uv, vis = cell.overlay(points)                # pixel coordinates (column, row) and visibility

The sheet is coloured with the temperature map of the videos, except below T_g, where the paper figures use
the darker cold colours of style.yaml (`sheet: {cold, mid}`): the light sheet of the videos is hard to tell
from a white background.

Frames store the joint angles of the run. If the tools of the arms changed after the run was saved (the
TCP no longer matches the stored gripper or nozzle pose), the joint angles are solved again by IK, seeded
with the stored ones, so that the figures can be regenerated with new robot visuals without new runs.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap, to_rgb

pv.OFF_SCREEN = True


def sheet_style(sheet: dict | None) -> dict:
    """The colours of the cold sheet set in style.yaml (`sheet: {cold, mid}`), without the unset ones; passed
    to thermoshape.render.sheet_cmap, so that the paper figures share one colour map (the videos keep theirs)."""
    return {k: v for k, v in (sheet or {}).items() if k in ("cold", "mid") and v}


def figure_cmap(sim, sheet: dict | None = None):
    """Colour map of the sheet temperature in the paper figures, and its range (ambient to above the window)."""
    from thermoshape.render import sheet_cmap
    mat, T0 = sim.mat, sim.cfg.T_amb
    return sheet_cmap(T0, mat.T_g, mat.T_lo, mat.T_form, mat.T_hi, mat.T_hi + 20.0, **sheet_style(sheet)), \
        (T0, mat.T_hi + 20.0)


def sheet_colors(sim, T: np.ndarray, chi: np.ndarray | None = None, mode: str = "temperature",
                 sheet: dict | None = None, target: str = "#9dbce6") -> np.ndarray:
    """RGB per node: the temperature colour map, the target colour, or the cold material tinted by the
    degradation variable chi (amber to brown)."""
    if mode == "temperature":
        cm, (T0, T1) = figure_cmap(sim, sheet)
        return cm(np.clip((np.asarray(T, float) - T0) / (T1 - T0), 0.0, 1.0))[:, :3]
    if mode == "target":
        return np.tile(np.array(to_rgb(target)), (len(T), 1))
    cold = sheet_style(sheet).get("cold", "#e9eef2")
    if chi is None or mode == "cold":
        return np.tile(np.array(to_rgb(cold)), (len(T), 1))
    burnt = LinearSegmentedColormap.from_list("chi", [cold, "#e9d8a6", "#c98a3c", "#7a3b14"])
    return burnt(np.clip(np.asarray(chi, float), 0.0, 1.0))[:, :3]


class Cell:
    def __init__(self, sim, size=(1800, 1350), parts=("arms", "grippers", "gun", "sensor"), ssaa: bool = True,
                 ao: bool = True, light: float = 1.0, sheet: dict | None = None, target: str = "#9dbce6",
                 mast: bool = True):
        """`sheet`: colours of the cold sheet (style.yaml); `target`: colour of the sheet drawn as the target
        shape; `mast`: draw the mast of the sensor head (False: the head alone)."""
        from thermoshape.render import GripperVisual, HeatGunVisual, SensorHead, UR10Visual
        self.sim, self.parts = sim, set(parts)
        self.sheet_colors, self.target_color = sheet, target
        p = pv.Plotter(off_screen=True, window_size=tuple(size), lighting="none")
        p.set_background("white")
        self.plotter = p
        c = sim.plant.x.mean(axis=0)
        self.centre = c
        for pos, intensity, color in (((c[0] - 1.6, c[1] - 2.2, 3.2), 0.80 * light, "#fffaf2"),
                                      ((c[0] + 2.4, c[1] - 0.8, 2.0), 0.40 * light, "#eef3ff"),
                                      ((c[0] + 0.4, c[1] + 2.6, 2.6), 0.45 * light, "#ffffff")):
            lt = pv.Light(position=pos, focal_point=tuple(c), color=color, intensity=intensity)
            lt.positional = True
            lt.cone_angle = 70.0
            p.add_light(lt)
        p.add_light(pv.Light(light_type="headlight", intensity=0.22 * light))
        faces = np.hstack([np.full((len(sim.mesh.F), 1), 3), sim.mesh.F]).ravel()
        self.sheet = pv.PolyData(sim.plant.x.copy(), faces)
        self.sheet["rgb"] = np.zeros((sim.mesh.n, 3), np.uint8)
        p.add_mesh(self.sheet, scalars="rgb", rgb=True, smooth_shading=True, specular=0.25, specular_power=25,
                   ambient=0.30, diffuse=0.75)
        self.rim = self.sheet.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
        self.rim_actor = p.add_mesh(self.rim, color="#5b6470", line_width=1.2)
        self.arms = [UR10Visual(p, a) for a in (*sim.arms, sim.gun)] if "arms" in self.parts else []
        if "arms" in self.parts and "gun" not in self.parts:
            for actor, _ in self.arms[2].parts:
                actor.visibility = False
        self.grippers = [GripperVisual(p, sim.s.thickness) for _ in range(2)] if "grippers" in self.parts else []
        self.gun = HeatGunVisual(p) if "gun" in self.parts else None
        self.sensor = None
        if "sensor" in self.parts:
            cam_pos = c + np.array([0.30, -0.36, 0.62])
            before = set(p.renderer.actors)
            self.sensor = SensorHead(p, cam_pos, c)
            if not mast:                                         # the head alone: hide its mast and base plate
                from thermoshape.render import PALETTE
                hide = {tuple(np.round(to_rgb(PALETTE[k]), 3)) for k in ("pedestal", "plate")}
                for name, actor in p.renderer.actors.items():
                    if name not in before and tuple(np.round(actor.prop.color.float_rgb, 3)) in hide:
                        actor.visibility = False
        if ssaa:
            p.enable_anti_aliasing("ssaa")
        if ao:
            try:
                p.enable_ssao(radius=0.06, bias=0.004, kernel_size=128, blur=True)
            except Exception:  # noqa: BLE001  (no SSAO support)
                pass

    # ------------------------------------------------------------------ state
    def _joints(self, fr: dict) -> list:
        """Joint angles of the three arms, re-solved when the stored TCP no longer matches the tools."""
        sim, out = self.sim, []
        targets = [fr["grippers"][0], fr["grippers"][1], fr["nozzle"]]
        for arm, q, T in zip((*sim.arms, sim.gun), fr["q"], targets):
            q = np.asarray(q, float)
            if np.linalg.norm(arm.tcp(q)[:3, 3] - np.asarray(T)[:3, 3]) > 1e-3:
                # seeded first with the placed (collision-checked) configuration of the arm, which wins ties
                q, _ = arm.ik(np.asarray(T, float), [np.asarray(arm.q, float), q])
            out.append(q)
        return out

    def update(self, fr: dict, color: str = "temperature", chi_key: str = "chi", x_key: str = "x") -> None:
        sim = self.sim
        x = np.asarray(fr[x_key], float)
        self.sheet.points = x
        rgb = sheet_colors(sim, fr["T"], fr.get(chi_key), color, sheet=self.sheet_colors, target=self.target_color)
        self.sheet["rgb"] = (255 * rgb).astype(np.uint8)
        self.sheet.compute_normals(inplace=True, split_vertices=False)
        self.rim_actor.mapper.dataset.copy_from(self.sheet.extract_feature_edges(
            boundary_edges=True, feature_edges=False, manifold_edges=False))
        if self.arms:
            q = self._joints(fr)
            for k, arm in enumerate(self.arms):
                arm.update(q[k])
        for g, grip in enumerate(self.grippers):
            grip.update(np.asarray(fr["grippers"][g], float), open_=not fr["active"][g])
        if self.gun is not None:
            from thermoshape.thermal import efficiency, kernel_width
            heater, d = sim.heater, float(fr["d"])
            self.gun.update(np.asarray(fr["nozzle"], float), np.asarray(fr["focal"], float),
                            float(kernel_width(d, heater)), float(efficiency(d, heater) / heater.eta_max),
                            bool(fr["gun_on"]))

    # ------------------------------------------------------------------ views
    def set_view(self, azimuth: float = 0.0, elevation: float = 24.0, distance: float = 1.55,
                 target_offset=(0.0, 0.0, 0.02), view_angle: float = 30.0, roll: float = 0.0) -> None:
        """Camera on a sphere around the sheet: azimuth from the front (-y), elevation above the horizon."""
        c = self.centre + np.asarray(target_offset, float)
        az, el = np.deg2rad(azimuth - 90.0), np.deg2rad(elevation)
        eye = c + distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        self.plotter.camera_position = [tuple(eye), tuple(c), (0, 0, 1)]
        self.plotter.camera.view_angle = view_angle
        if roll:
            self.plotter.camera.roll += roll

    def add_surface(self, points: np.ndarray, color: str, opacity: float = 0.35) -> None:
        """Another state of the sheet (the target shape) as a translucent surface, for comparisons in one view."""
        faces = np.hstack([np.full((len(self.sim.mesh.F), 1), 3), self.sim.mesh.F]).ravel()
        self.plotter.add_mesh(pv.PolyData(np.asarray(points, float), faces), color=color, opacity=opacity,
                              smooth_shading=True, ambient=0.45, diffuse=0.6, specular=0.0)

    def ray(self, fx: float, fy: float) -> tuple[np.ndarray, np.ndarray]:
        """Eye and unit direction of the ray through a point of the image (fractions of its width and height,
        from the top left), for the current camera."""
        cam = self.plotter.camera
        eye, focal, up = (np.asarray(v, float) for v in (cam.position, cam.focal_point, cam.up))
        W, H = self.plotter.window_size
        fwd = (focal - eye) / np.linalg.norm(focal - eye)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        upc = np.cross(right, fwd)
        tv = np.tan(np.deg2rad(cam.view_angle) / 2.0)
        d = fwd + (2.0 * fx - 1.0) * tv * (W / H) * right + (1.0 - 2.0 * fy) * tv * upc
        return eye, d / np.linalg.norm(d)

    def add_head(self, position, look_at, scale: float = 1.0) -> np.ndarray:
        """The RGB-D and thermal camera head alone (as in thermoshape.render.SensorHead, without its mast),
        scaled, at a position and looking at a point; returns its pose. For figures that show the camera
        where it is not in the cell (a close-up), as a reminder of the sensing."""
        from thermoshape.geometry import frame_from_z
        from thermoshape.render import PALETTE, _between, _box_matrix, _material, _unit_cylinder
        p, s = self.plotter, float(scale)
        pos, at = np.asarray(position, float), np.asarray(look_at, float)
        z = (at - pos) / np.linalg.norm(at - pos)
        R = frame_from_z(z, np.array([1.0, 0.0, 0.0]))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pos
        cyl = _unit_cylinder(32)
        p.add_mesh(pv.Cube().triangulate(), color=PALETTE["sensor"], **_material("matte")).user_matrix = \
            _box_matrix(T, [0.0, 0.0, 0.0], [0.16 * s, 0.05 * s, 0.05 * s])
        for dx, key, r in ((-0.045, "lens", 0.012), (0.0, "lens", 0.008), (0.05, "ir_lens", 0.016)):
            c = pos + R @ (np.array([dx, 0.0, 0.026]) * s)
            p.add_mesh(cyl.copy(), color=PALETTE[key], **_material("metal")).user_matrix = \
                _between(c - 0.004 * s * z, c + 0.008 * s * z, r * s)
        return T

    def render(self, fr: dict, camera: dict, color: str = "temperature", x_key: str = "x",
               background: str | None = None) -> np.ndarray:
        """Image of a frame: RGB on `background` (the colour of the panel it is placed on, so that the
        anti-aliased silhouettes blend with it), or RGBA with a transparent background if None."""
        self.update(fr, color=color, x_key=x_key)
        self.set_view(**camera)
        self.plotter.set_background(background or "white")
        self.plotter.render()
        self.plotter.render()                                   # the AA/SSAO passes otherwise lag one frame
        img = self.plotter.screenshot(None, transparent_background=background is None, return_img=True)
        self._zbuf = self._zbuffer()
        return img

    def _zbuffer(self) -> np.ndarray:
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
        W, H = self.plotter.window_size
        arr = vtk.vtkFloatArray()
        self.plotter.ren_win.GetZbufferData(0, 0, W - 1, H - 1, arr)
        return np.flipud(vtk_to_numpy(arr).astype(float).reshape(H, W))

    def overlay(self, points: np.ndarray, tol: float = 2e-4, radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (column, row from the top) of world points in the last render, and whether
        each is visible (not behind anything drawn; a small neighbourhood is checked)."""
        P = np.atleast_2d(np.asarray(points, float))
        W, H = self.plotter.window_size
        cam = self.plotter.renderer.GetActiveCamera()
        M = cam.GetCompositeProjectionTransformMatrix(W / H, -1.0, 1.0)
        A = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])
        Q = np.c_[P, np.ones(len(P))] @ A.T
        ndc = Q[:, :3] / Q[:, 3:4]
        u = (ndc[:, 0] + 1.0) * 0.5 * W
        v = (1.0 - (ndc[:, 1] + 1.0) * 0.5) * H
        zd = 0.5 * (ndc[:, 2] + 1.0)                             # window depth in [0, 1]
        vis = np.zeros(len(P), bool)
        z = self._zbuf
        for i in range(len(P)):
            r, c = int(round(v[i])), int(round(u[i]))
            if 0 <= r < H and 0 <= c < W:
                win = z[max(r - radius, 0):r + radius + 1, max(c - radius, 0):c + radius + 1]
                vis[i] = zd[i] <= win.max() + tol
        return np.c_[u, v], vis

    def close(self) -> None:
        self.plotter.close()


# ----------------------------------------------------------------------------- thermal camera
def thermal_camera(sim, centre, size=(960, 720), view_angle: float = 26.0):
    """The thermal camera of the cell (on the sensor head, as in the videos), without noise."""
    from thermoshape.render import ThermalCamera
    pose = (np.asarray(centre) + np.array([0.30, -0.36, 0.62]), np.asarray(centre))
    return ThermalCamera(sim, pose, size=tuple(size), view_angle=view_angle, noise=0.0)


def sheet_box(cam, xs, margin: float, aspect: float) -> tuple:
    """Pixel box (u0, v0, w, h) around the sheet over several frames, grown by a margin and to an aspect."""
    uv = np.vstack([cam.project(np.asarray(x, float)) for x in xs])
    (u0, v0), (u1, v1) = uv.min(axis=0), uv.max(axis=0)
    cu, cv, w, h = 0.5 * (u0 + u1), 0.5 * (v0 + v1), (u1 - u0) * (1 + 2 * margin), (v1 - v0) * (1 + 2 * margin)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    W, H = cam.size
    if w > W:
        w, h = W, W / aspect
    if h > H:
        w, h = H * aspect, H
    u0, v0 = int(np.clip(cu - w / 2, 0, W - w)), int(np.clip(cv - h / 2, 0, H - h))
    return u0, v0, int(w), int(h)


def thermal_images(sim, frames, cell, aspect: float, margin: float = 0.08, size=(960, 720),
                   view_angle: float = 26.0, outlines: bool = False):
    """Temperature images [C] of frames, cropped to one box around the sheet; and the display range.
    With outlines=True, also the outline of the sheet in each image (pixels of the crop): at ambient
    temperature the sheet is as dark as the background in LWIR, and the outline keeps its shape readable."""
    cam = thermal_camera(sim, cell.centre, size, view_angle)
    u0, v0, w, h = sheet_box(cam, [f["x"] for f in frames], margin, aspect)
    out, lines = [], []
    for fr in frames:
        T = cam.image({**fr, "q": np.array(cell._joints(fr))})
        out.append(T[v0:v0 + h, u0:u0 + w])
        lines.append([cam.project(line) - np.array([u0, v0]) for line in boundary(sim, fr["x"])])
    rng = (cam.T_lo, cam.T_hi)
    cam.close()
    return (out, rng, lines) if outlines else (out, rng)


# ----------------------------------------------------------------------------- overlays on the sheet
def iso_lines(sim, x: np.ndarray, field: np.ndarray, level: float, lift: float = 0.0015) -> list[np.ndarray]:
    """Iso-lines of a nodal field on the deformed sheet (3D polylines), lifted along the normal."""
    faces = np.hstack([np.full((len(sim.mesh.F), 1), 3), sim.mesh.F]).ravel()
    m = pv.PolyData(np.asarray(x, float), faces)
    m["f"] = np.asarray(field, float)
    m = m.compute_normals(point_normals=True, cell_normals=False, split_vertices=False)
    if not (m["f"].min() < level < m["f"].max()):
        return []
    iso = m.contour([level], scalars="f")
    if not iso.n_points:
        return []
    if "Normals" in iso.point_data:
        iso.points = iso.points + lift * iso.point_data["Normals"]
    return polylines(iso)


def polylines(poly: pv.PolyData) -> list[np.ndarray]:
    """Chains the line segments of a PolyData into ordered polylines."""
    poly = poly.strip() if hasattr(poly, "strip") else poly
    lines, out, i = np.asarray(poly.lines), [], 0
    while i < len(lines):
        n = lines[i]
        out.append(poly.points[lines[i + 1:i + 1 + n]])
        i += n + 1
    return out


def boundary(sim, x: np.ndarray) -> list[np.ndarray]:
    faces = np.hstack([np.full((len(sim.mesh.F), 1), 3), sim.mesh.F]).ravel()
    m = pv.PolyData(np.asarray(x, float), faces)
    return polylines(m.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False))


def project_polyline(cell: Cell, pts: np.ndarray, offset=(0.0, 0.0), scale: float = 1.0) -> list[np.ndarray]:
    """Visible runs (pixel polylines) of a 3D polyline in the last render of `cell`, shifted by the crop
    offset and scaled (when the image is shown downsampled)."""
    uv, vis = cell.overlay(pts)
    uv = (uv - np.asarray(offset, float)) * scale
    out, cur = [], []
    for i in range(len(uv)):
        if vis[i]:
            cur.append(uv[i])
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return [r for r in out if len(r) > 1]
