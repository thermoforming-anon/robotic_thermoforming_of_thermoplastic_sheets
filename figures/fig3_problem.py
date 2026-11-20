"""Fig. 3: the problem formulation (Sec. III-A), in one column.

Top: the material domain Omega of the sheet, flat, coloured by the temperature (which lives on Omega, as the
heat equation (1)), with its nodes, the grasp regions G_g, a material node x_i, and the focal point p of the heat
gun. Bottom: the deformed sheet surface phi(Omega, t) at the same instant, rendered as in Figs. 1 and 2, with vector
overlays: the measured mesh X (nodes), the target shape Y (dashed), the frame (R_1, c_1) and the twist
u_1 = [v_1; omega_1] of gripper 1 (commands, ink), the wrench w_2 = [f_2; m_2] on gripper 2 (measurement, red),
the jet with the normal n and the standoff d, the images phi(x_i, t) and phi(p, t), and the RGB-D and thermal
camera. A curved arrow, the deformation map phi(., t), links x_i to phi(x_i, t). Each tag sits right next to
the element it names, without a line to it (as in all the figures). Settings in fig3_problem.yaml.

    python fig3_problem.py               # the render is cached in .cache/ (--rerender to redo it)
    python fig3_problem.py --grid        # with a millimetre grid, to place the labels
"""
from __future__ import annotations

import sys

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib.tri import Triangulation

from cell3d import Cell, boundary, figure_cmap, project_polyline
from common import Frames, cached, config, latex, light_simulation, run, save, style
from diagram import Canvas

MM = 1.0 / 25.4


def _text(t):
    return "\n".join(t) if isinstance(t, (list, tuple)) else t


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _direction(spec, value) -> np.ndarray:
    """Unit direction of a glyph: that of the run at this instant ('run') or the vector given."""
    return _unit(value if isinstance(spec, str) and spec == "run" else spec)


def _ring(c, axis, radius, span, phase=0.0, n=60):
    """Points of a circular arc about `axis` through c, in the right-hand sense (the curved arrows of omega_1
    and m_2); span and phase in turns of pi."""
    a = _unit(axis)
    e1 = _unit(np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0]))
    e2 = np.cross(a, e1)
    th = np.pi * (phase + np.linspace(0.0, span, n))
    return c + radius * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def _bezier(p0, p1, p2, p3, n=80):
    s = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - s) ** 3 * p0 + 3 * (1 - s) ** 2 * s * p1 + 3 * (1 - s) * s ** 2 * p2 + s ** 3 * p3


# ----------------------------------------------------------------------------- data and render (cached)
def frame_data(cfg: dict) -> dict:
    F = Frames(cfg, cfg["run"])
    fr = dict(F.at(cfg["time"]))
    R = run(cfg, cfg["run"])
    k = int(np.argmin(np.abs(R["t"] - fr["t"])))
    return {"fr": fr, "u": np.asarray(R["u"][k], float)}


def render_cell(cfg: dict) -> dict:
    m = cfg["cell"]
    gl = m["glyphs"]
    D = frame_data(cfg)
    fr, u = D["fr"], D["u"]
    sim = light_simulation(cfg["run"])
    cell = Cell(sim, size=tuple(m["render_size"]), parts=tuple(m["parts"]), sheet=cfg.get("sheet"))
    pts = {}
    hd = m.get("camera_head")
    if hd:                                                    # camera head drawn where the view has room
        cell.set_view(**m["camera"])
        eye, ray = cell.ray(*hd["at"])
        x_mid = np.asarray(fr["x"], float).mean(axis=0)
        at = x_mid + hd.get("face", 0.0) * (eye - x_mid)      # turned toward the viewer, so the lenses show
        pts["head"] = cell.add_head(eye + hd["depth"] * ray, at, scale=hd["scale"])[:3, 3]
    img = cell.render(fr, m["camera"], background=m["panel"]["color"])[..., :3]
    x = np.asarray(fr["x"], float)
    X0 = sim.mesh.X
    node = int(np.argmin(np.linalg.norm(X0 - np.asarray(cfg["domain"]["node"]), axis=1)))
    noz = np.asarray(fr["nozzle"], float)
    g1, g2 = (np.asarray(fr["grippers"][g], float) for g in (0, 1))
    focal = np.asarray(fr["focal"], float)
    n = _unit(noz[:3, 3] - focal)                             # the standoff is measured along the normal
    c1, c2 = g1[:3, 3], g2[:3, 3]
    w = np.asarray(fr["wrench"], float)
    v1, f2 = _direction(gl["v1"], u[0:3]), _direction(gl["f2"], w[6:9])
    L, l = gl["arrow_len"], gl["frame_len"]
    pts.update({"nozzle": noz[:3, 3], "focal": focal,
                "normal": focal + gl["normal_len"] * n, "node3d": x[node], "c1": c1, "c2": c2,
                "v1": c1 + L * v1, "f2": c2 + L * f2})
    for k in range(3):
        pts[f"R1_{k}"] = c1 + l * g1[:3, k]
    names = list(pts)
    uv, _ = cell.overlay(np.array([pts[k] for k in names]))
    anchors = {k: uv[i] for i, k in enumerate(names)}
    rings = {}
    for key, c, spec, val in (("om1", c1, gl["omega1"], u[3:6]), ("m2", c2, gl["m2"], w[9:12])):
        rr = gl["rings"][key]
        rings[key] = cell.overlay(_ring(c, _direction(spec, val), rr["radius"], rr["span"], rr["phase"]))[0]
    target = [r for line in boundary(sim, sim.Y_al) for r in project_polyline(cell, line)]
    muv, mvis = cell.overlay(x)
    cell.close()
    return {"img": img, "anchors": anchors, "rings": rings, "target": target, "mesh_uv": muv, "mesh_vis": mvis,
            "node": node}


# ----------------------------------------------------------------------------- drawing helpers
def _halo(lw: float, extra: float = 1.1):
    return [pe.withStroke(linewidth=lw + extra, foreground="white")]


def _curve_arrow(cv: Canvas, P, color, lw=0.6, head_len=1.1, head_w=0.8, zorder=8.0, halo=False):
    """Curve with a filled head at its end; the curve is trimmed by arc length, so the head never folds back."""
    P = np.asarray(P, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    Q = P[s <= s[-1] - 0.9 * head_len]
    cv.ax.plot(Q[:, 0], Q[:, 1], color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="round", zorder=zorder,
               path_effects=_halo(lw, 1.4) if halo else None)
    end = P[-1]
    d = _unit(end - Q[-1])
    nrm = np.array([-d[1], d[0]])
    tri = [end, end - d * head_len + nrm * head_w / 2, end - d * head_len - nrm * head_w / 2]
    cv.ax.add_patch(Polygon(tri, closed=True, fc=color, ec="white" if halo else "none", lw=0.4 if halo else 0.0,
                            zorder=zorder))


def _color(cfg: dict, c: str | None) -> str:
    return cfg["colors"].get(c, c) if c else cfg["text"]["ink"]


def _tag(cv: Canvas, cfg: dict, co: dict, bg: str) -> None:
    """Tag at co['xy'] (vertically centred; ha from co), right next to the element it names, without a line to
    it; a light backing of the panel colour keeps it legible where it overlaps the render."""
    cv.text(co["xy"], _text(co["text"]), size=cfg["text"]["small"], color=_color(cfg, co.get("color")),
            ha=co.get("ha", "left"), va="center", linespacing=1.12, zorder=7.5,
            bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.5", fc=bg, ec="none", alpha=0.85))


def _grid(cv: Canvas) -> None:
    for v in np.arange(0, cv.W + 0.1, 2.0):
        cv.ax.axvline(v, color="#00a0ff", lw=0.15 if v % 10 else 0.35, alpha=0.6, zorder=50)
    for v in np.arange(0, cv.H + 0.1, 2.0):
        cv.ax.axhline(v, color="#00a0ff", lw=0.15 if v % 10 else 0.35, alpha=0.6, zorder=50)
    for v in np.arange(0, cv.W, 10.0):
        cv.ax.text(v + 0.2, 0.3, f"{v:g}", fontsize=3, color="#0070c0", zorder=51)
    for v in np.arange(0, cv.H, 10.0):
        cv.ax.text(0.2, v + 0.2, f"{v:g}", fontsize=3, color="#0070c0", zorder=51)


# ----------------------------------------------------------------------------- panels
def domain(cv: Canvas, cfg: dict, D: dict, sim, node: int) -> dict:
    """The material domain, flat, coloured by the temperature; returns the positions [mm] of x_i and p."""
    d, tx, col = cfg["domain"], cfg["text"], cfg["colors"]
    fr = D["fr"]
    cv.panel(d["panel"]["box"], d["panel"]["color"])
    X = sim.mesh.X
    (x0, y0), (x1, y1) = X.min(axis=0), X.max(axis=0)
    bx, by, bw, bh = d["strip"]
    s = min(bw / (x1 - x0), bh / (y1 - y0))
    ox, oy = bx + 0.5 * (bw - s * (x1 - x0)), by + 0.5 * (bh - s * (y1 - y0))
    to_mm = lambda P: np.c_[ox + s * (np.atleast_2d(P)[:, 0] - x0), oy + s * (np.atleast_2d(P)[:, 1] - y0)]  # noqa
    Q = to_mm(X)
    tri = Triangulation(Q[:, 0], Q[:, 1], sim.mesh.F)
    cm, (T0, T1) = figure_cmap(sim, cfg.get("sheet"))
    cv.ax.tripcolor(tri, np.asarray(fr["T"], float), cmap=cm, vmin=T0, vmax=T1, shading="gouraud", zorder=2,
                    rasterized=True)
    cv.ax.scatter(Q[:, 0], Q[:, 1], s=d["nodes"]["size"], c=col["mesh"], alpha=d["nodes"]["alpha"], lw=0,
                  zorder=2.2)
    cv.ax.plot(*to_mm(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])).T, color="#5f6670", lw=0.4,
               zorder=2.3)
    for g, nodes in enumerate(sim.grasp_nodes):              # grasp regions: hatched, named inside
        P = X[nodes]
        (gx0, gy0), (gx1, gy1) = P.min(axis=0), P.max(axis=0)
        R = to_mm(np.array([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]]))
        cv.ax.add_patch(Polygon(R, closed=True, fc="none", ec=col["grasp"], lw=0.0, hatch=d["grasp"]["hatch"],
                                alpha=d["grasp"]["alpha"], zorder=2.4))
        cv.text(R.mean(axis=0), rf"$\mathcal G_{g + 1}$", size=tx["small"], ha="center", va="center", zorder=2.6,
                bbox=dict(boxstyle="round,pad=0.12,rounding_size=0.4", fc="white", ec="none", alpha=1.0))
    pi = to_mm(X[node])[0]
    pp = to_mm(np.asarray(fr["p"], float))[0]
    r = d["marker"]
    for xy, c, key in ((pi, col["node"], "node"), (pp, col["focal"], "p")):
        cv.ax.add_patch(Circle(xy, r, fc=c, ec="white", lw=0.35, zorder=5))
        lb = d["labels"][key]
        cv.text(xy + np.asarray(lb["dxy"], float), lb["text"], size=tx["small"], ha=lb["ha"], va=lb["va"], zorder=6,
                color=tx["ink"] if key == "node" else col["focal_text"],
                bbox=dict(boxstyle="round,pad=0.1,rounding_size=0.3", fc="white", ec="none", alpha=1.0))
    for key in ("title", "symbol"):                           # name of the panel and its symbol
        cv.text(d[key]["xy"], d[key]["text"], size=tx["size"], ha=d[key].get("ha", "left"), va="top")
    cb = d["colorbar"]                                        # temperature scale, beside the strip
    bx, by, bw, bh = cb["box"]
    vertical = bh > bw                                        # upright next to the strip (ticks on its right)
    grad = np.linspace(0.0, 1.0, 256)[:, None] if vertical else np.linspace(0.0, 1.0, 256)[None, :]
    cv.ax.imshow(cm(grad)[..., :3], extent=[bx, bx + bw, by, by + bh], origin="lower", aspect="auto", zorder=4)
    cv.ax.set_xlim(0, cv.W)
    cv.ax.set_ylim(0, cv.H)
    for T in cb["ticks"]:
        if vertical:
            yy = by + bh * (T - T0) / (T1 - T0)
            cv.ax.plot([bx + bw, bx + bw + 0.45], [yy, yy], color=tx["muted"], lw=0.35, zorder=4)
            cv.text((bx + bw + 0.7, yy), f"{T:g}", size=tx["tiny"], ha="left", va="center")
        else:
            xx = bx + bw * (T - T0) / (T1 - T0)
            cv.ax.plot([xx, xx], [by - 0.45, by], color=tx["muted"], lw=0.35, zorder=4)
            cv.text((xx, by - 0.6), f"{T:g}", size=tx["tiny"], ha="center", va="top")
    lx, ly = cb.get("label_xy", (bx + 0.5 * bw, by + bh + 0.5))
    cv.text((lx, ly), cb["label"], size=tx["small"], ha=cb.get("label_ha", "center"), va="bottom")
    return {"node": pi, "p": pp}


def configuration(cv: Canvas, cfg: dict, R: dict) -> dict:
    m, tx, col = cfg["cell"], cfg["text"], cfg["colors"]
    gl = m["glyphs"]
    x, y, w, h = m["panel"]["box"]
    bg = m["panel"]["color"]
    cv.panel(m["panel"]["box"], bg)
    ct, cb = int(m.get("crop_top", 0)), int(m.get("crop_bottom", 0))   # rows of the render left out above, below
    img = R["img"][ct:R["img"].shape[0] - cb]
    ext = cv.image(img, (x + 0.3, y + 0.3, w - 0.6, h - 0.6), clip_radius=2.0)
    ih, iw = img.shape[:2]
    to_mm = lambda p: np.array([ext[0] + p[0] * (ext[1] - ext[0]) / iw,  # noqa: E731
                                ext[3] - (p[1] - ct) * (ext[3] - ext[2]) / ih])
    A = {k: to_mm(v) for k, v in R["anchors"].items()}
    rings = {k: np.array([to_mm(p) for p in v]) for k, v in R["rings"].items()}
    # (i) measured mesh: the visible nodes, as small dots (drawn at the end, clear of the labels without a backing)
    P = np.array([to_mm(p) for p in R["mesh_uv"]])
    vis = np.asarray(R["mesh_vis"], bool).copy()
    # target shape: dashed outline with a white halo
    for line in R["target"]:
        Q = np.array([to_mm(p) for p in line])
        cv.ax.plot(Q[:, 0], Q[:, 1], color=col["target"], lw=m["target"]["lw"], dashes=m["target"]["dash"],
                   zorder=3.2, path_effects=_halo(m["target"]["lw"]))
    # gripper 1: frame (R_1, c_1) and twist u_1 = [v_1; omega_1] (commands)
    c1 = A["c1"]
    if gl.get("frame_len", 0.0) > 0.0:                       # axes of the frame (left out when too small to read)
        for k in range(3):
            cv.arrow([c1, A[f"R1_{k}"]], color=col["frame"], lw=0.5, head_len=0.8, head_w=0.65, zorder=6,
                     halo=True)
    _curve_arrow(cv, rings["om1"], col["command"], lw=0.7, head_len=1.0, head_w=0.8, zorder=6.1, halo=True)
    cv.arrow([c1, A["v1"]], color=col["command"], lw=0.75, head_len=1.1, head_w=0.85, zorder=6.2, halo=True)
    cv.ax.add_patch(Circle(c1, 0.42, fc=col["command"], ec="white", lw=0.3, zorder=6.3))
    # gripper 2: wrench w_2 = [f_2; m_2] (measured)
    c2 = A["c2"]
    _curve_arrow(cv, rings["m2"], col["wrench"], lw=0.7, head_len=1.0, head_w=0.8, zorder=6.1, halo=True)
    cv.arrow([c2, A["f2"]], color=col["wrench"], lw=0.75, head_len=1.1, head_w=0.85, zorder=6.2, halo=True)
    cv.ax.add_patch(Circle(c2, 0.42, fc=col["wrench"], ec="white", lw=0.3, zorder=6.3))
    # jet: the normal n at phi(p, t) and the standoff d (dimension line beside the jet, on its open side)
    f, nz = A["focal"], A["nozzle"]
    cv.arrow([f, A["normal"]], color=col["command"], lw=0.6, head_len=0.95, head_w=0.7, zorder=6.2, halo=True)
    dvec = _unit(nz - f)
    side = np.array([dvec[1], -dvec[0]])
    off = m["standoff_offset"]
    a, b = f + off * side, nz + off * side
    for q in (f, nz):                                         # extension lines from phi(p, t) and the nozzle
        cv.ax.plot(*np.array([q + 0.6 * side, q + (off + 0.7) * side]).T, color=tx["ink"], lw=0.3, zorder=6,
                   solid_capstyle="butt", path_effects=_halo(0.3, 0.8))
    mid = 0.5 * (a + b)                                       # dimension line, with a head at each end
    for q in (a, b):
        cv.arrow([mid, q], color=tx["ink"], lw=0.45, head_len=0.8, head_w=0.6, zorder=6, halo=True)
    jl = m["jet_labels"]
    cv.text(0.5 * (a + b) + side * jl["d"][0] + dvec * jl["d"][1], r"$d$", size=tx["small"], ha="left",
            va="center", zorder=7)
    t_n = cv.text(A["normal"] + np.asarray(jl["n"], float), r"$\vn$", size=tx["small"], ha="right", va="bottom",
                  zorder=7)
    renderer = cv.fig.canvas.get_renderer()                   # no mesh dots under the bare label n
    bb = t_n.get_window_extent(renderer=renderer).transformed(cv.ax.transData.inverted())
    g_ = m["points"].get("clear", 0.25)
    vis &= ~((P[:, 0] > bb.x0 - g_) & (P[:, 0] < bb.x1 + g_) & (P[:, 1] > bb.y0 - g_) & (P[:, 1] < bb.y1 + g_))
    cv.ax.scatter(P[vis, 0], P[vis, 1], s=m["points"]["size"], c=col["mesh"], alpha=m["points"]["alpha"], lw=0,
                  zorder=3)
    r = cfg["domain"]["marker"]
    cv.ax.add_patch(Circle(f, r, fc=col["focal"], ec="white", lw=0.35, zorder=6.4))
    cv.ax.add_patch(Circle(A["node3d"], r, fc=col["node"], ec="white", lw=0.35, zorder=6.4))
    for co in m["tags"]:                                      # tags next to their elements
        _tag(cv, cfg, co, bg)
    for key in ("title", "symbol"):                           # name of the panel and its symbol
        cv.text(m[key]["xy"], m[key]["text"], size=tx["size"], ha=m[key].get("ha", "left"), va="top", zorder=7.5)
    return A


def deformation_map(cv: Canvas, cfg: dict, a, b) -> None:
    """The curved arrow phi(., t), from x_i on Omega to phi(x_i, t)."""
    mp, tx, r = cfg["cell"]["map"], cfg["text"], cfg["domain"]["marker"]
    c0, c1 = (np.asarray(c, float) for c in mp["controls"])
    p0, p3 = a - np.array([0.0, r + 0.25]), b + np.array([0.0, r + 0.2])
    P = _bezier(p0, p0 + c0, p3 + c1, p3)
    _curve_arrow(cv, P, tx["ink"], lw=0.55, head_len=1.1, head_w=0.8, zorder=8, halo=True)
    mid = P[len(P) // 2]
    cv.text(mid + np.asarray(mp["label_dxy"], float), mp["label"], size=tx["small"], ha=mp.get("label_ha", "left"),
            va="center", zorder=8)


def main() -> None:
    cfg = config("fig3_problem")
    style(cfg)
    latex(cfg)
    sim = light_simulation(cfg["run"])
    D = frame_data(cfg)
    m = cfg["cell"]
    spec = {"cell": {k: m.get(k) for k in ("render_size", "parts", "camera", "camera_head", "panel", "glyphs")},
            "node": cfg["domain"]["node"], "time": cfg["time"], "run": cfg["run"], "sheet": cfg.get("sheet"),
            "runs": [cfg["run"]]}
    R = cached(cfg, "cell", spec, lambda: render_cell(cfg))
    W, H = cfg["size_mm"]
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    top = domain(cv, cfg, D, sim, R["node"])
    A = configuration(cv, cfg, R)
    deformation_map(cv, cfg, top["node"], A["node3d"])
    if "--grid" in sys.argv:
        _grid(cv)
    save(fig, cfg)


if __name__ == "__main__":
    main()
