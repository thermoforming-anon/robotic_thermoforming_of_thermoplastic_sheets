"""Fig. 2: the process and the controller.

Top: the forming cycle of the PETG fold (close-up snapshots across FORM, HOLD, COOL, RELEASED, with the target
outline dashed and the heated band dotted) and the target shape. Bottom left: the block diagram, in the layout of
the analysis figure (fig7_analysis): the thermal loop (temperature target from the strain demand, temperature
error, EHCC) above the shape loop (shape error, secant shape servo, CBF-QP), each on its pastel lane, and the
perception block between them, which feeds both with vertical lines (the temperature that sets the priors and the
gain of the servo in red); then the robotic system seen from the front with its cameras. The two rows of the
diagram are level with the heat gun and with a gripper of the render, on which the commands end, and the
measurements return to perception between them. Bottom right: signal tiles (3 x 2): what the signals of the
diagram carry, all at one instant of the same run (measured mesh, thermal image, and the shape error as the sheet
and the target in 3D with the features and the errors between them; strain demand, temperature target, and
temperature error, each with its colour scale, and the path of the focal point on the error).
Settings in fig2_method.yaml.

    python fig2_method.py                 # renders are cached in .cache/ (--rerender to redo them)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from cell3d import Cell, boundary, iso_lines, project_polyline, sheet_box, sheet_style, thermal_camera
from common import PHASES, Frames, cached, config, latex, light_simulation, outputs, save, style
from diagram import Canvas

MM = 1.0 / 25.4


# ----------------------------------------------------------------------------- renders (cached)
def render_strip(cfg: dict) -> dict:
    """Close-up snapshots of the cycle with their overlays, and the target shape."""
    st = cfg["strip"]
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    cell = Cell(sim, size=tuple(st["render_size"]), parts=("arms", "grippers", "gun"), sheet=cfg.get("sheet"))
    level = sim.cfg.T_amb + 0.5 * (sim.mat.T_form - sim.cfg.T_amb)
    snaps = []
    for s in st["instants"]:
        fr = dict(F.at(s["t"]))
        img = cell.render(fr, st["camera"], background="#ffffff")[..., :3]
        roi = [r for line in iso_lines(sim, fr["x"], fr["T_star"], level) for r in project_polyline(cell, line)]
        target = [r for line in boundary(sim, sim.Y_al) for r in project_polyline(cell, line)]
        snaps.append({"img": img, "roi": roi, "target": target, "t": float(fr["t"]), "phase": fr["phase"]})
    cell.close()
    # the target shape alone (sheet only), from the same view, with the initial flat state
    x0 = np.asarray(F[0]["x"], float)
    tcell = Cell(sim, size=tuple(st["render_size"]), parts=(), sheet=cfg.get("sheet"),
                 target=st["target_tile"]["color"])
    fr = dict(F[0])
    img = tcell.render({**fr, "x": sim.Y_al}, st["camera"], color="target", background="#ffffff")[..., :3]
    init = [r for line in boundary(sim, x0) for r in project_polyline(tcell, line)]
    outline = [r for line in boundary(sim, sim.Y_al) for r in project_polyline(tcell, line)]
    tcell.close()
    return {"snaps": snaps, "target": {"img": img, "init": init, "outline": outline}}


def render_scene(cfg: dict) -> dict:
    """The robot cell from the front, with the sensor head, and the anchors of the arrows and callouts."""
    m = cfg["cell"]
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    fr = dict(F.at(cfg["time"]))
    cell = Cell(sim, size=tuple(m["render_size"]), parts=("arms", "grippers", "gun", "sensor"),
                sheet=cfg.get("sheet"), mast=m.get("mast", True))
    img = cell.render(fr, m["camera"], background=cfg["colors"]["cell"])[..., :3]
    level = sim.cfg.T_amb + 0.5 * (sim.mat.T_form - sim.cfg.T_amb)
    roi = [r for line in iso_lines(sim, fr["x"], fr["T_star"], level) for r in project_polyline(cell, line)]
    q = cell._joints(fr)
    noz, g1, g2 = (np.asarray(T, float) for T in (fr["nozzle"], fr["grippers"][0], fr["grippers"][1]))
    pts = {"gun": noz[:3, 3] - 0.17 * noz[:3, 2],
           "gun_arm": sim.gun.frames(q[2])[5][:3, 3],
           "gripper1": g1[:3, 3] - 0.09 * g1[:3, 2], "gripper2": g2[:3, 3] - 0.09 * g2[:3, 2],
           "arm2": sim.arms[1].frames(q[1])[3][:3, 3],
           "sensor": cell.sensor.pose[:3, 3]}
    uv, vis = cell.overlay(np.array(list(pts.values())))
    cell.close()
    return {"img": img, "roi": roi, "anchors": {k: uv[i] for i, k in enumerate(pts)},
            "visible": {k: bool(vis[i]) for i, k in enumerate(pts)}}


def render_tiles(cfg: dict) -> dict:
    """What the sensor head measures at the instant of the tiles: the thermal image and the measured mesh
    (node positions in the same view, with their depth), in one crop."""
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    fr = dict(F.at(cfg["time"]))
    cell = Cell(sim, size=(64, 48), parts=("arms",), ssaa=False, ao=False)
    cam = thermal_camera(sim, cell.centre, (960, 720), 26.0)
    u0, v0, w, h = sheet_box(cam, [fr["x"]], 0.06, 1.75)
    T = cam.image({**fr, "q": np.array(cell._joints(fr))})[v0:v0 + h, u0:u0 + w]
    x = np.asarray(fr["x"], float)
    uv = cam.project(x) - np.array([u0, v0])
    depth = np.linalg.norm(x - cam.plotter.camera_position[0], axis=1)
    lines = [cam.project(line) - np.array([u0, v0]) for line in boundary(sim, x)]
    out = {"T": T, "T_range": (cam.T_lo, cam.T_hi), "uv": uv, "depth": depth, "lines": lines, "size": (w, h)}
    cam.close()
    cell.close()
    return out


def render_shape(cfg: dict) -> dict:
    """The sheet at the instant of the tiles (coloured by temperature), the outline of the target shape, and the
    features on the sheet and on the target (pixels), for the shape-error tile."""
    sh = cfg["tiles"]["shape"]
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    fr = dict(F.at(cfg["time"]))
    x, Y = np.asarray(fr["x"], float), np.asarray(sim.Y_al, float)
    cell = Cell(sim, size=tuple(sh["render_size"]), parts=(), sheet=cfg.get("sheet"))
    cell.centre = 0.5 * (x.mean(axis=0) + Y.mean(axis=0))
    if sh.get("target_surface"):                              # the target shape as a translucent surface
        cell.add_surface(Y, sh["target_surface"]["color"], sh["target_surface"]["opacity"])
    img = cell.render(fr, sh["camera"], background=cfg["colors"]["tile"])[..., :3]
    target = [r for line in boundary(sim, Y) for r in project_polyline(cell, line)]
    f = np.asarray(sim.features)
    if sh.get("features", "all") == "edge":                  # the features on the edge that faces the camera
        Xm = np.asarray(sim.mesh.X, float)
        y0, w = Xm[:, 1].min(), np.ptp(Xm[:, 1])
        f = f[np.abs(Xm[f, 1] - y0) <= sh.get("edge_band", 0.12) * w]
    elif sh.get("features", "all") != "all":
        f = f[np.asarray(sh["features"], int)]
    s, vis = cell.overlay(x[f])
    s_star, _ = cell.overlay(Y[f])
    cell.close()
    return {"img": img, "target": target, "s": s, "visible": vis, "s_star": s_star}


def data(cfg: dict) -> dict:
    """Fields of the example on the material domain and the path of p, all at the instant of the tiles."""
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    fr = F.at(cfg["time"])
    d = np.load(outputs(cfg) / cfg["run"] / "run.npz", allow_pickle=False)
    return {"X": np.asarray(sim.mesh.X, float), "F": np.asarray(sim.mesh.F), "eps": np.asarray(fr["eps"], float),
            "T_star": np.asarray(fr["T_star"], float), "T": np.asarray(fr["T"], float),
            "roi": np.asarray(fr["roi"], float), "p": np.asarray(fr["p"], float), "t": fr["t"],
            "px": d["log/px"], "py": d["log/py"], "lt": d["log/t"], "T_amb": sim.cfg.T_amb,
            "mat": (sim.mat.T_g, sim.mat.T_lo, sim.mat.T_form, sim.mat.T_hi)}


# ----------------------------------------------------------------------------- drawing helpers
def _overlay(cv: Canvas, lines, ext, shape, zorder=3, **kw):
    h, w = shape[:2]
    for line in lines:
        P = np.c_[ext[0] + line[:, 0] * (ext[1] - ext[0]) / w, ext[3] - line[:, 1] * (ext[3] - ext[2]) / h]
        inside = (P[:, 0] >= ext[0]) & (P[:, 0] <= ext[1]) & (P[:, 1] >= ext[2]) & (P[:, 1] <= ext[3])
        P[~inside] = np.nan
        cv.ax.plot(P[:, 0], P[:, 1], zorder=zorder, **kw)


def _halo(lw: float):
    """Thin white outline under a line drawn on a render (the dashed target outline over the sheet)."""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw + 1.1, foreground="white")]


def _fit(box, aspect):
    """Largest box of a given aspect (w/h) centred in `box`."""
    x, y, w, h = box
    if w / h > aspect:
        w2 = h * aspect
        return (x + 0.5 * (w - w2), y, w2, h)
    h2 = w / aspect
    return (x, y + 0.5 * (h - h2), w, h2)


def _lines(label) -> str:
    """A label given as a list of lines in the YAML."""
    return chr(10).join(label) if isinstance(label, (list, tuple)) else label


def _sum(cv: Canvas, xy, r: float, signs, size: float, color: str) -> None:
    """Summing junction; `signs`: (sign, dx, dy) of each input, placed beside the line that enters there."""
    cv.ax.add_patch(plt.Circle(tuple(xy), r, fc="white", ec=color, lw=0.6, zorder=5))
    for s, dx, dy in signs:
        cv.ax.text(xy[0] + dx, xy[1] + dy, f"${s}$", fontsize=size, ha="center", va="center", color=color, zorder=6)


def _bar(cv: Canvas, box, title: str, sub: str, size: float, sub_size: float, ink: str, muted: str,
         gap: float = 0.3, radius: float = 0.8) -> None:
    """A low, wide block with two lines of text set close together (the perception block)."""
    from matplotlib.patches import FancyBboxPatch
    x, y, w, h = box
    cv.ax.add_patch(FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                                   boxstyle=f"round,pad={radius},rounding_size={radius}", fc="white", ec="#2b2f36",
                                   lw=0.6, zorder=3))
    cv.ax.text(x + 0.5 * w, y + 0.5 * h + 0.5 * gap, title, fontsize=size, color=ink, ha="center", va="bottom",
               zorder=4)
    cv.ax.text(x + 0.5 * w, y + 0.5 * h - 0.5 * gap, sub, fontsize=sub_size, color=muted, ha="center", va="top",
               zorder=4)


ERROR_CMAP = "RdBu"            # temperature error e = T* - T: red where overheated (e < 0), blue where underheated


def _map(cv: Canvas, box, D, field, cfg, path=None, focal_label=None):
    """A field on the material domain (flat sheet), fitted in `box`; returns the box of the map (mm)."""
    from matplotlib.colors import TwoSlopeNorm
    from thermoshape.render import sheet_cmap
    X = D["X"] - D["X"].min(axis=0)
    fit = _fit(box, X[:, 0].max() / X[:, 1].max())
    ax = cv.inset(fit)
    T_g, T_lo, T_f, T_hi = D["mat"]
    if field == "eps":
        ax.tripcolor(X[:, 0], X[:, 1], D["F"], D["eps"], shading="gouraud", cmap="magma", vmin=0.0, rasterized=True)
    elif field == "T_star":
        cm = sheet_cmap(D["T_amb"], T_g, T_lo, T_f, T_hi, T_hi + 20.0, **sheet_style(cfg.get("sheet")))
        ax.tripcolor(X[:, 0], X[:, 1], D["F"], D["T_star"], shading="gouraud", cmap=cm, vmin=D["T_amb"],
                     vmax=T_hi + 20.0, rasterized=True)
    else:
        e = D["T_star"] - D["T"]
        v = max(float(np.abs(e).max()), 1.0)
        ax.tripcolor(X[:, 0], X[:, 1], D["F"], e, shading="gouraud", cmap=ERROR_CMAP, norm=TwoSlopeNorm(0.0, -v, v),
                     rasterized=True)
    if field != "eps" and 0 < D["roi"].sum() < len(D["roi"]):
        ax.tricontour(X[:, 0], X[:, 1], D["F"], D["roi"], levels=[0.5], colors=cfg["colors"]["roi"], linewidths=0.6,
                      linestyles=[(0, (1.2, 1.0))])
    if path is not None:
        lo = D["X"].min(axis=0)
        sel = (D["lt"] <= D["t"]) & (D["lt"] >= D["t"] - path)
        ax.plot(D["px"][sel] - lo[0], D["py"][sel] - lo[1], color=cfg["colors"]["path"], lw=0.5)
        px_, py_ = D["p"][0] - lo[0], D["p"][1] - lo[1]
        ax.plot([px_], [py_], "o", ms=2.2, mfc=cfg["colors"]["focal"], mec="white", mew=0.35, zorder=5)
        if focal_label:
            ax.annotate(focal_label, (px_, py_), xytext=(2.2, 1.0), textcoords="offset points",
                        fontsize=cfg["text"]["note"], color=cfg["text"]["ink"], ha="left", va="bottom", zorder=6)
    ax.set_xlim(0, X[:, 0].max())
    ax.set_ylim(0, X[:, 1].max())
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.35)
        s.set_color("#9ca3af")
    return fit


SCALE_H = 4.55                 # [mm] height of a colour scale under a map: gap, bar, and one line of labels


def _scale(cv: Canvas, fit, cmap, labels, cfg, gap: float = 1.1, h: float = 0.9) -> None:
    """Horizontal colour scale under a map. `labels`: (position in [0, 1] along the scale, text); the labels at
    the two ends are aligned with them, and the others are centred under a tick."""
    tx = cfg["text"]
    x, y, w, _ = fit
    cax = cv.inset((x, y - gap - h, w, h))
    cax.imshow(np.linspace(0.0, 1.0, 256)[None, :], aspect="auto", cmap=cmap, extent=[0, 1, 0, 1])
    cax.set_xticks([])
    cax.set_yticks([])
    for s in cax.spines.values():
        s.set_linewidth(0.3)
        s.set_color("#9ca3af")
    y0 = y - gap - h
    for f, text in labels:
        ha = "left" if f <= 0.0 else "right" if f >= 1.0 else "center"
        if ha == "center":
            cv.ax.plot([x + f * w, x + f * w], [y0, y0 - 0.45], color=tx["muted"], lw=0.4, zorder=4)
        cv.text((x + f * w, y0 - 0.6), text, size=tx["note"], color=tx["muted"], ha=ha, va="top")


def _shape3d(cv: Canvas, area, Sh: dict, cfg: dict, it: dict) -> None:
    """The sheet (temperature) and the dashed outline of the target, with the features (filled) on the sheet,
    their targets (open), and the errors between them as arrows; under
    them, what the two markers are. `it`: the tile (crop of the render in pixels, legend)."""
    col, st, tx = cfg["colors"], cfg["strip"]["target"], cfg["text"]
    c0, r0, c1, r1 = it.get("crop") or (0, 0, Sh["img"].shape[1], Sh["img"].shape[0])
    img, off = Sh["img"][r0:r1, c0:c1], np.array([c0, r0], float)
    ih, iw = img.shape[:2]
    ax_, ay_, aw_, ah_ = area
    lg = it.get("legend")
    below = 3.0 if lg else 0.0                                # room for the two markers under the image
    hh = min(aw_ * ih / iw, ah_ - below)
    y_img = ay_ + 0.5 * (ah_ - below - hh) + below
    ext = cv.image(img, (ax_, y_img, aw_, hh))
    to_mm = lambda P: np.c_[ext[0] + P[:, 0] * (ext[1] - ext[0]) / iw, ext[3] - P[:, 1] * (ext[3] - ext[2]) / ih]  # noqa: E731
    _overlay(cv, [np.asarray(line, float) - off for line in Sh["target"]], ext, img.shape, zorder=3.1,
             color=st["color"], lw=st["lw"], dashes=st["dash"], path_effects=_halo(st["lw"]))
    s, s_star = to_mm(Sh["s"] - off), to_mm(Sh["s_star"] - off)
    for a, b in zip(s, s_star):                               # from each feature to its target (short: no shrink)
        if np.linalg.norm(b - a) > 0.5:
            cv.ax.annotate("", xy=b, xytext=a, zorder=5.5,
                           arrowprops=dict(arrowstyle="-|>", lw=0.4, color="#3b4048", mutation_scale=3.0,
                                           shrinkA=0.0, shrinkB=1.6))
    feature = dict(marker="o", ms=1.7, mfc=col["feature"], mec="#3a2a10", mew=0.25, ls="none", zorder=5)
    target = dict(marker="o", ms=1.7, mfc="white", mec=col["target"], mew=0.4, ls="none", zorder=5)
    cv.ax.plot(s[:, 0], s[:, 1], **feature)
    cv.ax.plot(s_star[:, 0], s_star[:, 1], **target)
    if lg:                                                    # filled: features of the sheet; open: of the target
        yl, xc = y_img - 1.7, ax_ + 0.5 * aw_
        for x0, style_, text in ((xc - lg["dx"], feature, lg["s"]), (xc + 0.35 * lg["dx"], target, lg["s_star"])):
            cv.ax.plot([x0], [yl], **style_)
            cv.text((x0 + 1.1, yl), text, size=tx["note"], color=tx["muted"], ha="left", va="center")


# ----------------------------------------------------------------------------- figure parts
def strip(cv: Canvas, cfg: dict, S: dict) -> None:
    st, tx, col = cfg["strip"], cfg["text"], cfg["colors"]
    cv.panel(st["panel"], col["strip"])
    c = st["cards"]
    n = len(S["snaps"])
    cw = (c["w"] - (n - 1) * c["gap"]) / n
    for k, s in enumerate(S["snaps"]):
        x = c["x"] + k * (cw + c["gap"])
        cv.card((x, c["y"], cw, c["h"]), radius=1.0)
        ext = cv.image(s["img"], (x + 0.3, c["y"] + 0.3, cw - 0.6, c["h"] - 0.6), clip_radius=0.8)
        _overlay(cv, s["target"], ext, s["img"].shape, color=st["target"]["color"], lw=st["target"]["lw"],
                 dashes=st["target"]["dash"], path_effects=_halo(st["target"]["lw"]))
        _overlay(cv, s["roi"], ext, s["img"].shape, zorder=3.1, color=st["roi"]["color"], lw=st["roi"]["lw"],
                 dashes=st["roi"]["dash"])
        name = cfg["phases"]["names"][s["phase"]]
        cv.text((x + 0.5 * cw, c["y"] + c["h"] + 0.7), rf"{name}, $t={s['t']:.0f}$\,s", size=tx["tiny"],
                color=cfg["phases"]["strong"][s["phase"]], ha="center", va="bottom")
    # time runs left to right
    cv.arrow([(c["x"], st["panel"][1] + 0.9), (c["x"] + c["w"], st["panel"][1] + 0.9)], lw=0.45, head_len=1.0,
             head_w=0.7, color=tx["muted"])
    # the target shape
    tt = st["target_tile"]
    x, y, w, h = tt["box"]
    cv.card(tt["box"], radius=1.0)
    ext = cv.image(S["target"]["img"], (x + 0.3, y + 0.3, w - 0.6, h - 0.6), clip_radius=0.8)
    _overlay(cv, S["target"]["init"], ext, S["target"]["img"].shape, color="#8b9098", lw=0.5, dashes=(0.8, 0.8))
    _overlay(cv, S["target"]["outline"], ext, S["target"]["img"].shape, zorder=3.1, color=st["target"]["color"],
             lw=st["target"]["lw"], dashes=st["target"]["dash"], path_effects=_halo(st["target"]["lw"]))
    cv.text((x + 0.5 * w, y + h + 0.7), tt["label"], size=tx["tiny"], color=col["target"], ha="center", va="bottom")


def scene(cv: Canvas, cfg: dict, R: dict) -> dict:
    """The robotic system (the part of the render given by `crop`); returns the anchors in mm, with the points
    on which the two commands end (command_gun, command_grippers)."""
    m, tx, col = cfg["cell"], cfg["text"], cfg["colors"]
    x, y, w, h = m["box"]
    c0, r0, c1, r1 = m.get("crop") or (0, 0, R["img"].shape[1], R["img"].shape[0])
    img = R["img"][r0:r1, c0:c1]
    off = np.array([c0, r0], float)
    cv.panel(m["box"], col["cell"])
    ext = cv.image(img, (x + 0.3, y + 0.3, w - 0.6, h - 0.6), clip_radius=2.0)
    ih, iw = img.shape[:2]
    to_mm = lambda p: (ext[0] + p[0] * (ext[1] - ext[0]) / iw, ext[3] - p[1] * (ext[3] - ext[2]) / ih)  # noqa: E731
    _overlay(cv, [np.asarray(line, float) - off for line in R["roi"]], ext, img.shape, zorder=3.1, color=col["roi"],
             lw=0.7, dashes=(1.0, 0.9))
    A = {k: np.array(to_mm(np.asarray(v, float) - off)) for k, v in R["anchors"].items()}
    for key, name in m["command_anchors"].items():            # where each command ends (pixels from its anchor)
        shift = np.asarray(m.get("command_shift", {}).get(key, (0.0, 0.0)), float)
        A[f"command_{key}"] = np.array(to_mm(np.asarray(R["anchors"][name], float) - off + shift))
    halo = dict(boxstyle="round,pad=0.18,rounding_size=0.4", fc=col["cell"], ec="none", alpha=0.85)
    cv.text((x + 1.6, y + 1.2), m["title"], size=tx["small"], color=tx["muted"], va="bottom")
    for co in m["callouts"]:                                  # labels next to their elements, without leader lines
        ax_, ay_ = A[co["anchor"]]
        dx, dy = co["offset"]
        cv.text((ax_ + dx, ay_ + dy), _lines(co["text"]), size=tx["tiny"], color=tx["ink"], ha=co.get("ha", "left"),
                va=co.get("va", "center"), bbox=halo, linespacing=1.1)
    return A


def diagram(cv: Canvas, cfg: dict, A: dict) -> None:
    """The two loops on their lanes and the perception block between them (layout of the analysis figure)."""
    dg, tx, col = cfg["diagram"], cfg["text"], cfg["colors"]
    th, sh, pc, tp, pn = dg["thermal"], dg["shape"], dg["perception"], dg["taps"], dg["panels"]
    cell = cfg["cell"]["box"]
    ink, red = tx["ink"], col["temperature"]
    bh, r = dg["block_h"], dg["junction_r"]
    yU, yL = float(A["command_gun"][1]), float(A["command_grippers"][1])   # the two rows, level with their targets
    ym = 0.5 * (yU + yL)
    y_p0, y_p1 = ym - 0.5 * pc["h"], ym + 0.5 * pc["h"]                    # the perception block
    y_bot, y_top = cell[1], cell[1] + cell[3]                              # the lanes span the height of the render

    def lab(xy, s, **kw):
        cv.text(xy, s, size=kw.pop("size", tx["small"]), color=kw.pop("color", ink), ha=kw.pop("ha", "center"),
                va=kw.pop("va", "bottom"), **kw)

    def block(b, yc):
        cv.block((b["x"], yc - bh / 2, b["w"], bh), b["title"], b.get("sub"), size=tx["size"], sub_size=tx["note"])

    # ---- lanes: titles in the outer corners (the inner edges face the perception block)
    y_th, y_sh = y_p1 + pn["gap"], y_p0 - pn["gap"]
    y_sb = yL - bh / 2 - sh["bottom"] if "bottom" in sh else y_bot      # lower edge of the shape lane
    cv.panel((pn["x"], y_th, pn["w"], y_top - y_th), col["lane_thermal"])
    cv.panel((pn["x"], y_sb, pn["w"], y_sh - y_sb), col["lane_shape"])
    cv.text((pn["x"] + 1.6, y_top - 1.2), th["title"], size=tx["small"], color=tx["muted"], ha="left", va="top")
    cv.text((pn["x"] + 1.6, y_sb + 1.2), sh["title"], size=tx["small"], color=tx["muted"], ha="left", va="bottom")

    # ---- thermal loop: temperature target -> T* - T -> EHCC -> heat-gun pose
    tt, eb, xT = th["target"], th["ehcc"], th["sum_x"]
    block(tt, yU)
    block(eb, yU)
    _sum(cv, (xT, yU), r, (("+", -r - 0.6, -1.2), ("-", 1.0, -r - 0.6)), tx["note"], ink)
    cv.arrow([(tt["x"] + tt["w"], yU), (xT - r, yU)])
    lab((0.5 * (tt["x"] + tt["w"] + xT - r), yU + 0.5), th["labels"]["T_star"])
    cv.arrow([(xT + r, yU), (eb["x"], yU)])
    lab((0.5 * (xT + r + eb["x"]), yU + 0.5), th["labels"]["e"])
    sp = th["supervisor"]                                                 # core temperature of each phase
    y_sp = y_top - sp["top"] - sp["h"]
    cv.block((sp["x"], y_sp, sp["w"], sp["h"]), sp["title"], size=tx["small"], radius=0.6)
    cv.arrow([(sp["tap_x"], y_sp), (sp["tap_x"], yU + bh / 2)])
    lab((sp["tap_x"] + 0.7, 0.5 * (y_sp + yU + bh / 2)), th["labels"]["T_c"], ha="left", va="center")

    # ---- shape loop: s* - s -> shape servo -> CBF-QP -> gripper twists
    vb, cb, xS = sh["servo"], sh["cbf"], sh["sum_x"]
    block(vb, yL)
    block(cb, yL)
    _sum(cv, (xS, yL), r, (("+", -r - 0.6, -1.2), ("-", -1.0, r + 0.6)), tx["note"], ink)
    cv.arrow([(xS + r, yL), (vb["x"], yL)])
    lab((0.5 * (xS + r + vb["x"]), yL + 0.5), sh["labels"]["e_s"])
    cv.arrow([(vb["x"] + vb["w"], yL), (cb["x"], yL)])
    lab((0.5 * (vb["x"] + vb["w"] + cb["x"]), yL + 0.5), sh["labels"]["nominal"])

    # ---- reference: the target shape, into the temperature target (strain demand) and into the shape error
    rf = dg["reference"]
    rb = rf["box"]                                                        # grey block: both arrows leave it
    cv.panel((rb["x"], ym + rb["dy"][0], rb["w"], rb["dy"][1] - rb["dy"][0]), rb["color"], radius=0.8, zorder=3)
    xr, xb = rb["x"] + 0.5 * rb["w"], rb["x"] + rb["w"]
    cv.text((xr, ym + rf["label_dy"]), rf["label"], size=tx["small"], color=col["target"], ha="center",
            va="center")
    cv.text((xr, ym + rf["note_dy"]), _lines(rf["note"]), size=tx["note"], color=col["target"], ha="center",
            va="top", linespacing=1.1)
    # each arrow leaves the right edge of the block horizontally, turns at xv, and enters its block horizontally
    # (no vertical wire along the block, which would read as a closed circuit)
    xv = rf["turn_x"]
    yu, yd = ym + rf["out_dy"][0], ym + rf["out_dy"][1]
    cv.arrow([(xb, yu), (xv, yu), (xv, yU), (tt["x"], yU)])
    cv.arrow([(xb, yd), (xv, yd), (xv, yL), (xS - r, yL)])
    lab((xv - 0.5, 0.5 * (yd + yL)), sh["labels"]["s_star"], ha="right", va="center")   # beside its vertical run

    # ---- perception, between the two loops: X and T upwards; s, T (priors and gain of the servo), w_g downwards
    _bar(cv, (pc["x"], y_p0, pc["w"], pc["h"]), pc["title"], pc["sub"], tx["small"], tx["note"], ink, tx["muted"])
    side = 1.45                                                           # label centre, from the block it enters
    xX, xw = tp["X"]["x"], tp["w"]["x"]
    cv.arrow([(xX, y_p1), (xX, yU - bh / 2)])
    lab((xX + 0.7, yU - bh / 2 - side), tp["X"]["label"], ha="left", va="center")
    cv.arrow([(xT, y_p1), (xT, yU - r)])
    lab((xT + 0.7, y_p1 + 1.9), tp["T"]["label"], ha="left", va="center")
    cv.arrow([(xS, y_p0), (xS, yL + r)])
    lab((xS + 0.7, y_p0 - 1.9), tp["s"]["label"], ha="left", va="center")
    cv.arrow([(xT, y_p0), (xT, yL + bh / 2)], color=red, lw=0.75)
    lab((xT + 0.7, yL + bh / 2 + side), tp["T_servo"]["label"], ha="left", va="center", color=red)
    lab((xT + tp["T_servo"]["note_dx"], yL + bh / 2 + side), tp["T_servo"]["note"], ha="left", va="center",
        size=tx["note"], color=tx["muted"])
    cv.arrow([(xw, y_p0), (xw, yL + bh / 2)])
    lab((xw + 0.7, yL + bh / 2 + side), tp["w"]["label"], ha="left", va="center")

    # ---- commands, straight into the heat gun and into the gripper; measurements back into perception
    x_out = 0.5 * (eb["x"] + eb["w"] + pn["x"] + pn["w"])
    for x0, key, text, yy in ((eb["x"] + eb["w"], "command_gun", th["labels"]["out"], yU),
                              (cb["x"] + cb["w"], "command_grippers", sh["labels"]["out"], yL)):
        ax_, ay_ = A[key]
        cv.ax.plot([x0, cell[0]], [yy, yy], color=ink, lw=0.6, solid_capstyle="butt", zorder=4)
        cv.arrow([(cell[0], yy), (ax_ - 1.2, ay_)], halo=True, zorder=8)   # white outline over the render
        cv.over.add_patch(plt.Circle((ax_, ay_), 0.5, fc=ink, ec="white", lw=0.3, zorder=9))
        lab((x_out, yy + 0.5), text[0])                                    # what it is, and its space under the line
        lab((x_out, yy - 0.7), text[1], va="top", size=tx["note"])
    cv.arrow([(cell[0], ym), (pc["x"] + pc["w"], ym)])
    lab((0.5 * (pc["x"] + pc["w"] + pn["x"] + pn["w"]), ym + 0.5), dg["measurements"]["label"])


def tiles(cv: Canvas, cfg: dict, M: dict, D: dict, Sh: dict) -> None:
    """Signal tiles in a grid, row by row from the top left."""
    from thermoshape.render import sheet_cmap, thermal_rgb
    tl, tx, col = cfg["tiles"], cfg["text"], cfg["colors"]
    bx, by, bw, bh = tl["box"]
    nc, gap, rows = tl["cols"], tl["gap"], tl["rows_h"]
    tw = (bw - (nc - 1) * gap) / nc
    # the thermal image and the measured mesh, in one crop around the sheet
    wpx, hpx = M["size"]
    wn = min(wpx, int(round(hpx * tl["image_aspect"])))
    c0 = int(np.clip(round(0.5 * (M["uv"][:, 0].min() + M["uv"][:, 0].max() - wn)), 0, wpx - wn))
    shift = np.array([c0, 0.0])
    Xd = D["X"] - D["X"].min(axis=0)
    aspect = Xd[:, 0].max() / Xd[:, 1].max()                  # of the material domain (the maps)
    for k, it in enumerate(tl["items"]):
        row, c = divmod(k, nc)
        h = rows[row]
        x, y = bx + c * (tw + gap), by + bh - sum(rows[:row + 1]) - row * gap
        cv.card((x, y, tw, h), color=col["tile"], radius=1.0)
        cv.text((x + 1.0, y + h - 3.0), it["sym"], size=tx["small"], color=tx["ink"])
        cv.text((x + tw - 1.0, y + h - 3.0), it["cap"], size=tx["note"], color=tx["muted"], ha="right")
        area = (x + 1.0, y + 1.0, tw - 2.0, h - 1.0 - tl["header"])
        if it["kind"] == "thermal":
            T = M["T"][:, c0:c0 + wn]
            ext = cv.image(thermal_rgb(T, *M["T_range"]), _fit(area, wn / hpx), clip_radius=0.5)
            _overlay(cv, [np.asarray(line, float) - shift for line in M["lines"]], ext, T.shape, color="#d9dee5",
                     lw=0.35, alpha=0.75)
        elif it["kind"] == "cloud":
            fx, fy, fw, fh = _fit(area, wn / hpx)
            s = fw / wn
            cv.ax.add_patch(plt.Rectangle((fx, fy), fw, fh, fc="white", ec="none", zorder=2))
            d = M["depth"]
            P = np.c_[fx + (M["uv"][:, 0] - c0) * s, fy + fh - M["uv"][:, 1] * s]
            cv.ax.scatter(P[:, 0], P[:, 1], s=0.25, c=(d - d.min()) / max(np.ptp(d), 1e-9), cmap="viridis", lw=0,
                          zorder=3)
        elif it["kind"] in ("eps", "T_star", "e"):
            # the three maps at one height, each with its colour scale under it, centred in the tile
            ax_, ay_, aw_, ah_ = area
            mh = aw_ / aspect
            fit = _map(cv, (ax_, ay_ + 0.5 * (ah_ - mh - SCALE_H) + SCALE_H, aw_, mh), D, it["kind"], cfg,
                       path=tl["path_seconds"] if it["kind"] == "e" else None, focal_label=it.get("focal"))
            sc = it.get("scale")
            if sc and it["kind"] == "eps":                    # from zero to the largest demand of the map
                _scale(cv, fit, "magma", ((0.0, sc["lo"]), (1.0, sc["hi"] % float(D["eps"].max()))), cfg)
            elif sc and it["kind"] == "T_star":               # the colours of the sheet in every render
                T_g, T_lo, T_f, T_hi = D["mat"]
                T0, T1 = D["T_amb"], T_hi + 20.0
                cm = sheet_cmap(T0, T_g, T_lo, T_f, T_hi, T1, **sheet_style(cfg.get("sheet")))
                at = {"T_amb": T0, "T_g": T_g, "T_lo": T_lo, "T_f": T_f, "T_hi": T_hi}
                _scale(cv, fit, cm, [((at[key] - T0) / (T1 - T0), text) for key, text in sc.items()], cfg)
            elif sc:                                          # red where the sheet is above its target
                _scale(cv, fit, ERROR_CMAP, ((0.0, sc["lo"]), (1.0, sc["hi"])), cfg)
        elif it["kind"] == "shape3d":
            _shape3d(cv, area, Sh, cfg, it)


# ----------------------------------------------------------------------------- figure
def main() -> None:
    cfg = config("fig2_method")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    runs = [cfg["run"]]
    st = cfg["strip"]                                         # only what the renders depend on, not the layout
    show_strip = st.get("show", True)                         # off: the phases are shown in Fig. 4 (fig4_phases)
    S = cached(cfg, "strip", {"instants": st["instants"], "camera": st["camera"], "size": st["render_size"],
                              "target": st["target_tile"]["color"], "sheet": cfg.get("sheet"), "runs": runs},
               lambda: render_strip(cfg)) if show_strip else None
    R = cached(cfg, "scene", {"c": cfg["cell"]["camera"], "r": cfg["cell"]["render_size"], "t": cfg["time"],
                              "mast": cfg["cell"].get("mast", True), "sheet": cfg.get("sheet"), "v": 2, "runs": runs},
               lambda: render_scene(cfg))
    M = cached(cfg, "tiles", {"t": cfg["time"], "runs": runs}, lambda: render_tiles(cfg))
    Sh = cached(cfg, "shape", {"t": cfg["time"], "s": cfg["tiles"]["shape"], "bg": cfg["colors"]["tile"],
                               "sheet": cfg.get("sheet"), "runs": runs}, lambda: render_shape(cfg))
    D = data(cfg)
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    if show_strip:
        strip(cv, cfg, S)
    A = scene(cv, cfg, R)
    diagram(cv, cfg, A)
    tiles(cv, cfg, M, D, Sh)
    save(fig, cfg)


if __name__ == "__main__":
    main()
