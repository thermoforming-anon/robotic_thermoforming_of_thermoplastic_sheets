"""Fig. 1: the problem and the proposed system, in one column.

Top: close-up of the cell while forming (heat gun, gripper, heated band dotted, target shape dashed); the
render is cropped above and below (cell.crop) to the part that matters. Middle: the closed loop: 3D and thermal
measurements (the measured mesh as a point cloud coloured by depth, and the thermal image) -> controller ->
commands (heat-gun pose in SE(3), gripper twists in se(3)). Bottom: the sheet at instants of the forming phase and
after release (coloured by temperature, with its initial shape and the target shape), and, on a continuous time
axis, the plots listed in plots.rows: the temperature of the cumulative forming region and the shape error, with the run
without heating in grey for comparison (cold, the error stalls and the strip springs back). A row of kind
"moment" (the gripper moment against its limit) can be added in the YAML. Settings in fig1_overview.yaml.

    python fig1_overview.py               # renders are cached in .cache/ (--rerender to redo them)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from cell3d import Cell, boundary, iso_lines, project_polyline, sheet_box, sheet_style, thermal_camera
from common import PHASES, Frames, cached, config, latex, light_simulation, outputs, save, style
from diagram import Canvas

MM = 1.0 / 25.4


def _text(t):
    return "\n".join(t) if isinstance(t, (list, tuple)) else t


# ----------------------------------------------------------------------------- renders (cached)
def render_cell(cfg: dict) -> dict:
    """Close-up of the cell, its overlays (Omega_ROI, target outline), and the callout anchors (pixels)."""
    m = cfg["cell"]
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    fr = dict(F.at(m["time"]))
    cell = Cell(sim, size=tuple(m["render_size"]), parts=tuple(m.get("parts", ("arms", "grippers", "gun"))),
                sheet=cfg.get("sheet"))
    pts = {}
    hd = m.get("camera_head")
    if hd:                     # the camera head, drawn where the close-up has room (it is above the cell)
        cell.set_view(**m["camera"])
        eye, ray = cell.ray(*hd["at"])
        x_mid = np.asarray(fr["x"], float).mean(axis=0)
        at = x_mid + hd.get("face", 0.0) * (eye - x_mid)       # turned toward the viewer, so the lenses show
        head = cell.add_head(eye + hd["depth"] * ray, at, scale=hd["scale"])
        pts["head"] = head[:3, 3]
    img = cell.render(fr, m["camera"], background=m["panel"]["color"])[..., :3]
    level = sim.cfg.T_amb + 0.5 * (sim.mat.T_form - sim.cfg.T_amb)
    roi = [r for line in iso_lines(sim, fr["x"], fr["T_star"], level) for r in project_polyline(cell, line)]
    target = [r for line in boundary(sim, sim.Y_al) for r in project_polyline(cell, line)]
    noz, g1, g2 = (np.asarray(T, float) for T in (fr["nozzle"], fr["grippers"][0], fr["grippers"][1]))
    pts.update({"gun": noz[:3, 3] - 0.17 * noz[:3, 2], "barrel": noz[:3, 3] - 0.03 * noz[:3, 2],
                "nozzle": noz[:3, 3], "focal": np.asarray(fr["focal"], float),
                "gripper1": g1[:3, 3] - 0.06 * g1[:3, 2], "gripper2": g2[:3, 3] - 0.06 * g2[:3, 2]})
    uv, _ = cell.overlay(np.array(list(pts.values())))
    anchors = {k: uv[i] for i, k in enumerate(pts)}
    H_, W_ = img.shape[:2]
    for key, lines in (("roi", roi), ("target", target)):          # point of each outline nearest to a hint
        if lines:
            P = np.vstack(lines)
            hx, hy = m.get("anchor_hints", {}).get(key, (0.5, 1.0))
            anchors[key] = P[np.argmin(np.hypot(P[:, 0] / W_ - hx, P[:, 1] / H_ - hy))]
    cell.close()
    return {"img": img, "roi": roi, "target": target, "anchors": anchors}


def render_measurements(cfg: dict) -> dict:
    """What the sensor head measures at the instant of the close-up, in one crop: the thermal image and the
    measured mesh (node positions projected in the same view, with their depth)."""
    m = cfg["loop"]["measured"]
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    fr = dict(F.at(cfg["cell"]["time"]))
    cell = Cell(sim, size=(64, 48), parts=("arms",), ssaa=False, ao=False)
    cam = thermal_camera(sim, cell.centre, m["camera_size"], m["view_angle"])
    u0, v0, w, h = sheet_box(cam, [fr["x"]], m["margin"], m["aspect"])
    T = cam.image({**fr, "q": np.array(cell._joints(fr))})[v0:v0 + h, u0:u0 + w]
    x = np.asarray(fr["x"], float)
    uv = cam.project(x) - np.array([u0, v0])
    depth = np.linalg.norm(x - cam.plotter.camera_position[0], axis=1)
    lines = [cam.project(line) - np.array([u0, v0]) for line in boundary(sim, x)]
    out = {"T": T, "T_range": (cam.T_lo, cam.T_hi), "uv": uv, "depth": depth, "lines": lines, "size": (w, h)}
    cam.close()
    cell.close()
    return out


def render_snapshots(cfg: dict) -> dict:
    """The sheet alone at instants of the cycle, coloured by temperature, with the outlines of its initial
    flat state and of the target shape (vector overlays), all from one side view."""
    sn = cfg["snapshots"]
    F = Frames(cfg, cfg["run"])
    sim = light_simulation(cfg["run"])
    x0 = np.asarray(F[0]["x"], float)
    cell = Cell(sim, size=tuple(sn["render_size"]), parts=(), sheet=cfg.get("sheet"))
    cell.centre = x0.mean(axis=0)
    out = []
    for s in sn["instants"]:
        fr = dict(F.at(s["t"])) if "t" in s else dict(F.pick(s["phase"], s["where"]))
        img = cell.render(fr, sn["camera"], background=sn["background"])[..., :3]
        init = [r for line in boundary(sim, x0) for r in project_polyline(cell, line)]
        cur = [r for line in boundary(sim, fr["x"]) for r in project_polyline(cell, line)]
        target = [r for line in boundary(sim, sim.Y_al) for r in project_polyline(cell, line)]
        out.append({"img": img, "init": init, "cur": cur, "target": target, "t": float(fr["t"]),
                    "phase": fr["phase"]})
    cell.close()
    T0, T1 = sim.cfg.T_amb, sim.mat.T_hi + 20.0
    return {"snaps": out, "T_range": (T0, T1)}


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


def top(cv: Canvas, cfg: dict, R: dict) -> None:
    m, tx = cfg["cell"], cfg["text"]
    x, y, w, h = m["panel"]["box"]
    cv.panel(m["panel"]["box"], m["panel"]["color"])
    ct, cb = m.get("crop", (0.0, 0.0))                       # shares of the render left out above and below
    H0 = R["img"].shape[0]
    r0, r1 = int(round(ct * H0)), H0 - int(round(cb * H0))
    img = R["img"][r0:r1]
    shift = np.array([0.0, float(r0)])
    ext = cv.image(img, (x + 0.3, y + 0.3, w - 0.6, h - 0.6), clip_radius=2.0)
    ih, iw = img.shape[:2]
    to_mm = lambda p: (ext[0] + p[0] * (ext[1] - ext[0]) / iw,  # noqa: E731
                       ext[3] - (p[1] - r0) * (ext[3] - ext[2]) / ih)
    _overlay(cv, [ln - shift for ln in R["target"]], ext, img.shape, color=m["target"]["color"],
             lw=m["target"]["lw"], dashes=m["target"]["dash"], path_effects=_halo(m["target"]["lw"]))
    _overlay(cv, [ln - shift for ln in R["roi"]], ext, img.shape, zorder=3.1, color=m["roi"]["color"],
             lw=m["roi"]["lw"], dashes=m["roi"]["dash"])
    ti = m.get("title")
    if ti:                                                    # what the panel shows, placed next to the sheet
        cv.text(ti["xy"], ti["text"], size=ti.get("size", tx["size"]), color=tx["ink"], ha=ti.get("ha", "right"),
                va=ti.get("va", "top"))
    for co in m["callouts"]:                                  # labels next to their elements, without leader lines
        if co["anchor"] not in R["anchors"]:
            continue
        ax_, ay_ = to_mm(R["anchors"][co["anchor"]])
        dx, dy = co["offset"]
        cv.text((ax_ + dx, ay_ + dy), _text(co["text"]), size=tx["small"], color=co.get("color", tx["ink"]),
                ha=co.get("ha", "left"), va=co.get("va", "center"), linespacing=1.12,
                bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc=m["panel"]["color"], ec="none",
                          alpha=0.85))


def loop(cv: Canvas, cfg: dict, M: dict) -> None:
    from thermoshape.render import thermal_rgb
    lp, tx = cfg["loop"], cfg["text"]
    for key in ("measured", "core", "commands"):
        b = lp[key]
        x, y, w, h = b["box"]
        cv.card(b["box"], radius=1.3)
        if "pairs" in b:                                      # role over method, e.g. temperature controller / EHCC
            n = len(b["pairs"])
            for k, (role, method) in enumerate(b["pairs"]):
                yc = y + 0.5 * h + (0.5 * (n - 1) - k) * b["pair_gap"]
                cv.text((x + 0.5 * w, yc + 0.2), role, size=tx["small"], color=tx["ink"], ha="center", va="bottom")
                cv.text((x + 0.5 * w, yc - 0.2), rf"\textbf{{{method}}}", size=tx["small"], color=tx["ink"],
                        ha="center", va="top")
            continue
        cv.text((x + 0.5 * w, y + h - 1.1), b["title"], size=tx["size"], color=tx["ink"], ha="center", va="top")
        for k, line in enumerate(b.get("lines", [])):
            cv.text((x + 0.5 * w, y + h - 4.8 - k * 2.9), line, size=tx["small"], color=tx["ink"], ha="center",
                    va="top")
    # the two measurements, side by side: the measured mesh (points, coloured by depth) and the thermal image
    b = lp["measured"]
    x, y, w, h = b["box"]
    iw_ = 0.5 * (w - 2.4)
    ih_ = h - 7.2
    for k, (label, kind) in enumerate(zip(b["labels"], ("mesh", "thermal"))):
        box = (x + 0.8 + k * (iw_ + 0.8), y + 3.0, iw_, ih_)
        if kind == "thermal":
            ext = cv.image(thermal_rgb(M["T"], *M["T_range"]), box, clip_radius=0.6)
            _overlay(cv, M["lines"], ext, M["T"].shape, color=cfg["thermal_outline"]["color"],
                     lw=cfg["thermal_outline"]["lw"], alpha=cfg["thermal_outline"]["alpha"])
        else:
            wpx, hpx = M["size"]
            s = min(box[2] / wpx, box[3] / hpx)
            ext = [box[0] + 0.5 * (box[2] - wpx * s), 0, box[1] + 0.5 * (box[3] - hpx * s), 0]
            ext = [ext[0], ext[0] + wpx * s, ext[2], ext[2] + hpx * s]
            cv.ax.add_patch(plt.Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fc=b["cloud_bg"],
                                          ec="none", zorder=2))
            d = M["depth"]
            P = np.c_[ext[0] + M["uv"][:, 0] * s, ext[3] - M["uv"][:, 1] * s]
            cv.ax.scatter(P[:, 0], P[:, 1], s=b["point_size"], c=(d - d.min()) / max(np.ptp(d), 1e-9),
                          cmap=b["cloud_cmap"], lw=0, zorder=3)
        cv.text((0.5 * (ext[0] + ext[1]), y + 1.0), label, size=tx["tiny"], color=tx["ink"], ha="center",
                va="bottom")
    (mx, my, mw, mh), (kx, ky, kw, kh), (ox, oy, ow, oh) = (lp[k]["box"] for k in ("measured", "core", "commands"))
    yc = my + 0.5 * mh
    cv.arrow([(mx + mw, yc), (kx, yc)])
    cv.arrow([(kx + kw, yc), (ox, yc)])
    top_y = cfg["cell"]["panel"]["box"][1]
    lx0, lx1 = lp["loop_x"]
    cv.arrow([(lx0, top_y), (lx0, my + mh)])                 # from the cell to the measurements
    cv.arrow([(lx1, oy + oh), (lx1, top_y)])                 # from the commands to the cell


def snapshots(cv: Canvas, cfg: dict, S: dict) -> list:
    """The sheet at the chosen instants; returns the x of the centre of each snapshot (for the guides)."""
    from thermoshape.render import sheet_cmap  # noqa: F401
    sn, tx = cfg["snapshots"], cfg["text"]
    x0, y0, w0, h0 = sn["box"]
    n = len(S["snaps"])
    gap = sn["gap"]
    cw = (w0 - (n - 1) * gap) / n
    centres = []
    for k, s in enumerate(S["snaps"]):
        cx = x0 + k * (cw + gap)
        cv.card((cx, y0, cw, h0), color=sn["background"], radius=0.8)
        ext = cv.image(s["img"], (cx + 0.2, y0 + 0.2, cw - 0.4, h0 - 0.4))
        _overlay(cv, s["init"], ext, s["img"].shape, color=sn["init"]["color"], lw=sn["init"]["lw"],
                 dashes=sn["init"]["dash"])
        _overlay(cv, s["cur"], ext, s["img"].shape, zorder=3.05, color=sn["current"]["color"],
                 lw=sn["current"]["lw"])
        _overlay(cv, s["target"], ext, s["img"].shape, zorder=3.1, color=sn["target"]["color"],
                 lw=sn["target"]["lw"], dashes=sn["target"]["dash"], path_effects=_halo(sn["target"]["lw"]))
        unit = "" if k == 0 else r"\,\mathrm{s}"
        label = sn["instants"][k].get("label") or rf"$t_{{{k}}}={s['t']:.0f}{unit}$"
        cv.text((cx + 0.6, y0 + h0 - 0.5), label, size=tx["tiny"] - 0.6, color=cfg["phases"]["strong"][s["phase"]],
                ha="left", va="top", zorder=6)
        centres.append(cx + 0.5 * cw)
    # legend of the two outlines, in one line above the row
    lg = sn["legend"]
    renderer = cv.fig.canvas.get_renderer()
    xx = lg["x"]
    for key in ("init", "target"):
        st = sn[key]
        cv.ax.plot([xx, xx + 3.0], [lg["y"], lg["y"]], color=st["color"], lw=st["lw"] + 0.2, dashes=st["dash"],
                   zorder=4)
        t_ = cv.text((xx + 3.6, lg["y"]), lg[key], size=tx["tiny"] - 0.6, color=tx["muted"], va="center")
        bb = t_.get_window_extent(renderer=renderer).transformed(cv.ax.transData.inverted())
        xx = bb.x1 + 2.0
    # colour scale of the sheet temperature (the colour map of the renders)
    from thermoshape.render import sheet_cmap as _cm
    sim_rng = S["T_range"]
    mat = cfg["_mat"]
    cm = _cm(sim_rng[0], mat.T_g, mat.T_lo, mat.T_form, mat.T_hi, sim_rng[1], **sheet_style(cfg.get("sheet")))
    cb = sn["colorbar"]
    cax = cv.inset(cb["box"])
    cax.imshow(np.linspace(1, 0, 256)[:, None], aspect="auto", cmap=cm, extent=[0, 1, *sim_rng])
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks(cb["ticks"])
    cax.tick_params(labelsize=tx["tiny"] - 1.0, length=1.2, pad=0.6, width=0.4)
    for s_ in cax.spines.values():
        s_.set_visible(False)
    bx, by, bw, bh = cb["box"]
    cv.text((bx + 0.5 * bw, by + bh + 0.5), cb["label"], size=tx["tiny"] - 1.0, color=tx["muted"], ha="center",
            va="bottom")
    return centres


def plots(cv: Canvas, cfg: dict, L: dict, L0: dict, S: dict) -> None:
    pl, tx = cfg["plots"], cfg["text"]
    mat = cfg["_mat"]
    t, ph = L["t"], L["phase"].astype(int)
    t_end = float(t[-1])
    # One phase clock drives every row. In particular, never shade the error row from the no-heating run: that
    # ablation has a longer FORM phase and skips HOLD, so its native phase clock cannot align with temperature.
    phase_edges = np.r_[0, np.flatnonzero(np.diff(ph)) + 1, len(t)]
    phase_spans = [(PHASES[ph[i0]], float(t[i0]), float(t[min(i1, len(t) - 1)]))
                   for i0, i1 in zip(phase_edges[:-1], phase_edges[1:])]
    phase_starts = {name: a for name, a, _ in phase_spans}
    t_release = phase_starts.get("released", t_end)
    col = pl["colors"]
    noheat_dash = pl.get("noheat_dash", (0.7, 1.3))
    rows = {}
    spec = {row["kind"]: row for row in pl["rows"]}
    for k, row in enumerate(pl["rows"]):
        box = (pl["x"], row["y"], pl["w"], row["h"])
        ax = cv.inset(box)
        rows[row["kind"]] = ax
        ax.set_xlim(0.0, t_end)
        for name, t0, t1 in phase_spans:
            ax.axvspan(t0, t1, color=cfg["phases"]["colors"][name], lw=0, zorder=0, alpha=0.7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_linewidth(0.5)
        ax.spines["bottom"].set_linewidth(0.5)
        ax.tick_params(labelsize=tx["tiny"] - 0.3, length=1.5, pad=0.8, width=0.5)
        ax.patch.set_alpha(0.0)
        if k < len(pl["rows"]) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        if row.get("key") is None:                                # the name of the plot, centred above it
            cv.text((pl["x"] + 0.5 * pl["w"], row["y"] + row["h"] + 0.35), row["title"], size=tx["tiny"] - 0.4,
                    color=tx["ink"], ha="center", va="bottom")
        ax.set_xticks(pl["ticks"])
        if row.get("ylabel"):
            cv.text((pl["ylabel_x"], row["y"] + 0.5 * row["h"]), row["ylabel"], size=tx["tiny"] - 0.3, color=tx["ink"],
                    ha="center", va="center", rotation=90)
    aT, aE = rows["temperature"], rows["error"]
    # temperature of the cumulative forming region (mean, with its range), its setpoint, the process window, and T_g
    # (the glass transition in its own colour: line, name, and tick label)
    c_g = col.get("T_g", tx["muted"])
    aT.axhspan(mat.T_lo, mat.T_hi, color=col["window"], alpha=0.85, lw=0, zorder=0.5)
    aT.axhline(mat.T_g, color=c_g, lw=0.6, ls=(0, tuple(pl.get("T_g_dash", (1, 1.4)))), zorder=1)
    aT.fill_between(t, L["T_core_min"], L["T_core_max"], color=col["T"], alpha=0.16, lw=0, zorder=2)
    aT.plot(t, L["T_c"], color=tx["ink"], lw=0.7, dashes=(3.0, 1.4), zorder=3)
    aT.plot(t, L["T_core"], color=col["T"], lw=1.0, zorder=4)
    aT.set_ylim(*spec["temperature"]["ylim"])
    aT.set_yticks([mat.T_g, mat.T_form])
    aT.set_yticklabels([f"{mat.T_g:.0f}", f"{mat.T_form:.0f}"])
    aT.get_yticklabels()[0].set_color(c_g)
    aT.text(pl["label_t"]["window"], 0.5 * (mat.T_lo + mat.T_hi), pl["labels"]["window"], ha="center", va="center",
            fontsize=tx["tiny"] - 0.8, color="#7a4f00", zorder=6)
    aT.text(pl["label_t"]["T_g"], mat.T_g - 2.0, pl["labels"]["T_g"], ha="left", va="top",
            fontsize=tx["tiny"] - 0.8, color=c_g, zorder=6)
    # Above the plot, its two curves as a key in one line (centred on the plot): the mean temperature over the formed
    # region (solid) and the temperature target (dashed); the key stays off the process window and the phase colours.
    rowT = spec["temperature"]
    if rowT.get("key"):
        renderer = cv.fig.canvas.get_renderer()
        inv = cv.ax.transData.inverted()
        y_k = rowT["y"] + rowT["h"] + rowT["key"].get("dy", 1.3)
        sample, gap, sep = rowT["key"].get("sample", 3.0), 0.6, rowT["key"].get("sep", 2.4)
        items = []
        for text_, st in ((rowT["title"], dict(color=col["T"], lw=1.0)),
                          (pl["labels"]["target"], dict(color=tx["ink"], lw=0.7, dashes=(3.0, 1.4)))):
            t_ = cv.text((0.0, y_k), text_, size=tx["tiny"] - 0.4, color=tx["ink"], va="center")
            items.append((t_, st, t_.get_window_extent(renderer=renderer).transformed(inv).width))
        total = sum(sample + gap + w_ for _, _, w_ in items) + sep * (len(items) - 1)
        xx = pl["x"] + 0.5 * pl["w"] - 0.5 * total
        for t_, st, w_ in items:
            cv.ax.plot([xx, xx + sample], [y_k, y_k], zorder=4, solid_capstyle="butt", **st)
            t_.set_position((xx + sample + gap, y_k))
            xx += sample + gap + w_ + sep
    # Shape error: RMS distance of all nodes to the target after rigid alignment (the e_rel of the tables after
    # release). Keep the no-heating trace, but synchronize its release with the heated run: no heating has no HOLD
    # or COOL phases, so its still-constrained FORM trace is continued through those shared phases and its RELEASED
    # samples are shifted to start at the shared release boundary.
    ph0 = L0["phase"].astype(int)
    constrained0 = ph0 == 0
    t0 = L0["t"][constrained0]
    e0 = L0["e_proc"][constrained0] * 1e3
    before_release = t0 <= t_release
    t0, e0 = t0[before_release], e0[before_release]
    aE.plot(t0, e0, color=col["noheat"], lw=0.9, dashes=noheat_dash, dash_capstyle="round", zorder=3)
    if t0[-1] < t_release:                                  # keep the stalled strip constrained until shared release
        aE.plot([t0[-1], t_release], [e0[-1], e0[-1]], color=col["noheat"], lw=0.9, dashes=noheat_dash,
                dash_capstyle="round", zorder=3)
    aE.plot(t, L["e_proc"] * 1e3, color=col["e"], lw=1.0, zorder=4)
    aE.set_ylim(*spec["error"]["ylim"])
    released0 = ph0 == 3
    tr0 = L0["t"][released0]
    er0 = L0["e_proc"][released0] * 1e3
    tr0 = t_release + tr0 - tr0[0]
    shown0 = tr0 <= t_end
    aE.plot([t_release, t_release], [e0[-1], er0[0]], color=col["noheat"], lw=0.9, dashes=noheat_dash,
            dash_capstyle="round", zorder=3)
    aE.plot(tr0[shown0], er0[shown0], color=col["noheat"], lw=0.9, dashes=noheat_dash,
            dash_capstyle="round", zorder=3)
    # Put the released value outside the data rectangle; the y-axis label already supplies the unit [mm].
    y0, y1 = spec["error"]["ylim"]
    aE.text(1.005, (float(er0[-1]) - y0) / (y1 - y0), pl["labels"]["springback"], transform=aE.transAxes,
            ha="left", va="center", fontsize=tx["tiny"] - 0.3, color=col["noheat"], clip_on=False)
    aE.set_yticks(spec["error"]["yticks"])
    aE.set_yticklabels([f"{v:g}" for v in spec["error"]["yticks"]])
    # Both shape-error curves are named inside their plot.
    lgE = pl["legends"]["error"]
    for key, yy, kw in (("withheat", lgE["with_y"], dict(color=col["e"], lw=1.0)),
                        ("noheat", lgE["without_y"], dict(color=col["noheat"], lw=0.9,
                                                          dashes=noheat_dash, dash_capstyle="round"))):
        aE.plot([lgE["x"], lgE["x"] + lgE["sample"]], [yy] * 2, zorder=6, **kw)
        aE.text(lgE["x"] + lgE["sample"] + 4.0, yy, pl["labels"][key], ha="left", va="center",
                fontsize=tx["tiny"] - 0.4, color=tx["ink"], zorder=6)
    if "moment" in rows:                                      # gripper moment against its limit (optional row)
        aM = rows["moment"]
        m = np.maximum(L["m1"], L["m2"]) / cfg["_m_max"]
        m0 = np.maximum(L0["m1"], L0["m2"]) / cfg["_m_max"]
        aM.axhline(1.0, color=col["limit"], lw=0.7, zorder=2)
        aM.plot(L0["t"], m0, color=col["noheat"], lw=0.9, zorder=3)
        aM.plot(t, m, color=col["m"], lw=0.9, zorder=4)
        aM.set_ylim(*spec["moment"]["ylim"])
        aM.set_yticks([0, 1])
        aM.text(t_end, 1.02, pl["labels"]["limit"] + " ", ha="right", va="bottom", fontsize=tx["tiny"] - 0.6,
                color=col["limit"], zorder=6)
    # phase names above the temperature panel
    for name, t0, t1 in phase_spans:
        tm = 0.5 * (t0 + t1)
        ha = "center"
        if name == "released":                                # narrow span at the end: right-aligned
            tm, ha = 0.995 * t_end, "right"
        aT.text(tm, spec["temperature"]["ylim"][0] + 4.0, cfg["phases"]["names"][name], ha=ha, va="bottom",
               fontsize=tx["tiny"] - 1.2, color=cfg["phases"]["strong"][name], zorder=6,
               bbox=dict(boxstyle="square,pad=0.1", fc=cfg["phases"]["colors"][name], ec="none"))
    # x label; `xlabel_at: end` puts it at the right end of the row of tick labels
    if pl.get("xlabel_at", "below") == "end":
        cv.text((pl["x"] + pl["w"], pl["xlabel_y"]), pl["xlabel"], size=tx["tiny"] - 0.3, color=tx["ink"], ha="right",
                va="top")
    else:
        cv.text((pl["x"] + 0.5 * pl["w"], pl["xlabel_y"]), pl["xlabel"], size=tx["tiny"], color=tx["ink"],
                ha="center", va="bottom")
    # Snapshot instants: the card labels give their times, while dashed lines and dots mark those times in the plots.
    # Each line carries its name, upright, just above the temperature plot (on top of the line).
    il = pl["instant_line"]
    x_of = lambda tt: pl["x"] + pl["w"] * tt / t_end                       # noqa: E731
    top_T = rowT["y"] + rowT["h"]
    for k, s in enumerate(S["snaps"]):
        tk = s["t"]
        for ax in rows.values():
            ax.axvline(tk, color=col["guide"], lw=il["lw"], dashes=il["dash"], zorder=1.6)
        up = float(il.get("raise", {}).get(k, 0.0))           # a name lifted clear of its neighbour, its line extended
        if up > 0.0:
            cv.ax.plot([x_of(tk)] * 2, [top_T, top_T + up + 0.1], color=col["guide"], lw=il["lw"], dashes=il["dash"],
                       zorder=1.6)
        cv.text((x_of(tk), top_T + il.get("tag_dy", 0.15) + up), rf"$t_{{{k}}}$",
                size=tx["tiny"] - il.get("tag_smaller", 0.9), color=tx["muted"], ha="center", va="bottom", zorder=7)
        i = int(np.argmin(np.abs(t - tk)))
        disp = aT.transData.transform((tk, L["T_core"][i]))
        xm, ym = cv.over.transData.inverted().transform(disp)
        cv.over.plot([xm], [ym], "o", ms=2.4, mfc=tx["ink"], mec="white", mew=0.4, zorder=8)


def _material(cfg: dict):
    from thermoshape.materials import material
    from thermoshape.scenarios import get
    return material(get(cfg["run"].split("@")[0]).material)


def _logs(cfg: dict, key: str) -> dict:
    data = np.load(outputs(cfg) / key / "run.npz", allow_pickle=False)
    names = ("t", "phase", "T_c", "T_core", "T_core_min", "T_core_max", "e_feat", "e_proc", "m1", "m2")
    return {k: np.asarray(data[f"log/{k}"], float) for k in names}


def main() -> None:
    cfg = config("fig1_overview")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    cfg["_mat"] = _material(cfg)
    from thermoshape.scenarios import get
    cfg["_m_max"] = float(get(cfg["run"].split("@")[0]).m_max)
    runs = [cfg["run"]]
    keys = ("time", "render_size", "camera", "camera_head", "anchor_hints", "parts")   # what the render depends on
    spec = {k: cfg["cell"][k] for k in keys if k in cfg["cell"]}
    R = cached(cfg, "cell", {"cell": spec, "bg": cfg["cell"]["panel"]["color"], "sheet": cfg.get("sheet"), "runs": runs},
               lambda: render_cell(cfg))
    M = cached(cfg, "measurements", {"m": cfg["loop"]["measured"], "t": cfg["cell"]["time"], "runs": runs},
               lambda: render_measurements(cfg))
    sn = cfg["snapshots"]
    S = cached(cfg, "snapshots", {"i": sn["instants"], "c": sn["camera"], "r": sn["render_size"],
                                  "sheet": cfg.get("sheet"), "runs": runs}, lambda: render_snapshots(cfg))
    L = _logs(cfg, cfg["run"])
    L0 = _logs(cfg, cfg["plots"]["noheat_run"])
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    cv.panel(cfg["lower_panel"]["box"], cfg["lower_panel"]["color"])
    top(cv, cfg, R)
    loop(cv, cfg, M)
    snapshots(cv, cfg, S)
    plots(cv, cfg, L, L0, S)
    save(fig, cfg)


if __name__ == "__main__":
    main()
