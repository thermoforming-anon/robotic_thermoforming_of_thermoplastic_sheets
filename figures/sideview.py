"""Side views of the strip and small sketch plots, shared by the method figures (phases, heating and servoing,
estimation): the strip as a polyline of the run (world x horizontal, z vertical), coloured by its temperature, with
the target outline, the grippers, and the heat gun; small axes drawn as the sketches of the analysis figure.

    D = load(cfg, times=[16.0, 28.0], chain_time=28.0)   # profiles of the saved run (cached)
    side = Side(centre_mm, centre_world, scale)            # world -> mm
    sheet(cv, side(fr["line"]), fr["T"], cm, lim, thick, edge)
"""
from __future__ import annotations

import json

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle

from common import Frames, cached, light_simulation, outputs
from diagram import Canvas

MM = 1.0 / 25.4
PT = 72.0 / 25.4               # points per millimetre (line widths that must match a size in mm)


def lines(t) -> str:
    """A label given as a list of lines in the YAML."""
    return "\n".join(t) if isinstance(t, (list, tuple)) else t


# ----------------------------------------------------------------------------- data of the run (cached)
def load(cfg: dict, times, chain_time: float | None = None, log: bool = True) -> dict:
    """Profiles along the strip (averaged across its width) at the given instants, the target profile, the prior
    (chain of frame elements) at `chain_time`, the logs, and the constants of the controller."""
    key = cfg["run"]
    spec = {"run": key, "runs": [key], "times": sorted(float(t) for t in times), "chain": chain_time, "log": log,
            "v": 3}

    def make() -> dict:
        sim = light_simulation(key)
        F = Frames(cfg, key)
        arc = np.load(outputs(cfg) / key / "run.npz", allow_pickle=False)
        mesh, mat, sc = sim.mesh, sim.mat, sim.cfg
        X = np.asarray(mesh.X, float)
        stations = np.unique(np.round(X[:, 0], 6))
        rows = [np.flatnonzero(np.abs(X[:, 0] - s) < 1e-5) for s in stations]

        def prof(a) -> np.ndarray:
            a = np.asarray(a, float)
            return np.array([a[r].mean(axis=0) for r in rows])

        # the forming region (5), replayed on the stored frames of the Form phase (one per control period)
        exc = np.asarray(sim.heating.excluded, bool)
        on, off = sc.demand.eps_on, sc.demand.eps_off
        eps_all = F.array("eps")
        idx_form = np.flatnonzero(F.phase == "form")
        forming, masks = np.zeros(mesh.n, bool), []
        for i in idx_form:
            forming = ((eps_all[i] > on) | (forming & (eps_all[i] > off))) & ~exc
            masks.append(forming.copy())
        masks = np.array(masks)

        def frame(t: float) -> dict:
            fr = F.at(t)
            x = np.asarray(fr["x"], float)
            out = {"t": fr["t"], "phase": fr["phase"], "line": prof(x), "T": prof(fr["T"]),
                   "T_star": prof(fr["T_star"]), "eps": prof(fr["eps"]),
                   "grip": np.array([np.asarray(G, float)[:3, 3] for G in fr["grippers"]]),
                   "nozzle": np.asarray(fr["nozzle"], float)[:3, 3], "focal": np.asarray(fr["focal"], float),
                   "d": fr["d"], "gun_on": fr["gun_on"], "p": np.asarray(fr["p"], float)}
            if fr["phase"] == "form":
                k = int(np.argmin(np.abs(F.t[idx_form] - fr["t"])))
                out["forming"] = prof(masks[k]) > 0.5
                out["formed"] = prof(masks[:k + 1].any(axis=0)) > 0.5      # Omega_FD: union of Omega_F so far
            return out

        out = {"stations": stations, "frames": {f"{t:g}": frame(t) for t in spec["times"]},
               "Y_line": prof(np.asarray(sim.Y_al, float))}
        if chain_time is not None:   # the prior: frame elements along the measured centreline, with their moduli
            frc = F.at(chain_time)
            xc, Tc = np.asarray(frc["x"], float), np.asarray(frc["T"], float)
            out["chain"] = {"P": np.array([xc[s].mean(axis=0) for s in sim.frame.slab]),
                            "T": np.array([Tc[b].mean() for b in sim.frame.bins]),
                            "E": np.array([np.mean(mat.modulus(Tc[b])) for b in sim.frame.bins]),
                            "grip": np.array([np.asarray(G, float)[:3, 3] for G in frc["grippers"]])}
            T_grid = np.linspace(sc.T_amb, mat.T_hi + 12.0, 240)
            out["E_curve"] = (T_grid, np.asarray(mat.modulus(T_grid), float))
        if log:
            est = sc.servo.estimator
            u = np.asarray(arc["log/u"], float).copy()
            u[:, 3:6] *= est.l_c
            u[:, 9:12] *= est.l_c
            q = np.cumsum(u, axis=0) * sc.dt
            dq = np.r_[np.full(est.window, np.nan), np.linalg.norm(q[est.window:] - q[:-est.window], axis=1)]
            L = {k: np.asarray(arc[f"log/{k}"], float) for k in ("t", "phase", "T_c", "T_core", "readiness", "gain",
                                                                 "e_feat")}
            L["dq"] = dq
            out["log"] = L
        meta = json.loads(str(arc["meta"]))
        out["switch_times"] = [meta["t_reached"], meta["t_cool"], meta["t_release"]]
        out["par"] = {"T_amb": sc.T_amb, "T_g": mat.T_g, "T_lo": mat.T_lo, "T_f": mat.T_form, "T_hi": mat.T_hi,
                      "eps_on": on, "eps_off": off, "delta_q": est.min_motion if log else None,
                      "delta_s": est.standstill if log else None, "xi_min": sc.readiness_min,
                      "eps_h": sc.servo.barrier.eps}
        return out

    return cached(cfg, "data", spec, make)


# ----------------------------------------------------------------------------- the strip in side view
def sheet_colormap(cfg: dict, P: dict):
    """The colour map of the sheet temperature of the paper renders, and its range."""
    from thermoshape.render import sheet_cmap
    sh = {k: v for k, v in (cfg.get("sheet") or {}).items() if k in ("cold", "mid") and v}
    lim = (P["T_amb"], P["T_hi"] + 20.0)
    return sheet_cmap(P["T_amb"], P["T_g"], P["T_lo"], P["T_f"], P["T_hi"], lim[1], **sh), lim


class Side:
    """Side view of the strip (world x horizontal, z vertical) at one scale [mm per m] around a centre."""

    def __init__(self, centre_mm, centre_world, scale: float):
        self.c, self.w, self.s = np.asarray(centre_mm, float), np.asarray(centre_world, float), float(scale)

    def __call__(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))
        return self.c + self.s * (P[:, [0, 2]] - self.w)


def normals(P) -> np.ndarray:
    """Unit normals of a polyline (to the left of its direction)."""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return np.c_[-d[:, 1], d[:, 0]]


def band(P, half: float) -> np.ndarray:
    """Outline of a strip of half-thickness `half` around the polyline P (a closed polygon with square ends)."""
    P = np.asarray(P, float)
    n = normals(P)
    return np.vstack([P + half * n, (P - half * n)[::-1]])


def strip(cv: Canvas, P: np.ndarray, colors, thick: float, edge: str, zorder: float = 3.0, lw: float = 0.4) -> None:
    """A strip in side view, of thickness `thick` [mm]: one colour per segment inside a thin dark outline."""
    outline = band(P, 0.5 * thick)
    lc = LineCollection(np.stack([P[:-1], P[1:]], axis=1), colors=colors, linewidths=(thick + 0.4) * PT,
                        capstyle="projecting", zorder=zorder)
    cv.ax.add_collection(lc)
    lc.set_clip_path(Polygon(outline, closed=True, transform=cv.ax.transData))
    cv.ax.add_patch(Polygon(outline, closed=True, fc="none", ec=edge, lw=lw, joinstyle="round", zorder=zorder + 0.1))


def sheet(cv: Canvas, P: np.ndarray, T: np.ndarray, cm, lim, thick: float, edge: str, zorder: float = 3.0) -> None:
    """The strip coloured by the temperature along it."""
    strip(cv, P, cm(np.clip((0.5 * (T[:-1] + T[1:]) - lim[0]) / (lim[1] - lim[0]), 0.0, 1.0)), thick, edge, zorder)


def target(cv: Canvas, P: np.ndarray, color: str, thick: float, lw: float = 0.5, zorder: float = 2.6) -> None:
    """The target shape of the strip: the dashed outline of a strip of the same thickness and extent."""
    cv.ax.add_patch(Polygon(band(P, 0.5 * thick), closed=True, fc="none", ec=color, lw=lw, ls=(0, (3.4, 1.9)),
                            joinstyle="round", capstyle="butt", zorder=zorder))


def gripper(cv: Canvas, xy, along, color: str, size=(2.1, 1.5), opened: bool = False, zorder: float = 5.0) -> None:
    """A gripper as a small block aligned with the strip where it holds it (an outline when it has opened)."""
    w, h = size
    ang = float(np.degrees(np.arctan2(along[1], along[0])))
    cv.ax.add_patch(Rectangle((xy[0] - w / 2, xy[1] - h / 2), w, h, angle=ang, rotation_point="center",
                              fc="white" if opened else color, ec=color, lw=0.55, joinstyle="round", zorder=zorder))


def jaws(cv: Canvas, end, d, color: str, length: float, thick: float, gap: float = 0.5, plate: float = 0.42,
         zorder: float = 5.0) -> None:
    """An open gripper: two jaw plates along the strip at its end `end` (direction `d`, outward), each `gap` mm
    clear of the strip of thickness `thick`."""
    end, d = np.asarray(end, float), np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    ang = float(np.degrees(np.arctan2(d[1], d[0])))
    for s in (-1.0, 1.0):
        c = end + d * (0.5 * length - 0.35) + s * n * (0.5 * thick + gap + 0.5 * plate)
        cv.ax.add_patch(Rectangle((c[0] - 0.5 * length, c[1] - 0.5 * plate), length, plate, angle=ang,
                                  rotation_point="center", fc=color, ec=color, lw=0.3, zorder=zorder))


def grippers(cv: Canvas, side: Side, line, grip, color: str, size=(2.1, 1.5), released: bool = False,
             gap: float = 0.9, thick: float | None = None) -> list:
    """The two grippers at the ends of the strip; once the part is released, the second one is drawn as two open
    jaws around the end of the strip (if `thick` is given) or as an outline off the end. Returns the centre and
    direction (along the strip, outward) of each."""
    P = side(line)
    G = side(grip)
    out = []
    for g, (a, b) in enumerate(((P[3], P[0]), (P[-4], P[-1]))):
        d = (b - a) / np.linalg.norm(b - a)
        xy = G[g]
        opened = released and g == 1
        if opened and thick is not None:                      # the gripper that released the part: open jaws
            jaws(cv, P[-1], d, color, size[0], thick)
            out.append((np.asarray(P[-1], float), d))
            continue
        if opened:                                            # the gripper that released the part, drawn off its end
            xy = P[-1] + d * (0.5 * size[0] + gap)
        gripper(cv, xy, d, color, size=size, opened=opened)
        out.append((np.asarray(xy, float), d))
    return out


def gun(cv: Canvas, tip, toward, colors: dict, body=(2.6, 1.7), nozzle: float = 1.0, half: float = 1.2,
        jet_alpha: float = 0.3, zorder: float = 4.0) -> None:
    """Heat gun: a body and a tapered nozzle that ends at `tip`, and its jet as a light cone that widens toward the
    point `toward` (no jet if `jet_alpha` is 0)."""
    tip, toward = np.asarray(tip, float), np.asarray(toward, float)
    a = (toward - tip) / np.linalg.norm(toward - tip)
    n = np.array([-a[1], a[0]])
    L, wd = body
    w0 = 0.27 * wd                                            # half-width of the nozzle mouth
    if jet_alpha > 0:
        cv.ax.add_patch(Polygon([tip + n * w0, toward + n * half, toward - n * half, tip - n * w0], closed=True,
                                fc=colors["jet"], ec="none", alpha=jet_alpha, zorder=zorder - 1.6))
    back = tip - a * nozzle
    for pts in ([tip + n * w0, back + n * 0.42 * wd, back - n * 0.42 * wd, tip - n * w0],
                [back + n * 0.5 * wd, back - a * L + n * 0.5 * wd, back - a * L - n * 0.5 * wd, back - n * 0.5 * wd]):
        cv.ax.add_patch(Polygon(pts, closed=True, fc=colors["gun"], ec=colors["gun"], lw=0.5, joinstyle="round",
                                zorder=zorder))


# ----------------------------------------------------------------------------- marks
def dot(cv: Canvas, xy, color: str, r: float = 0.42, edge: str = "none", lw: float = 0.3, zorder: float = 6.0,
        ax=None) -> None:
    (ax or cv.ax).add_patch(Circle(tuple(xy), r, fc=color, ec=edge, lw=lw, zorder=zorder))


def head(ax, tip, d, color: str, head_len: float = 1.0, head_w: float = 0.65, zorder: float = 6.0) -> None:
    d = np.asarray(d, float) / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    tip = np.asarray(tip, float)
    ax.add_patch(Polygon([tip, tip - d * head_len + n * head_w / 2, tip - d * head_len - n * head_w / 2], closed=True,
                         fc=color, ec="none", zorder=zorder))


def arrow2(cv: Canvas, a, b, color: str, lw: float = 0.45, head_len: float = 0.9, head_w: float = 0.65,
           zorder: float = 6.0, ax=None) -> None:
    """Straight line from a to b (mm) with a filled head at both ends (a dimension, or a quantity that varies)."""
    ax = ax or cv.ax
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    ax.plot(*np.c_[a + d * 0.8 * head_len, b - d * 0.8 * head_len], color=color, lw=lw, solid_capstyle="butt",
            zorder=zorder)
    head(ax, a, -d, color, head_len, head_w, zorder)
    head(ax, b, d, color, head_len, head_w, zorder)


def curve_arrow(cv: Canvas, P, color: str, lw: float = 0.9, head_len: float = 1.2, head_w: float = 0.9,
                zorder: float = 5.0, dashes=None, ax=None) -> None:
    """A path (mm) with a filled head at its end; the line stops one head length before the end, along the path."""
    ax = ax or cv.ax
    P = np.asarray(P, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    Q = P[s <= s[-1] - 0.9 * head_len]
    kw = {"dashes": dashes} if dashes else {}
    ax.plot(Q[:, 0], Q[:, 1], color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="round", zorder=zorder, **kw)
    head(ax, P[-1], P[-1] - Q[-1], color, head_len, head_w, zorder)


def dim(cv: Canvas, a, b, color: str, off: float = 0.0, lw: float = 0.45, tick: float = 0.65) -> np.ndarray:
    """Dimension line between a and b (mm), shifted sideways by `off`, with end ticks; returns its middle."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    a2, b2 = a + off * n, b + off * n
    cv.ax.plot([a2[0], b2[0]], [a2[1], b2[1]], color=color, lw=lw, zorder=6)
    for p in (a2, b2):
        cv.ax.plot([p[0] - tick * n[0], p[0] + tick * n[0]], [p[1] - tick * n[1], p[1] + tick * n[1]], color=color,
                   lw=lw, zorder=6)
    return 0.5 * (a2 + b2)


# ----------------------------------------------------------------------------- small axes
class Plot:
    """Small axes placed in mm, drawn as the axes of the sketches of the analysis figure: two thin lines with a
    filled head, which extend `ext` mm beyond the data area. `to` maps data to mm (linear axes), for the arrows and
    labels that are drawn on the canvas."""

    def __init__(self, cv: Canvas, box, xlim, ylim, color: str, lw: float = 0.45, size: float = 6.0,
                 ext=(1.3, 1.3)):
        self.box, self.xlim, self.ylim = box, xlim, ylim
        x, y, w, h = box
        ax = cv.inset(box)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=1.1, width=lw, pad=1.0, labelsize=size, colors=color)
        ax.set_xticks([])
        ax.set_yticks([])
        self.ax = ax
        for end in ((x + w + ext[0], y), (x, y + h + ext[1])):   # above the content of the axes (tints reach the axes)
            e = np.array(end)
            d = (e - np.array([x, y])) / np.linalg.norm(e - np.array([x, y]))
            cv.over.plot(*np.c_[(x, y), e - d * 0.8], color=color, lw=lw, solid_capstyle="butt", zorder=5)
            head(cv.over, e, d, color, zorder=5)
        self.x_end, self.y_end = (x + w + ext[0], y), (x, y + h + ext[1])

    def to(self, px, py) -> np.ndarray:
        x, y, w, h = self.box
        return np.array([x + w * (px - self.xlim[0]) / (self.xlim[1] - self.xlim[0]),
                         y + h * (py - self.ylim[0]) / (self.ylim[1] - self.ylim[0])])
