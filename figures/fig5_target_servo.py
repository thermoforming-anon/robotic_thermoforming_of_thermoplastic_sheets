"""Heating and servoing figure (Fig. 5 of the paper, Secs. IV-A and IV-C), one column.

Each panel is one scene of the strip in side view, from the run, with the quantities of its subsection drawn on the
strip itself, and small plots tied to the scene by colour (no cards and no arrows between steps):
  A  where to heat: the strain demand (4) drawn along the strip as a ribbon on its concave side, the offsets at the
     thresholds of the hysteretic rule (5), the forming region they select (teal, dotted bounds across the strip, as
     the heated band of Figs. 1-2), and the heat gun on it (close to the strip, not to scale); beside it, the
     temperature target (6) along the strip, which rises at a bounded rate toward its flat-top profile;
  B  how heating changes the shape servo: the prior J_0(T) as a chain of frame elements coloured by their measured
     temperature (cold stiff segments, a hot compliant hinge), the features, their targets, and the feature error,
     and the twists of the grippers; beside it, the datasheet modulus E(T) with the elements on it and the process
     window, and the gain (9), scaled by the fraction of the forming region inside the window.
Settings in fig5_target_servo.yaml.

    python fig5_target_servo.py
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle

from common import cached, config, latex, save, style
from diagram import Canvas
from sideview import (MM, Plot, Side, arrow2, band, curve_arrow, dot, gripper, grippers, gun, head, lines, load,
                      normals, sheet, sheet_colormap, strip, target)


def panel(cv: Canvas, cfg: dict, key: str) -> np.ndarray:
    """Wash and header of a panel; returns its origin (mm)."""
    p, tx = cfg["panels"][key], cfg["text"]
    x, y, w, h = p["box"]
    cv.panel(p["box"], cfg["colors"][p["lane"]])
    yh = y + h - 0.5 * cfg["header_h"]
    cv.marker((x + 3.2, yh), key, r=1.6, size=6.0)
    cv.text((x + 5.8, yh), p["title"], size=tx["title"], color=tx["ink"], va="center")
    cv.text((x + w - 1.9, yh), p["tag"], size=tx["note"], color=tx["muted"], ha="right", va="center")
    return np.array([x, y], float)


def _label_x(cv: Canvas, plot: Plot, text: str, cfg: dict) -> None:
    cv.text((plot.x_end[0], plot.x_end[1] - 1.05), text, size=cfg["text"]["note"], color=cfg["colors"]["axis"],
            ha="right", va="top")


# ----------------------------------------------------------------------------- A: where to heat
def scene_A(cv: Canvas, cfg: dict, D: dict, cm, lim, O) -> None:
    A, tx, col, sk, P = cfg["A"], cfg["text"], cfg["colors"], cfg["strokes"], D["par"]
    sc, lb = A["scene"], A["scene"]["labels"]
    fr = D["frames"][f"{A['time']:g}"]
    side = Side(O + sc["centre"], sc["world"], sc["scale"])
    Xl, Yl = side(fr["line"]), side(D["Y_line"])
    n = normals(Xl)                                           # toward the convex side of the fold
    half, k = 0.5 * sc["thick"], sc["demand"]
    backing = dict(boxstyle="square,pad=0.06", fc=col[cfg["panels"]["A"]["lane"]], ec="none")
    eps = np.clip(fr["eps"], 0.0, None)
    # the strain demand, as a ribbon on the concave side of the strip
    base = Xl - n * half
    outer = Xl - n * (half + k * eps[:, None])
    bg, fg = (np.array(to_rgb(col[c_])) for c_ in (cfg["panels"]["A"]["lane"], "eps"))
    w_ = 0.5 * (eps[:-1] + eps[1:]) / eps.max()
    shades = [tuple(bg + (fg - bg) * (0.08 + 0.5 * v)) for v in w_]   # opaque blends of the panel colour
    quads = [np.array([base[i], base[i + 1], outer[i + 1], outer[i]]) for i in range(len(base) - 1)]
    cv.ax.add_collection(PolyCollection(quads, facecolors=shades, edgecolors=shades, linewidths=0.15, zorder=2.2))
    big = np.flatnonzero(eps > sc["outline"] * P["eps_off"])
    run = np.arange(big.min(), big.max() + 1)
    cv.ax.plot(outer[run, 0], outer[run, 1], color=col["eps"], lw=sk["minor"], solid_joinstyle="round", zorder=2.3)
    # the thresholds of (5): the levels eps_on (dashed) and eps_off (dotted) of the ribbon, at the same scale, over the
    # same number of stations on each side of the forming region
    sel = np.flatnonzero(fr["forming"])
    i0, i1 = sel.min(), sel.max()
    m_ = int(sc["thresholds"])
    seg = slice(max(i0 - m_, 1), min(i1 + m_, len(Xl) - 2) + 1)
    for v, dash in ((P["eps_on"], sk["dash"]), (P["eps_off"], sk["dot"])):
        Q = Xl[seg] - n[seg] * (half + k * v)
        cv.ax.plot(Q[:, 0], Q[:, 1], color=tx["ink"], lw=sk["thin"] + 0.05, ls=(0, tuple(dash)), zorder=2.4)
    ky = sc["key"]                                            # the rule (5): what each level does, with its sample
    xk, yk = O[0] + ky["x"], O[1] + ky["y"]
    cv.text((xk, yk), lb["key_title"], size=tx["note"], color=tx["muted"], ha="left", va="center")
    for row, (dash, key) in enumerate(((sk["dash"], "e_on"), (sk["dot"], "e_off"))):
        yr = yk - (row + 1) * ky["dy"]
        cv.ax.plot([xk, xk + ky["sample"]], [yr, yr], color=tx["ink"], lw=sk["thin"] + 0.05, ls=(0, tuple(dash)),
                   zorder=2.4)
        cv.text((xk + ky["sample"] + 0.6, yr), lb[key], size=tx["note"], color=tx["ink"], ha="left", va="center")
    # its label, under the deepest point of the ribbon
    m = int(np.argmax(eps))
    cv.text(outer[m] + np.array([0.0, -0.6]), lines(lb["eps"]), size=tx["note"], color=col["eps"], ha="center",
            va="top", linespacing=1.1)
    # the target, the strip, the grippers, and the heat gun on the forming region (close to the strip, not to scale)
    target(cv, Yl, col["target"], sc["thick"])
    sheet(cv, Xl, fr["T"], cm, lim, sc["thick"], col["sheet_edge"])
    grippers(cv, side, fr["line"], fr["grip"], col["grip"], size=tuple(sc["gripper"]))
    g = sc["gun"]
    f_mm, n_mm = side(fr["focal"])[0], side(fr["nozzle"])[0]
    a = (n_mm - f_mm) / np.linalg.norm(n_mm - f_mm)
    gun(cv, f_mm + a * (g["gap"] + half), f_mm + a * half, col, body=tuple(g["body"]), nozzle=g["nozzle"],
        half=g["half"])
    # the bounds of the forming region, dotted across the strip and through the ribbon down to the level eps_on
    # (where the demand selects the region)
    inner = half + k * P["eps_on"] + sc["bound_in"]
    for i, j in ((i0 - 1, i0), (i1, i1 + 1)):
        c = 0.5 * (Xl[i] + Xl[j])
        nn = 0.5 * (n[i] + n[j])
        cv.ax.plot(*np.c_[c - nn * inner, c + nn * sc["bound"]], color=col["roi"], lw=0.9,
                   ls=(0, (1.0, 0.8)), solid_capstyle="butt", zorder=4.5)
    c = 0.5 * (Xl[i1] + Xl[i1 + 1]) + 0.5 * (n[i1] + n[i1 + 1]) * (sc["bound"] + 0.2)
    cv.text(c + np.array(sc["region_d"]), lb["region"], size=tx["size"], color=col["roi"], ha="left", va="bottom",
            bbox=backing, zorder=7)
    # names of the two shapes
    i, j = sc["names_at"]
    cv.text(Xl[i] + n[i] * (half + 0.5), lb["X"], size=tx["size"], color=tx["ink"], ha="center", va="bottom")
    nY = normals(Yl)
    cv.text(Yl[j] - nY[j] * 1.2, lb["Y"], size=tx["size"], color=col["target"], ha="left", va="top")  # inner side


def plot_A(cv: Canvas, cfg: dict, D: dict, cm, lim, O) -> None:
    A, tx, col, sk, P = cfg["A"], cfg["text"], cfg["colors"], cfg["strokes"], D["par"]
    tg, lb = A["target"], A["target"]["labels"]
    st = D["stations"]
    x, y, w, h = tg["box"]
    box = (O[0] + x, O[1] + y, w, h)
    ylim = (P["T_amb"] - 22.0, P["T_f"] + 12.0)
    pl = Plot(cv, box, (st[0], st[-1]), ylim, col["axis"], size=tx["note"])
    ax = pl.ax
    ax.set_yticks([P["T_amb"], P["T_f"]])
    ax.set_yticklabels([lb["T_amb"], lb["T_f"]])
    sel = D["frames"][f"{tg['times'][-1]:g}"]["formed"]       # Omega_FD at the last profile
    ax.axvspan(st[sel].min(), st[sel].max(), color=col["roi_fill"], lw=0, zorder=0.5)
    # the profiles of T* at the chosen instants, each coloured along its value by the temperature colour map of the
    # renders and of the strips (cold steel blue, amber at T_g, red in the process window)
    profiles = [D["frames"][f"{tt:g}"]["T_star"] for tt in tg["times"]]
    for k, T in enumerate(profiles):
        seg = np.stack([np.c_[st[:-1], T[:-1]], np.c_[st[1:], T[1:]]], axis=1)
        c = cm(np.clip((0.5 * (T[:-1] + T[1:]) - lim[0]) / (lim[1] - lim[0]), 0.0, 1.0))
        ax.add_collection(LineCollection(seg, colors=c, linewidths=tg.get("lw", 1.0), capstyle="round",
                                         joinstyle="round", zorder=3 + 0.1 * k))
    last = profiles[-1]                    # the last profile has reached the raw target: dashed where it rises (on the
    up = np.flatnonzero(last > P["T_amb"] + 0.5)                          # ambient base it equals every profile)
    rs = slice(max(up.min() - 1, 0), min(up.max() + 2, len(st)))
    ax.plot(st[rs], last[rs], color=tx["ink"], lw=tg.get("raw_lw", 0.55), dashes=tuple(tg.get("raw_dash", sk["dash"])),
            zorder=4)
    # the rate bound: a vertical chain of dimension lines between the plateaus of successive profiles, with extension
    # lines from their right shoulders; the bound in one line beside the chain, the raw target at its top
    dm = tg["dims"]
    levels = [float(T.max()) for T in profiles]
    shoulder = max(float(st[T >= T.max() - 0.5].max()) for T in profiles)
    hi = st[last > P["T_amb"] + 0.5].max()                     # right foot of the profiles
    xc = pl.to(hi, 0.0)[0] + dm["gap"]                         # x [mm] of the chain
    for v in levels:
        a = pl.to(shoulder, v) + np.array([dm["ext_gap"], 0.0])
        cv.over.plot([a[0], xc + dm["ext_over"]], [a[1], a[1]], color=col["axis"], lw=dm["ext_lw"],
                     solid_capstyle="butt", zorder=6)
    for v0, v1 in zip(levels[:-1], levels[1:]):
        arrow2(cv, (xc, pl.to(0.0, v0)[1]), (xc, pl.to(0.0, v1)[1]), tx["ink"], lw=dm["lw"], head_len=dm["head"][0],
               head_w=dm["head"][1], zorder=6, ax=cv.over)
    y_top, y_bot = pl.to(0.0, levels[-1])[1], pl.to(0.0, levels[0])[1]
    cv.text((xc + dm["label_dx"], y_top), lb["raw"], size=tx["note"], color=tx["ink"], ha="left", va="center")
    cv.text((xc + dm["label_dx"], y_bot + dm["rate_at"] * (y_top - y_bot)), lb["rate"], size=tx["note"],
            color=tx["ink"], ha="left", va="center")
    ax.text(st[sel].max() + 0.004, ylim[0] + 1.5, lb["region"], fontsize=tx["note"], color=col["roi"], ha="left",
            va="bottom", zorder=5)
    _label_x(cv, pl, lb["x"], cfg)
    cv.text((box[0] - 4.2, box[1] + h + 2.1), lines(lb["title"]), size=tx["note"], color=tx["ink"], ha="left",
            va="bottom", linespacing=1.1)


# ----------------------------------------------------------------------------- B: the shape servo under heating
def response(cfg: dict, t: float) -> dict:
    """The motion of the frame nodes that the temperature-dependent prior J_0(T) predicts for the gripper twist applied at t,
    per second: the prior J_0(t) (Sec. IV-C; (S1.4)-(S1.5) of the supplementary material) at the measured temperatures and shape of the frame closest to t, evaluated at
    every node of the sheet and averaged over the slab of each frame node (cached)."""
    from common import Frames, light_simulation, outputs

    key = cfg["run"]

    def make() -> dict:
        from thermoshape.priors import ThermoElasticFrame
        sim = light_simulation(key)
        F = Frames(cfg, key)
        fr = F.at(t)
        x, T = np.asarray(fr["x"], float), np.asarray(fr["T"], float)
        poses = [np.asarray(G, float) for G in fr["grippers"]]
        f0 = sim.frame
        frame = ThermoElasticFrame(sim.mesh, sim.mat, f0.h, f0.grasp_nodes, np.arange(sim.mesh.n), segments=f0.N,
                                   l_c=f0.l_c, scale=f0.scale, grasp_stiffness=f0.k_grasp)
        J_s, _ = frame.priors(T, x, poses)
        arc = np.load(outputs(cfg) / key / "run.npz", allow_pickle=False)
        i = int(np.argmin(np.abs(arc["log/t"] - fr["t"])))
        u = np.asarray(arc["log/u"][i], float).copy()          # applied twists, scaled as in (8)
        u[3:6] *= f0.l_c
        u[9:12] *= f0.l_c
        dx = (J_s @ u).reshape(-1, 3)
        return {"t": fr["t"], "P": np.array([x[sl].mean(axis=0) for sl in f0.slab]),
                "dP": np.array([dx[sl].mean(axis=0) for sl in f0.slab]),
                "grip": np.array([P_[:3, 3] for P_ in poses]),
                "dgrip": np.array([u[0:3], u[6:9]])}

    return cached(cfg, "response", {"run": key, "runs": [key], "t": t, "v": 1}, make)



def scene_B(cv: Canvas, cfg: dict, D: dict, R: dict, cm, lim, O) -> None:
    """The prior J_0(T) as frame elements coloured by their measured temperature, and the response that it predicts
    for the applied gripper twists (light, dashed, magnified): the hot hinge bends, the cold segments turn."""
    B, tx, col, sk = cfg["B"], cfg["text"], cfg["colors"], cfg["strokes"]
    sc, lb = B["scene"], B["scene"]["labels"]
    ch = D["chain"]
    side = Side(O + sc["centre"], sc["world"], sc["scale"])
    Pc = side(ch["P"])
    ce = cm(np.clip((ch["T"] - lim[0]) / (lim[1] - lim[0]), 0.0, 1.0))
    w_ = sc["gripper"][0]

    def ends(P):
        d0 = (P[0] - P[2]) / np.linalg.norm(P[0] - P[2])
        d1 = (P[-1] - P[-3]) / np.linalg.norm(P[-1] - P[-3])
        return [P[0] + d0 * 0.5 * w_, P[-1] + d1 * 0.5 * w_], [d0, d1]

    # the predicted response, magnified so that its largest node motion is `ghost_mm` on the page
    tau = sc["ghost_mm"] / (sc["scale"] * np.linalg.norm(R["dP"][:, [0, 2]], axis=1).max())
    Pg = side(R["P"] + tau * R["dP"])
    cv.ax.add_patch(Polygon(band(Pg, 0.5 * sc["thick"]), closed=True, fc="none", ec=col["ghost_edge"], lw=0.45,
                            ls=(0, (2.2, 1.2)), joinstyle="round", zorder=2.0))
    G, dirs = ends(Pc)
    Gg, dg = ends(Pg)
    for g in (0, 1):
        cv.ax.add_patch(Rectangle((Gg[g][0] - w_ / 2, Gg[g][1] - sc["gripper"][1] / 2), w_, sc["gripper"][1],
                                  angle=float(np.degrees(np.arctan2(dg[g][1], dg[g][0]))), rotation_point="center",
                                  fc="none", ec=col["ghost_edge"], lw=0.45, ls=(0, (1.6, 0.9)), zorder=2.1))
        v = Gg[g] - G[g]                                       # the gripper moves: an arrow beside it
        off = dirs[g] * sc["arrow_off"]
        cv.arrow([G[g] + off, Gg[g] + off], color=tx["ink"], lw=0.6, head_len=0.95, head_w=0.75, zorder=6)
        if g == 0:
            cv.text(G[g] + off + 0.5 * v + np.array(sc["u_label_d"]), lb["u"], size=tx["size"], color=tx["ink"],
                    ha="right", va="top")
    # the prior: frame elements coloured by their measured temperature, joined at nodes
    strip(cv, Pc, ce, sc["thick"], col["sheet_edge"])
    for p_ in Pc[1:-1]:
        dot(cv, p_, col["sheet_edge"], r=0.22, zorder=3.4)
    for g in (0, 1):
        gripper(cv, G[g], dirs[g], col["grip"], size=tuple(sc["gripper"]))
    nc = normals(Pc)
    hot = int(np.argmax(ch["T"]))
    c = 0.5 * (Pc[hot] + Pc[hot + 1])                         # the hot hinge: named under the apex (concave side)
    nh = 0.5 * (nc[hot] + nc[hot + 1])
    cv.text(c - nh * sc["hinge_gap"], lb["hinge"], size=tx["note"], color=col["hinge"], ha="center", va="top")
    for i in sc["stiff_at"]:                                  # the cold segments: named above each leg
        cv.text(Pc[i] + nc[i] * 1.2, lb["stiff"], size=tx["note"], color=col["stiff"],
                ha="right" if Pc[i][0] < c[0] else "left", va="bottom")
    cv.text(c + np.array([0.0, -sc["ghost_dy"]]), lines(lb["ghost"]), size=tx["note"], color=tx["muted"],
            ha="center", va="top", linespacing=1.1)
    pr = sc["prior_note"]                                     # what the scene shows, in the free top left corner
    cv.text(O + np.array(pr["xy"]), lines(lb["prior"]), size=tx["note"], color=tx["muted"], ha="left", va="top",
            linespacing=1.15)


def plot_modulus(cv: Canvas, cfg: dict, D: dict, cm, lim, O) -> None:
    B, tx, col, sk, P = cfg["B"], cfg["text"], cfg["colors"], cfg["strokes"], D["par"]
    md, lb = B["modulus"], B["modulus"]["labels"]
    x, y, w, h = md["box"]
    Tg_, E_ = D["E_curve"]
    pl = Plot(cv, (O[0] + x, O[1] + y, w, h), (Tg_[0] - 6.0, Tg_[-1]), (6.2, 9.6), col["axis"], size=tx["note"],
              ext=(1.3, 1.1))
    ax = pl.ax
    ax.plot(Tg_, np.log10(E_), color=tx["ink"], lw=sk["main"] - 0.1, zorder=3)
    ch = D["chain"]
    ce = cm(np.clip((ch["T"] - lim[0]) / (lim[1] - lim[0]), 0.0, 1.0))
    # each element at the modulus that the prior uses (the mean of the nodal moduli), placed on the datasheet curve
    # at the temperature that gives this modulus (the curve decreases with T)
    logE = np.log10(ch["E"])
    T_eq = np.interp(logE, np.log10(E_)[::-1], Tg_[::-1])
    r_mm = md.get("dot_r", 0.4)
    ax.scatter(T_eq, logE, s=(2 * r_mm * 72 / 25.4) ** 2, c=ce, edgecolors=col["sheet_edge"],
               linewidths=0.3, zorder=4, clip_on=False)
    ax.set_xticks([P["T_g"]])
    ax.set_xticklabels([lb["T_g"]])
    cv.text((pl.y_end[0] - 0.5, pl.y_end[1] + 0.2), lb["E"], size=tx["note"], color=tx["ink"], ha="left",
            va="bottom")
    _label_x(cv, pl, lb["T"], cfg)


def plot_gain(cv: Canvas, cfg: dict, D: dict, O) -> None:
    B, tx, col, sk, P = cfg["B"], cfg["text"], cfg["colors"], cfg["strokes"], D["par"]
    gn, lb = B["gain"], B["gain"]["labels"]
    x, y, w, h = gn["box"]
    pl = Plot(cv, (O[0] + x, O[1] + y, w, h), (0.0, 1.0), (0.0, 1.0), col["axis"], size=tx["note"], ext=(1.4, 1.4))
    ax = pl.ax
    ax.plot([0.0, 1.0], [P["xi_min"], 1.0], color=col["readiness"], lw=sk["main"], solid_capstyle="butt", zorder=3)
    ax.plot([0.0, 1.0, 1.0], [1.0, 1.0, 0.0], color=col["level"], lw=sk["thin"], zorder=1)
    L = D["log"]
    xi = float(np.interp(B["time"], L["t"], L["readiness"]))
    lam = P["xi_min"] + (1.0 - P["xi_min"]) * xi
    ax.plot([xi, xi], [0.0, lam], color=col["readiness"], lw=sk["thin"], ls=(0, tuple(sk["dot"])), zorder=2)
    ax.plot([xi], [lam], "o", ms=2 * sk["dot_r"] * 72 / 25.4, mfc=col["readiness"], mec="white", mew=0.35, zorder=5,
            clip_on=False)
    ax.set_yticks([P["xi_min"], 1.0])
    ax.set_yticklabels([lb["min"], lb["one"]])
    ax.set_xticks([1.0])
    ax.set_xticklabels([lb["one"]])
    cv.text((pl.y_end[0] - 0.6, pl.y_end[1] + 0.3), lb["gain"], size=tx["note"], color=tx["ink"], ha="left",
            va="bottom")
    cv.text((pl.x_end[0] + 0.5, pl.x_end[1]), lb["xi"], size=tx["note"], color=col["axis"], ha="left", va="center")
    nx, ny = gn.get("note_d", (4.2, 0.1))
    cv.text((O[0] + x + w + nx, O[1] + y + ny), lines(lb["note"]), size=tx["note"], color=tx["muted"], ha="left",
            va="bottom", linespacing=1.1)


def main() -> None:
    cfg = config("fig5_target_servo")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    A, B = cfg["A"], cfg["B"]
    D = load(cfg, sorted({A["time"], B["time"], *A["target"]["times"]}), chain_time=B["time"])
    cm, lim = sheet_colormap(cfg, D["par"])
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    O = panel(cv, cfg, "A")
    scene_A(cv, cfg, D, cm, lim, O)
    plot_A(cv, cfg, D, cm, lim, O)
    O = panel(cv, cfg, "B")
    scene_B(cv, cfg, D, response(cfg, B["time"]), cm, lim, O)
    plot_modulus(cv, cfg, D, cm, lim, O)
    plot_gain(cv, cfg, D, O)
    cv.ax.set_xlim(0, W)
    cv.ax.set_ylim(0, H)
    if "--grid" in sys.argv:                                  # millimetre grid, to place the elements
        for v in np.arange(0, W + 0.1, 2.0):
            cv.ax.axvline(v, color="#00a0ff", lw=0.15 if v % 10 else 0.35, alpha=0.6, zorder=50)
        for v in np.arange(0, H + 0.1, 2.0):
            cv.ax.axhline(v, color="#00a0ff", lw=0.15 if v % 10 else 0.35, alpha=0.6, zorder=50)
        for v in np.arange(0, W, 10.0):
            cv.ax.text(v + 0.2, 0.3, f"{v:g}", fontsize=3, color="#0070c0", zorder=51)
        for v in np.arange(0, H, 10.0):
            cv.ax.text(0.2, v + 0.2, f"{v:g}", fontsize=3, color="#0070c0", zorder=51)
    save(fig, cfg)


if __name__ == "__main__":
    main()
