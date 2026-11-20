"""Phases figure (Fig. 4 of the paper, Sec. IV), one column: the four phases of the list that opens Sec. IV.

One column per phase, on the phase colours of the other figures: the strip in side view at one instant of the run
(coloured by temperature, target outline dashed, the heat gun drawn close to the strip and not to scale), and what
the robots do. In FORM, the flat strip at the start is dotted and two arrows follow the gripped ends. The conditions
on which the supervisor switches sit on the boundaries between the columns. The bottom lane shows the core
temperature T_c(t) set by the supervisor and the mean measured temperature of the cumulative forming region, on a time axis
scaled per phase, with the process window and the glass transition; nothing of the lane overlaps the side views.
Settings in fig4_phases.yaml.

    python fig4_phases.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import PHASES, config, latex, save, style
from diagram import Canvas
from sideview import MM, Plot, Side, curve_arrow, grippers, gun, lines, load, sheet, sheet_colormap, target


def columns(cv: Canvas, cfg: dict, D: dict, cm, lim) -> None:
    """Background, name, side view, and action of each phase."""
    co, vg, tx, col, ph = cfg["columns"], cfg["vignette"], cfg["text"], cfg["colors"], cfg["phases"]
    W, H = cfg["size_mm"]
    r = co["radius"]
    clip = FancyBboxPatch((r, co["y"] + r), W - 2 * r, H - co["y"] - 2 * r,
                          boxstyle=f"round,pad={r},rounding_size={r}", transform=cv.ax.transData)
    bw = W / 4
    fy = co["footer"]                                         # phase washes stop above the white axis footer
    for k, item in enumerate(vg["phases"]):
        name = item["key"]
        x0 = k * bw
        bg = Rectangle((x0, fy), bw, H - fy, fc=ph["colors"][name], ec="none", zorder=0.1)
        cv.ax.add_patch(bg)
        bg.set_clip_path(clip)
        if k:
            cv.ax.plot([x0, x0], [fy, H], color="white", lw=0.9, zorder=0.2)
        mk = co["marker"]
        cv.marker((x0 + mk["dx"], co["header_y"]), k + 1, r=mk["r"], size=mk["size"])
        cv.text((x0 + co["name_dx"], co["header_y"]), ph["names"][name], size=tx["name"], color=ph["strong"][name],
                va="center")
        cv.text((x0 + 0.5 * bw, co["action_y"]), lines(item["action"]), size=tx["size"], color=tx["ink"],
                ha="center", va="center", linespacing=1.2)
        # the strip at one instant of the phase
        fr = D["frames"][f"{item['t']:g}"]
        side = Side((x0 + 0.5 * bw, vg["y"]), vg["centre"], vg["scale"])
        if name == "form":                                    # the flat strip at the start, and the gripped ends
            ini = D["frames"][f"{vg['initial_t']:g}"]
            P0, P1 = side(ini["line"]), side(fr["line"])
            cv.ax.plot(P0[:, 0], P0[:, 1], color=col["initial"], lw=0.6, ls=(0, tuple(cfg["strokes"]["dot"])),
                       zorder=2.4)
            Yl = side(D["Y_line"])                                # the target, named up left of its apex
            apex = Yl[int(np.argmax(Yl[:, 1]))]
            cv.text(apex + np.array(vg["target_label_d"]), vg["target_label"], size=tx["size"], color=col["target"],
                    ha="right", va="bottom")
        target(cv, side(D["Y_line"]), col["target"], vg["thick"])
        sheet(cv, side(fr["line"]), fr["T"], cm, lim, vg["thick"], col["sheet_edge"])
        grippers(cv, side, fr["line"], fr["grip"], col["grip"], size=tuple(vg["gripper"]),
                 released=(name == "released"), thick=vg["thick"])
        if fr["gun_on"] and name in vg["jet_alpha"]:          # the heat gun, close to the strip (not to scale)
            g = vg["gun"]
            f_mm, n_mm = side(fr["focal"])[0], side(fr["nozzle"])[0]
            a = (n_mm - f_mm) / np.linalg.norm(n_mm - f_mm)
            gun(cv, f_mm + a * (g["gap"] + 0.4), f_mm + a * 0.4, col, body=tuple(g["body"]), nozzle=g["nozzle"],
                half=g["half"], jet_alpha=vg["jet_alpha"][name])


def switches(cv: Canvas, cfg: dict) -> None:
    """The conditions of the supervisor, on the boundaries between the phases."""
    sw, tx = cfg["switches"], cfg["text"]
    bw = cfg["size_mm"][0] / 4
    renderer = cv.fig.canvas.get_renderer()
    inv = cv.ax.transData.inverted()
    for k, label in enumerate(sw["labels"]):
        xc = (k + 1) * bw
        t = cv.text((xc, sw["y"]), label, size=tx["note"], color=tx["ink"], ha="center", va="center", zorder=7)
        bb = t.get_window_extent(renderer=renderer).transformed(inv)
        w = bb.width + 2.2
        cv.card((xc - 0.5 * w, sw["y"] - 0.5 * sw["h"], w, sw["h"]), radius=0.9, zorder=1.0)


def lane(cv: Canvas, cfg: dict, D: dict) -> None:
    """Core temperature and mean measured temperature of the cumulative forming region, on axes: temperature [deg C], and time
    [s] scaled per phase (each phase spans its column; the ticks are the instants at which the phases start)."""
    ln, tx, col, sk, P = cfg["lane"], cfg["text"], cfg["colors"], cfg["strokes"], D["par"]
    lb = ln["labels"]
    L = D["log"]
    t, phs = L["t"], L["phase"].astype(int)
    edges = [float(t[0])] + [float(t[np.flatnonzero(phs == k)[0]]) for k in (1, 2, 3)] + [float(t[-1])]
    x, y, w, h = ln["box"]
    bw = cfg["size_mm"][0] / 4
    xs = [x, bw, 2 * bw, 3 * bw, x + w]                       # each phase in its column (the first after the axis)
    u = np.interp(t, edges, xs)
    pl = Plot(cv, ln["box"], (x, x + w), tuple(ln["ylim"]), col["axis"], size=tx["note"], ext=tuple(ln["ext"]))
    ax = pl.ax
    ax.axhspan(P["T_lo"], P["T_hi"], color=col["window"], lw=0, alpha=0.9, zorder=0.5)
    ax.axhline(P["T_g"], color=tx["muted"], lw=sk["thin"], ls=(0, tuple(sk["dot"])), zorder=1)
    ax.plot(u, L["T_core"], color=col["T"], lw=sk["main"], zorder=3)
    ax.plot(u, L["T_c"], color=col["Tc"], lw=sk["setpoint"], dashes=tuple(sk["dash"]), zorder=4)
    ax.set_yticks(ln["yticks"])
    ax.set_yticklabels([f"{v:g}" for v in ln["yticks"]])
    ax.set_xticks(xs[:4])
    ax.set_xticklabels([f"{v:.0f}" for v in [0.0] + list(D["switch_times"])])
    cv.text((pl.y_end[0] + 0.7, pl.y_end[1] - 0.25), lb["T"], size=tx["note"], color=col["axis"], ha="left",
            va="center")
    cv.text((pl.x_end[0], pl.x_end[1] - 1.05), lb["t"], size=tx["note"], color=col["axis"], ha="right", va="top")
    cv.text((ln["scale_x"], pl.x_end[1] - 1.05), lb["scale"], size=tx["note"], color=tx["muted"], ha="center", va="top")
    ax.text(ln["T_g_x"], P["T_g"] + ln["T_g_dy"], lb["T_g"], fontsize=tx["note"], color=tx["muted"], ha="right",
            va="bottom", zorder=5)
    ax.text(ln["window_x"], 0.5 * (P["T_lo"] + P["T_hi"]), lb["window"], fontsize=tx["note"], color="#7a4f00",
            ha="center", va="center", zorder=5)
    lg = ln["legend"]                                         # inside one column, under the curves
    for key, kw in (("T_c", dict(color=col["Tc"], lw=sk["setpoint"], dashes=tuple(sk["dash"]))),
                    ("T_mean", dict(color=col["T"], lw=sk["main"]))):
        ax.plot([lg["x"], lg["x"] + lg["sample"]], [lg[key]] * 2, zorder=4, **kw)
        ax.text(lg["x"] + lg["sample"] + 0.6, lg[key], lb[key], fontsize=tx["note"], color=tx["ink"], ha="left",
                va="center", zorder=5)
    # the two rates of the ramp: the first above it, the second under it
    Tc = L["T_c"]
    cool = (t >= edges[2]) & (t < edges[3]) & (Tc > P["T_amb"] + 1.0)
    rate = -np.gradient(Tc, t)
    fast, slow = cool & (rate > 0.2), cool & (rate > 0.02) & (rate <= 0.2)
    if fast.any():
        idx = np.flatnonzero(fast)                            # the end of the first fast run (the ramp from T_f)
        gaps = np.flatnonzero(np.diff(idx) > 1)
        i = idx[gaps[0]] if len(gaps) else idx[-1]
        ax.text(u[i] + ln["rho_1_dx"], 0.5 * (P["T_lo"] + P["T_hi"]), lb["rho_1"], fontsize=tx["note"],
                color=tx["ink"], ha="left", va="center", zorder=5)
    if slow.any():
        i = np.flatnonzero(slow)[len(np.flatnonzero(slow)) // 2]
        ax.text(u[i], Tc[i] + ln["rho_c_dy"], lb["rho_c"], fontsize=tx["note"], color=tx["ink"], ha="center",
                va="center", zorder=5)


def main() -> None:
    cfg = config("fig4_phases")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    vg = cfg["vignette"]
    D = load(cfg, [p["t"] for p in vg["phases"]] + [vg["initial_t"]])
    cm, lim = sheet_colormap(cfg, D["par"])
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    columns(cv, cfg, D, cm, lim)
    switches(cv, cfg)
    lane(cv, cfg, D)
    cv.ax.set_xlim(0, W)
    cv.ax.set_ylim(0, H)
    save(fig, cfg)


if __name__ == "__main__":
    assert PHASES == ("form", "hold", "cool", "released")
    main()
