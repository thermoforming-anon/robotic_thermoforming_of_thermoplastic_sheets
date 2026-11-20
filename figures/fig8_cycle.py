"""Cycle figure (Sec. VI-B), one column: the time histories of one complete cycle (FORM, HOLD, COOL, RELEASED) in a
grid of panels with a common time axis, broken after the FORM phase as in Fig. 1 (the short FORM phase takes the
left part of every panel):

  shape error   RMS error of the features and of all nodes after rigid alignment (logarithmic), with the tolerance
                at which the supervisor ends the FORM phase;
  temperature   mean and range of the temperature of the cumulative forming region against its target, the process window,
                and the glass transition;
  moments       gripper moments over their limit, with the margin of the barriers and the periods in which a
                barrier is active;
  EHCC          heat-input authority, normalized nozzle-to-surface distance, and process-window fraction.

The legends are inside the panels, on a semi-transparent background, where they hide no curve; the phases are named
once, above the panels. Settings in fig8_cycle.yaml (`layout.grid`: [rows, columns], e.g. [2, 2] or [4, 1]).

    python fig8_cycle.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import PHASES, config, latex, run, save, simulation, style
from diagram import Canvas

MM = 1.0 / 25.4


def _broken(cv: Canvas, box, split: float, gap: float):
    """Two axes side by side in a box (mm): the FORM phase and the rest of the cycle."""
    x, y, w, h = box
    wl = (w - gap) * split
    return cv.inset((x, y, wl, h)), cv.inset((x + wl + gap, y, w - wl - gap, h))


def _legend(ax, handles, cfg: dict, **kw):
    lg = cfg["legend"]
    leg = ax.legend(handles=handles, fontsize=lg["size"], frameon=True, framealpha=lg["alpha"], facecolor="white",
                    edgecolor="none", borderpad=0.25, labelspacing=0.2, handlelength=kw.pop("handlelength", 1.3),
                    handletextpad=0.4, borderaxespad=0.25, columnspacing=0.8, **kw)
    leg.set_zorder(8)
    leg.get_frame().set_boxstyle("round,pad=0.05,rounding_size=0.35")
    return leg


def main() -> None:
    cfg = config("fig8_cycle")
    style(cfg)
    latex(cfg)
    key = cfg["run"]
    sim = simulation(cfg, key)
    L = run(cfg, key)
    col, tx, lay, p = cfg["colors"], cfg["text"], cfg["layout"], cfg["panels"]
    mat, s, heater = sim.mat, sim.s, sim.heater
    t, ph = L["t"], L["phase"].astype(int)
    held = ph < 3
    t_split = float(t[np.flatnonzero(ph == 1)[0]])
    t_end = float(t[-1])
    W, H = cfg["size_mm"]
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))

    # ---- the panels, each with its broken time axis
    rows, cols = lay["grid"]
    order = lay["order"]
    cw = (W - lay["left"] - lay["right"] - (cols - 1) * lay["wgap"]) / cols
    ch = (H - lay["bottom"] - lay["top"] - (rows - 1) * lay["hgap"]) / rows
    axes = {}
    for k, name in enumerate(order):
        r, c = divmod(k, cols)
        x = lay["left"] + c * (cw + lay["wgap"])
        y = lay["bottom"] + (rows - 1 - r) * (ch + lay["hgap"])
        axl, axr = _broken(cv, (x, y, cw, ch), lay["split"], lay["gap"])
        axes[name] = (axl, axr)
        for ax, (a, b) in ((axl, (0.0, t_split)), (axr, (t_split, t_end))):
            ax.set_xlim(a, b)
            edges = np.r_[0, np.flatnonzero(np.diff(ph)) + 1, len(t)]
            for i0, i1 in zip(edges[:-1], edges[1:]):
                ax.axvspan(t[i0], t[min(i1, len(t) - 1)], color=cfg["phases"]["colors"][PHASES[ph[i0]]], lw=0,
                           zorder=0, alpha=lay["phase_alpha"])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_linewidth(0.5)
            ax.tick_params(labelsize=tx["tick"], length=1.5, pad=0.9, width=0.5)
            ax.patch.set_alpha(0.0)
            if r < rows - 1:
                ax.set_xticklabels([])
        axr.spines["left"].set_visible(False)
        axr.tick_params(axis="y", left=False, labelleft=False)
        axl.set_xticks(lay["ticks_form"])
        axr.set_xticks(lay["ticks_rest"])
        if r < rows - 1:
            axl.set_xticklabels([])
            axr.set_xticklabels([])
        cv.text((x, y + ch + 0.55), p[name]["title"], size=tx["title"], color=tx["ink"], va="bottom")
        xb = x + (cw - lay["gap"]) * lay["split"] + 0.5 * lay["gap"]           # break marks on the time axis
        for dx in (-0.4, 0.4):
            cv.over.plot([xb + dx - 0.3, xb + dx + 0.3], [y - 0.55, y + 0.55], color=tx["ink"], lw=0.5, zorder=9)
        if r == rows - 1:
            cv.text((x + 0.5 * cw, y - lay["xlabel_dy"]), cfg["xlabel"], size=tx["tick"] + 0.3, color=tx["ink"],
                    ha="center", va="top")

    def both(name):
        return axes[name]

    # ---- shape error
    q = p["shape"]
    for ax in both("shape"):
        ax.set_yscale("log")
        ax.plot(t, np.where(held, 1e3 * L["e_feat"], np.nan), color=col["shape"], lw=0.9, zorder=4)
        ax.plot(t, 1e3 * L["e_proc"], color=col["procrustes"], lw=0.7, zorder=3)
        ax.axhline(1e3 * s.tol, color=tx["muted"], lw=0.5, dashes=(3.0, 1.6), zorder=2)
        ax.set_ylim(*q["ylim"])
        ax.set_yticks(q["yticks"])
        ax.set_yticklabels([f"{v:g}" for v in q["yticks"]])
        ax.minorticks_off()
    axl, axr = both("shape")
    axr.text(t_end, 1e3 * s.tol * 1.12, q["tolerance"] + " ", ha="right", va="bottom", fontsize=tx["note"],
             color=tx["muted"], zorder=6)
    _legend(axr, [Line2D([], [], color=col["shape"], lw=0.9, label=q["features"]),
                  Line2D([], [], color=col["procrustes"], lw=0.7, label=q["procrustes"])], cfg, loc="upper right")

    # ---- temperature of the cumulative forming region
    q = p["temperature"]
    for ax in both("temperature"):
        ax.axhspan(mat.T_lo, mat.T_hi, color=col["window"], alpha=0.85, lw=0, zorder=0.5)
        ax.axhline(mat.T_g, color=tx["muted"], lw=0.5, ls=(0, (1, 1.4)), zorder=1)
        ax.fill_between(t, L["T_core_min"], L["T_core_max"], color=col["temperature"], alpha=0.16, lw=0, zorder=2)
        ax.plot(t, L["T_core_star"], color=tx["ink"], lw=0.7, dashes=(3.0, 1.4), zorder=3)
        ax.plot(t, L["T_core"], color=col["temperature"], lw=0.9, zorder=4)
        ax.set_ylim(*q["ylim"])
        ax.set_yticks(q["yticks"])
    axl, axr = both("temperature")
    axr.text(q["label_t"]["window"], 0.5 * (mat.T_lo + mat.T_hi), q["window"], ha="center", va="center",
             fontsize=tx["note"], color=col["window_text"], zorder=6)
    axr.text(t_end, mat.T_g + 2.0, q["T_g"] + " ", ha="right", va="bottom", fontsize=tx["note"], color=tx["muted"],
             zorder=6)
    core = (Patch(fc=col["temperature"], alpha=0.2, lw=0), Line2D([], [], color=col["temperature"], lw=0.9))
    leg = axr.legend([core, Line2D([], [], color=tx["ink"], lw=0.7, dashes=(3.0, 1.4))], [q["core"], q["target"]],
                     loc=q["legend_loc"], fontsize=cfg["legend"]["size"], frameon=True,
                     framealpha=cfg["legend"]["alpha"], facecolor="white", edgecolor="none", borderpad=0.25,
                     labelspacing=0.2, handlelength=1.3, handletextpad=0.4, borderaxespad=0.25)
    leg.set_zorder(8)

    # ---- gripper moments over their limit
    q = p["wrench"]
    eps_h = sim.cfg.servo.barrier.eps
    act = L["n_active"] > 0
    y0, y1 = q["active_band"]
    for ax in both("wrench"):
        ax.axhline(1.0, color=col["limit"], lw=0.7, zorder=2)
        ax.axhline(1.0 - eps_h, color=col["limit"], lw=0.5, dashes=(2.0, 1.4), zorder=2)
        ax.plot(t, L["m1"] / s.m_max, color=col["gripper1"], lw=0.7, zorder=4)
        ax.plot(t, L["m2"] / s.m_max, color=col["gripper2"], lw=0.7, zorder=3)
        ax.fill_between(t, y0, y1, where=act, color=col["cbf"], alpha=0.8, lw=0, step="mid", zorder=3)
        ax.set_ylim(*q["ylim"])
        ax.set_yticks(q["yticks"])
        ax.set_yticklabels([f"{v:g}" for v in q["yticks"]])
    axl, axr = both("wrench")
    axr.text(t_end, 1.0 + 0.03, q["limit"] + " ", ha="right", va="bottom", fontsize=tx["note"], color=col["limit"],
             zorder=6)
    axr.text(t_split + 0.02 * (t_end - t_split), 0.5 * (y0 + y1), q["cbf"], ha="left", va="center",
             fontsize=tx["note"], color=col["limit"], zorder=6)       # named next to its marks, at the end of FORM
    _legend(axr, [Line2D([], [], color=col["gripper1"], lw=0.7, label=q["m1"]),
                  Line2D([], [], color=col["gripper2"], lw=0.7, label=q["m2"])], cfg, loc=q["legend_loc"],
            bbox_to_anchor=q.get("legend_anchor"), handlelength=1.1)

    # ---- EHCC heat-input authority, nozzle distance, and process-window fraction
    q = p["ehcc"]
    for ax in both("ehcc"):
        ax.plot(t, (L["d"] - heater.d_min) / (heater.d_max - heater.d_min), color=col["standoff"], lw=0.45,
                alpha=0.8, zorder=2)
        ax.plot(t, L["gate"], color=col["gate"], lw=0.9, zorder=4)
        ax.plot(t, np.where(held, L["readiness"], np.nan), color=col["readiness"], lw=0.8, zorder=3)
        ax.set_ylim(*q["ylim"])
        ax.set_yticks(q["yticks"])
        ax.set_yticklabels([f"{v:g}" for v in q["yticks"]])
    axl, axr = both("ehcc")
    _legend(axr, [Line2D([], [], color=col["gate"], lw=0.9, label=q["gate"]),
                  Line2D([], [], color=col["standoff"], lw=0.45, label=q["standoff"]),
                  Line2D([], [], color=col["readiness"], lw=0.8, label=q["readiness"])], cfg, loc="upper right",
            ncol=q.get("legend_ncol", 2))

    # ---- the phases, named once above the panels
    ld = lay["phase_legend"]
    xs = lay["left"] + np.arange(4) * ld["step"] + ld["x0"]
    for xk, name in zip(xs, PHASES):
        cv.ax.add_patch(Rectangle((xk, H - ld["dy"] - 0.9), 3.0, 1.8, fc=cfg["phases"]["colors"][name],
                                  ec=cfg["phases"]["strong"][name], lw=0.5, zorder=3))
        cv.text((xk + 3.7, H - ld["dy"]), cfg["phases"]["names"][name], size=tx["note"],
                color=cfg["phases"]["strong"][name], va="center")
    save(fig, cfg)


if __name__ == "__main__":
    main()
