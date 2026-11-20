"""Fig. S2 of the supplementary document: the simulated plant, which the controller never uses.

(a) The thermo-visco-elasto-plastic discrete shell: two membrane triangles with their rest metric, the hinge
between them with its rest angle, compliant grasp pads that attach nodes to the gripper frame, gravity, and the
inelastic updates of the rest state. (b) The heat equation on the sheet: the flux of the jet with its Gaussian
footprint, efficiency and incidence, convection on both faces, conduction, and the jaws as heat sinks. (c) The
constitutive curves of the simulated PETG, computed by thermoshape.materials: modulus, relaxation time of the
flow, yield strain, and the degradation rate (cold-crystallization rate for PLA).
Settings in figS2_plant.yaml.

    python figS2_plant.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Polygon

from common import config, latex, save, style
from diagram import Canvas

MM = 1.0 / 25.4


def _arrow(ax, a, b, color, lw=0.6, head=1.0, z=5, ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=f"-|>,head_length={0.25 * head},head_width="
                                                    f"{0.12 * head}", color=color, lw=lw, ls=ls, shrinkA=0,
                                                    shrinkB=0), zorder=z)


def _spring(ax, a, b, color, n=5, amp=0.55, lw=0.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    t = d / L
    nrm = np.array([-t[1], t[0]])
    s = np.linspace(0.2, 0.8, 2 * n + 1)
    pts = [a, a + 0.2 * d]
    for k, si in enumerate(s[1:-1]):
        pts.append(a + si * d + ((-1) ** k) * amp * nrm)
    pts += [a + 0.8 * d, b]
    P = np.array(pts)
    ax.plot(P[:, 0], P[:, 1], color=color, lw=lw, zorder=4)


def panel_shell(cv: Canvas, cfg: dict) -> None:
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["a"]["box"]
    # two triangles sharing the hinge (n0, n1), the second one folded down (oblique view)
    n0, n1 = np.array([x0 + 26.0, y0 + 37.0]), np.array([x0 + 31.0, y0 + 50.0])
    a = np.array([x0 + 12.0, y0 + 44.0])
    b = np.array([x0 + 45.0, y0 + 38.5])
    cv.ax.add_patch(Polygon([n0, n1, a], closed=True, fc=c["sheet"], ec=c["sheet_edge"], lw=0.6, zorder=2))
    cv.ax.add_patch(Polygon([n0, n1, b], closed=True, fc="#b6c6d6", ec=c["sheet_edge"], lw=0.6, zorder=2))
    # rest position of the second triangle (the rest angle), dotted
    b_rest = n0 + 1.0 * (b - n0) + np.array([0.0, 5.5])
    cv.ax.add_patch(Polygon([n0, n1, b_rest], closed=True, fc="none", ec=tx["muted"], lw=0.5, ls=":", zorder=2.5))
    cv.ax.plot(*np.c_[n0, n1], color=c["hot"], lw=1.6, zorder=3, solid_capstyle="round")
    mid = 0.5 * (n0 + n1)
    cv.ax.add_patch(Arc(mid, 12.0, 8.0, theta1=-18.0, theta2=8.0, color=tx["ink"], lw=0.5, zorder=4))
    sz = tx["small"]
    cv.text(mid + [6.6, 1.2], r"$\theta_{\mathsf{e}}$", size=sz, ha="left", va="center")
    cv.text(b_rest + [-1.0, 0.8], r"$\bar\theta_{\mathsf{e}}$", size=sz, ha="left", va="bottom", color=tx["muted"])
    cv.text(n1 + [0.0, 0.8], r"hinge $\mathsf{e}$: $k_{\mathsf{e}}(T)$", size=sz, ha="center", va="bottom", color=c["hot"])
    cent = (n0 + n1 + a) / 3.0
    cv.text(cent + [-2.0, 0.0], r"$f$: $G_f$, $\bar G_f$", size=sz, ha="center", va="center")
    # grasp pads: springs from three nodes of the left triangle to the gripper frame
    jaw = np.array([x0 + 4.0, y0 + 52.0])
    cv.ax.add_patch(plt.Rectangle((jaw[0] - 1.6, jaw[1] - 9.0), 3.2, 11.0, fc="#2b2f36", ec="none", zorder=3))
    for k, q in enumerate([a, a + 0.25 * (n1 - a), a + 0.25 * (n0 - a)]):
        _spring(cv.ax, q, jaw + np.array([1.6, -1.0 - 3.2 * k]), c["spring"])
        cv.ax.add_patch(plt.Circle(q, 0.5, fc=tx["ink"], ec="white", lw=0.3, zorder=5))
    cv.text(jaw + [0.0, 2.6], r"pads $k_i$ to gripper $g$", size=sz, ha="left", va="bottom")
    # gravity
    _arrow(cv.ax, b + [-6.0, -1.0], b + [-6.0, -6.5], tx["ink"], lw=0.6)
    cv.text(b + [-5.2, -4.5], r"$m_i\bm g$", size=sz, ha="left", va="center")
    for k, line in enumerate(cfg["shell_notes"]):
        cv.text((x0 + 2.0, y0 + 25.0 - 3.6 * k), line, size=tx["tiny"], ha="left", va="center",
                color=tx["ink"] if k < 2 else tx["muted"])


def panel_heat(cv: Canvas, cfg: dict) -> None:
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["b"]["box"]
    sz = tx["small"]
    # the sheet in cross-section (thin band, slightly bent), the jet from above
    xs = np.linspace(x0 + 3.0, x0 + w - 3.0, 120)
    yc = y0 + 30.0 + 2.0 * np.cos((xs - (x0 + 0.5 * w)) / 18.0)
    hb = 1.4
    focal_x = x0 + 0.5 * w
    sig = 4.0
    prof = np.exp(-0.5 * ((xs - focal_x) / sig) ** 2)
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("s", [c["sheet"], "#c9c3b6", c["hot"], "#d0432b"])
    polys, cols = [], []
    for k in range(len(xs) - 1):
        polys.append([[xs[k], yc[k] - hb], [xs[k + 1], yc[k + 1] - hb], [xs[k + 1], yc[k + 1] + hb],
                      [xs[k], yc[k] + hb]])
        cols.append(cm(0.85 * prof[k]))
    cv.ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=2))
    cv.ax.plot(xs, yc + hb, color=c["sheet_edge"], lw=0.4, zorder=3)
    cv.ax.plot(xs, yc - hb, color=c["sheet_edge"], lw=0.4, zorder=3)
    # footprint of the jet on the sheet
    yf = yc + hb + 0.2
    cv.ax.fill_between(xs, yf, yf + 6.0 * prof, color=c["heat"], alpha=0.18, lw=0, zorder=2)
    cv.ax.plot(xs, yf + 6.0 * prof, color=c["heat"], lw=0.7, zorder=3)
    k0 = int(np.argmin(np.abs(xs - focal_x)))
    fp = np.array([focal_x, yc[k0] + hb])
    noz = fp + np.array([-4.0, 20.0])
    cv.ax.add_patch(plt.Rectangle((noz[0] - 2.2, noz[1]), 4.4, 6.0, fc="#5b6068", ec="none", zorder=4,
                                  angle=0.0))
    axis = (fp - noz) / np.linalg.norm(fp - noz)
    nrm = np.array([-axis[1], axis[0]])
    cone = [noz + 1.2 * nrm, noz - 1.2 * nrm, fp - 5.5 * nrm + [0.0, 0.0], fp + 5.5 * nrm]
    cv.ax.add_patch(Polygon(cone, closed=True, fc=c["hot"], ec="none", alpha=0.18, zorder=1.5))
    cv.ax.plot(*np.c_[noz, fp], color=tx["ink"], lw=0.5, ls=(0, (3, 1.5)), zorder=4)
    cv.text(0.5 * (noz + fp) + [-1.0, 0.0], r"$z$, $\bm a$", size=sz, ha="right", va="center")
    _arrow(cv.ax, fp, fp + [0.0, 9.0], tx["ink"], lw=0.6)
    cv.text(fp + [0.6, 8.0], r"$\vn$", size=sz, ha="left", va="center")
    cv.text(fp + [7.5, 6.2], r"$\mathcal K(\varrho;\ell_q(z))$", size=sz, ha="left", va="center", color=c["heat"])
    cv.text(noz + [3.0, 4.0], r"$P$, $T_{\mathrm{src}}$", size=sz, ha="left", va="center")
    # convection on both faces, conduction along the sheet
    for xq in (x0 + 9.0, x0 + w - 11.0):
        kq = int(np.argmin(np.abs(xs - xq)))
        _arrow(cv.ax, [xq, yc[kq] + hb + 0.3], [xq, yc[kq] + hb + 4.5], c["target"], lw=0.5)
        _arrow(cv.ax, [xq, yc[kq] - hb - 0.3], [xq, yc[kq] - hb - 4.5], c["target"], lw=0.5)
    cv.text((x0 + 9.0, yc[0] + 7.5), r"$h_c(T-\Tamb)$", size=tx["tiny"], ha="center", va="bottom",
            color=c["target"])
    kq = int(np.argmin(np.abs(xs - (focal_x + 9.0))))
    _arrow(cv.ax, [focal_x + 6.5, yc[kq] - 0.1], [focal_x + 13.0, yc[kq] - 0.6], tx["ink"], lw=0.5)
    cv.text((focal_x + 10.0, yc[kq] - 2.4), r"$\kappa h_s\nabla T$", size=tx["tiny"], ha="center", va="top")
    # jaw as a heat sink at the end
    cv.ax.add_patch(plt.Rectangle((x0 + 1.5, yc[0] - 3.2), 3.6, 6.4, fc="#2b2f36", ec="none", zorder=4))
    cv.text((x0 + 3.3, yc[0] - 4.0), "jaw: sink", size=tx["tiny"], ha="center", va="top")
    for k, line in enumerate(cfg["heat_notes"]):
        cv.text((x0 + 0.5 * w, y0 + 15.5 - 4.6 * k), line, size=tx["tiny"], ha="center", va="center",
                color=tx["ink"] if k < 2 else tx["muted"])


def panel_material(cv: Canvas, cfg: dict) -> None:
    from thermoshape.materials import material
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["c"]["box"]
    m, m2 = material(cfg["material"]), material(cfg["compare"])
    T = np.linspace(*cfg["T_range"], 400)
    gw, gh = 0.5 * (w - 17.0), 0.5 * (h - 29.0)
    boxes = [(x0 + 9.0, y0 + 8.0 + gh + 8.5), (x0 + 9.0 + gw + 7.0, y0 + 8.0 + gh + 8.5),
             (x0 + 9.0, y0 + 8.0), (x0 + 9.0 + gw + 7.0, y0 + 8.0)]
    specs = [("modulus $E(T)$ [MPa]", lambda t: m.modulus(t) / 1e6, True),
             (r"flow time $\tau(T)$ [s]", lambda t: m.relaxation_time(t), True),
             (r"yield strain $\eps_y(T)$", lambda t: m.yield_strain(t) if hasattr(m, "yield_strain")
              else 0.30 + (m.eps_yield - 0.30) / (1 + np.exp(-(m.T_g - t) / m.dT_g)), False),
             (r"rate of $\chi$ [s$^{-1}$]", lambda t: m.overheat_rate(t), True)]
    for k, ((bx, by), (title, fn, log)) in enumerate(zip(boxes, specs)):
        ax = cv.inset((bx, by, gw, gh))
        ax.axvspan(*m.window, color=c["window"], lw=0, zorder=0)
        ax.axvline(m.T_g, color=tx["muted"], lw=0.5, ls=":", zorder=1)
        y = np.asarray(fn(T), float)
        ax.plot(T, y, color=tx["ink"], lw=0.9, zorder=3)
        if k == 3:
            ax.plot(T, m2.overheat_rate(T), color=c["crystal"], lw=0.8, ls="--", zorder=3)
            ax.text(m2.T_over + 4, 0.6 * m2.over_rate, "PLA", fontsize=tx["tiny"], color=c["crystal"], va="top")
            ax.set_ylim(1e-6, 1.0)
        if log:
            ax.set_yscale("log")
        ax.set_xlim(*cfg["T_range"])
        ax.set_title(title, fontsize=tx["tiny"], pad=1.5)
        ax.tick_params(labelsize=tx["tiny"] - 0.5, length=1.8, pad=1)
        if k >= 2:
            ax.set_xlabel(r"$T$ [$^\circ$C]", fontsize=tx["tiny"], labelpad=0.5)
        else:
            ax.set_xticklabels([])
        if k == 0:
            ax.text(m.T_g + 2, ax.get_ylim()[1] * 0.4, r"$\Tg$", fontsize=tx["tiny"], color=tx["muted"], va="top")
            ax.text(0.5 * sum(m.window), ax.get_ylim()[0] * 3, "window", fontsize=tx["tiny"] - 0.5,
                    color="#8a6d00", ha="center", va="bottom", rotation=90)


def main() -> None:
    cfg = config("figS2_plant")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    for key in ("a", "b", "c"):
        p = cfg["panels"][key]
        cv.panel(p["box"], cfg["colors"]["panel"])
        x, y, w, h = p["box"]
        cv.text((x + 1.8, y + h - 1.6), p["title"], size=cfg["text"]["size"], ha="left", va="top")
    panel_shell(cv, cfg)
    panel_heat(cv, cfg)
    panel_material(cv, cfg)
    save(fig, cfg)


if __name__ == "__main__":
    main()
