"""Fig. S1 of the supplementary document: the strain demand on the mesh, and the heating target.

(a) The quantities of the mesh on the material domain: a node x_i, its one-ring and its area A_i (one third of
the areas of its triangles, the barycentric cell), an interior edge e with its two triangles, and a triangle f
with its edge vectors D_f = [d_1, d_2]. (b) The bending demand: the dihedral angle of e in the perceived shape X
and in the target shape Y, seen along e. (c) The membrane demand: a triangle in X and in Y, its metric
G_f = D_f^T D_f, and the principal stretches sqrt(lambda_k) of G_f(X)^{-1} G_f(Y) (a circle of X becomes an
ellipse of Y). (d) The strain demand of the PETG fold at t = 0 (computed by thermoshape.demand on the flat
sheet and the target), its forming region, the grasp margin, and the raw heating target of that region.
Settings in figS1_demand.yaml.

    python figS1_demand.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Ellipse, Polygon
from matplotlib.tri import Triangulation

from cell3d import figure_cmap
from common import Frames, config, latex, light_simulation, save, style
from diagram import Canvas

MM = 1.0 / 25.4


def _arrow(ax, a, b, color, lw=0.6, head=1.0, z=5):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=f"-|>,head_length={0.25 * head},head_width="
                                                    f"{0.12 * head}", color=color, lw=lw, shrinkA=0, shrinkB=0),
                zorder=z)


def panel_mesh(cv: Canvas, cfg: dict) -> None:
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["a"]["box"]
    s = cfg["mesh"]["spacing"]                       # node spacing [mm]
    nx, ny = cfg["mesh"]["nodes"]
    ox, oy = x0 + 0.5 * (w - (nx - 1) * s), y0 + cfg["mesh"]["bottom"]
    P = np.array([[ox + i * s, oy + j * s] for j in range(ny) for i in range(nx)])
    idx = lambda i, j: j * nx + i                    # noqa: E731
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, cc, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            F += [[a, b, cc], [a, cc, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, cc, d]]
    F = np.array(F)
    node = idx(2, 1)
    ring = [f for f in F if node in f]
    for f in ring:
        cv.ax.add_patch(Polygon(P[f], closed=True, fc=c["ring"], ec="none", zorder=1))
    # barycentric cell of the node: centroids of its triangles and midpoints of its edges, in angular order
    pts = [P[f].mean(axis=0) for f in ring]
    nb = sorted({int(v) for f in ring for v in f if v != node})
    pts += [0.5 * (P[node] + P[v]) for v in nb]
    pts = np.array(pts)
    ang = np.arctan2(pts[:, 1] - P[node, 1], pts[:, 0] - P[node, 0])
    cv.ax.add_patch(Polygon(pts[np.argsort(ang)], closed=True, fc=c["area"], ec=c["area"], alpha=0.35, lw=0.5,
                            zorder=2))
    # the edge e = (node, right neighbour) and its two triangles
    e = (node, idx(3, 1))
    fe = [f for f in F if e[0] in f and e[1] in f]
    for f in fe:
        cv.ax.add_patch(Polygon(P[f], closed=True, fc=c["edge"], ec="none", alpha=0.18, zorder=1.5))
    cv.ax.plot(*P[list(e)].T, color=c["edge"], lw=1.6, zorder=4, solid_capstyle="round")
    # a triangle f with its edge vectors
    ft = F[[k for k, f in enumerate(F) if set(f) == {idx(0, 0), idx(1, 0), idx(1, 1)} or
            set(f) == {idx(0, 0), idx(1, 1), idx(0, 1)}][0]]
    cv.ax.add_patch(Polygon(P[ft], closed=True, fc=c["tri"], ec="none", alpha=0.15, zorder=1.5))
    a0 = P[ft[0]]
    _arrow(cv.ax, a0, P[ft[1]], c["tri"], lw=0.8)
    _arrow(cv.ax, a0, P[ft[2]], c["tri"], lw=0.8)
    # mesh
    for f in F:
        cv.ax.add_patch(Polygon(P[f], closed=True, fc="none", ec=tx["muted"], lw=0.35, zorder=3))
    cv.ax.scatter(P[:, 0], P[:, 1], s=2.0, c=tx["muted"], zorder=3.5, lw=0)
    cv.ax.add_patch(plt.Circle(P[node], 0.75, fc=c["current"], ec="white", lw=0.4, zorder=6))
    sz = tx["small"]
    cv.text(P[node] + [-1.2, 1.4], r"$\vx_i$", size=sz, ha="right", va="bottom", zorder=7,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    cv.text(P[node] + [-2.6, -3.6], r"$A_i$", size=sz, color="#0b6f66", ha="center", va="center", zorder=7)
    mid = P[list(e)].mean(axis=0)
    cv.text(mid + [0.0, -1.1], r"$\mathsf{e}$", size=sz, color=c["edge"], ha="center", va="top", zorder=7)
    cent = P[ft].mean(axis=0)
    cv.text(cent + [0.9, -0.3], r"$f$", size=sz, color=c["tri"], ha="left", va="center", zorder=7)
    cv.text(0.5 * (a0 + P[ft[1]]) + [0.0, -1.2], r"$\vd_1$", size=sz, color=c["tri"], ha="center", va="top")
    cv.text(0.5 * (a0 + P[ft[2]]) + [-1.2, 0.0], r"$\vd_2$", size=sz, color=c["tri"], ha="right", va="center")
    # legend lines under the mesh
    for k, line in enumerate(cfg["mesh"]["legend"]):
        cv.text((x0 + 2.0, y0 + 13.0 - k * 2.7), line, size=tx["tiny"], color=tx["ink"], ha="left", va="center")


def panel_bending(cv: Canvas, cfg: dict) -> None:
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["b"]["box"]
    o = np.array([x0 + 0.5 * w - 2.0, y0 + 36.0])                  # the edge e, seen along its direction
    L = 12.0
    left = o + L * np.array([-1.0, 0.0])
    cv.ax.plot(*np.c_[left, o], color=c["current"], lw=1.3, solid_capstyle="round", zorder=4)
    for th, col, ls, lab, r in ((0.35, c["current"], "-", r"$\theta_{\mathsf{e}}(\X)$", 7.5),
                                (1.05, c["target"], (0, (3.0, 1.5)), r"$\theta_{\mathsf{e}}(\Y)$", 10.5)):
        d = np.array([np.cos(-th), np.sin(-th)])              # bent down by the dihedral angle
        cv.ax.plot(*np.c_[o, o + L * d], color=col, lw=1.3 if ls == "-" else 1.0, ls=ls, zorder=4,
                   solid_capstyle="round")
        cv.ax.add_patch(Arc(o, 2 * r, 2 * r, theta1=-np.degrees(th), theta2=0.0, color=col, lw=0.6, zorder=4))
        a_lab = 0.18 if col == c["current"] else -0.5 * th      # the label of X above the dotted line
        m = o + (r + 1.0) * np.array([np.cos(a_lab), np.sin(a_lab)])
        cv.text(m, lab, size=tx["small"], color=col, ha="left", va="bottom" if col == c["current"] else "center")
    cv.ax.plot(*np.c_[o, o + [L, 0.0]], color=tx["muted"], lw=0.4, ls=":", zorder=3)
    cv.ax.add_patch(plt.Circle(o, 0.8, fc=c["edge"], ec="white", lw=0.4, zorder=6))
    cv.text(o + [0.0, -1.6], r"$\mathsf{e}$", size=tx["small"], color=c["edge"], ha="center", va="top")
    cv.text((x0 + 0.5 * w, y0 + h - 6.0), r"seen along the edge $\mathsf{e}$", size=tx["tiny"], color=tx["muted"],
            ha="center", va="top")
    cv.text(left + [1.0, 1.2], r"$f_A$", size=tx["small"], ha="left", va="bottom")
    cv.text(o + [9.0, 1.2], r"$f_B$", size=tx["small"], ha="left", va="bottom")
    for k, line in enumerate(cfg["formulas"]["b"]):
        cv.text((x0 + 0.5 * w, y0 + 15.0 - 5.0 * k), line, size=tx["small"] if k == 0 else tx["tiny"],
                ha="center", va="center", color=tx["ink"] if k == 0 else tx["muted"])


def panel_membrane(cv: Canvas, cfg: dict) -> None:
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["c"]["box"]
    A = np.array([[0.0, 0.0], [9.0, 0.0], [2.0, 8.0]])
    Fm = np.array([[1.30, 0.20], [0.0, 0.85]])                 # in-plane map from X to Y (stretch and shear)
    oX = np.array([x0 + 4.0, y0 + 32.0])
    oY = np.array([x0 + 20.5, y0 + 32.0])
    TX, TY = A + oX, A @ Fm.T + oY
    cv.ax.add_patch(Polygon(TX, closed=True, fc=c["tri"], ec=c["current"], alpha=1.0, lw=0.9, zorder=3,
                            fill=False))
    cv.ax.add_patch(Polygon(TY, closed=True, fc="none", ec=c["target"], lw=0.9, ls=(0, (3.0, 1.5)), zorder=3))
    _arrow(cv.ax, TX[0], TX[1], c["tri"], lw=0.8)
    _arrow(cv.ax, TX[0], TX[2], c["tri"], lw=0.8)
    # a circle of X and its image, an ellipse whose axes are the principal stretches
    ctr = TX.mean(axis=0)
    r = 1.9
    cv.ax.add_patch(plt.Circle(ctr, r, fc="none", ec=c["current"], lw=0.5, zorder=4))
    U, S, Vt = np.linalg.svd(Fm)
    ctrY = TY.mean(axis=0)
    ang = np.degrees(np.arctan2(U[1, 0], U[0, 0]))
    cv.ax.add_patch(Ellipse(ctrY, 2 * r * S[0], 2 * r * S[1], angle=ang, fc="none", ec=c["target"], lw=0.5,
                            zorder=4))
    for k in range(2):
        d = U[:, k] * r * S[k]
        cv.ax.plot(*np.c_[ctrY, ctrY + d], color=c["target"], lw=0.5, zorder=4)
    cv.text(ctrY + U[:, 0] * r * S[0] + [0.5, 0.9], r"$\sqrt{\lambda_1}$", size=tx["tiny"], color=c["target"],
            ha="left", va="bottom")
    cv.text(TX[0] + [4.5, -1.2], r"$\vd_1$", size=tx["small"], color=c["tri"], ha="center", va="top")
    cv.text(TX[0] + [0.2, 4.4], r"$\vd_2$", size=tx["small"], color=c["tri"], ha="right", va="center")
    cv.text(oX + [4.5, 10.0], r"$f$ in $\X$", size=tx["small"], ha="center", va="bottom")
    cv.text(oY + [7.0, 10.0], r"$f$ in $\Y$", size=tx["small"], color=c["target"], ha="center", va="bottom")
    for k, line in enumerate(cfg["formulas"]["c"]):
        cv.text((x0 + 0.5 * w, y0 + 20.0 - 5.0 * k), line, size=tx["small"] if k < 2 else tx["tiny"],
                ha="center", va="center", color=tx["ink"] if k < 2 else tx["muted"])


def panel_data(cv: Canvas, cfg: dict) -> None:
    from thermoshape.demand import HeatingTarget, taubin
    c, tx = cfg["colors"], cfg["text"]
    x0, y0, w, h = cfg["panels"]["d"]["box"]
    sim = light_simulation(cfg["run"])
    F = Frames(cfg, cfg["run"])
    x = np.asarray(F[0]["x"], float)
    D = sim.demand
    xf = taubin(x, D.S, D.cfg.taubin)
    eb, em = D.bending(xf), D.membrane(xf)
    eps = D(x)
    H = HeatingTarget(sim.mesh, D.cfg, sim.cfg.T_amb, sim.mat.T_form, sim.heating.excluded)
    Traw = H.update(eps, 1e6, mode="form")                   # raw target (the rate bound is not active)
    Xm, Fm = sim.mesh.X, sim.mesh.F
    (mx0, my0), (mx1, my1) = Xm.min(axis=0), Xm.max(axis=0)
    bw = w - 12.0
    s = bw / (mx1 - mx0)
    bh = s * (my1 - my0)

    def strip(yb, field, cmap, vmin, vmax, label, outline=None):
        Q = np.c_[x0 + 6.0 + s * (Xm[:, 0] - mx0), yb + s * (Xm[:, 1] - my0)]
        tri = Triangulation(Q[:, 0], Q[:, 1], Fm)
        cv.ax.tripcolor(tri, field, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud", zorder=2, rasterized=True)
        cv.ax.plot([Q[:, 0].min(), Q[:, 0].max(), Q[:, 0].max(), Q[:, 0].min(), Q[:, 0].min()],
                   [Q[:, 1].min(), Q[:, 1].min(), Q[:, 1].max(), Q[:, 1].max(), Q[:, 1].min()],
                   color=tx["muted"], lw=0.4, zorder=3)
        ex = sim.heating.excluded.astype(float)
        cv.ax.tricontourf(tri, ex, levels=[0.5, 1.5], colors="none", hatches=["//////"], zorder=2.5)
        if outline is not None:
            cv.ax.tricontour(tri, outline, levels=[0.5], colors=c["forming"], linewidths=0.9,
                             linestyles=[(0, (1.2, 1.0))], zorder=3)
        cv.text((x0 + 5.0, yb + 0.5 * bh), label, size=tx["small"], ha="right", va="center")
        return Q

    forming = (eps > D.cfg.eps_on) & ~sim.heating.excluded
    yb1 = y0 + h - 8.5 - bh
    strip(yb1, eps, "magma", 0.0, eps.max(), r"$\eps$", outline=forming.astype(float))
    cmT, (T0, T1) = figure_cmap(sim, cfg.get("sheet"))
    yb2 = yb1 - bh - 3.5
    strip(yb2, Traw, cmT, T0, T1, r"$\Ts_{\mathrm{raw}}$")
    # notes on the maps
    cv.text((x0 + 6.0 + 0.5 * bw, yb1 + bh + 0.8), r"forming region $\OF=\{\eps>\eps_{\mathrm{on}}\}$ (dotted), "
            r"grasp margin $\mathcal G_\delta$ (hatched)", size=tx["tiny"], ha="center", va="bottom",
            color=tx["ink"])
    # centre-line profiles
    yc = 0.5 * (my0 + my1)
    sel = np.abs(Xm[:, 1] - yc) < 0.004
    order = np.argsort(Xm[sel, 0])
    xs = Xm[sel, 0][order]
    ax = cv.inset((x0 + 6.0, y0 + 4.5, bw, yb2 - y0 - 8.5))
    ax.plot(xs * 1e3, eb[sel][order], color="#d97706", lw=0.6, label=r"$\eps_b$")
    ax.plot(xs * 1e3, em[sel][order], color="#6b7280", lw=0.6, ls="--", label=r"$\eps_m$")
    ax.plot(xs * 1e3, eps[sel][order], color=tx["ink"], lw=1.0, label=r"$\eps$")
    for v, nm, va in ((D.cfg.eps_on, r"$\eps_{\mathrm{on}}$", "bottom"), (D.cfg.eps_off, r"$\eps_{\mathrm{off}}$", "top")):
        ax.axhline(v, color=c["forming"], lw=0.5, ls=":")
        ax.text(xs.min() * 1e3 + 4.0, v, nm, fontsize=tx["tiny"], color=c["forming"], va=va, ha="left")
    ax.set_xlim(xs.min() * 1e3, xs.max() * 1e3)
    ax.set_ylim(0, 1.08 * max(eps.max(), eb.max()))
    ax.set_xlabel(r"$x_1$ along the centre line [mm]", fontsize=tx["tiny"], labelpad=1)
    ax.tick_params(labelsize=tx["tiny"], length=2, pad=1)
    ax.legend(fontsize=tx["tiny"], loc="upper right", frameon=False, handlelength=1.4, borderaxespad=0.1,
              bbox_to_anchor=(0.86, 1.02))
    ax2 = ax.twinx()
    ax2.plot(xs * 1e3, Traw[sel][order], color=c["heat"], lw=0.8)
    ax2.set_ylim(sim.cfg.T_amb - 5, sim.mat.T_form + 15)
    ax2.set_yticks([sim.cfg.T_amb, sim.mat.T_form])
    ax2.set_yticklabels([r"$\Tamb$", r"$\Tf$"], fontsize=tx["tiny"], color=c["heat"])
    ax2.tick_params(length=2, pad=1, colors=c["heat"])
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(c["heat"])
    ax2.text(xs.max() * 1e3 - 30, sim.mat.T_form + 4, r"$\Ts_{\mathrm{raw}}$", color=c["heat"],
             fontsize=tx["tiny"], ha="center", va="bottom")


def main() -> None:
    cfg = config("figS1_demand")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    for key in ("a", "b", "c", "d"):
        p = cfg["panels"][key]
        cv.panel(p["box"], cfg["colors"]["panel"])
        x, y, w, h = p["box"]
        cv.text((x + 1.8, y + h - 1.6), p["title"], size=cfg["text"]["size"], ha="left", va="top")
    panel_mesh(cv, cfg)
    panel_bending(cv, cfg)
    panel_membrane(cv, cfg)
    panel_data(cv, cfg)
    save(fig, cfg)


if __name__ == "__main__":
    main()
