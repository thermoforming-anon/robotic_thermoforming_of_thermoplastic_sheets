"""Analysis figure (Sec. V), one column: the structure of the coupled loop and the three bounds of Theorem 1.

Top: block diagram of the two loops and of their coupling. The thermal loop (EHCC, heat conduction) acts on the
shape loop through the temperature: the gain and the priors of the servo, and the Jacobians and drifts of the sheet
(the bus between the two panels). The shape loop (servo, CBF-QP, sheet) acts back only through the temperature
target: the strain demand and then the rate limiter, on the lane at the left. The tags i, ii, iii mark the block
behind each bound of Theorem 1: the CBF-QP (loads, for any temperature), the rate limiter (temperature, for any
shape), and the sheet, whose response the temperature changes (shape).
Bottom: one geometric sketch per bound, with the same tags:
  i    the wrench stays inside the limit: it reaches the margin and moves along it;
  ii   the steady-state map of the mean error decreases with the heat-input authority; its zero moves at a bounded rate, because the
       target does, and the integral law drives the state into the band of radius b around zero;
  iii  with active rows, the applied command is the projection of the nominal one onto the commands that the rows
       allow, in the metric H: it lies in the ball whose diameter joins the zero command and the nominal one, so it
       does not reverse the nominal command; with inactive rows, eta enters the ball of radius b.
Settings in fig7_analysis.yaml.

    python fig7_analysis.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from common import config, latex, save, style
from diagram import Canvas

MM = 1.0 / 25.4


class Box:
    """Abstract coordinates of a sketch mapped onto a box of the canvas (mm), optionally with equal scales."""

    def __init__(self, box, xlim, ylim, equal: bool = False):
        x, y, w, h = box
        (self.x0, x1), (self.y0, y1) = xlim, ylim
        self.sx, self.sy = w / (x1 - self.x0), h / (y1 - self.y0)
        self.ox = self.oy = 0.0
        if equal:
            s = min(self.sx, self.sy)
            self.ox, self.oy = 0.5 * (w - s * (x1 - self.x0)), 0.5 * (h - s * (y1 - self.y0))
            self.sx = self.sy = s
        self.x, self.y = x, y

    def __call__(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        return self.x + self.ox + (X - self.x0) * self.sx, self.y + self.oy + (Y - self.y0) * self.sy

    def pts(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))
        return np.c_[self(P[:, 0], P[:, 1])]


def _lines(label) -> str:
    """A label given as a list of lines in the YAML."""
    return chr(10).join(label) if isinstance(label, (list, tuple)) else label


def _axis(cv: Canvas, B: Box, a, b, color: str, label: str | None = None, size: float = 6.0, side: str = "right"):
    """Thin axis arrow from a to b (sketch coordinates), with an optional label beyond its head."""
    cv.arrow(B.pts([a, b]), color=color, lw=0.45, head_len=1.0, head_w=0.65)
    if label:
        x, y = B(*b)
        if side == "right":
            cv.text((x + 0.6, y), label, size=size, color=color, ha="left", va="center")
        else:
            cv.text((x, y + 0.5), label, size=size, color=color, ha="center", va="bottom")


def _curve_arrow(cv: Canvas, P, color: str, lw: float = 0.9, head_len: float = 1.35, head_w: float = 1.05,
                 zorder: float = 5) -> None:
    """A curved path (mm) with a crisp head: the line stops one head length before the end, measured along the
    path, and the head points from there to the end (a dense path trimmed only at its last point folds back)."""
    P = np.asarray(P, float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    keep = s <= s[-1] - 0.9 * head_len
    Q = P[keep]
    cv.ax.plot(Q[:, 0], Q[:, 1], color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="round",
               zorder=zorder)
    end = P[-1]
    d = end - Q[-1]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    tri = [end, end - d * head_len + n * head_w / 2, end - d * head_len - n * head_w / 2]
    cv.ax.add_patch(Polygon(tri, closed=True, fc=color, ec="none", zorder=zorder))


def _bezier(*C, n: int = 120) -> np.ndarray:
    """Points of a Bezier curve with control points C (sketch coordinates)."""
    C = np.asarray(C, float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    k = len(C) - 1
    from math import comb
    return sum(comb(k, i) * (1 - t) ** (k - i) * t ** i * C[i] for i in range(k + 1))


def _tag(cv: Canvas, xy, text: str, ink: str, size: float = 5.6, zorder: float = 8) -> None:
    """Small outlined tag that links a diagram block to the corresponding sketch."""
    w, h, r = 2.0 + 0.62 * len(text), 2.5, 0.9
    x, y = xy[0] - 0.5 * w, xy[1] - 0.5 * h
    cv.ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}",
                                   fc="white", ec="#64748b", lw=0.75, zorder=zorder))
    cv.ax.text(xy[0], xy[1] - 0.04, rf"\textbf{{{text}}}", fontsize=size, ha="center", va="center", color=ink,
               zorder=zorder + 0.1)


def _dot(cv: Canvas, xy, color: str, r: float = 0.42, zorder: float = 6) -> None:
    cv.ax.add_patch(Circle(tuple(xy), r, fc=color, ec="none", zorder=zorder))


# ----------------------------------------------------------------------------- top: the two loops and their coupling
def structure(cv: Canvas, cfg: dict) -> None:
    dg, tx, col = cfg["diagram"], cfg["text"], cfg["colors"]
    th, sh, ln, bus = dg["thermal"], dg["shape"], dg["lane"], dg["bus"]
    bh, r = dg["block_h"], 1.35
    ink = tx["ink"]
    sub = tx["note"]

    def lab(xy, s, **kw):
        cv.text(xy, s, size=kw.pop("size", tx["small"]), color=kw.pop("color", ink), ha=kw.pop("ha", "center"),
                va=kw.pop("va", "bottom"), **kw)

    def block(b, yc):
        cv.block((b["x"], yc - bh / 2, b["w"], bh), b["title"], b.get("sub"), size=tx["size"], sub_size=sub)

    for loop, key in ((th, "thermal"), (sh, "shape")):
        cv.panel(loop["panel"], col[key])
        x, y, w, h = loop["panel"]
        cv.text((x + 1.6, y + h - 1.2), loop["title"], size=tx["small"], color=tx["muted"], ha="left", va="top")

    # ---- thermal loop: T* - T -> EHCC -> (focal point, standoff) -> heat conduction -> T
    yT, yTf, xs = th["y"], th["y_fb"], th["sum_x"]
    e, q = th["blocks"]["ehcc"], th["blocks"]["heat"]
    block(e, yT)
    block(q, yT)
    cv.junction((xs, yT), r=r, signs=("+", "-"), positions=("left", "bottom"), size=tx["note"] - 0.6)
    cv.arrow([(xs + r, yT), (e["x"], yT)])
    lab((0.5 * (xs + r + e["x"]), yT + 0.5), th["labels"]["e"])
    cv.arrow([(e["x"] + e["w"], yT), (q["x"], yT)])
    lab((0.5 * (e["x"] + e["w"] + q["x"]), yT + 0.5), th["labels"]["cmd"])
    xq = q["x"] + q["w"]
    xt = th["tap_x"]
    cv.arrow([(xt, yT), (xt, yTf), (xs, yTf), (xs, yT - r)])                     # feedback of the temperature
    _dot(cv, (xt, yT), ink)

    # ---- shape loop: s* - s -> servo -> CBF-QP -> sheet -> X, w
    yS, ySf = sh["y"], sh["y_fb"]
    v, c, p = (sh["blocks"][k] for k in ("servo", "cbf", "sheet"))
    for b in (v, c, p):
        block(b, yS)
    cv.junction((xs, yS), r=r, signs=("+", "-"), positions=("left", "bottom"), size=tx["note"] - 0.6)
    cv.arrow([(xs - 4.6, yS), (xs - r, yS)])
    lab((xs - 3.6, yS + 0.5), sh["labels"]["s_star"])
    cv.arrow([(xs + r, yS), (v["x"], yS)])
    lab((0.5 * (xs + r + v["x"]), yS + 0.5), sh["labels"]["e_s"])
    cv.arrow([(v["x"] + v["w"], yS), (c["x"], yS)])
    lab((0.5 * (v["x"] + v["w"] + c["x"]), yS + 0.5), sh["labels"]["ubar"])
    cv.arrow([(c["x"] + c["w"], yS), (p["x"], yS)])
    lab((0.5 * (c["x"] + c["w"] + p["x"]), yS + 0.5), sh["labels"]["u"])
    xo = sh["out_x"]
    cv.arrow([(p["x"] + p["w"], yS), (xo, yS), (xo, ySf), (xs, ySf), (xs, yS - r)])   # measured shape and wrenches
    lab((xs + 0.7, 0.5 * (ySf + yS - r)), sh["labels"]["s"], ha="left", va="center")
    xw = sh["w_tap_x"]
    cv.arrow([(xw, ySf), (xw, yS - bh / 2)])
    _dot(cv, (xw, ySf), ink)
    lab((xw + 0.7, 0.5 * (ySf + yS - bh / 2)), sh["labels"]["w"], ha="left", va="center")

    # ---- return path (left lane): X -> strain demand -> rate limiter -> T*
    xl = ln["x"] + 0.5 * ln["w"]
    d, m = ln["demand"], ln["limiter"]
    for b in (d, m):
        cv.block((ln["x"], b["y"], ln["w"], b["h"]), b["title"], b["sub"], size=tx["size"], sub_size=sub)
    cv.arrow([(xs, ySf), (xl, ySf), (xl, d["y"])])
    _dot(cv, (xs, ySf), ink)
    lab((0.5 * (xl + sh["panel"][0]) + 0.4, ySf + 0.5), sh["labels"]["X"])
    cv.arrow([(xl, d["y"] + d["h"]), (xl, m["y"])])
    lab((xl + 0.8, 0.5 * (d["y"] + d["h"] + m["y"])), ln["labels"]["raw"], ha="left", va="center")
    cv.arrow([(xl, m["y"] + m["h"]), (xl, yT), (xs - r, yT)])
    lab((0.5 * (xl + xs - r) + 0.4, yT + 0.5), th["labels"]["T_star"])

    # ---- the temperature, from the thermal loop down to the servo and the sheet (the remaining coupling)
    xb, yb = bus["x"], bus["y"]
    red = col["T"]
    top = yS + bh / 2
    xd_v, xd_p = bus["drops"]["servo"]["x"], bus["drops"]["sheet"]["x"]
    cv.arrow([(xq, yT), (xb, yT), (xb, yb), (xd_p, yb), (xd_p, top)], color=red, lw=0.75)
    cv.arrow([(xd_p, yb), (xd_v, yb), (xd_v, top)], color=red, lw=0.75)
    _dot(cv, (xd_p, yb), red, r=0.48)
    cv.ax.plot([xq, xt], [yT, yT], color=ink, lw=0.6, zorder=4.1, solid_capstyle="butt")   # up to the feedback tap
    _dot(cv, (xt, yT), ink)
    lab((0.5 * (xt + xb) + 0.3, yT + 0.5), th["labels"]["T"], color=red)
    for key in ("servo", "sheet"):
        dr = bus["drops"][key]
        ha = "left" if dr["dx"] > 0 else "right"
        cv.text((dr["x"] + dr["dx"], yb - 0.75), dr["label"][0], size=tx["note"], color=red, ha=ha, va="top")
        cv.text((dr["x"] + dr["dx"], yb + 0.75), dr["label"][1], size=tx["note"], color=tx["muted"], ha=ha,
                va="bottom")

    # ---- the block behind each bound of Theorem 1
    tg = dg["tags"]
    _tag(cv, (c["x"] + 0.4, yS + bh / 2 - 0.2), tg["cbf"], ink)
    _tag(cv, (p["x"] + 0.5, yS + bh / 2 - 0.2), tg["sheet"], ink)
    _tag(cv, (ln["x"] + 1.6, m["y"] + m["h"] - 0.2), tg["limiter"], ink)


# ----------------------------------------------------------------------------- bottom: one sketch per bound
def sketch_loads(cv: Canvas, cfg: dict, box) -> None:
    """i: the limit and the margin of one load, with a wrench path that reaches the margin and moves along it."""
    sk, tx, c = cfg["sketches"]["loads"], cfg["text"], cfg["colors"]
    lb, eps = sk["labels"], sk["eps_h"]
    x, y, w, h = box
    side = min(h, w - 6.6)                                                    # a square at the left of the card
    B = Box((x, y + 0.5 * (h - side), side, side), (-1.1, 1.1), (-1.1, 1.1), equal=True)
    O, R = B(0.0, 0.0), B.sx
    rm = 1 - eps
    cv.ax.add_patch(Circle(O, rm * R, fc=c["safe"], ec="none", zorder=1))
    cv.ax.add_patch(Circle(O, R, fc="none", ec=c["limit"], lw=0.65, zorder=2))
    cv.ax.add_patch(Circle(O, rm * R, fc="none", ec=c["limit"], lw=0.45, ls=(0, (2.0, 1.4)), zorder=2))
    S = np.array([-0.38, -0.42])
    a0 = np.deg2rad(-8.0)
    q = rm * np.array([np.cos(a0), np.sin(a0)])
    approach = _bezier(S, (0.2, -0.55), q)
    arc = np.linspace(a0, np.deg2rad(118.0), 90)
    along = 0.985 * rm * np.c_[np.cos(arc), np.sin(arc)]
    _curve_arrow(cv, B.pts(np.vstack([approach, along])), c["wrench"])
    _dot(cv, B(*S), tx["ink"])
    cv.text(B(0.0, 0.15), lb["load"], size=tx["note"], color=c["wrench"], ha="center", va="center")   # what the path is
    xr = x + side + 0.7                                                       # line samples and labels at the right
    for yy, key, lw, ls in ((y + 0.74 * h, "limit", 0.65, "-"), (y + 0.4 * h, "margin", 0.45, (0, (2.0, 1.4)))):
        cv.ax.plot([xr, xr + 2.6], [yy, yy], color=c["limit"], lw=lw, ls=ls, zorder=3)
        cv.text((xr, yy - 0.6), lb[key], size=tx["note"], color=c["limit"], ha="left", va="top")


def sketch_thermal(cv: Canvas, cfg: dict, box) -> None:
    """ii: the steady-state map of the mean error decreases with the heat-input authority; its zero moves (the target does), and the
    integral law drives the state along the map into the band of radius b."""
    sk, tx, c = cfg["sketches"]["thermal"], cfg["text"], cfg["colors"]
    lb, zs, dz, b = sk["labels"], sk["zeta_star"], sk["shift"], sk["band"]
    B = Box(box, (-0.1, 1.32), (-1.0, 1.02))
    g = np.linspace(0.0, 1.06, 300)
    A, k = 0.86, 2.6

    def f(z, z0):
        return A * np.tanh(-k * (z - z0))

    X, Ylo = B(g, np.full_like(g, -b))
    _, Yhi = B(g, np.full_like(g, b))
    cv.ax.fill_between(X, Ylo, Yhi, color=c["band"], lw=0, zorder=1)
    _axis(cv, B, (0, 0), (1.14, 0), c["axis"], lb["zeta"], tx["note"])
    _axis(cv, B, (0, -0.96), (0, 1.0), c["axis"], lb["ebar"], tx["note"])            # vertical axis: the mean error
    cv.ax.plot(*B(g, f(g, zs + dz)), color=c["T"], lw=0.6, dashes=(2.2, 1.3), alpha=0.55, zorder=3)   # later instant
    cv.text(B(g[-1] + 0.025, float(f(g[-1], zs + dz)) + 0.05), lb["later"], size=tx["note"], color=c["T"], ha="left",
            va="center")
    cv.ax.plot(*B(g, f(g, zs)), color=c["T"], lw=1.0, zorder=4)
    cv.text(B(0.47, 0.86), lb["map"], size=tx["note"], color=c["T"], ha="left", va="center")
    z = np.linspace(0.05, 0.33, 60)                                           # the state moves along the map
    P = B.pts(np.c_[z, f(z, zs)])
    P[:, 1] -= 1.25
    _curve_arrow(cv, P, tx["ink"], lw=0.8, head_len=1.15, head_w=0.9)
    cv.text(B(0.04, -0.74), lb["law"], size=tx["note"], color=tx["ink"], ha="left", va="center")
    _dot(cv, B(zs, 0.0), tx["ink"])
    cv.arrow(B.pts([(zs + 0.02, 0.0), (zs + dz, 0.0)]), color=tx["ink"], lw=0.7, head_len=1.0, head_w=0.75, zorder=5)
    cv.text(B(zs - 0.01, -0.22), lb["star"], size=tx["note"], color=tx["ink"], ha="right", va="top")
    xb_ = 0.99                                                                # the radius of the band
    cv.ax.annotate("", xy=B(xb_, b), xytext=B(xb_, 0.0),
                   arrowprops=dict(arrowstyle="<->", lw=0.4, color=tx["ink"], mutation_scale=3.0, shrinkA=0,
                                   shrinkB=0), zorder=5)
    cv.text(B(xb_ + 0.035, 0.5 * b + 0.02), lb["b"], size=tx["note"], color=tx["ink"], ha="left", va="center")


def sketch_projection(cv: Canvas, cfg: dict, box) -> None:
    """iii, active rows: in the metric H, the applied command is the projection of the nominal one onto the allowed
    half-plane, which contains the zero command; it lies in the ball whose diameter joins the two."""
    sk, tx, c = cfg["sketches"]["shape"], cfg["text"], cfg["colors"]
    lb = sk["labels"]
    B = Box(box, (-0.42, 2.5), (-1.0, 1.78), equal=True)
    U = np.array([2.0, 0.92])
    n = np.array([np.cos(np.deg2rad(14.0)), np.sin(np.deg2rad(14.0))])        # normal of the row, toward what it forbids
    cst = 1.16
    Us = U - (n @ U - cst) * n
    t = np.array([-n[1], n[0]])
    cv.ax.add_patch(Circle(B(*(0.5 * U)), 0.5 * np.linalg.norm(U) * B.sx, fc=c["ball"], ec=c["servo"], lw=0.45,
                           ls=(0, (2.0, 1.2)), zorder=1))
    L0, L1 = Us - 1.02 * t, Us + 1.05 * t
    cv.ax.plot(*B([L0[0], L1[0]], [L0[1], L1[1]]), color=tx["ink"], lw=0.6, zorder=3)
    for s in np.linspace(0.04, 0.96, 9):                                      # hatching on the forbidden side
        a = L0 + s * (L1 - L0)
        e = a + 0.17 * (n + 0.55 * t)
        cv.ax.plot(*B([a[0], e[0]], [a[1], e[1]]), color=c["forbidden"], lw=0.4, zorder=2)
    cv.ax.plot(*B([U[0], Us[0]], [U[1], Us[1]]), color=tx["muted"], lw=0.45, dashes=(1.6, 1.1), zorder=3)
    cv.arrow(B.pts([(0, 0), U]), color=tx["muted"], lw=0.5, head_len=1.0, head_w=0.7, zorder=4)
    cv.arrow(B.pts([(0, 0), Us]), color=c["servo"], lw=0.95, head_len=1.25, head_w=0.95, zorder=5)
    _dot(cv, B(0, 0), tx["ink"], r=0.4)
    cv.text(B(-0.1, -0.02), lb["zero"], size=tx["note"], color=tx["ink"], ha="right", va="center")
    cv.text(B(U[0] + 0.07, U[1] + 0.02), lb["ubar"], size=tx["note"], color=tx["ink"], ha="left", va="center")
    cv.text(B(Us[0] - 0.14, Us[1] + 0.13), lb["u"], size=tx["note"], color=c["servo"], ha="right", va="bottom")
    cv.text(B(L1[0] + 0.2, L1[1] + 0.02), lb["row"], size=tx["note"], color=tx["muted"], ha="left", va="center")
    cv.text((box[0] + 0.2, box[1] + 0.1), lb["active"], size=tx["note"], color=tx["muted"], ha="left", va="bottom")


def sketch_contraction(cv: Canvas, cfg: dict, box) -> None:
    """iii, inactive rows: eta crosses the level sets of its norm inward and enters the ball of radius b."""
    sk, tx, c = cfg["sketches"]["shape"], cfg["text"], cfg["colors"]
    lb, rb = sk["labels"], sk["r_bar"]
    B = Box(box, (-1.1, 1.1), (-1.5, 1.1), equal=True)
    O = B(0.0, 0.0)
    for r in (0.45, 0.72, 1.0):
        cv.ax.add_patch(Circle(O, r * B.sx, fc="none", ec=c["level"], lw=0.45, zorder=1))
    cv.ax.add_patch(Circle(O, rb * B.sx, fc=c["ball"], ec=c["servo"], lw=0.5, ls=(0, (2.0, 1.2)), zorder=2))
    phi = np.deg2rad(128.0)
    P = np.array([np.cos(phi), np.sin(phi)])
    path = _bezier(P, (0.15, 0.75), (0.5, -0.05), (0.06, -0.05))
    _curve_arrow(cv, B.pts(path), c["servo"], lw=0.95)
    _dot(cv, B(*P), c["servo"])
    cv.text(B(P[0] - 0.1, P[1] + 0.04), lb["eta"], size=tx["note"] + 0.3, color=c["servo"], ha="right", va="bottom")
    cv.ax.annotate("", xy=B(0.0, -rb), xytext=B(0.0, 0.0),
                   arrowprops=dict(arrowstyle="<->", lw=0.4, color=tx["ink"], mutation_scale=3.0, shrinkA=0,
                                   shrinkB=0), zorder=5)
    cv.text(B(0.07, -0.5 * rb - 0.3), lb["b"], size=tx["note"], color=tx["ink"], ha="left", va="center")
    cv.text((box[0] + box[2] - 0.2, box[1] + 0.1), lb["inactive"], size=tx["note"], color=tx["muted"], ha="right",
            va="bottom")


def sketches(cv: Canvas, cfg: dict) -> None:
    sk, tx, col = cfg["sketches"], cfg["text"], cfg["colors"]
    x = sk["x"]
    for k, card in enumerate(sk["cards"]):
        y, w, h = sk["y"], card["w"], sk["h"]
        if k:
            sep_x = x - 0.5 * sk["gap"]
            cv.ax.plot([sep_x, sep_x], [y + 0.4, y + h - 0.4], color=tx["muted"], lw=0.4, zorder=1)
        _tag(cv, (x + 2.6, y + h - 2.25), card["tag"], tx["ink"])
        cv.text((x + 4.5 + 0.31 * len(card["tag"]), y + h - 2.25), card["title"], size=tx["small"], color=tx["ink"],
                ha="left", va="center")
        area = (x + 1.0, y + 0.9, w - 2.0, h - 5.4)
        if card["key"] == "loads":
            sketch_loads(cv, cfg, area)
        elif card["key"] == "thermal":
            sketch_thermal(cv, cfg, area)
        else:
            half = 0.5 * (area[2] - 0.8)
            sketch_projection(cv, cfg, (area[0], area[1], half + 1.2, area[3]))
            sketch_contraction(cv, cfg, (area[0] + half + 2.0, area[1], half - 1.2, area[3]))
        x += w + sk["gap"]


def main() -> None:
    cfg = config("fig7_analysis")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    structure(cv, cfg)
    sketches(cv, cfg)
    save(fig, cfg)


if __name__ == "__main__":
    main()
