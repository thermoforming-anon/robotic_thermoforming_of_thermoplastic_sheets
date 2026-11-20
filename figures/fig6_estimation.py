"""Estimation figure (Sec. IV-C1), one column, in the layout of the analysis figure: the estimator (8) of the shape
controller as a data flow, and one sketch per mechanism.

Top: the increments of the measurements over a window, Delta y = J Delta q + d Delta t_w + r, go to the drifts on
slow windows (1) and to the Jacobians on moving windows (2); the Jacobian estimate keeps the variation of the
temperature-dependent prior J_0(T), and only its correction decays (3). Each estimate enters the residual of the other.
Bottom:
  1  a feature over time: at rest its slope is the drift; under motion the response adds to it;
  2  the secant update moves the predicted increment toward the measured one (drift removed) by the gain gamma;
  3  the estimate between the true Jacobian and the prior: the updates pull it toward J, the leakage back toward
     J_0(t), which follows the temperature.
Settings in fig6_estimation.yaml.

    python fig6_estimation.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import config, latex, save, style
from diagram import Canvas
from fig7_analysis import Box, _axis, _dot, _tag
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Polygon
from sideview import curve_arrow, gripper, strip

MM = 1.0 / 25.4


# ----------------------------------------------------------------------------- top: the estimator as a data flow
def flow(cv: Canvas, cfg: dict) -> None:
    dg, tx, col = cfg["diagram"], cfg["text"], cfg["colors"]
    ink, sub = tx["ink"], tx["note"]
    bh = dg["block_h"]
    yA, yB = dg["rows"]["slow"], dg["rows"]["moving"]
    x, y, w, h = dg["panel"]
    cv.text((x + 1.6, y + h - 1.2), dg["title"], size=tx["small"], color=tx["muted"], ha="left", va="top")

    def lab(xy, s, **kw):
        cv.text(xy, s, size=kw.pop("size", tx["small"]), color=kw.pop("color", ink), ha=kw.pop("ha", "center"),
                va=kw.pop("va", "bottom"), **kw)

    def block(b, yc):
        cv.block((b["x"], yc - bh / 2, b["w"], bh), b["title"], b["sub"], size=tx["size"], sub_size=sub)

    # the increments of the window, split by the motion of the grippers
    inc = dg["increments"]
    cv.block((inc["x"], inc["y0"], inc["w"], inc["y1"] - inc["y0"]), "", None, size=tx["size"])
    xc, ys = inc["x"] + 0.5 * inc["w"], inc["ys"]
    lab((xc, ys[0]), inc["title"], size=tx["size"], va="center")
    lab((xc, ys[1]), inc["sub"], size=sub, color=tx["muted"], va="center")
    for yy, line in zip(ys[2:], inc["model"]):                 # the model of the increments, in two lines
        lab((xc, yy), line, size=sub, va="center")
    dr, se, lk = dg["drift"], dg["secant"], dg["leak"]
    x0 = inc["x"] + inc["w"]
    for yy, key, b in ((yA, "slow", dr), (yB, "moving", se)):
        cv.arrow([(x0, yy), (b["x"], yy)])
        above, below = dg["routes"][key]
        mid = dg.get("route_x", 0.5 * (x0 + b["x"]))          # centre of its names (clear of the corner tags)
        lab((mid, yy + 0.5), above, size=sub, color=tx["muted"])
        lab((mid, yy - 0.6), "\n".join(below) if isinstance(below, list) else below, size=sub, va="top",
            linespacing=1.15)
    block(dr, yA)
    block(se, yB)
    block(lk, yB)
    cv.arrow([(se["x"] + se["w"], yB), (lk["x"], yB)], color=col["jacobian"])

    # each estimate in the residual of the other: the drift into the secant update, the Jacobian into the drift
    cp = dg["couple"]
    gap0, gap1 = yB + bh / 2, yA - bh / 2
    cv.arrow([(cp["d_x"], gap1), (cp["d_x"], gap0)], color=col["drift"], lw=0.55, head_len=0.9, head_w=0.65)
    lab((cp["d_x"] - 0.6, 0.5 * (gap0 + gap1)), cp["d"], ha="right", va="center", color=col["drift"])
    cv.arrow([(cp["J_x"], gap0), (cp["J_x"], gap1)], color=col["jacobian"], lw=0.55, head_len=0.9, head_w=0.65)
    lab((cp["J_x"] + 0.6, 0.5 * (gap0 + gap1)), cp["J"], ha="left", va="center", color=col["jacobian"])

    # the temperature-dependent prior, from below (it follows the measured temperature: red, as T in the analysis figure)
    pr = dg["prior"]
    yp = y + 0.2
    cv.arrow([(pr["x"], yp + 0.4), (pr["x"], yB - bh / 2)], color=col["prior"], lw=0.75)
    lab((pr["x"] + 0.7, yp + 0.6), pr["label"], ha="left", va="bottom", color=col["prior"])

    # outputs, to the shape controller (10) and to the barriers (12)
    ou = dg["outputs"]
    xr = x + w - 0.6
    xo = 0.5 * (lk["x"] + lk["w"] + xr)
    cv.arrow([(dr["x"] + dr["w"], yA), (xr, yA)], color=col["drift"])
    lab((xo, yA + 0.5), ou["slow"], color=col["drift"])
    cv.arrow([(lk["x"] + lk["w"], yB), (xr, yB)], color=col["jacobian"])
    lab((xo, yB + 0.5), ou["moving"], color=col["jacobian"])
    lab((xr, 0.5 * (yA + yB) + 0.9), ou["note"], size=sub, color=tx["muted"], ha="right", va="center")   # both

    tg = dg["tags"]
    for key, b, yy in (("drift", dr, yA), ("secant", se, yB), ("leak", lk, yB)):
        _tag(cv, (b["x"] + 0.4, yy + bh / 2 - 0.2), tg[key], ink, size=cfg["text"]["tag"])


# ----------------------------------------------------------------------------- bottom: one sketch per mechanism
def _fold(sk: dict, x):
    """Centreline of the schematic strip: a rounded fold of height `apex`, the grippers at x = -1 and 1."""
    x = np.asarray(x, float)
    return sk["apex"] * (1.0 - np.sqrt(x ** 2 + sk["round"] ** 2) + sk["round"])


def _mini_strip(cv: Canvas, cfg: dict, B: Box, moving: bool) -> None:
    """A schematic strip: two cold legs and a hot hinge, held by two grippers (turning when `moving`)."""
    c = cfg["colors"]
    sk = cfg["sketches"]["drift"]
    t = np.linspace(-1.0, 1.0, 81)
    P = np.c_[t, _fold(sk, t)]
    heat = np.exp(-(0.5 * (t[:-1] + t[1:]) / sk["hinge"]) ** 2)
    cold, hot = np.array(to_rgb(c["cold"])), np.array(to_rgb(c["hot"]))
    Pm = B.pts(P)
    strip(cv, Pm, [tuple(cold + (hot - cold) * h) for h in heat], sk["thick"], c["edge"], zorder=3.0)
    for k, (a, b) in enumerate(((Pm[4], Pm[0]), (Pm[-5], Pm[-1]))):
        d = (b - a) / np.linalg.norm(b - a)
        g = Pm[0 if k == 0 else -1] + d * 0.5 * sk["gripper"][0]
        gripper(cv, g, d, c["grip"], size=tuple(sk["gripper"]))
        if moving:                                             # the gripper turns: a short arc beside it
            sgn = 1.0 if k == 0 else -1.0
            a0 = np.arctan2(d[1], d[0]) + sgn * np.deg2rad(60.0)
            ang = a0 + sgn * np.linspace(0.0, np.deg2rad(85.0), 24)
            curve_arrow(cv, g + sk["arc_r"] * np.c_[np.cos(ang), np.sin(ang)], cfg["text"]["ink"], lw=0.5,
                        head_len=0.75, head_w=0.6, zorder=6)


def _feature(cv: Canvas, xy, cfg: dict) -> None:
    """A feature point, as the features of Fig. 2 (orange dot, dark edge)."""
    c = cfg["colors"]
    cv.ax.add_patch(Circle(tuple(xy), 0.45, fc=c["feature"], ec=c["feature_edge"], lw=0.35, zorder=6.4))


def _rich(cv: Canvas, xy, parts, size: float, gap: float = 0.42) -> None:
    """One line of text in several colours, centred at xy: parts = [(tex, colour), ...] set side by side, `gap` mm
    apart (the space around a relation or an operator, which the glyph boxes do not include)."""
    renderer = cv.fig.canvas.get_renderer()
    inv = cv.ax.transData.inverted()
    texts, x = [], 0.0
    for tex, color in parts:
        t = cv.text((xy[0] + x, xy[1]), tex, size=size, color=color, ha="left", va="baseline")
        bb = t.get_window_extent(renderer=renderer).transformed(inv)
        x += bb.width + gap
        texts.append(t)
    x -= gap
    for t in texts:                                            # centre the whole line
        px, py = t.get_position()
        t.set_position((px - 0.5 * x, py))


def sketch_drift(cv: Canvas, cfg: dict, box) -> None:
    """1: one feature over a window. Slow: it moves by the drift alone (the heated band creeps); moving: the response to
    the grippers adds to the same drift, which only the slow windows reveal. Under each scene, the increment of the
    feature in the colours of its arrows (orange: drift, blue: response; black: the measured increment)."""
    sk, tx, c = cfg["sketches"]["drift"], cfg["text"], cfg["colors"]
    lb = sk["labels"]
    x, y, w, h = box
    half = 0.5 * (w - sk["gap"])
    xf = sk["feature_x"]
    s0 = np.array([xf, _fold(sk, xf)])
    for k, moving in enumerate((False, True)):
        x0 = x + k * (half + sk["gap"])
        sub_box = (x0, y + sk["label_h"], half, h - sk["label_h"] - sk["head_h"])
        B = Box(sub_box, tuple(sk["xlim"]), tuple(sk["ylim"]), equal=True)
        _mini_strip(cv, cfg, B, moving)
        kw = dict(lw=0.75, head_len=0.95, head_w=0.75)
        if moving:                                             # the response, then the same drift, tip to tail
            r1 = s0 + np.array(sk["response"])
            cv.arrow(B.pts([s0, r1]), color=c["jacobian"], zorder=6, **kw)
            d2 = r1 + np.array(sk["drift"])
            cv.arrow(B.pts([r1, d2]), color=c["drift"], zorder=6.2, **kw)
            cv.arrow(B.pts([s0, d2]), color=tx["ink"], lw=0.5, head_len=0.85, head_w=0.65, zorder=5.8)
        else:                                                  # the drift alone
            cv.arrow(B.pts([s0, s0 + np.array(sk["drift"])]), color=c["drift"], zorder=6.2, **kw)
        _feature(cv, B(*s0), cfg)
        xc = x0 + 0.5 * half
        cv.text((xc, y + h - 0.2), lb["moving" if moving else "rest"], size=tx["note"], color=tx["muted"],
                ha="center", va="top")
        ds, dr, jq = ("$\\Delta\\vs=$", tx["ink"]), (lb["d"], c["drift"]), (lb["r"], c["jacobian"])
        if moving:
            _rich(cv, (xc, y + sk["eq_y"][0]), [ds, jq], tx["note"])
            _rich(cv, (xc, y + sk["eq_y"][1]), [("$+$", tx["ink"]), dr], tx["note"])
        else:
            _rich(cv, (xc, y + sk["eq_y"][0]), [ds, dr], tx["note"])
    xm = x + half + 0.5 * sk["gap"]
    cv.ax.plot([xm, xm], [y + 0.4, y + h - 0.4], color=c["axis"], lw=0.4, dashes=(1.2, 1.0), zorder=2)


def sketch_secant(cv: Canvas, cfg: dict, box) -> None:
    """2: at a feature at the end of a piece of the strip, the predicted increment moves toward the measured one
    (drift removed) by the gain gamma."""
    sk, tx, c = cfg["sketches"]["secant"], cfg["text"], cfg["colors"]
    lb, g = sk["labels"], sk["gamma"]
    B = Box(box, tuple(sk["xlim"]), tuple(sk["ylim"]), equal=True)
    M, P = np.array(sk["measured"]), np.array(sk["predicted"])
    N = P + g * (M - P)
    stub = B.pts(np.array(sk["stub"]))                       # a piece of the strip, with the feature at its end
    strip(cv, stub, [c["cold"]] * (len(stub) - 1), cfg["sketches"]["drift"]["thick"], c["edge"], zorder=3.0)
    cv.arrow(B.pts([(0, 0), M]), color=tx["ink"], lw=0.7, head_len=1.1, head_w=0.8, zorder=5)
    cv.arrow(B.pts([(0, 0), P]), color=c["truth"], lw=0.55, head_len=1.0, head_w=0.7, zorder=4, dashed=True)
    cv.arrow(B.pts([(0, 0), N]), color=c["jacobian"], lw=0.95, head_len=1.2, head_w=0.9, zorder=6)
    cv.arrow(B.pts([P, N]), color=tx["ink"], lw=0.5, head_len=0.8, head_w=0.6, zorder=6)
    cv.ax.plot(*B([N[0], M[0]], [N[1], M[1]]), color=tx["ink"], lw=0.45, dashes=(1.0, 1.0), zorder=5)
    _feature(cv, B(0, 0), cfg)
    cv.text(B(M[0] - 0.05, M[1] + 0.06), lb["meas"], size=tx["note"], color=tx["ink"], ha="right", va="bottom")
    cv.text(B(P[0] + 0.02, P[1] - 0.1), lb["pred"], size=tx["note"], color=c["truth"], ha="right", va="top")
    cv.text(B(N[0] + 0.1, N[1] + 0.02), lb["new"], size=tx["note"], color=c["jacobian"], ha="left", va="bottom")
    Q = 0.5 * (P + N)
    cv.text(B(Q[0] + 0.1, Q[1] - 0.04), lb["res"], size=tx["note"], color=tx["ink"], ha="left", va="center")


def sketch_leak(cv: Canvas, cfg: dict, box) -> None:
    """3: the estimate between the true Jacobian and the prior; updates pull it toward J, the leakage back toward
    J_0(t), which follows the measured temperature (both change as the band softens)."""
    sk, tx, c = cfg["sketches"]["leak"], cfg["text"], cfg["colors"]
    lb, ups, k = sk["labels"], sk["updates"], sk["rate"]
    B = Box(box, (-0.06, 1.42), (-0.25, 1.12))
    _axis(cv, B, (0, 0), (1.08, 0), c["axis"], lb["t"], tx["note"])
    _axis(cv, B, (0, 0), (0, 1.08), c["axis"])
    t = np.linspace(0.0, 1.0, 400)
    soft = 1.0 / (1.0 + np.exp(-(t - 0.5) / 0.09))               # the band softens
    J = 0.93 - 0.38 * soft                                        # the true Jacobian entry changes with it
    J0 = J - sk["mismatch"]                                       # the prior, with a mismatch
    corr, Jh, last = 0.0, [], None
    for ti in t:                                                  # correction: set by the updates, then it decays
        for u in ups:
            if last is not None and last < u <= ti:
                corr = 0.85 * (np.interp(u, t, J) - np.interp(u, t, J0))
        corr *= np.exp(-k * (ti - last)) if last is not None else 1.0
        last = ti
        Jh.append(np.interp(ti, t, J0) + corr)
    Jh = np.array(Jh)
    # the measured temperature, as a thin bar in the colours of the strip
    cold, hot = np.array(to_rgb(c["cold"])), np.array(to_rgb(c["hot"]))
    y0, y1 = sk["bar"]
    n = 40
    t0 = sk["bar_from"]                                           # the name of the bar sits before it
    for i in range(n):
        a, b = t0 + (1.0 - t0) * i / n, t0 + (1.0 - t0) * (i + 1) / n
        f = float(np.interp(0.5 * (a + b), t, soft))
        cv.ax.add_patch(Polygon(B.pts([(a, y0), (b + 0.002, y0), (b + 0.002, y1), (a, y1)]), closed=True,
                                fc=tuple(cold + (hot - cold) * f), ec="none", zorder=2))
    cv.text(B(0.5 * t0, 0.5 * (y0 + y1)), lb["T"], size=tx["note"], color=tx["ink"], ha="center", va="center")
    cv.ax.plot(*B(t, J), color=c["truth"], lw=0.7, zorder=3)
    cv.ax.plot(*B(t, J0), color=c["prior"], lw=0.7, dashes=(2.0, 1.2), zorder=3)
    cv.ax.plot(*B(t, Jh), color=c["jacobian"], lw=1.0, zorder=4)
    cv.text(B(1.02, J[-1]), lb["J"], size=tx["note"], color=c["truth"], ha="left", va="center")
    cv.text(B(1.02, J0[-1]), lb["J0"], size=tx["note"], color=c["prior"], ha="left", va="center")
    i = int(sk["Jhat_at"] * len(t))                               # the estimate starts at the prior
    cv.text(B(t[i], Jh[i] - 0.05), lb["Jhat"], size=tx["note"], color=c["jacobian"], ha="center", va="top")
    for u in ups:                                                 # the moving windows, on the time axis
        xu, yu = B(u, 0.0)
        cv.ax.plot([xu, xu], [yu - 0.5, yu + 0.5], color=tx["ink"], lw=0.6, zorder=5)
    cv.text(B(0.5 * (ups[0] + ups[1]), -0.06), lb["moving"], size=tx["note"], color=tx["muted"], ha="center",
            va="top")
    cv.text(B(ups[0] + 0.02, float(np.interp(ups[0], t, J)) + 0.07), lb["update"], size=tx["note"],
            color=c["jacobian"], ha="left", va="bottom")
    tl = sk["leak_at"]
    cv.text(B(tl, float(np.interp(tl, t, J0)) - 0.2), lb["leak"], size=tx["note"], color=tx["muted"], ha="center",
            va="top")


def sketches(cv: Canvas, cfg: dict) -> None:
    sk, tx, col = cfg["sketches"], cfg["text"], cfg["colors"]
    # White insets, divided structurally instead of enclosed in shaded cards.
    px, py, pw, ph = sk["panel"]
    top_y = py + ph
    flow_y = cfg["diagram"]["panel"][1]
    rule_y = 0.5 * (top_y + flow_y)
    cv.ax.plot([sk["x"], px + pw - sk["x"]], [rule_y, rule_y], color=tx["muted"], lw=0.4, zorder=1)
    x = sk["x"]
    for k, card in enumerate(sk["cards"]):
        y, w, h = sk["y"], card["w"], sk["h"]
        if k:
            sep_x = x - 0.5 * sk["gap"]
            cv.ax.plot([sep_x, sep_x], [y + 0.4, y + h - 0.4], color=tx["muted"], lw=0.4, zorder=1)
        _tag(cv, (x + 2.2, y + h - 2.25), card["tag"], tx["ink"], size=tx["tag"])
        cv.text((x + 4.0, y + h - 2.25), card["title"], size=tx["small"], color=tx["ink"], ha="left", va="center")
        area = (x + 1.0, y + 0.9, w - 2.0, h - 5.0)
        {"drift": sketch_drift, "secant": sketch_secant, "leak": sketch_leak}[card["key"]](cv, cfg, area)
        x += w + sk["gap"]


def main() -> None:
    cfg = config("fig6_estimation")
    style(cfg)
    latex(cfg)
    W, H = cfg["size_mm"]
    fig = plt.figure(figsize=(W * MM, H * MM))
    cv = Canvas(fig, (W, H))
    flow(cv, cfg)
    sketches(cv, cfg)
    save(fig, cfg)


if __name__ == "__main__":
    main()
