"""Drawing primitives of the schematic figures (Figs. 1 and 2), on a canvas in millimetres.

The look follows the earlier figures of the authors: soft pastel panels without outlines, white cards
without outlines on them, thin dark connectors routed at right angles with small filled heads, numbered
outline markers, and colour only where it carries meaning (the quantities keep the colours of the plots).

    cv = Canvas(fig, (182, 84))              # figure-wide axes in mm, origin at the bottom left
    cv.panel((x, y, w, h), "#eef2f6")        # wash
    cv.card((x, y, w, h))                    # white card
    cv.arrow([(x0, y0), (x1, y0), (x1, y1)]) # orthogonal connector, head at the end
    cv.marker((x, y), 1)                     # numbered marker
    ax = cv.inset((x, y, w, h))              # axes placed in mm (maps, plots)
    cv.image(img, (x, y, w, h))              # image fitted in a box (aspect kept)
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MPath

INK = "#1f2328"        # text and connectors
MUTED = "#5f6670"      # secondary text


class Canvas:
    def __init__(self, fig, size_mm):
        self.fig = fig
        self.W, self.H = size_mm
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.W)
        ax.set_ylim(0, self.H)
        ax.axis("off")
        ax.set_zorder(0)
        self.ax = ax
        over = fig.add_axes([0, 0, 1, 1])                      # above the insets (markers on plots)
        over.set_xlim(0, self.W)
        over.set_ylim(0, self.H)
        over.axis("off")
        over.set_zorder(20)
        over.patch.set_alpha(0.0)
        self.over = over

    # ------------------------------------------------------------------ geometry
    def frac(self, box):
        x, y, w, h = box
        return [x / self.W, y / self.H, w / self.W, h / self.H]

    def inset(self, box, zorder: int = 3):
        ax = self.fig.add_axes(self.frac(box))
        ax.set_zorder(zorder)
        ax.patch.set_alpha(0.0)
        return ax

    # ------------------------------------------------------------------ shapes
    def panel(self, box, color: str, radius: float = 2.2, zorder: float = 0.1, **kw):
        x, y, w, h = box
        p = FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                           boxstyle=f"round,pad={radius},rounding_size={radius}", fc=color, ec="none",
                           zorder=zorder, **kw)
        self.ax.add_patch(p)
        return p

    def card(self, box, color: str = "white", radius: float = 1.6, edge: str | None = None, lw: float = 0.5,
             zorder: float = 0.5):
        x, y, w, h = box
        p = FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                           boxstyle=f"round,pad={radius},rounding_size={radius}", fc=color,
                           ec=edge or "none", lw=lw, zorder=zorder)
        self.ax.add_patch(p)
        return p

    def block(self, box, title: str, subtitle: str | None = None, size: float = 7.0, sub_size: float = 6.0,
              edge: str = "#2b2f36", lw: float = 0.6, fill: str = "white", radius: float = 0.8,
              sub_color: str = MUTED, zorder: float = 3):
        """Block of a control diagram: white, thin dark outline, a title
        and an optional grey line under it."""
        x, y, w, h = box
        self.ax.add_patch(FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius,
                                         boxstyle=f"round,pad={radius},rounding_size={radius}", fc=fill, ec=edge,
                                         lw=lw, zorder=zorder))
        if subtitle:
            self.ax.text(x + 0.5 * w, y + 0.5 * h + 0.5, title, fontsize=size, color=INK, ha="center",
                         va="bottom", zorder=zorder + 1)
            self.ax.text(x + 0.5 * w, y + 0.5 * h - 0.4, subtitle, fontsize=sub_size, color=sub_color,
                         ha="center", va="top", zorder=zorder + 1)
        else:
            self.ax.text(x + 0.5 * w, y + 0.5 * h, title, fontsize=size, color=INK, ha="center", va="center",
                         zorder=zorder + 1)

    def text(self, xy, s: str, size: float = 7.0, color: str = INK, ha: str = "left", va: str = "baseline",
             zorder: float = 6, **kw):
        return self.ax.text(xy[0], xy[1], s, fontsize=size, color=color, ha=ha, va=va, zorder=zorder, **kw)

    def arrow(self, pts, color: str = INK, lw: float = 0.6, head: bool = True, head_len: float = 1.25,
              head_w: float = 0.85, zorder: float = 4, tail_dot: bool = False, dashed: bool = False,
              halo: bool = False):
        """Polyline through `pts` (mm) with a filled triangular head at the last point; `halo` draws a thin
        white outline under it, for arrows that cross a render."""
        import matplotlib.patheffects as pe
        fx = [pe.withStroke(linewidth=lw + 1.4, foreground="white")] if halo else None
        P = np.asarray(pts, float)
        end = P[-1].copy()
        if head:
            d = P[-1] - P[-2]
            d /= np.linalg.norm(d)
            P[-1] = end - d * head_len * 0.9
        self.ax.plot(P[:, 0], P[:, 1], color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter",
                     zorder=zorder, ls=(0, (2.5, 1.5)) if dashed else "-", path_effects=fx)
        if head:
            n = np.array([-d[1], d[0]])
            tri = [end, end - d * head_len + n * head_w / 2, end - d * head_len - n * head_w / 2]
            self.ax.add_patch(Polygon(tri, closed=True, fc=color, ec="white" if halo else "none",
                                      lw=0.4 if halo else 0.0, zorder=zorder))
        if tail_dot:
            self.ax.add_patch(Circle(tuple(P[0]), 0.45, fc=color, ec="none", zorder=zorder))

    def junction(self, xy, r: float = 1.6, signs=("+", "-"), color: str = INK, lw: float = 0.6, size: float = 5.5,
                 positions=("left", "bottom")):
        """Summing junction with the sign of each input next to where it enters."""
        self.ax.add_patch(Circle(xy, r, fc="white", ec=color, lw=lw, zorder=5))
        # each sign outside the circle, beside the arrow that enters there
        off = {"left": (-r - 0.6, -0.95), "bottom": (0.95, -r - 0.6), "top": (0.95, r + 0.6), "right": (r + 0.6, -0.95)}
        for s, pos in zip(signs, positions):
            dx, dy = off[pos]
            self.ax.text(xy[0] + dx, xy[1] + dy, "$" + ("+" if s == "+" else "-") + "$", fontsize=size, ha="center",
                         va="center", color=color, zorder=6)

    def marker(self, xy, n, r: float = 1.45, size: float = 5.8, color: str = INK, zorder: float = 8, top: bool = False):
        ax = self.over if top else self.ax
        ax.add_patch(Circle(xy, r, fc="white", ec="#64748b", lw=0.8, zorder=zorder))
        ax.text(xy[0], xy[1] - 0.05, rf"\textbf{{{n}}}", fontsize=size, ha="center", va="center", color=color,
                zorder=zorder + 0.1)

    def image(self, img, box, align: str = "center", zorder: float = 2, clip_radius: float | None = None):
        """Image fitted inside a box (aspect kept); returns its extent [x0, x1, y0, y1] in mm."""
        x, y, w, h = box
        ih, iw = img.shape[:2]
        s = min(w / iw, h / ih)
        dw, dh = iw * s, ih * s
        x0 = {"center": x + 0.5 * (w - dw), "left": x, "right": x + w - dw}[align]
        y0 = y + 0.5 * (h - dh)
        ext = [x0, x0 + dw, y0, y0 + dh]
        im = self.ax.imshow(img, extent=ext, zorder=zorder, interpolation="lanczos")
        if clip_radius:
            clip = FancyBboxPatch((x0 + clip_radius, y0 + clip_radius), dw - 2 * clip_radius, dh - 2 * clip_radius,
                                  boxstyle=f"round,pad={clip_radius},rounding_size={clip_radius}",
                                  transform=self.ax.transData, fc="none", ec="none")
            im.set_clip_path(clip)
        self.ax.set_xlim(0, self.W)
        self.ax.set_ylim(0, self.H)
        return ext

    def leader(self, anchor, text_xy, color: str = INK, lw: float = 0.45, dot: float = 0.42, elbow: str | None = None):
        """Thin callout line from a text position to an anchor, with a small dot on the anchor."""
        pts = [text_xy, anchor]
        if elbow == "h":
            pts = [text_xy, (anchor[0], text_xy[1]), anchor]
        elif elbow == "v":
            pts = [text_xy, (text_xy[0], anchor[1]), anchor]
        P = np.asarray(pts, float)
        self.ax.plot(P[:, 0], P[:, 1], color=color, lw=lw, zorder=7, solid_capstyle="round")
        if dot:
            self.ax.add_patch(Circle(tuple(P[-1]), dot, fc=color, ec="white", lw=0.3, zorder=7.1))


def check(ax, xy, ok: bool, size: float = 8.0, colors=("#1a7f37", "#c2410c")):
    """A tick or a cross (drawn, so they do not depend on the font)."""
    x, y = xy
    s = size / 8.0
    if ok:
        P = np.array([[-0.9, 0.0], [-0.25, -0.65], [1.0, 0.85]]) * s + [x, y]
        ax.plot(P[:, 0], P[:, 1], color=colors[0], lw=1.2 * s, solid_capstyle="round", solid_joinstyle="round", zorder=9)
    else:
        for a, b in (([-0.7, -0.7], [0.7, 0.7]), ([-0.7, 0.7], [0.7, -0.7])):
            P = np.array([a, b]) * s + [x, y]
            ax.plot(P[:, 0], P[:, 1], color=colors[1], lw=1.2 * s, solid_capstyle="round", zorder=9)


def path_arrow(ax, pts, **kw):
    """Smooth (Bezier) connector through control points, for the few links that should not be orthogonal."""
    P = np.asarray(pts, float)
    codes = [MPath.MOVETO] + [MPath.CURVE4] * (len(P) - 1)
    ax.add_patch(FancyArrowPatch(path=MPath(P, codes), arrowstyle=kw.pop("arrowstyle", "-|>"),
                                 mutation_scale=kw.pop("mutation_scale", 5), **kw))
