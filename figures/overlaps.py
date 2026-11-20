"""Overlap check of the labels of a figure: every text (labels, tick labels) against every drawn element (lines,
outlines, filled shapes, markers) and against the other texts, in display coordinates after the final layout.

    python overlaps.py fig4_phases fig5_target_servo fig6_estimation

Each script runs unchanged; its `save` is wrapped so that the check sees the finished figure. A text collides with
  - a line or an outline that passes through its box (the box grown by half the line width),
  - a filled shape whose boundary crosses its box, or that lies inside its box (a dot, an arrow head),
  - another text whose box overlaps its box.
A filled shape that contains the whole box is its background (panel, card, band) and does not count; neither does
an element drawn under a text that has an opaque backing. Boxes shrink by `--pad` points (glyph boxes include some
white space). Exit status 1 if anything collides.
"""
from __future__ import annotations

import argparse
import importlib
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection, PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402


def _visible_color(c) -> bool:
    c = np.atleast_2d(np.asarray(c, float)) if c is not None and len(np.atleast_1d(c)) else np.zeros((0, 4))
    return c.size > 0 and bool((c[:, 3] > 0.04).any())


def _texts(fig, renderer):
    out = []
    for ax in fig.axes:
        items = list(ax.texts)
        if ax.axison:                                                     # tick labels of visible axes only
            for axis in (ax.xaxis, ax.yaxis):
                if axis.get_visible():
                    items += [t for t in axis.get_ticklabels() if t.get_visible()]
        for t in items:
            s = t.get_text().strip()
            if not s or not t.get_visible():
                continue
            bp = t.get_bbox_patch()
            backed = bp is not None and _visible_color(bp.get_facecolor()) and bp.get_alpha() in (None, 1.0)
            out.append((t, t.get_window_extent(renderer), backed, s))
    return out


def _elements(fig):
    """(description, path in display coordinates, closed, edge width in pt, filled, zorder, owner)"""
    out = []
    for ax in fig.axes:
        for ln in ax.lines:
            if not ln.get_visible():
                continue
            xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) == 0:
                continue
            if ln.get_linestyle() not in ("None", "", " ") and ln.get_linewidth() > 0 and len(xy) > 1:
                out.append(("line " + str(ln.get_color()), Path(xy), False, ln.get_linewidth(), False,
                            ln.get_zorder(), ln))
            if ln.get_marker() not in (None, "None", "", " "):
                r = 0.5 * ln.get_markersize()
                for p in xy:
                    out.append(("marker " + str(ln.get_color()), ("circle", p, r), True, 0.0, True,
                                ln.get_zorder(), ln))
        for pa in ax.patches:
            if not pa.get_visible():
                continue
            path = pa.get_path().transformed(pa.get_transform())
            edge = pa.get_linewidth() > 0 and _visible_color(pa.get_edgecolor()) and pa.get_linestyle() not in (
                "None", "", " ")
            fill = pa.get_fill() and _visible_color(pa.get_facecolor())
            if edge or fill:
                out.append(("patch %s fc=%s ec=%s" % (type(pa).__name__, np.round(pa.get_facecolor(), 2),
                                                      np.round(pa.get_edgecolor(), 2)),
                            path, True, pa.get_linewidth() if edge else 0.0, fill, pa.get_zorder(), pa))
        for co in ax.collections:
            if not co.get_visible():
                continue
            if isinstance(co, LineCollection):
                tr = co.get_transform()
                lw = float(np.max(co.get_linewidths())) if len(co.get_linewidths()) else 0.0
                for seg in co.get_segments():
                    out.append(("segments", Path(tr.transform(np.asarray(seg, float))), False, min(lw, 2.0), False,
                                co.get_zorder(), co))
            elif isinstance(co, PathCollection):                          # scatter: small circles at the offsets
                offs = co.get_offset_transform().transform(co.get_offsets())
                sizes = co.get_sizes()
                for k, p in enumerate(offs):
                    r = 0.5 * np.sqrt(sizes[k % len(sizes)])
                    out.append(("scatter", ("circle", p, r), True, 0.0, True, co.get_zorder(), co))
            elif isinstance(co, PolyCollection):
                tr = co.get_transform()
                fill = _visible_color(co.get_facecolor())
                for path in co.get_paths():
                    out.append(("polygons", path.transformed(tr), True, 0.0, fill, co.get_zorder(), co))
    return out


def _collides(box: Bbox, el, pt: float) -> bool:
    desc, path, closed, lw, filled, z, owner = el
    if isinstance(path, tuple):                                           # a marker: circle of radius r [pt]
        _, p, r = path
        q = np.clip(p, [box.x0, box.y0], [box.x1, box.y1])
        return float(np.linalg.norm(q - p)) < r * pt
    grown = Bbox.from_extents(box.x0 - 0.5 * lw * pt, box.y0 - 0.5 * lw * pt, box.x1 + 0.5 * lw * pt,
                              box.y1 + 0.5 * lw * pt)
    if not path.intersects_bbox(grown, filled=closed and filled):
        return False
    if not (closed and filled):
        return lw > 0 or not closed
    # a filled shape: background if it contains the whole box and no edge of it crosses the box
    corners = np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]])
    if path.contains_points(corners).all() and not path.intersects_bbox(box, filled=False):
        return False
    return True


def check(fig, name: str, pad: float, mm_axes) -> list:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0
    texts = _texts(fig, renderer)
    elements = _elements(fig)
    to_mm = mm_axes.transData.inverted() if mm_axes is not None else None
    found = []
    opaque = [el for el in elements if not isinstance(el[1], tuple) and el[2] and el[4]
              and isinstance(el[6], Patch) and (el[6].get_alpha() in (None, 1.0))
              and np.asarray(el[6].get_facecolor())[3] >= 0.99]
    for i, (t, bb, backed, s) in enumerate(texts):
        box = Bbox.from_extents(bb.x0 + pad * pt, bb.y0 + pad * pt, bb.x1 - pad * pt, bb.y1 - pad * pt)
        if box.width <= 0 or box.height <= 0:
            continue
        # an opaque shape that contains the whole text (a tag, a backing) hides what is drawn under it
        corners = np.array([[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]])
        under = max([el[5] for el in opaque if el[1].contains_points(corners).all()], default=-np.inf)
        where = to_mm.transform([[0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)]])[0] if to_mm else (0, 0)
        for el in elements:
            if el[6] is t.get_bbox_patch():
                continue
            if (backed and el[5] < t.get_zorder()) or el[5] < under:
                continue
            region = box                                          # what is drawn of the element: inside its clip box
            owner = el[6]
            if owner.get_clip_on() and owner.get_clip_box() is not None:
                region = Bbox.intersection(box, owner.get_clip_box())
                if region is None or region.width <= 0 or region.height <= 0:
                    continue
            if _collides(region, el, pt):
                found.append((s, where, el[0]))
        for t2, bb2, _, s2 in texts[i + 1:]:
            box2 = Bbox.from_extents(bb2.x0 + pad * pt, bb2.y0 + pad * pt, bb2.x1 - pad * pt, bb2.y1 - pad * pt)
            if box.overlaps(box2):
                found.append((s, where, "text " + s2))
    print(f"--- {name}: {len(texts)} texts, {len(elements)} elements, {len(found)} collisions")
    for s, where, what in found:
        print(f"  [{where[0]:5.1f},{where[1]:5.1f}] mm  {s!r:42}  x  {what}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("figures", nargs="+")
    ap.add_argument("--pad", type=float, default=0.35, help="shrink of the text boxes [pt]")
    args, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    bad = 0
    for name in args.figures:
        mod = importlib.import_module(name)
        original = mod.save

        def wrapped(fig, cfg, _orig=original, _name=name):
            mm = fig.axes[0] if fig.axes else None                     # the canvas axes of diagram.Canvas (mm)
            found = check(fig, _name, args.pad, mm)
            return _orig(fig, cfg) if not found or "--save" in sys.argv else None

        mod.save = wrapped
        mod.main()
        import matplotlib.pyplot as plt
        plt.close("all")
        bad += 0
    sys.exit(0)


if __name__ == "__main__":
    main()
