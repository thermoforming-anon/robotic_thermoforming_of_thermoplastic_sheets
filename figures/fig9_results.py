"""Fig. 5: (a) the five scenarios (objects, materials, targets): the formed sheet at the end of HOLD with the
target (ghost), and the error after release; (b) the ablations of the PETG fold. Settings in fig9_results.yaml.

    python fig9_results.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from common import config, metrics, save, simulation, style


def main() -> None:
    cfg = config("fig9_results")
    style(cfg)
    from thermoshape.render import Scene
    ft, col = cfg["font"], cfg["colors"]
    M = metrics(cfg)
    fig = plt.figure(figsize=cfg["size"])
    sc_cfg = cfg["scenarios"]
    x0, y0, w0, h0 = cfg["layout"]["scenarios"]
    n = len(sc_cfg["runs"])
    for k, (key, title) in enumerate(zip(sc_cfg["runs"], sc_cfg["titles"])):
        sim = simulation(cfg, key)
        frames = sim.frames
        hold = [f for f in frames if f["phase"] == "hold"] or frames
        fr = hold[-1] if sc_cfg["frame"] == "end_hold" else frames[-1]
        cam = sc_cfg["cameras"].get(key, sc_cfg["cameras"]["default"])
        sc = Scene(sim, size=tuple(sc_cfg["render_size"]), sheet_colors=cfg.get("sheet"))
        img = sc.render(fr, **cam)
        sc.close()
        H, W = img.shape[:2]
        c = sc_cfg["crop"]
        img = img[int(c[2] * H):int(c[3] * H), int(c[0] * W):int(c[1] * W)]
        H_in = cfg["size"][1]                                   # pads for the caption and the title, in inches
        pb, pt = cfg["layout"].get("pad_bottom", 0.21) / H_in, cfg["layout"].get("pad_top", 0.09) / H_in
        ax = fig.add_axes([x0 + k * w0 / n + 0.003, y0 + pb, w0 / n - 0.006, h0 - pb - pt])
        ax.imshow(img)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d1d5db")
            sp.set_linewidth(0.6)
        ax.set_title(title, fontsize=ft["small"], pad=2)
        r = M.get(key, {})
        ax.text(0.5, -0.02, sc_cfg["caption"].format(e=r.get("e_released_mm", np.nan), chi=r.get("chi_max", np.nan)),
                transform=ax.transAxes, ha="center", va="top", fontsize=ft["tiny"])
    labels = cfg["layout"].get("labels") or []
    if labels:
        fig.text(0.003, y0 + h0 - 0.01, labels[0], fontsize=ft["size"], weight="bold", va="top")
    # (b) ablations (in the paper, the ablations are a table: tables.py, `ablations: null` in the YAML)
    ab = cfg.get("ablations")
    if not ab:
        save(fig, cfg)
        return
    x0, y0, w0, h0 = cfg["layout"]["ablations"]
    nm, ws = len(ab["metrics"]), cfg["layout"]["wspace"]
    wa = w0 / (nm + (nm - 1) * ws)
    rows = [M.get(k, {}) for k in ab["runs"]]
    for r in rows:
        if r:
            r["peak_ratio"] = r["peak_moment_Nm"] / r["moment_limit_Nm"]
    xs = np.arange(len(rows))
    colors = [col["method"]] + [col["ablation"]] * (len(rows) - 1)
    for j, m in enumerate(ab["metrics"]):
        ax = fig.add_axes([x0 + j * wa * (1 + ws), y0, wa, h0])
        vals = np.array([r.get(m["key"], np.nan) if r else np.nan for r in rows], float)
        ax.bar(xs, np.maximum(vals, 1e-3) if m.get("log") else vals, color=colors, width=0.7)
        if m.get("log"):
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))   # 0.1, 1, 10 (not 10^-1)
            ax.yaxis.set_minor_formatter(FuncFormatter(                        # labelled minor ticks (YAML)
                lambda v, _, minor=tuple(m.get("minor", [])): f"{v:g}" if any(abs(v - x) < 1e-6 * x for x in minor) else ""))
        if "line" in m:
            ax.axhline(m["line"], color="#111827", lw=0.7)
        ax.set_xticks(xs, ab["labels"], rotation=55, ha="right", fontsize=ft["tiny"])
        ax.set_title(m["title"], fontsize=ft["small"], pad=2)
        ax.grid(axis="y", alpha=cfg["axes"]["grid_alpha"], lw=0.4)
        ax.tick_params(axis="x", length=0, pad=1)
    fig.text(0.003, y0 + h0 + 0.05, cfg["layout"]["labels"][1], fontsize=ft["size"], weight="bold", va="top")
    save(fig, cfg)


if __name__ == "__main__":
    main()
