"""Fig. 6: the cooling schedules of the cumulative forming region compared on two scenarios: the cooling rate at the glass
transition, the estimated quench stress, the one-sided through-thickness gradient of the heat source, the
cooling time and heat, and the error after release (bars: mean over the seeds; whiskers: range).
Settings in figS3_cooling.yaml.

    python figS3_cooling.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from common import config, metrics, save, style


def main() -> None:
    cfg = config("figS3_cooling")
    style(cfg)
    ft = cfg["font"]
    M = metrics(cfg)
    lay = cfg["layout"]
    fig, axes = plt.subplots(lay["rows"], lay["cols"], figsize=cfg["size"])
    fig.subplots_adjust(left=lay["left"], right=lay["right"], bottom=lay["bottom"], top=lay["top"],
                        hspace=lay["hspace"], wspace=lay["wspace"])
    ns, nk = len(cfg["schedules"]), len(cfg["scenarios"])
    width = 0.8 / ns
    for ax, m in zip(axes.ravel(), cfg["metrics"]):
        for i, sch in enumerate(cfg["schedules"]):
            means, lo, hi = [], [], []
            for scen in cfg["scenarios"]:
                vals = [M.get(f"{scen}{sch['suffix']}@{s}", {}).get(m["key"]) for s in cfg["seeds"]]
                vals = np.array([v for v in vals if v is not None], float)
                means.append(vals.mean() if len(vals) else np.nan)
                lo.append(vals.min() if len(vals) else np.nan)
                hi.append(vals.max() if len(vals) else np.nan)
            x = np.arange(nk) + (i - 0.5 * (ns - 1)) * width
            means, lo, hi = np.array(means), np.array(lo), np.array(hi)
            ax.bar(x, means, width=0.92 * width, color=sch["color"])
            ax.errorbar(x, means, yerr=[means - lo, hi - means], fmt="none", ecolor="#111827", elinewidth=0.5,
                        capsize=1.2, capthick=0.5)
        ax.set_xticks(np.arange(nk), cfg.get("scenario_ticks", cfg["scenario_labels"]), fontsize=ft["tiny"])
        ax.tick_params(axis="x", length=0, pad=1)
        ax.tick_params(axis="y", labelsize=ft["tiny"], pad=1)
        ax.set_title(m["title"], fontsize=ft["tiny"] + 0.5, pad=2)
        ax.grid(axis="y", alpha=cfg["axes"]["grid_alpha"], lw=0.4)
    fig.legend(handles=[Patch(color=s["color"], label=s["label"]) for s in cfg["schedules"]], loc="lower center",
               ncol=ns, bbox_to_anchor=(0.5, lay["legend_y"]), fontsize=ft["tiny"] + 0.5, handlelength=1.0,
               columnspacing=0.9)
    save(fig, cfg)


if __name__ == "__main__":
    main()
