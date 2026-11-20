"""Videos and the summary figure of a finished run.

    Dashboard(sim).image(frame, view, speed)   one 1920 x 1080 frame:
        left    the simulated cell in 3D (pyvista): UR10s, grippers, heat gun and jet, the sheet coloured
                by temperature with the outline of Omega_ROI, the target (ghost), the features; joint rates
                of the three arms and a readout of the heat gun as overlays
        right   what the thermal camera measures (LWIR, ironbow, spot and maximum readouts), EHCC on the
                material domain (T, Omega_ROI, focal point and its path), and five compact time histories:
                shape error, temperatures and window, gripper twists, gripper loads against their limits
                with the activity of the barriers, and the heat-input authority zeta (`gate`), the
                nozzle-to-surface distance d, and the process-window area fraction xi (`readiness`)
        header  scenario, phase timeline (FORM, HOLD, COOL, RELEASED) with a cursor, time, playback speed
    make_video(sim, path)    MP4 (and a GIF preview): a time-lapse whose speed depends on the phase, an
                             establishing shot of the whole cell, then a slow orbit around the sheet
    summary_figure(sim, path)
"""
from __future__ import annotations

import os

import imageio.v2 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from .render import IRONBOW, PALETTE, Scene, ThermalCamera, thermal_rgb  # noqa: E402

PHASES = ("form", "hold", "cool", "released")
PHASE_LABEL = {0: "FORM", 1: "HOLD", 2: "COOL", 3: "RELEASED"}
PHASE_TEXT = {0: "FORM  ·  heat where it bends, servo the shape",
              1: "HOLD  ·  steady state at the reference",
              2: "COOL  ·  regulated cooling under constraint",
              3: "RELEASED  ·  the part keeps its shape"}
PHASE_COLORS = {0: "#fde7c4", 1: "#dcefd9", 2: "#d9e8fb", 3: "#e7e9ed"}
PHASE_STRONG = {0: "#e8912d", 1: "#3f9a4a", 2: "#3b78c4", 3: "#6b7280"}
SPEED = {"form": 4, "hold": 16, "cool": 24, "released": 16}       # playback speed (x real time) per phase
PIP_VIEW = dict(azimuth=-25.0, elevation=22.0, distance=3.0, target_offset=(0.0, 0.10, 0.25), view_angle=34.0)
C_E, C_P = "#1f4e8c", "#7c3aed"
C_G1, C_G2 = "#0f766e", "#c2410c"
C_T, C_WIN, C_GATE, C_READY, C_STAND = "#b91c1c", "#fde68a", "#15803d", "#9333ea", "#64748b"


def style() -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
                         "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#4b5563", "xtick.color": "#374151", "ytick.color": "#374151"})


def phase_spans(ax, t, phase) -> None:
    edges = np.r_[0, np.flatnonzero(np.diff(phase)) + 1, len(t)]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=PHASE_COLORS[int(phase[a])], lw=0, zorder=0)


def _smooth(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class Dashboard:
    def __init__(self, sim, dpi: int = 120):
        style()
        self.sim, self.L = sim, sim.logs()
        L, mat, s, h = self.L, sim.mat, sim.s, sim.heater
        self.scene = Scene(sim, size=(1150, 1000))
        self.thermal = ThermalCamera(sim, self.scene.camera_pose, size=(320, 240), view_angle=20.0)
        self.T_disp = (sim.cfg.T_amb - 3.0, mat.T_hi + 15.0)
        fig = plt.figure(figsize=(16, 9), dpi=dpi)
        fig.patch.set_facecolor("white")
        self.fig = fig
        t = L["t"]
        self.t = t
        ph = L["phase"].astype(int)
        self.phase = ph
        # ---------------------------------------------------------------- header
        fig.text(0.010, 0.968, s.title, fontsize=17, weight="bold", va="center", color="#111827")
        fig.text(0.010, 0.934, f"{mat.label}, {1e3 * s.thickness:.0f} mm  ·  window {mat.T_lo:.0f}–{mat.T_hi:.0f} °C "
                 f"($T_g$ {mat.T_g:.0f} °C)  ·  moment limit {s.m_max:.2f} N m  ·  EHCC + uncalibrated "
                 f"shape servoing with load limits", fontsize=10, va="center", color="#374151")
        ax_tl = fig.add_axes([0.635, 0.935, 0.355, 0.040])
        ax_tl.set_xlim(0, t[-1])
        ax_tl.set_ylim(0, 1)
        ax_tl.axis("off")
        edges = np.r_[0, np.flatnonzero(np.diff(ph)) + 1, len(t)]
        for a, b in zip(edges[:-1], edges[1:]):
            k = int(ph[a])
            t0, t1 = t[a], t[min(b, len(t) - 1)]
            ax_tl.add_patch(Rectangle((t0, 0.15), t1 - t0, 0.7, color=PHASE_COLORS[k], lw=0))
            ax_tl.add_patch(Rectangle((t0, 0.15), t1 - t0, 0.7, fill=False, ec=PHASE_STRONG[k], lw=0.8))
            if t1 - t0 > 0.06 * t[-1]:
                ax_tl.text(0.5 * (t0 + t1), 0.5, PHASE_LABEL[k], ha="center", va="center", fontsize=8,
                           color=PHASE_STRONG[k], weight="bold")
        self.tl_cursor, = ax_tl.plot([0, 0], [0.0, 1.0], color="#111827", lw=2.0)
        self.badge = fig.text(0.598, 0.968, "", fontsize=12, ha="right", va="center", weight="bold",
                              bbox=dict(boxstyle="round,pad=0.35", fc=PHASE_COLORS[0], ec="none"))
        self.clock = fig.text(0.990, 0.912, "", fontsize=9.5, ha="right", va="center", color="#111827",
                              family="monospace")
        # ---------------------------------------------------------------- 3D view and its overlays
        self.ax3d = fig.add_axes([0.0, 0.0, 0.605, 0.915])
        self.ax3d.axis("off")
        self.im3d = self.ax3d.imshow(np.zeros((1000, 1150, 3), np.uint8), aspect="auto")
        cax = fig.add_axes([0.578, 0.43, 0.008, 0.30])
        cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(*self.scene.T_range), cmap=self.scene.cmap), cax=cax)
        cb.set_label("sheet T [°C]", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.ax.axhspan(mat.T_lo, mat.T_hi, xmin=-1.2, xmax=0.0, color=C_WIN, clip_on=False)
        cb.ax.text(-1.6, 0.5 * (mat.T_lo + mat.T_hi), "window", rotation=90, ha="center", va="center", fontsize=7,
                   color="#92400e")
        fig.legend(handles=[Patch(color=PALETTE["target"], alpha=0.35, label="target $\\mathbf{Y}$ (ghost)"),
                            Patch(color=PALETTE["roi"], label="outline of $\\Omega_{\\mathrm{ROI}}$"),
                            Patch(color="#9ca3af", label="features (white), their targets (blue)")],
                   loc="upper left", bbox_to_anchor=(0.006, 0.655), frameon=True, fontsize=7.5, framealpha=0.85,
                   edgecolor="none")
        self.ax_pip = fig.add_axes([0.008, 0.668, 0.185, 0.240])
        self.ax_pip.set_xticks([]), self.ax_pip.set_yticks([])
        for sp in self.ax_pip.spines.values():
            sp.set_visible(True)
            sp.set_color("#6b7280")
            sp.set_linewidth(0.8)
        self.im_pip = self.ax_pip.imshow(np.zeros((300, 360, 3), np.uint8), aspect="auto")
        self.ax_pip.text(0.03, 0.95, "the cell", transform=self.ax_pip.transAxes, fontsize=8, va="top",
                         bbox=dict(boxstyle="round,pad=0.2", fc=(1, 1, 1, 0.8), ec="none"))
        # joint rates of the three arms (live bars)
        self.ax_q = fig.add_axes([0.022, 0.050, 0.205, 0.105])
        self.ax_q.patch.set_alpha(0.0)
        self.ax_q.set_zorder(2)
        fig.patches.append(Rectangle((0.008, 0.008), 0.232, 0.178, transform=fig.transFigure, fc=(1, 1, 1, 0.82),
                                     ec="none", zorder=0.5))
        qd = np.abs(L["qdot"]) if len(L["qdot"]) else np.zeros((1, 3, 6))
        self.q_scale = [max(np.rad2deg(np.percentile(qd[:, a].max(axis=1), 99.5)), 0.5) for a in range(3)]
        x = np.arange(18) + np.repeat([0, 1, 2], 6)
        self.q_bars = self.ax_q.bar(x, np.zeros(18), color=[C_G1] * 6 + [C_G2] * 6 + [PALETTE["gun"]] * 6, width=0.75)
        self.ax_q.axhline(0, color="#374151", lw=0.6)
        self.ax_q.set_ylim(-1.05, 1.05)
        self.ax_q.set_xticks([2.5, 9.5, 16.5], [f"gripper arm 1\n±{self.q_scale[0]:.1f} °/s",
                                                  f"gripper arm 2\n±{self.q_scale[1]:.1f} °/s",
                                                  f"heat-gun arm\n±{self.q_scale[2]:.0f} °/s"], fontsize=7)
        self.ax_q.set_yticks([])
        self.ax_q.set_title("robot actions: joint rates $\\dot{\\mathbf{q}}$ (J1–J6, live)", fontsize=8, pad=3)
        for sp in self.ax_q.spines.values():
            sp.set_visible(False)
        self.gun_text = fig.text(0.598, 0.045, "", fontsize=8.5, ha="right", va="bottom", family="monospace",
                                 bbox=dict(boxstyle="round,pad=0.4", fc=(1, 1, 1, 0.85), ec="none"))
        # ---------------------------------------------------------------- thermal camera
        self.ax_th = fig.add_axes([0.632, 0.655, 0.180, 0.255])
        self.ax_th.set_xticks([]), self.ax_th.set_yticks([])
        self.im_th = self.ax_th.imshow(np.zeros((240, 320, 3), np.uint8), aspect="auto", interpolation="nearest")
        self.ax_th.set_title("thermal camera (LWIR, what EHCC measures)", fontsize=8.5, pad=3)
        cth = fig.add_axes([0.814, 0.655, 0.006, 0.255])
        cbt = fig.colorbar(plt.cm.ScalarMappable(Normalize(*self.T_disp), cmap=IRONBOW), cax=cth)
        cbt.ax.tick_params(labelsize=6.5, length=2)
        self.th_spot = self.ax_th.text(4, 232, "", color="white", fontsize=7.5, family="monospace", va="bottom")
        self.th_max = self.ax_th.text(4, 8, "", color="white", fontsize=7.5, family="monospace", va="top")
        self.ax_th.plot([150, 170], [120, 120], color="white", lw=0.8)
        self.ax_th.plot([160, 160], [110, 130], color="white", lw=0.8)
        self.th_marker, = self.ax_th.plot([], [], marker="v", ms=6, mfc="none", mec="#00e5ff", mew=1.4, ls="none")
        self.ax_th.set_xlim(-0.5, 319.5)
        self.ax_th.set_ylim(239.5, -0.5)
        # ---------------------------------------------------------------- EHCC on the material domain
        mesh = sim.mesh
        self.ax_map = fig.add_axes([0.855, 0.655, 0.138, 0.255])
        X = mesh.X - mesh.X.min(axis=0)
        self.Xm = 100.0 * X
        self.tri = self.ax_map.tripcolor(self.Xm[:, 0], self.Xm[:, 1], mesh.F, sim.plant.T, shading="gouraud",
                                         cmap=self.scene.cmap, vmin=self.scene.T_range[0], vmax=self.scene.T_range[1])
        self.ax_map.set_aspect("equal")
        self.ax_map.set_title("EHCC on $\\Omega$: $T$, $\\partial\\Omega_{\\mathrm{ROI}}$, $\\mathbf{p}$", fontsize=8.5, pad=3)
        self.ax_map.set_xticks([]), self.ax_map.set_yticks([])
        for sp in self.ax_map.spines.values():
            sp.set_visible(True)
            sp.set_color("#9ca3af")
        self.roi_artists = []
        self.trail, = self.ax_map.plot([], [], color="#0ea5e9", lw=0.8, alpha=0.9)
        self.dot, = self.ax_map.plot([], [], "o", ms=5, mfc=PALETTE["focal"], mec="white", mew=0.8)
        # ---------------------------------------------------------------- time histories
        rows = [("shape error\n[mm]", 0.522), ("temperature\n[°C]", 0.405), ("gripper twist\n[mm/s], [°/s]", 0.288),
                ("load /\nlimit", 0.171), ("heat input,\ngain schedule", 0.054)]
        self.axes = []
        for label, y0 in rows:
            ax = fig.add_axes([0.678, y0, 0.292, 0.095])
            phase_spans(ax, t, ph)
            ax.set_xlim(0, t[-1])
            ax.set_ylabel(label, fontsize=8, labelpad=2)
            ax.grid(alpha=0.25, lw=0.5)
            self.axes.append(ax)
        a_e, a_T, a_u, a_w, a_g = self.axes
        a_g.set_xlabel("time [s]", fontsize=8)
        for a in self.axes[:-1]:
            a.set_xticklabels([])
        # shape error (log scale: the steady state is visible)
        held = ph < 3
        e = np.where(held, 1e3 * L["e_feat"], np.nan)
        ep = 1e3 * L["e_proc"]
        self.e, self.ep = e, ep
        a_e.set_yscale("log")
        a_e.set_ylim(max(0.08, 0.6 * np.nanmin(np.r_[e, ep])), 1.6 * np.nanmax(np.r_[e, ep]))
        a_e.axhline(1e3 * s.tol, color="#6b7280", lw=0.7, ls="--")
        a_e.text(1.0, 1e3 * s.tol, " tol", fontsize=6.5, color="#6b7280", va="center", transform=a_e.get_yaxis_transform())
        self.l_e, = a_e.plot([], [], color=C_E, lw=1.3, label="features $\\|\\mathbf{e}_s\\|$ (RMS)")
        self.l_p, = a_e.plot([], [], color=C_P, lw=1.0, label="Procrustes $d_{\\mathcal{P}}/\\sqrt{M}$")
        a_e.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=2, frameon=False, fontsize=7, borderaxespad=0.0)
        # temperatures
        a_T.axhspan(mat.T_lo, mat.T_hi, color=C_WIN, alpha=0.65, lw=0)
        a_T.axhline(mat.T_g, color="#6b7280", lw=0.7, ls=":")
        a_T.text(1.0, mat.T_g, " $T_g$", fontsize=6.5, color="#6b7280", va="center", transform=a_T.get_yaxis_transform())
        a_T.set_ylim(sim.cfg.T_amb - 3, max(mat.T_hi + 8, np.nanmax(L["T_max"]) + 4))
        self.l_Ts, = a_T.plot([], [], color="#111827", lw=0.9, ls="--", label="target $T^\\star$ (core)")
        self.l_Tc, = a_T.plot([], [], color=C_T, lw=1.4, label="core (mean, min–max)")
        self.l_Tm, = a_T.plot([], [], color=C_T, lw=0.6, alpha=0.6, label="sheet max")
        self.band_T = None
        a_T.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=3, frameon=False, fontsize=7, borderaxespad=0.0)
        # gripper twists
        u = L["u"] if len(L["u"]) else np.zeros((len(t), 12))
        self.v1, self.v2 = 1e3 * np.linalg.norm(u[:, 0:3], axis=1), 1e3 * np.linalg.norm(u[:, 6:9], axis=1)
        self.w1, self.w2 = np.rad2deg(np.linalg.norm(u[:, 3:6], axis=1)), np.rad2deg(np.linalg.norm(u[:, 9:12], axis=1))
        top = max(1.0, 1.1 * np.percentile(np.r_[self.v1, self.v2, self.w1, self.w2], 99.7))
        a_u.set_ylim(0, top)
        self.l_v1, = a_u.plot([], [], color=C_G1, lw=1.0, label="$\\|\\mathbf{v}_1\\|$")
        self.l_v2, = a_u.plot([], [], color=C_G2, lw=1.0, label="$\\|\\mathbf{v}_2\\|$")
        self.l_w1, = a_u.plot([], [], color=C_G1, lw=0.8, ls=(0, (2, 1.2)), label="$\\|\\boldsymbol{\\omega}_1\\|$")
        self.l_w2, = a_u.plot([], [], color=C_G2, lw=0.8, ls=(0, (2, 1.2)), label="$\\|\\boldsymbol{\\omega}_2\\|$")
        a_u.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=4, frameon=False, fontsize=7, borderaxespad=0.0)
        # wrenches and barriers
        bar = sim.cfg.servo.barrier
        a_w.axhline(1.0, color="#111827", lw=0.9)
        a_w.axhline(1.0 - bar.eps, color="#111827", lw=0.6, ls=":")
        a_w.text(1.0, 1.0 - bar.eps, " $1-\\varepsilon_h$", fontsize=6.5, va="center", transform=a_w.get_yaxis_transform())
        wmax = float(np.max([L["m1"].max() / s.m_max, L["m2"].max() / s.m_max, L["f1"].max() / s.f_max, L["f2"].max() / s.f_max]))
        a_w.set_ylim(-0.12, max(1.25, 1.05 * wmax))
        self.l_m1, = a_w.plot([], [], color=C_G1, lw=1.2, label="$\\|\\mathbf{m}_1\\|/\\bar m$")
        self.l_m2, = a_w.plot([], [], color=C_G2, lw=1.2, label="$\\|\\mathbf{m}_2\\|/\\bar m$")
        self.l_f1, = a_w.plot([], [], color=C_G1, lw=0.8, ls=(0, (2, 1.2)), label="$\\|\\mathbf{f}_1\\|/\\bar f$")
        self.l_f2, = a_w.plot([], [], color=C_G2, lw=0.8, ls=(0, (2, 1.2)), label="$\\|\\mathbf{f}_2\\|/\\bar f$")
        self.cbf = (L["n_active"] > 0).astype(float) if "n_active" in L else np.zeros(len(t))
        self.cbf_art = None
        a_w.legend(handles=[self.l_m1, self.l_m2, self.l_f1, self.l_f2, Patch(color="#ef4444", alpha=0.6, label="CBF active")],
                   loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=5, frameon=False, fontsize=7, columnspacing=0.8,
                   handlelength=1.4, borderaxespad=0.0)
        # EHCC
        a_g.set_ylim(-0.03, 1.08)
        self.l_g, = a_g.plot([], [], color=C_GATE, lw=1.2, label="authority $\\zeta$")
        self.l_d, = a_g.plot([], [], color=C_STAND, lw=0.6, alpha=0.8, label="nozzle distance $(d-d_{\\min})/\\Delta d$")
        self.l_r, = a_g.plot([], [], color=C_READY, lw=1.0, label="window fraction $\\xi$")
        a_g.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=3, frameon=False, fontsize=7, borderaxespad=0.0)
        self.cursors = [ax.axvline(0, color="#111827", lw=0.6, alpha=0.6) for ax in self.axes]
        self.dn = (L["d"] - h.d_min) / (h.d_max - h.d_min)

    # ------------------------------------------------------------------ one frame
    def _thermal(self, fr: dict) -> None:
        sim = self.sim
        Timg = self.thermal.image(fr)
        self.im_th.set_data(thermal_rgb(Timg, *self.T_disp))
        H, W = Timg.shape
        self.th_spot.set_text(f"Sp1 {Timg[H // 2 - 2:H // 2 + 3, W // 2 - 2:W // 2 + 3].mean():6.1f} °C")
        uv = self.thermal.project(fr["x"])
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if ok.any():
            ij = np.clip(np.round(uv[ok]).astype(int), 0, [W - 1, H - 1])
            vals = Timg[ij[:, 1], ij[:, 0]]
            k = int(np.argmax(vals))
            self.th_marker.set_data([ij[k, 0]], [ij[k, 1] - 6])
            self.th_max.set_text(f"sheet max {vals[k]:6.1f} °C   ε 0.92   {sim.cfg.T_amb:.0f} °C amb.")

    def image(self, fr: dict, view: dict, speed: int | None = None) -> np.ndarray:
        sim, L = self.sim, self.L
        self.im3d.set_data(self.scene.render(fr, **view))
        self._n = getattr(self, "_n", -1) + 1
        if self._n % 3 == 0:                                  # the overview changes slowly: every third frame
            self.im_pip.set_data(self.scene.render(fr, **PIP_VIEW)[::2, ::2])
        self._thermal(fr)
        self.tri.set_array(fr["T"])
        for a in self.roi_artists:
            a.remove()
        self.roi_artists = []
        roi = np.asarray(fr["roi"], float)
        if 0.0 < roi.sum() < len(roi):
            cs = self.ax_map.tricontour(self.Xm[:, 0], self.Xm[:, 1], sim.mesh.F, roi, levels=[0.5],
                                        colors=PALETTE["roi"], linewidths=1.2, linestyles=[(0, (1.5, 1.2))])
            self.roi_artists.append(cs)
        i = int(np.searchsorted(self.t, fr["t"], side="right"))
        i = max(1, min(i, len(self.t)))
        t = self.t[:i]
        lo = sim.mesh.X.min(axis=0)
        j0 = max(0, i - int(15.0 / sim.cfg.dt))
        self.trail.set_data(100 * (L["px"][j0:i] - lo[0]), 100 * (L["py"][j0:i] - lo[1]))
        self.dot.set_data([100 * (fr["p"][0] - lo[0])], [100 * (fr["p"][1] - lo[1])])
        on = bool(fr["gun_on"])
        self.dot.set_alpha(1.0 if on else 0.25)
        self.trail.set_alpha(0.9 if on else 0.2)
        # time histories
        self.l_e.set_data(t, self.e[:i])
        self.l_p.set_data(t, self.ep[:i])
        self.l_Ts.set_data(t, L["T_core_star"][:i])
        self.l_Tc.set_data(t, L["T_core"][:i])
        self.l_Tm.set_data(t, L["T_max"][:i])
        if self.band_T is not None:
            self.band_T.remove()
        self.band_T = self.axes[1].fill_between(t, L["T_core_min"][:i], L["T_core_max"][:i], color=C_T, alpha=0.15, lw=0)
        self.l_v1.set_data(t, self.v1[:i])
        self.l_v2.set_data(t, self.v2[:i])
        self.l_w1.set_data(t, self.w1[:i])
        self.l_w2.set_data(t, self.w2[:i])
        s = sim.s
        self.l_m1.set_data(t, L["m1"][:i] / s.m_max)
        self.l_m2.set_data(t, L["m2"][:i] / s.m_max)
        self.l_f1.set_data(t, L["f1"][:i] / s.f_max)
        self.l_f2.set_data(t, L["f2"][:i] / s.f_max)
        if self.cbf_art is not None:
            self.cbf_art.remove()
        self.cbf_art = self.axes[3].fill_between(t, -0.11, -0.02, where=self.cbf[:i] > 0, color="#ef4444", alpha=0.6, lw=0,
                                                 step="mid")
        self.l_g.set_data(t, L["gate"][:i])
        self.l_d.set_data(t, self.dn[:i])
        self.l_r.set_data(t, L["readiness"][:i])
        for c in self.cursors:
            c.set_xdata([fr["t"], fr["t"]])
        self.tl_cursor.set_xdata([fr["t"], fr["t"]])
        ph = PHASES.index(fr["phase"])
        self.badge.set_text(PHASE_TEXT[ph])
        self.badge.get_bbox_patch().set_facecolor(PHASE_COLORS[ph])
        self.clock.set_text(f"t = {fr['t']:6.1f} s" + (f"  ·  ×{speed} real time" if speed else ""))
        # joint rates and the heat gun
        k = min(i - 1, len(L["qdot"]) - 1)
        if k >= 0:
            qd = np.rad2deg(L["qdot"][k])
            for a in range(3):
                for j in range(6):
                    self.q_bars[6 * a + j].set_height(float(np.clip(qd[a, j] / self.q_scale[a], -1.0, 1.0)))
        h = sim.heater
        self.gun_text.set_text(f"heat gun   {'ON ' if on else 'off'}\ndistance d  {1e3 * fr['d']:5.0f} mm\n"
                               f"authority ζ {L['gate'][k]:5.2f}\npower      {L['power'][k]:5.0f} W")
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self) -> None:
        self.scene.close()
        self.thermal.close()
        plt.close(self.fig)


# ----------------------------------------------------------------------------- the video
def _schedule(sim, fps: int):
    """Stored frames shown in the video: every frame while forming, sparser in the long phases (and twice as fast
    while forming when the target is never reached, as in the ablations without heat)."""
    speed = dict(SPEED)
    if getattr(sim, "t_reached", None) is None:
        speed["form"] = 2 * SPEED["form"]
    out, last = [], {}
    for k, fr in enumerate(sim.frames):
        ph = fr["phase"]
        step = speed[ph] / fps                               # seconds of simulation per video frame
        if ph not in last or fr["t"] - last[ph] >= step - 1e-6:
            out.append((k, speed[ph]))
            last[ph] = fr["t"]
    return out


def _camera(v: int, n: int, fps: int, phase: str) -> dict:
    """Establishing shot of the whole cell, a dolly to the sheet, then a slow orbit around it."""
    wide = dict(PIP_VIEW)
    close = dict(azimuth=15.0, elevation=55.0, distance=0.85, target_offset=(0.0, 0.0, 0.0), view_angle=30.0)
    t = v / fps
    a = _smooth((t - 1.0) / 3.0)
    orbit = 8.0 * np.sin(2.0 * np.pi * max(t - 4.0, 0.0) / 40.0)
    view = {}
    for key in wide:
        w, c = np.asarray(wide[key], float), np.asarray(close[key], float)
        val = (1.0 - a) * w + a * c
        view[key] = tuple(val) if np.ndim(val) else float(val)
    view["azimuth"] = float(view["azimuth"]) + a * orbit
    if phase == "released":
        view["distance"] = float(view["distance"]) + 0.08
    return view


def make_video(sim, path: str, fps: int = 20, gif: bool = True, progress: bool = True) -> str:
    """MP4 time-lapse of the stored frames (the playback speed depends on the phase) and a GIF preview."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    dash = Dashboard(sim)
    plan = _schedule(sim, fps)
    n = len(plan)
    writer = iio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8, ffmpeg_log_level="error",
                            output_params=["-pix_fmt", "yuv420p"])
    preview = []
    img = None
    for v, (k, speed) in enumerate(plan):
        fr = sim.frames[k]
        img = dash.image(fr, _camera(v, n, fps, fr["phase"]), speed)
        writer.append_data(img)
        if v == 0:                                          # hold the establishing shot
            for _ in range(int(1.0 * fps)):
                writer.append_data(img)
        if gif and v % 4 == 0:
            preview.append(img[::3, ::3])
        if progress and v % 100 == 0:
            print(f"    frame {v}/{n}", flush=True)
    for _ in range(int(1.5 * fps)):                         # hold the last frame
        writer.append_data(img)
    writer.close()
    if gif and preview:
        iio.mimsave(os.path.splitext(path)[0] + ".gif", preview, duration=4.0 / fps, loop=0)
    dash.close()
    return path


# ----------------------------------------------------------------------------- summary figure
def _snapshot_frames(sim) -> list:
    by = {ph: [f for f in sim.frames if f["phase"] == ph] for ph in PHASES}
    form = by["form"] or sim.frames[:1]
    pick = [sim.frames[0], form[len(form) // 2], (by["hold"] or form)[-1], (by["cool"] or form)[-1], sim.frames[-1]]
    return pick


def summary_figure(sim, path: str) -> str:
    """Snapshots, maps on the material domain, and the time histories of a finished run (PNG and PDF)."""
    style()
    L = sim.logs()
    mesh, mat = sim.mesh, sim.mat
    scene = Scene(sim, size=(900, 760))
    cmap = scene.cmap
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.2, 0.75, 1.0], hspace=0.32, wspace=0.2)
    labels = ["initial", "forming", "end of HOLD (hot)", "end of COOL (set)", "released"]
    for k, (fr, lab) in enumerate(zip(_snapshot_frames(sim), labels)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(scene.render(fr, azimuth=-22.0, elevation=31.0, distance=1.0)[90:-60, 90:-90])
        ax.set_title(f"{lab}, t = {fr['t']:.0f} s", fontsize=10)
        ax.axis("off")
    scene.close()
    X = 100.0 * (mesh.X - mesh.X.min(axis=0))
    form_frames = [f for f in sim.frames if f["phase"] == "form"] or sim.frames
    hold_frames = [f for f in sim.frames if f["phase"] == "hold"] or form_frames
    f0 = form_frames[min(3, len(form_frames) - 1)]
    rec = sim.plant.cooling
    maps = [("strain demand $\\varepsilon$ at t = %.0f s" % f0["t"], f0["eps"], "magma", (0, max(0.08, float(np.max(f0["eps"]))))),
            ("T at the end of HOLD [°C]", hold_frames[-1]["T"], cmap, scene.T_range),
            ("vitrification time [s]", rec.t_vit, "viridis", None),
            ("permanent set $|\\bar\\kappa|$ [1/m]", sim.results.get("set_map", np.zeros(mesh.n)), "cividis", None),
            ("overheating state $\\chi$", sim.frames[-1]["chi"], "Reds", (0, max(0.05, float(np.max(sim.frames[-1]["chi"])))))]
    for k, (title, val, cm, rng) in enumerate(maps):
        ax = fig.add_subplot(gs[1, k])
        val = np.where(np.isfinite(val), val, np.nan)
        kw = {} if rng is None else {"vmin": rng[0], "vmax": rng[1]}
        tc = ax.tripcolor(X[:, 0], X[:, 1], mesh.F, np.nan_to_num(val, nan=np.nanmin(val) if np.isfinite(val).any() else 0),
                          shading="gouraud", cmap=cm, **kw)
        formed = sim.heating.formed.astype(float)
        if 0 < formed.sum() < len(formed):
            ax.tricontour(X[:, 0], X[:, 1], mesh.F, formed, levels=[0.5], colors=PALETTE["roi"], linewidths=1.0,
                          linestyles=[(0, (1.5, 1.5))])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(tc, ax=ax, fraction=0.046, pad=0.02)
    t, ph = L["t"], L["phase"].astype(int)
    axs = [fig.add_subplot(gs[2, k]) for k in range(5)]
    for ax in axs:
        phase_spans(ax, t, ph)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel("t [s]")
        ax.set_xlim(0, t[-1])
    held = ph < 3
    axs[0].semilogy(t, np.where(held, 1e3 * L["e_feat"], np.nan), color=C_E, lw=1.2, label="features")
    axs[0].semilogy(t, 1e3 * L["e_proc"], color=C_P, lw=1.0, label="Procrustes")
    axs[0].axhline(1e3 * sim.s.tol, color="#6b7280", ls="--", lw=0.7)
    axs[0].set_ylabel("shape error [mm]")
    axs[0].legend(frameon=False)
    axs[1].axhspan(mat.T_lo, mat.T_hi, color=C_WIN, alpha=0.6, lw=0, label="window")
    axs[1].axhline(mat.T_g, color="#6b7280", lw=0.7, ls=":", label="$T_g$")
    axs[1].fill_between(t, L["T_core_min"], L["T_core_max"], color=C_T, alpha=0.15, lw=0)
    axs[1].plot(t, L["T_core"], color=C_T, lw=1.2, label="core")
    axs[1].plot(t, L["T_core_star"], color="#111827", lw=0.8, ls="--", label="target")
    axs[1].set_ylabel("temperature [°C]")
    axs[1].legend(frameon=False, fontsize=7, ncol=2)
    s = sim.s
    axs[2].plot(t, L["m1"] / s.m_max, color=C_G1, lw=1.1, label="$\\|\\mathbf{m}_1\\|/\\bar m$")
    axs[2].plot(t, L["m2"] / s.m_max, color=C_G2, lw=1.1, label="$\\|\\mathbf{m}_2\\|/\\bar m$")
    axs[2].axhline(1.0, color="#111827", lw=0.9)
    axs[2].set_ylabel("moment / limit")
    axs[2].legend(frameon=False, fontsize=7)
    u = L["u"]
    axs[3].plot(t, 1e3 * np.linalg.norm(u[:, 0:3], axis=1), color=C_G1, lw=0.9, label="$\\|\\mathbf{v}_1\\|$")
    axs[3].plot(t, 1e3 * np.linalg.norm(u[:, 6:9], axis=1), color=C_G2, lw=0.9, label="$\\|\\mathbf{v}_2\\|$")
    axs[3].set_ylabel("gripper speed [mm/s]")
    axs[3].legend(frameon=False, fontsize=7)
    h = sim.heater
    axs[4].plot(t, L["gate"], color=C_GATE, lw=1.1, label="authority $\\zeta$")
    axs[4].plot(t, L["readiness"], color=C_READY, lw=1.0, label="window fraction $\\xi$")
    axs[4].plot(t, (L["d"] - h.d_min) / (h.d_max - h.d_min), color=C_STAND, lw=0.5, alpha=0.7, label="nozzle distance")
    axs[4].set_ylim(-0.03, 1.05)
    axs[4].set_ylabel("heat input")
    axs[4].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{s.title} — {mat.label}, {1e3 * s.thickness:.0f} mm", fontsize=13, weight="bold", y=0.995)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return path
