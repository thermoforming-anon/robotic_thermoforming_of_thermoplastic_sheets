"""Shared helpers of the figure scripts: configuration (style.yaml + <figure>.yaml), matplotlib style, saved
runs of the simulation (outputs/<key>/run.npz, comparison.json), phase shading, and saving.

Every figure script reads its YAML next to it, so labels, notation, colours, and sizes can be edited without
touching the code:

    python fig8_cycle.py                 # writes fig8_cycle.pdf and fig8_cycle.png next to the script
    python fig8_cycle.py --config my.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
PHASES = ("form", "hold", "cool", "released")


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config(name: str) -> dict:
    """style.yaml merged with <name>.yaml (or the file given with --config)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / f"{name}.yaml"))
    args, _ = parser.parse_known_args()
    with open(HERE / "style.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(args.config, encoding="utf-8") as fh:
        cfg = _merge(cfg, yaml.safe_load(fh))
    cfg["_name"] = name
    sys.path.insert(0, str((HERE / cfg["code"]).resolve()))
    return cfg


def style(cfg: dict) -> None:
    f, a = cfg["font"], cfg["axes"]
    plt.rcParams.update({
        "font.family": f["family"], "font.serif": f["serif"], "mathtext.fontset": f["math"],
        "font.size": f["size"], "axes.titlesize": f["size"], "axes.labelsize": f["size"],
        "legend.fontsize": f["small"], "xtick.labelsize": f["small"], "ytick.labelsize": f["small"],
        "axes.linewidth": a["linewidth"], "axes.edgecolor": a["edgecolor"], "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": cfg["dpi"], "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "legend.frameon": False, "legend.handlelength": 1.6, "pdf.fonttype": 42,
    })


def latex(cfg: dict) -> None:
    """Typesets the figure with LaTeX and the notation of the paper (macros.tex): Times text and Computer
    Modern math, as in the IEEEtran body, so that the labels read like the equations they name."""
    tx = cfg.get("latex", {})
    if not tx.get("enabled", True):
        return
    macros = (HERE / tx.get("macros", "macros.tex")).resolve().read_text(encoding="utf-8")
    macros = "\n".join(line for line in macros.splitlines() if not line.strip().startswith("%"))
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif",
        "text.latex.preamble": "\n".join(tx.get("packages", [])) + "\n" + macros,
        "image.composite_image": False,          # keep every image separate in the PDF (renders, maps, scales)
    })


def outputs(cfg: dict) -> Path:
    return (HERE / cfg["outputs"]).resolve()


def run(cfg: dict, key: str) -> dict:
    """Logs of a saved run as a dict: log/<name> -> 'name', plus frames and cooling records."""
    data = np.load(outputs(cfg) / key / "run.npz", allow_pickle=False)
    out = {k.split("/", 1)[1] if k.startswith("log/") else k: data[k] for k in data.files}
    out["meta"] = json.loads(str(data["meta"]))
    return out


def metrics(cfg: dict) -> dict:
    """Metrics of every saved run, keyed by its folder name (outputs/<key>/metrics.json)."""
    out = {}
    for path in sorted(outputs(cfg).glob("*/metrics.json")):
        with open(path, encoding="utf-8") as fh:
            out[path.parent.name] = json.load(fh)
    return out


def simulation(cfg: dict, key: str):
    """The Simulation of a saved run (for the 3D renders)."""
    from thermoshape.runs import load
    return load(key.split("@")[0], str(outputs(cfg) / key))


class Frames:
    """Stored frames of a saved run, read lazily: each array of the archive is decompressed once (not once
    per frame), so that a figure that needs a few frames of a long run loads in seconds.

        F = Frames(cfg, "fold_petg")
        fr = F.pick("form", 0.6)        # frame at 60 % of FORM;  F.at(30.0): frame closest to t = 30 s
    """

    def __init__(self, cfg: dict, key: str):
        self.path = outputs(cfg) / key / "run.npz"
        self.data = np.load(self.path, allow_pickle=False)
        self.cache: dict = {}
        self.t = self.array("t").astype(float)
        self.phase = np.array([PHASES[int(k)] for k in self.data["frame/phase"]])
        self.meta = json.loads(str(self.data["meta"]))

    def array(self, name: str) -> np.ndarray:
        if name not in self.cache:
            self.cache[name] = self.data[f"frame/{name}"]
        return self.cache[name]

    def __len__(self) -> int:
        return len(self.t)

    def __getitem__(self, i: int) -> dict:
        from thermoshape.runs import FRAME_ARRAYS
        fr = {k: self.array(k)[i] for k in FRAME_ARRAYS if f"frame/{k}" in self.data.files}
        fr.update(t=float(fr["t"]), d=float(fr["d"]), gun_on=bool(fr["gun_on"]), phase=str(self.phase[i]),
                  active=[bool(a) for a in fr["active"]], index=int(i))
        for k in ("x_released", "set_map"):
            if f"result/{k}" in self.data.files:
                fr[k] = self.data[f"result/{k}"]
        return fr

    def at(self, t: float) -> dict:
        return self[int(np.argmin(np.abs(self.t - t)))]

    def pick(self, phase: str | None = None, where: float | str = 0.5) -> dict:
        """Frame of a phase ('form', 'hold', 'cool', 'released', or None for the whole run) at a fraction
        of its duration, or 'first' / 'last'."""
        idx = np.arange(len(self)) if phase is None else np.flatnonzero(self.phase == phase)
        if not len(idx):
            idx = np.arange(len(self))
        if where == "first":
            return self[int(idx[0])]
        if where == "last":
            return self[int(idx[-1])]
        return self[int(idx[int(round(float(where) * (len(idx) - 1)))])]


def cached(cfg: dict, name: str, spec, make):
    """Result of make() stored in figures/.cache, reused while `spec` (the settings of a render), the run,
    and the rendering code are unchanged (renders take seconds; the layout is iterated often)."""
    import hashlib
    import pickle
    code = HERE.parent / "thermoshape"
    stamp = [json.dumps(spec, sort_keys=True, default=str)]
    for p in (code / "render.py", code / "meshes.py", code / "robots.py", HERE / "cell3d.py"):
        stamp.append(str(p.stat().st_mtime) if p.exists() else "")
    for key in spec.get("runs", []) if isinstance(spec, dict) else []:
        p = outputs(cfg) / key / "run.npz"
        stamp.append(str(p.stat().st_mtime) if p.exists() else "")
    h = hashlib.sha1("|".join(stamp).encode()).hexdigest()[:16]
    folder = HERE / ".cache"
    folder.mkdir(exist_ok=True)
    path = folder / f"{cfg['_name']}_{name}_{h}.pkl"
    if path.exists() and "--rerender" not in sys.argv:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = make()
    for old in folder.glob(f"{cfg['_name']}_{name}_*.pkl"):
        old.unlink()
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return out


def light_simulation(key: str):
    """The Simulation of a scenario, built without loading its logs (cell geometry, arms, target)."""
    from thermoshape.simulation import Simulation
    return Simulation(key.split("@")[0])


def phase_spans(ax, t, phase, cfg: dict, alpha: float = 1.0) -> None:
    ph = np.asarray(phase).astype(int)
    edges = np.r_[0, np.flatnonzero(np.diff(ph)) + 1, len(t)]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=cfg["phases"]["colors"][PHASES[ph[a]]], lw=0, zorder=0,
                   alpha=alpha)


def phase_labels(ax, t, phase, cfg: dict, y: float = 1.02, min_share: float = 0.07) -> None:
    ph = np.asarray(phase).astype(int)
    edges = np.r_[0, np.flatnonzero(np.diff(ph)) + 1, len(t)]
    for a, b in zip(edges[:-1], edges[1:]):
        t0, t1 = t[a], t[min(b, len(t) - 1)]
        if (t1 - t0) > min_share * t[-1]:
            name = PHASES[ph[a]]
            ax.text(0.5 * (t0 + t1), y, cfg["phases"]["names"][name], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=cfg["font"]["tiny"], color=cfg["phases"]["strong"][name],
                    weight="bold")


def panel_label(ax, text: str, cfg: dict, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=cfg["font"]["size"], weight="bold")


def save(fig, cfg: dict) -> Path:
    path = HERE / f"{cfg['_name']}.pdf"
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    print("written:", path)
    return path
