"""Data of the interactive pages in docs/ (run after examples/run_all.py, then tools/build_web.py).

    docs/data/site.json        the materials and parameters of the paper (the strip of the method page uses them),
                               the catalogue of the runs with their metrics, and the cooling records
    docs/data/run_<key>.js     the frames and logs of one run, replayed in 3D on the cycle page
    docs/data/cell.js          the visual meshes of the UR10 and of the Robotiq 2F-85 and their kinematics
    docs/js/lib/math.js        the KaTeX macros, copied from figures/macros.tex

A run file is a classic script that sets window.THERMO_BLOBS[name] to a base64 string of a gzip-compressed
container (docs/js/lib/shell.js, decodeBlob): a JSON header, then integer arrays (value = add + scale * stored;
the frames are stored as differences between consecutive frames, which compress well). The frames are a subset
of the stored ones: every 0.4 s while forming and every 2 s afterwards (the pages interpolate between them).

    python examples/export_web_data.py            # every run of the catalogue (about 1 min)
    python examples/export_web_data.py fold_petg  # one run
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from thermoshape import SCENARIOS                                    # noqa: E402
from thermoshape.barriers import BarrierConfig                       # noqa: E402
from thermoshape.demand import CoolingConfig, DemandConfig           # noqa: E402
from thermoshape.ehcc import EHCCConfig                              # noqa: E402
from thermoshape.estimation import EstimatorConfig                   # noqa: E402
from thermoshape.materials import MATERIALS                          # noqa: E402
from thermoshape.meshes import (FLANGE_TO_TOOL0, UR10_JOINTS, UR10_LINKS, UR10_VISUAL, Robotiq2F85, part,  # noqa: E402
                                tf)
from thermoshape.robots import FLOOR                                 # noqa: E402
from thermoshape.scenarios import get as get_scenario                # noqa: E402
from thermoshape.servo import ServoConfig                            # noqa: E402
from thermoshape.simulation import PHASES, SimConfig, Simulation     # noqa: E402
from thermoshape.thermal import HeaterConfig                         # noqa: E402

OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"
DATA = DOCS / "data"

# runs replayed in 3D (they store every frame) and their labels on the pages
RUNS = {
    "fold_petg": ("PETG strip, 90° fold", "scenario", "full controller"),
    "zfold_pmma": ("PMMA strip, Z-fold ±70°", "scenario", "full controller"),
    "twist_pc": ("PC strip, 90° twist", "scenario", "full controller"),
    "arc_pvc": ("PVC strip, 125° arc", "scenario", "full controller"),
    "diagonal_pla": ("PLA plate, diagonal 80° fold", "scenario", "full controller"),
    "fold_petg-noheat": ("PETG fold", "ablation", "no heat"),
    "fold_petg-nocbf": ("PETG fold", "ablation", "no barriers"),
    "fold_petg-uniform": ("PETG fold", "ablation", "ungrasped sheet at T_f"),
    "fold_petg-openloop": ("PETG fold", "ablation", "open-loop full-power heating"),
    "fold_petg-coldprior": ("PETG fold", "ablation", "temperature-independent priors"),
    "fold_petg-nosched": ("PETG fold", "ablation", "constant shape-control gain"),
    "fold_petg-driftall": ("PETG fold", "ablation", "d_s in all phases"),
    "diagonal_pla-openloop": ("PLA plate", "ablation", "open-loop full-power heating"),
}
# cooling schedules (seed 0; logs only): label of each variant
COOLING = {"": "ramp 0.1 °C/s", "-slowramp": "ramp 0.05 °C/s", "-equalize": "transition hold", "-natural": "natural"}
LOG_KEYS = ("e_feat", "e_proc", "e_rms", "T_core", "T_core_min", "T_core_max", "T_core_star", "T_c", "in_window", "gate", "d",
            "d_lb", "power", "m1", "m2", "f1", "f2", "readiness", "gain", "chi_max", "T_max", "h_min", "n_active",
            "relaxed", "eps_max")


# ----------------------------------------------------------------------------- container
class Container:
    """Arrays of a blob; see the docstring of this module and decodeBlob in docs/js/lib/shell.js."""

    def __init__(self, meta: dict):
        self.meta, self.arrays, self.chunks, self.offset = meta, [], [], 0

    def add(self, name: str, values, dtype: str = "f32", scale: float | None = None, add: float = 0.0,
            delta: bool = False) -> None:
        a = np.asarray(values, float)
        info = {"name": name, "dtype": dtype, "shape": list(a.shape), "offset": self.offset}
        if dtype == "f32" and scale is None and not delta:
            raw = a.astype("<f4")
        else:
            scale = 1.0 if scale is None else scale
            q = np.round((a - add) / scale).astype(np.int64)
            if delta:
                q = q.reshape(a.shape[0], -1)
                q = np.vstack([q[:1], np.diff(q, axis=0)]).reshape(a.shape)
            limits = {"u8": (0, 255), "i8": (-128, 127), "u16": (0, 65535), "i16": (-32768, 32767),
                      "i32": (-2 ** 31, 2 ** 31 - 1), "u32": (0, 2 ** 32 - 1)}[dtype]
            if q.min() < limits[0] or q.max() > limits[1]:
                raise ValueError(f"{name}: values out of the range of {dtype} (scale {scale})")
            raw = q.astype({"u8": "<u1", "i8": "<i1", "u16": "<u2", "i16": "<i2", "i32": "<i4", "u32": "<u4"}[dtype])
            info.update(scale=scale, add=add, delta=delta)
        b = raw.tobytes()
        pad = (-len(b)) % 8
        self.chunks.append(b + b"\0" * pad)
        self.offset += len(b) + pad
        self.arrays.append(info)

    def write(self, name: str) -> int:
        header = json.dumps({"meta": self.meta, "arrays": self.arrays}, separators=(",", ":")).encode()
        head = len(header).to_bytes(4, "little") + header
        head += b"\0" * ((-len(head)) % 8)
        blob = gzip.compress(head + b"".join(self.chunks), compresslevel=9, mtime=0)
        text = base64.b64encode(blob).decode("ascii")
        DATA.mkdir(parents=True, exist_ok=True)
        path = DATA / f"{name}.js"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"/* {name}: written by examples/export_web_data.py */\n")
            fh.write(f"(window.THERMO_BLOBS = window.THERMO_BLOBS || {{}})['{name}'] = '{text}';\n")
        return path.stat().st_size


# ----------------------------------------------------------------------------- selection
def select(t: np.ndarray, phase: np.ndarray, fast: float = 0.4, slow: float = 2.0) -> np.ndarray:
    """Indices on a grid of `fast` seconds while forming and `slow` seconds afterwards, plus every phase change."""
    keep, last = [], -np.inf
    for i, (ti, ph) in enumerate(zip(t, phase)):
        step = fast if ph == 0 else slow
        change = i > 0 and phase[i] != phase[i - 1]
        if ti - last >= step - 1e-6 or change or i == len(t) - 1:
            if change and keep and keep[-1] != i - 1:
                keep.append(i - 1)                          # the last frame of the previous phase
            keep.append(i)
            last = ti
    return np.array(sorted(set(keep)))


# ----------------------------------------------------------------------------- runs
def export_run(key: str) -> dict:
    data = np.load(OUTPUTS / key / "run.npz", allow_pickle=False)
    meta_run = json.loads(str(data["meta"]))
    metrics = json.loads((OUTPUTS / key / "metrics.json").read_text(encoding="utf-8"))
    sim = Simulation(key)                                   # geometry, target, arms; no stepping
    s, mat, cfg = sim.s, sim.mat, sim.cfg
    t = data["frame/t"]
    phase = data["frame/phase"]
    idx = select(t, phase)
    x = data["frame/x"][idx].astype(float)
    centre = np.round(x[0].mean(axis=0), 3)

    meta = {
        "key": key, "title": RUNS[key][0], "group": RUNS[key][1], "variant": RUNS[key][2],
        "material": s.material, "T_amb": cfg.T_amb, "T_g": mat.T_g, "T_lo": mat.T_lo, "T_hi": mat.T_hi,
        "T_f": mat.T_form, "thickness": s.thickness, "m_max": s.m_max, "f_max": s.f_max, "tol": s.tol,
        "eps_h": cfg.servo.barrier.eps, "heat": s.heat, "cbf": s.cbf,
        "t_reached": meta_run.get("t_reached"), "t_cool": meta_run.get("t_cool"),
        "t_release": meta_run.get("t_release"), "t_end": float(t[-1]),
        "centre": centre.tolist(), "floor": FLOOR,
        "heater": {"d_min": sim.heater.d_min, "d_max": sim.heater.d_max, "sigma_min": sim.heater.sigma_min,
                   "sigma_max": sim.heater.sigma_max, "P": sim.heater.P,
                   "eta_max": sim.heater.eta_max, "eta_min": sim.heater.eta_min},
        "bases": [arm.base.tolist() for arm in sim.arms] + [sim.gun.base.tolist()],
        "tcp_length": Robotiq2F85.tcp_length(s.thickness),
        "theta_closed": Robotiq2F85.theta_for_gap(s.thickness), "theta_open": 0.35,
        "features": [int(i) for i in sim.features],
        "metrics": {k: metrics.get(k) for k in ("t_form", "reached", "e_released_mm", "peak_load", "chi_max",
                                               "energy_kJ", "hold_e_feat_mean_mm", "hold_T_core_mean")},
    }
    c = Container(meta)
    F = np.asarray(sim.mesh.F)
    c.add("faces", F, "u16")
    c.add("rest", np.asarray(sim.mesh.X)[:, :2], "f32")    # material coordinates on Omega
    c.add("target", sim.Y_al - centre, "i32", scale=1e-5)
    c.add("x_released", np.asarray(data["result/x_released"]) - centre, "i32", scale=1e-5)
    grasped = np.zeros(sim.mesh.n)
    for nodes in sim.grasp_nodes:
        grasped[nodes] = 1
    c.add("grasped", grasped, "u8")
    # frames
    c.add("t", t[idx], "f32")
    c.add("phase", phase[idx], "u8")
    c.add("x", x - centre, "i16", scale=2e-5, delta=True)
    T = data["frame/T"][idx].astype(float)
    c.add("T", T, "i16", scale=0.02, add=cfg.T_amb, delta=True)
    c.add("Ts", data["frame/T_star"][idx].astype(float), "i16", scale=0.02, add=cfg.T_amb, delta=True)
    eps = np.clip(data["frame/eps"][idx].astype(float), 0.0, 0.6)
    c.add("eps", eps, "i16", scale=2e-5, delta=True)
    c.add("chi", data["frame/chi"][idx].astype(float), "i16", scale=1e-4, delta=True)
    c.add("q", data["frame/q"][idx], "f32")
    c.add("grippers", data["frame/grippers"][idx][:, :, :3, :].reshape(len(idx), 2, 12), "f32")
    c.add("nozzle", data["frame/nozzle"][idx][:, :3, :].reshape(len(idx), 12), "f32")
    c.add("focal", data["frame/focal"][idx], "f32")
    c.add("d", data["frame/d"][idx], "f32")
    c.add("gun_on", data["frame/gun_on"][idx].astype(float), "u8")
    c.add("active", data["frame/active"][idx].astype(float), "u8")
    c.add("wrench", data["frame/wrench"][idx], "f32")
    # logs
    lt, lphase = data["log/t"], data["log/phase"].astype(int)
    li = select(lt, lphase, fast=0.4, slow=2.0)
    c.add("log_t", lt[li], "f32")
    c.add("log_phase", lphase[li], "u8")
    for k in LOG_KEYS:
        c.add(f"log_{k}", np.nan_to_num(data[f"log/{k}"][li], nan=-1.0), "f32")
    # absorbed power at the frames (for the opacity of the jet)
    c.add("power", np.interp(t[idx], lt, data["log/power"]), "f32")
    size = c.write(f"run_{key}")
    entry = {k: meta[k] for k in ("key", "title", "group", "variant", "material", "t_reached", "t_cool", "t_release",
                                  "t_end", "metrics", "m_max", "f_max", "T_g", "T_lo", "T_hi", "T_f")}
    entry.update(frames=int(len(idx)), kB=round(size / 1024))
    print(f"  run_{key}: {len(idx)} frames, {size / 1024:.0f} kB")
    return entry


# ----------------------------------------------------------------------------- robots
def export_cell() -> None:
    """Visual meshes (deduplicated vertices, 0.02 mm grid) and the kinematic constants of meshes.py."""
    parts = []
    c = Container({})

    def add_part(robot, name):
        for k, (v, f, col) in enumerate(part(robot, name)):
            key = np.round(v / 2e-5).astype(np.int64)
            uniq, inv = np.unique(key, axis=0, return_inverse=True)
            ff = inv.ravel()[f]
            ff = ff[(ff[:, 0] != ff[:, 1]) & (ff[:, 1] != ff[:, 2]) & (ff[:, 0] != ff[:, 2])]
            vname, fname = f"{robot}/{name}/{k}/v", f"{robot}/{name}/{k}/f"
            c.add(vname, uniq * 2e-5, "i16" if np.abs(uniq).max() < 32767 else "i32", scale=2e-5)
            c.add(fname, ff, "u16" if len(uniq) < 65535 else "u32")
            parts.append({"robot": robot, "name": name, "k": k, "v": vname, "f": fname,
                          "color": [round(float(x), 4) for x in col]})

    for link in UR10_LINKS:
        add_part("ur10", link)
    for name in Robotiq2F85.PARTS:
        add_part("robotiq_2f_85", name)
    y = (0.0, -1.0, 0.0)
    c.meta = {
        "parts": parts,
        "ur10": {"links": list(UR10_LINKS), "joints": [J.tolist() for J in UR10_JOINTS],
                 "visual": {k: v.tolist() for k, v in UR10_VISUAL.items()}, "flange_to_tool0": FLANGE_TO_TOOL0.tolist()},
        # Robotiq2F85.poses: fixed offsets; the knuckles turn about -y (left) and +y (right) by theta
        "robotiq": {"adapter": tf((0, 0, Robotiq2F85.ADAPTER)).tolist(),
                    "lk": tf((0.03060114, 0, 0.05490452)).tolist(), "rk": tf((-0.03060114, 0, 0.05490452)).tolist(),
                    "lf": tf((0.03152616, 0, -0.00376347)).tolist(), "rf": tf((-0.03152616, 0, -0.00376347)).tolist(),
                    "lik": tf((0.0127, 0, 0.06142)).tolist(), "rik": tf((-0.0127, 0, 0.06142)).tolist(),
                    "lft": tf((0.00563134, 0, 0.04718515)).tolist(), "rft": tf((-0.00563134, 0, 0.04718515)).tolist(),
                    "axis": list(y)},
    }
    size = c.write("cell")
    print(f"  cell: {len(parts)} sub-meshes, {size / 1024:.0f} kB")


# ----------------------------------------------------------------------------- site
def material_table() -> dict:
    out = {}
    for k, m in MATERIALS.items():
        out[k] = {f: getattr(m, f) for f in ("label", "rho", "c", "kappa", "E_glassy", "E_rubbery", "nu_glassy",
                                             "nu_rubbery", "T_g", "dT_g", "T_form", "eps_yield", "T_flow", "tau_flow",
                                             "flow_decade", "overheat", "T_over", "over_width", "over_rate", "a_chi",
                                             "T_src")}
        out[k]["window"] = list(m.window)
    return out


def cooling_records() -> dict:
    out = {}
    for scen in ("fold_petg", "zfold_pmma"):
        out[scen] = []
        for suffix, label in COOLING.items():
            path = OUTPUTS / f"{scen}{suffix}@0" / "run.npz"
            if not path.exists():
                continue
            d = np.load(path)
            meta = json.loads(str(d["meta"]))
            t, ph = d["log/t"], d["log/phase"].astype(int)
            keep = (ph >= 2) & (t <= (meta.get("t_release") or t[-1]) + 1e-6)
            keep |= (ph == 1) & (t >= (meta.get("t_cool") or t[-1]) - 20.0)
            i = np.flatnonzero(keep)[::5]
            out[scen].append({"label": label, "t_cool": meta.get("t_cool"), "t_release": meta.get("t_release"),
                              "t": np.round(t[i], 2).tolist(), "T_core": np.round(d["log/T_core"][i], 2).tolist(),
                              "T_c": np.round(np.nan_to_num(d["log/T_c"][i], nan=-1.0), 2).tolist()})
    return out


def site(entries: list) -> None:
    cfg = SimConfig()
    params = {
        "T_amb": cfg.T_amb, "dt": cfg.dt, "t_hold": cfg.t_hold, "t_post": cfg.t_post,
        "readiness_min": cfg.readiness_min,
        "demand": vars(DemandConfig()), "cooling": vars(CoolingConfig()), "ehcc": vars(EHCCConfig()),
        "heater": vars(HeaterConfig()), "barrier": vars(BarrierConfig()),
        "servo": {k: v for k, v in vars(ServoConfig()).items() if k not in ("estimator", "barrier")},
        "estimator": vars(EstimatorConfig()),
    }
    scenarios = {k: {"title": s.title, "material": s.material, "thickness": s.thickness, "m_max": s.m_max,
                     "f_max": s.f_max, "heater_P": s.heater_P, "tol": s.tol} for k, s in SCENARIOS.items()}
    out = {"materials": material_table(), "params": params, "scenarios": scenarios, "runs": entries,
           "cooling": cooling_records(), "phases": list(PHASES)}
    # keep the records of the cooling runs that are not in outputs/ (e.g. when only one run is exported)
    if (DATA / "site.json").exists():
        previous = json.loads((DATA / "site.json").read_text(encoding="utf-8")).get("cooling", {})
        for scen, records in previous.items():
            if not out["cooling"].get(scen):
                out["cooling"][scen] = records
    text = json.dumps(out, separators=(",", ":"), default=float)
    (DATA / "site.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"  site.json: {len(text) / 1024:.0f} kB")


def macros() -> None:
    """docs/js/lib/math.js with the macros of figures/macros.tex."""
    src = (ROOT / "figures" / "macros.tex").read_text(encoding="utf-8")
    found = {m.group(1): m.group(3) for m in
             re.finditer(r"\\newcommand\{(\\\w+)\}(?:\[(\d)\])?\{(.*)\}\s*$", src, flags=re.M)}

    def js(s):
        return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"

    body = "\n".join(f"    {js(k)}: {js(v)}," for k, v in found.items())
    path = DOCS / "js" / "lib" / "math.js"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"export const MACROS = \{.*?\n\};", lambda _: "export const MACROS = {\n" + body + "\n};", text, flags=re.S)
    path.write_text(text, encoding="utf-8", newline="\n")


# figures of the paper shown on the pages (figures/<name>.pdf, written by figures/make_all.py -> docs/img/<name>.jpg) and their width [px]
FIGURES = {"fig1_overview": 1100, "fig2_method": 2000, "fig3_problem": 1100, "fig4_phases": 1100,
           "fig5_target_servo": 1100, "fig6_estimation": 1100, "fig7_analysis": 1100, "fig8_cycle": 1100,
           "fig9_results": 2000}


def figures() -> None:
    import fitz                                          # PyMuPDF
    from PIL import Image
    out = DOCS / "img"
    out.mkdir(parents=True, exist_ok=True)
    for name, width in FIGURES.items():
        pdf = ROOT / "figures" / f"{name}.pdf"
        if not pdf.exists():
            continue
        page = fitz.open(pdf)[0]
        zoom = width / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        img.save(out / f"{name}.jpg", quality=88, optimize=True, progressive=True)
        print(f"  img/{name}.jpg: {pix.width} x {pix.height}")


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    keys = sys.argv[1:] or list(RUNS)
    DATA.mkdir(parents=True, exist_ok=True)
    print("export_web_data:")
    macros()
    figures()
    export_cell()
    old = {}
    if (DATA / "site.json").exists():
        old = {r["key"]: r for r in json.loads((DATA / "site.json").read_text(encoding="utf-8")).get("runs", [])}
    for key in keys:
        old[key] = export_run(key)
    site([old[k] for k in RUNS if k in old])


if __name__ == "__main__":
    main()
