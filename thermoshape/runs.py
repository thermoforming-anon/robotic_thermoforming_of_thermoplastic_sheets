"""Saved runs: outputs/<key>/run.npz (logs, frames, results) and metrics.json.

    save(sim, folder)     after Simulation.run()
    load(key, folder)     a Simulation rebuilt for the scenario (same seed, no stepping) with the
                          saved logs, frames, results, and cooling records, ready for figures and videos
"""
from __future__ import annotations

import json
import os

import numpy as np

from .simulation import PHASES, SCALARS, Simulation

FRAME_ARRAYS = ("x", "T", "T_star", "roi", "eps", "chi", "grippers", "nozzle", "focal", "q", "gun_on", "d", "p",
                "wrench", "active", "t")
SERIES = ("u", "qdot", "tau")
RECORDS = ("t_vit", "rate_vit", "q_vit")


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            v = v.item()
        if isinstance(v, float) and not np.isfinite(v):
            v = None
        out[k] = v
    return out


def save(sim: Simulation, folder: str, frames: bool = True) -> str:
    """frames=False keeps only the first and the last stored frame (runs used for statistics only)."""
    os.makedirs(folder, exist_ok=True)
    L = sim.logs()
    arrays = {f"log/{k}": np.asarray(L[k]) for k in list(SCALARS) + list(SERIES)}
    kept = sim.frames if frames else [sim.frames[0], sim.frames[-1]]
    for k in FRAME_ARRAYS:
        arrays[f"frame/{k}"] = np.array([np.asarray(f[k]) for f in kept])
    arrays["frame/phase"] = np.array([PHASES.index(f["phase"]) for f in kept])
    for k in ("x_released", "set_map"):
        if k in sim.results:
            arrays[f"result/{k}"] = np.asarray(sim.results[k])
    for k in RECORDS:
        arrays[f"cooling/{k}"] = getattr(sim.plant.cooling, k)
    arrays["heating/formed"] = sim.heating.formed
    meta = {k: v for k, v in sim.results.items() if np.isscalar(v)}
    meta.update({"key": sim.s.key, "t": sim.t, "wall": sim.wall, "t_reached": sim.t_reached,
                 "t_cool": sim.t_cool, "t_release": sim.t_release})
    path = os.path.join(folder, "run.npz")
    np.savez_compressed(path, meta=json.dumps(_jsonable(meta)), **arrays)
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(_jsonable(sim.summary()), fh, indent=2)
    return path


def load(key: str, folder: str) -> Simulation:
    data = np.load(os.path.join(folder, "run.npz"), allow_pickle=False)
    sim = Simulation(key)
    sim.log = {k: list(data[f"log/{k}"]) for k in SCALARS}
    sim.u_log = list(data["log/u"])
    sim.qdot_log = list(data["log/qdot"])
    sim.tau_log = list(data["log/tau"])
    arrays = {k: data[f"frame/{k}"] for k in FRAME_ARRAYS}          # decompress every array once
    phases = data["frame/phase"]
    n = len(arrays["t"])
    sim.frames = []
    for i in range(n):
        fr = {k: arrays[k][i] for k in FRAME_ARRAYS}
        fr["phase"] = PHASES[int(phases[i])]
        fr["t"] = float(fr["t"])
        fr["d"] = float(fr["d"])
        fr["gun_on"] = bool(fr["gun_on"])
        fr["active"] = [bool(a) for a in fr["active"]]
        sim.frames.append(fr)
    meta = json.loads(str(data["meta"]))
    sim.results = {k: v for k, v in meta.items() if k not in ("key", "t", "wall", "t_reached", "t_cool", "t_release")}
    for k in ("x_released", "set_map"):
        if f"result/{k}" in data.files:
            sim.results[k] = data[f"result/{k}"]
    for k in RECORDS:
        setattr(sim.plant.cooling, k, data[f"cooling/{k}"])
    sim.heating.formed = data["heating/formed"].astype(bool)
    sim.t, sim.wall, sim.phase = meta["t"], meta.get("wall", 0.0), "released"
    sim.t_reached, sim.t_cool, sim.t_release = meta.get("t_reached"), meta.get("t_cool"), meta.get("t_release")
    sim.done = True
    return sim
