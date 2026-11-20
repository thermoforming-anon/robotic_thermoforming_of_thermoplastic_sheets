"""Objects, materials, and target shapes of the simulated runs (Sec. VI, Tables II and S2).

Every scenario is a thermoplastic sheet held by two UR10 grippers at two grasp regions of
Omega, a target Y(X), the gripper load limits (moment limit mbar, force limit fbar), and the
forming temperature of the material (datasheet). Ablations modify a scenario (see `variant`,
Table III).

As in line bending practice ("bend away from the heated side"), single folds and arcs bend away
from the heat gun, which stands above the sheet: the heated face becomes the convex face, and
the jet keeps a free line of sight to the bend. The Z-fold has one fold of each sign.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import mesh as meshes
from .targets import arc_profile, developable, fold_profile, twist


@dataclass
class Scenario:
    key: str
    title: str
    material: str
    thickness: float                                   # [m]
    make_mesh: Callable[[], meshes.SheetMesh]
    grasps: Callable[[np.ndarray], list]               # X -> [mask_1, mask_2]
    approach: Callable[[np.ndarray], list]             # X -> [a_1, a_2], in-plane approach directions
    target: Callable[[np.ndarray], np.ndarray]         # X -> Y (n, 3)
    m_max: float = 1.0                                 # gripper moment limit [N m]
    f_max: float = 40.0                                # gripper force limit [N]
    heater_P: float = 300.0                            # nominal absorbed power of the heat gun [W]
    t_form: float = 240.0                              # forming time limit [s]
    t_set: float = 600.0                               # time limit of the COOL phase [s]
    tol: float = 0.003                                 # feature RMS error to end forming [m]
    gun_side: tuple = (0.25, 1.0)                      # the heat-gun arm stands on this side (behind, right)
    # switches for ablations
    heat: str = "ehcc"                                 # ehcc | off | uniform | open_loop
    cbf: bool = True
    drift: bool = True
    adapt: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _ends(width: float):
    def grasps(X):
        lo, hi = X[:, 0].min(), X[:, 0].max()
        return [X[:, 0] < lo + width + 1e-9, X[:, 0] > hi - width - 1e-9]
    return grasps


def _ends_approach(X):
    return [np.array([1.0, 0.0]), np.array([-1.0, 0.0])]


def _corners(radius: float):
    def grasps(X):
        lo, hi = X.min(axis=0), X.max(axis=0)
        return [np.linalg.norm(X - lo, axis=1) < radius, np.linalg.norm(X - hi, axis=1) < radius]
    return grasps


def _diag_approach(X):
    d = np.array([1.0, 1.0]) / np.sqrt(2.0)
    return [d, -d]


SCENARIOS: dict[str, Scenario] = {}


def _add(s: Scenario) -> None:
    SCENARIOS[s.key] = s


_add(Scenario(
    "fold_petg", "PETG strip, 90 deg fold", "PETG", 0.003,
    lambda: meshes.rectangle(0.28, 0.06, 0.006, "strip 280 x 60 x 3 mm"),
    _ends(0.04), _ends_approach,
    lambda X: developable(X, [0.14, 0.03], [1.0, 0.0], fold_profile([(0.0, -np.pi / 2, 0.03)])),
    m_max=1.0, f_max=40.0, notes="single fold: a 30 mm band must reach 7.8 % surface strain"))

_add(Scenario(
    "zfold_pmma", "acrylic strip, Z-fold", "PMMA", 0.003,
    lambda: meshes.rectangle(0.32, 0.05, 0.0065, "strip 320 x 50 x 3 mm"),
    _ends(0.04), _ends_approach,
    lambda X: developable(X, [0.16, 0.025], [1.0, 0.0],
                          fold_profile([(-0.055, np.deg2rad(70.0), 0.026), (0.055, -np.deg2rad(70.0), 0.026)])),
    m_max=1.2, f_max=40.0, heater_P=600.0, t_form=300.0,
    notes="two opposite folds: a disconnected region of interest for the ergodic coverage"))

_add(Scenario(
    "twist_pc", "polycarbonate strip, 90 deg twist", "PC", 0.002,
    lambda: meshes.rectangle(0.36, 0.04, 0.006, "strip 360 x 40 x 2 mm"),
    _ends(0.04), _ends_approach,
    lambda X: twist(X, [0.0, 0.02], [1.0, 0.0], np.pi / 2, 0.11, 0.25),
    m_max=0.25, f_max=30.0, heater_P=600.0, t_form=300.0,
    notes="torsion: bending and membrane demand over the middle 140 mm"))

_add(Scenario(
    "arc_pvc", "rigid PVC strip, 125 deg arc", "PVC", 0.004,
    lambda: meshes.rectangle(0.30, 0.08, 0.0075, "strip 300 x 80 x 4 mm"),
    _ends(0.045), _ends_approach,
    lambda X: developable(X, [0.15, 0.04], [1.0, 0.0], arc_profile(-0.05, 0.05, -1.0 / 0.046)),
    m_max=2.5, f_max=60.0, heater_P=450.0, t_form=320.0,
    notes="large region of interest (100 x 80 mm) and a thick sheet"))

_add(Scenario(
    "diagonal_pla", "PLA plate, diagonal fold", "PLA", 0.003,
    lambda: meshes.polygon([[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]], 0.0085, "plate 200 x 200 x 3 mm"),
    _corners(0.045), _diag_approach,
    lambda X: developable(X, [0.1, 0.1], np.array([1.0, 1.0]) / np.sqrt(2.0), fold_profile([(0.0, -np.deg2rad(80.0), 0.03)])),
    m_max=1.0, f_max=40.0, heater_P=250.0, gun_side=(-1.0, 1.0),
    notes="oblique fold line; PLA crystallizes above about 90 C (narrow window 68-85 C)"))


def scenario(key: str) -> Scenario:
    return SCENARIOS[key]


VARIANTS = {
    "noheat": dict(heat="off", notes="ablation: no heating, the load limits alone"),
    "nocbf": dict(cbf=False, notes="ablation: no barriers, the load limits are ignored"),
    "uniform": dict(heat="uniform", notes="ablation: the whole free sheet is heated to T_f"),
    "openloop": dict(heat="open_loop", notes="ablation: open-loop heating, full power on Omega_ROI without temperature feedback"),
    "nodrift": dict(drift=False, notes="ablation: secant estimator without the drift term"),
    "nowdrift": dict(extra={"servo.estimator.wrench_drift": False},
                     notes="ablation: no estimate of the wrench drift (d_w = 0 in the barrier rows)"),
    "driftall": dict(extra={"drift_hold": True},
                     notes="ablation: the estimated drift is compensated in every phase, also once the target is reached"),
    "coldprior": dict(extra={"prior": "cold"}, notes="ablation: priors of a cold sheet (no heat awareness)"),
    "nosched": dict(extra={"readiness": False}, notes="ablation: no thermal-readiness scheduling of the servo gain"),
    # cooling schedules of Omega_FD (Sec. IV-A, (S1.3)); the default is the annealing ramp
    "natural": dict(extra={"cooling.schedule": "natural"},
                    notes="cooling: the source retreats after HOLD and the formed region cools freely"),
    "equalize": dict(extra={"cooling.schedule": "equalize"},
                     notes="cooling: transition hold, EHCC holds the formed region at T_g + 12 C, then retreats"),
    "slowramp": dict(extra={"cooling.rate_slow": 0.05},
                     notes="cooling: annealing ramp at 0.05 C/s through the glass transition"),
}


def variant(key: str, name: str) -> Scenario:
    """A scenario with one of the ablations of VARIANTS, keyed '<scenario>-<variant>'."""
    base = SCENARIOS[key]
    return replace(base, key=f"{key}-{name}", title=f"{base.title} [{name}]", **VARIANTS[name])


def get(key: str) -> Scenario:
    if key in SCENARIOS:
        return SCENARIOS[key]
    base, _, name = key.partition("-")
    return variant(base, name)
