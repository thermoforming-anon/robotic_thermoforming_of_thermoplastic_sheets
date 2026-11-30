# Robotic Thermoforming of Thermoplastic Sheets Through Localized Heating and Shape Control

Supplementary material, code, interactive pages, formal proofs, and video of the paper *Robotic Thermoforming of
Thermoplastic Sheets Through Localized Heating and Shape Control* (IEEE Robotics and Automation Letters, under
review).

**Supplementary material: [`supplementary_material.pdf`](supplementary_material.pdf)** (materials S1-S3 cited in
the paper: the method on the mesh, the simulation models and the cooling study, and the parameters).

**Interactive pages: [thermoforming-anon.github.io/robotic_thermoforming_of_thermoplastic_sheets](https://thermoforming-anon.github.io/robotic_thermoforming_of_thermoplastic_sheets/)** (the `docs/` folder of this repository).

Thermoforming is the process of heating and deforming thermoplastic materials so that they retain a desired shape
after cooling. In the proposed robotic system, two torque-limited arms grasp and deform the sheet, while a third
positions a heat gun. The controller estimates the strain that the sheet still has to undergo to reach the target
shape and regulates the temperature of the regions that must deform with ergodic heat coverage control (EHCC). The
arms follow an uncalibrated shape controller, whose shape and wrench Jacobians are estimated online with
temperature-dependent priors, and control barrier functions keep the gripper loads within their limits. A rate
limit on the target temperature makes the coupled thermal and shape loops tractable for analysis.

![The proposed method on the PETG fold](docs/img/fig1_overview.jpg)

This repository contains:

- **`thermoshape/`**: the controller of Sec. IV and the simulated robotic system of Sec. VI (numpy, scipy, numba;
  pyvista for the 3D views): strain demand and temperature target, EHCC on the deforming sheet, the online
  estimator with temperature-dependent priors, the gain schedule, the CBF-QP for the gripper load limits, and the
  plant (a thermo-visco-elasto-plastic discrete shell with the heat equation, three UR10 arms, the heat gun, and
  the RGB-D, thermal, and force/torque sensors).
- **`examples/`**: the scripts that run every simulation of the paper.
- **`figures/`**: one script and one YAML file per figure of the paper and of its supplementary material, and the
  tables (`figN_<name>.py` produces Fig. N).
- **`lean/`**: the Lean 4 formalization of the analysis of Sec. V (see [`lean/README.md`](lean/README.md)).
- **`docs/`**: the interactive pages and the video.
- **`tests/`**: checks of the plant, the controller, and the pages.

## Interactive pages

| page | content |
|---|---|
| `index.html` | summary, Fig. 1, the video, the results, the code |
| `cycle.html` | Secs. III and VI: replay of the simulations in a 3D view of the robotic system, for the five scenarios, the ablations of Table III, and open-loop heating of the PLA plate; the sheet colored by temperature, temperature target, temperature error, strain demand, or degradation; the feature error, the temperature of the forming region, the gripper loads, and the heat input over time |
| `method.html` | Sec. IV: the laws (4)–(13) running in the browser on a strip seen from the side; heating, barriers, prior, gain schedule, cooling schedule, and moment limit can be changed during the run |
| `analysis.html` | Sec. V: the comparison bound (14) for each row of Theorem 1, condition (15), the CBF-QP as a projection, and what the simulations show about the assumptions |

To open them locally, run `python run.py` (Python standard library only), which serves `docs/` at
http://127.0.0.1:8765 and opens the browser. The strip of the method page is a reduced model of the simulated
sheet, not the simulator itself; the forming cycle page replays the runs of the simulator. Building the pages is
described in [`tools/README.md`](tools/README.md).

## Reproducing the results

```bash
pip install -r requirements.txt
python examples/run_all.py --jobs 6 --no-video     # every run of the paper (58 runs, about 1 h)
python figures/make_all.py                         # figures and tables of the paper (needs LaTeX)
python -m unittest discover tests -v
```

`run_all.py` writes each run to `outputs/<key>/` (`run.npz`, `metrics.json`, a summary figure, and, without
`--no-video`, a video) and the metrics of every run to `outputs/comparison.md`. Each run uses one BLAS thread:
threaded BLAS changes the rounding and shifts the switching times of the phases by seconds.

| result | runs |
|---|---|
| Table II, Figs. 8 and 9 | `fold_petg`, `zfold_pmma`, `twist_pc`, `arc_pvc`, `diagonal_pla` (and `@1`, `@2`: other noise seeds) |
| Table III | `fold_petg-noheat`, `-nocbf`, `-uniform`, `-openloop`, `-coldprior`, `-nosched`, `-driftall`, and `diagonal_pla-openloop` |
| load limits without the wrench-drift estimate (Sec. VI) | `<scenario>-nowdrift@0..2` |
| cooling schedules (supplementary material) | `fold_petg`, `zfold_pmma` with `-natural`, `-equalize`, `-slowramp` |

One run, with its summary figure and video:

```bash
python examples/run_scenario.py fold_petg
python examples/run_scenario.py fold_petg-natural --no-video     # a variant: <scenario>-<variant>
python examples/run_scenario.py --list
```

```python
from thermoshape import Simulation
sim = Simulation("fold_petg")
logs = sim.run()                      # Form -> Hold -> Cool -> Released
print(sim.summary())                  # forming time, error after release, peak load, chi_max, heat, ...
```

The controller uses only the measured mesh, the thermal image, the wrist wrenches, and the datasheet properties of
the material; the parameters of the simulated material are used by the plant only.

## Results

Five material–target combinations (first noise seed; Table II of the paper):

| material, target | target reached | error after release | peak load / limit | degradation χ_max | heat |
|---|---|---|---|---|---|
| PETG strip, 90° fold | 45 s | 0.10 mm | 0.84 | 0.014 | 5.0 kJ |
| PMMA strip, Z-fold ±70° | 105 s | 3.83 mm | 0.87 | 0.041 | 15.8 kJ |
| PC strip, 90° twist | 83 s | 0.70 mm | 0.84 | 0.049 | 9.4 kJ |
| PVC strip, 125° arc | 110 s | 1.16 mm | 0.88 | 0.099 | 14.9 kJ |
| PLA plate, diagonal 80° fold | 141 s | 1.11 mm | 0.93 | 0.001 | 12.8 kJ |

No gripper load exceeds its limit in the 33 runs of the complete controller (the largest reaches 97% of it), and
the quadratic program is always feasible without slack. Ablations on the PETG fold (Table III):

| variant | error after release | peak load / limit | χ_max |
|---|---|---|---|
| full controller | 0.10 mm | 0.84 | 0.014 |
| no heat | 35.94 mm (springs back) | 0.91 | 0.000 |
| no barriers | 1.63 mm | 4.55 | 0.017 |
| ungrasped sheet at T_f | 5.39 mm | 0.87 | 0.005 |
| open-loop full-power heating | 35.60 mm (degraded) | 0.88 | 1.000 |
| temperature-independent priors | 0.11 mm | 0.84 | 0.015 |
| constant shape-control gain | 0.59 mm | 1.41 | 0.019 |
| d̂_s in all phases | 0.56 mm | 0.87 | 0.014 |

## Paper and code

| paper | code |
|---|---|
| heat equation (1), jet flux, degradation (supplementary material S2) | `thermal.ThermalModel`, `thermal.gun_flux` |
| sheet response (2): discrete shell, constitutive and inelastic laws (S2.1)–(S2.3) | `shell.Shell`, `materials.Thermoplastic`, `plant.Plant` |
| measurements (i)–(iii) (Sec. III-A) | `perception.Sensors` |
| strain demand (4) | `demand.StrainDemand` |
| forming region (5), temperature target (6) | `demand.HeatingTarget` |
| cooling schedule (Sec. IV-A) | `demand.CoolingSchedule` |
| EHCC on the deforming sheet, nozzle distance (7) | `ehcc.EHCC`, `ehcc.ErgodicCoverage`, `ehcc.Standoff` |
| estimator (8.1)–(8.4) | `estimation.SecantEstimator` |
| temperature-dependent priors J_0(t) (Sec. IV-C, supplementary material S1) | `priors.ThermoElasticFrame` |
| gain schedule (9), nominal law (10) | `servo.ShapeServo`, `simulation.Simulation.step` |
| barriers (11)–(12) | `barriers.wrench_rows` |
| CBF-QP (13) | `servo.ShapeServo.command`, `qp.solve_qp` |
| phases and supervisor (Sec. IV) | `simulation.Simulation` |
| scenarios and ablations (Sec. VI) | `scenarios` |
| comparison bound (14), Theorem 1, condition (15), projection property | `lean/` |

## Third-party files

- Visual meshes of the UR10: Universal Robots,
  [Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description),
  BSD-3-Clause ([`thermoshape/assets/ur10/LICENSE`](thermoshape/assets/ur10/LICENSE)).
- Visual meshes of the Robotiq 2F-85 gripper: PickNik Robotics,
  [ros2_robotiq_gripper](https://github.com/PickNikRobotics/ros2_robotiq_gripper), BSD-3-Clause
  ([`thermoshape/assets/robotiq_2f_85/LICENSE`](thermoshape/assets/robotiq_2f_85/LICENSE)). Both were converted
  and decimated by `tools/convert_meshes.py`.
- KaTeX and three.js r160 (MIT license), in `docs/vendor/`.
- Background music of the pages (optional): Erik Satie (public-domain recordings) and Kevin MacLeod (CC BY 4.0),
  credited in [`docs/audio/CREDITS.md`](docs/audio/CREDITS.md).

## Citation

The reference will be added once the paper is published.

## Acknowledgment of AI use

The code, the figure scripts, the interactive pages, the Lean formalization, and the video in this repository were
developed with the assistance of Claude Code (Anthropic's Claude, model Claude Opus 5.5) and Codex (OpenAI), under
the direction of the authors, who checked the code and the results and are responsible for the content of this
repository.
