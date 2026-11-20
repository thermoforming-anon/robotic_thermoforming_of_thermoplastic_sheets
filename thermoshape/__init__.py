"""Thermally assisted, torque-limited bimanual shape control of thermoplastic sheets.

    from thermoshape import Simulation
    sim = Simulation("fold_petg")
    logs = sim.run()

The controller (demand.py, ehcc.py, estimation.py, barriers.py, servo.py) uses only the
perceived mesh, the thermal image, and the wrist wrenches. The plant (materials.py,
shell.py, thermal.py, plant.py) and the UR10 arms of the simulated cell (robots.py) are the
simulation. Equation, section, figure, and table numbers in the docstrings refer to the paper;
those with the prefix S, e.g. (S2.3) or Table S1, refer to its supplementary material, whose
parts S1-S3 hold the method on the mesh, the simulation models, and the parameters.
"""
from .scenarios import SCENARIOS, VARIANTS, Scenario, get, scenario, variant
from .simulation import SimConfig, Simulation

__all__ = ["Simulation", "SimConfig", "Scenario", "SCENARIOS", "VARIANTS", "get", "scenario", "variant"]
