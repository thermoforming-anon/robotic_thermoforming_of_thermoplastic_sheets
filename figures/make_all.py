"""Generate every figure of the paper (PDF and PNG next to each script).

    python make_all.py            # needs the runs of examples/run_all.py
    python make_all.py fig8_cycle figS3_cooling

Each figure is a script figN_<name>.py with its settings in figN_<name>.yaml (texts, notation, colours,
sizes, runs, camera views); style.yaml holds the settings shared by all figures.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = ["fig1_overview", "fig2_method", "fig3_problem", "fig4_phases", "fig5_target_servo", "fig6_estimation",
           "fig7_analysis", "fig8_cycle", "fig9_results", "figS1_demand", "figS2_plant", "figS3_cooling", "tables"]

if __name__ == "__main__":
    names = sys.argv[1:] or FIGURES
    failed = []
    for name in names:
        print(f"--- {name}", flush=True)
        code = subprocess.call([sys.executable, str(HERE / f"{name}.py")], cwd=HERE)
        if code:
            failed.append(name)
    print("failed: " + ", ".join(failed) if failed else "all figures written")
    sys.exit(1 if failed else 0)
