"""All runs of the paper in parallel processes, then the comparison tables.

    python examples/run_all.py                  # scenarios, ablations, cooling study, seeds (videos of VIDEOS)
    python examples/run_all.py --jobs 4 --no-video
    python examples/run_all.py --compare-only   # tables from the saved runs

Writes outputs/<key>/... for every run, outputs/comparison.md, and outputs/comparison.json (every metric
of every run, read by the figure scripts of figures/).
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermoshape import SCENARIOS  # noqa: E402

OUTPUTS = os.path.join(ROOT, "outputs")
ABLATIONS = ["fold_petg-noheat", "fold_petg-nocbf", "fold_petg-uniform", "fold_petg-openloop", "fold_petg-coldprior",
             "fold_petg-nosched", "fold_petg-driftall", "diagonal_pla-openloop"]
COOLING = [f"{k}{v}@{seed}" for k in ("fold_petg", "zfold_pmma") for v in ("", "-natural", "-equalize", "-slowramp")
           for seed in (0, 1, 2)]
# two more realizations of the sensor noise for the scenarios that the cooling study does not repeat
SEEDS = [f"{k}@{seed}" for k in ("twist_pc", "arc_pvc", "diagonal_pla") for seed in (1, 2)]
# the same three seeds of every scenario without the estimate of the wrench drift (8.2): the load limits at the
# glass transition, where the loads redistribute at fixed grippers
WRENCH_DRIFT = [f"{k}-nowdrift@{seed}" for k in SCENARIOS for seed in (0, 1, 2)]
VIDEOS = list(SCENARIOS) + ["fold_petg-noheat", "fold_petg-openloop"]


def run(spec: str, video: bool) -> int:
    key, _, seed = spec.partition("@")
    cmd = [sys.executable, os.path.join(ROOT, "examples", "run_scenario.py"), key]
    if seed:
        cmd += ["--seed", seed, "--no-figure"]
    if not video:
        cmd += ["--no-video"]
    os.makedirs(os.path.join(OUTPUTS, spec), exist_ok=True)
    # one linear-algebra thread per run: the runs are parallel, and the threading of the BLAS changes the
    # rounding of the equilibrium solves, which the closed loop amplifies (the release time of a run moves by
    # a few seconds); the numbers of the paper are those of single-threaded runs
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env.setdefault(var, "1")
    with open(os.path.join(OUTPUTS, spec, "log.txt"), "w", encoding="utf-8") as fh:
        code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    print(f"  {spec:28s} {'ok' if code == 0 else f'FAILED ({code})'}", flush=True)
    return code


def compare(keys) -> None:
    rows = {}
    for k in keys:
        path = os.path.join(OUTPUTS, k, "metrics.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                rows[k] = json.load(fh)
    if not rows:
        return
    with open(os.path.join(OUTPUTS, "comparison.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    f = lambda v, fmt: "-" if v is None else format(v, fmt)  # noqa: E731
    head = ("run", "material", "t_form [s]", "e_released [mm]", "e_final [mm]", "HOLD e_s [mm]", "HOLD core in window",
            "peak |m| / budget", "time over budget [s]", "chi_max", "T_max [C]", "energy [kJ]", "cooling [s]",
            "rate at T_g [C/s]", "dT_sym [C]", "dT_asym [C]")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k, r in rows.items():
        vals = [k, r["material"], f(r["t_form"], ".0f"), f(r["e_released_mm"], ".2f"), f(r.get("e_final_mm"), ".2f"),
                f(r.get("hold_e_feat_mean_mm"), ".2f"), f(r.get("hold_in_window"), ".2f"),
                f(r["peak_moment_Nm"] / r["moment_limit_Nm"], ".2f"), f(r["time_over_limit_s"], ".1f"),
                f(r["chi_max"], ".3f"), f(r["T_max"], ".0f"), f(r["energy_kJ"], ".1f"), f(r.get("t_cool_s"), ".0f"),
                f(r.get("vit_rate_vit_Cps"), ".2f"), f(r.get("vit_dT_sym_C"), ".1f"), f(r.get("vit_dT_asym_C"), ".1f")]
        lines.append("| " + " | ".join(vals) + " |")
    with open(os.path.join(OUTPUTS, "comparison.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--no-cooling", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    keys = list(SCENARIOS) + ([] if args.no_ablations else ABLATIONS) + ([] if args.no_cooling else COOLING + SEEDS + WRENCH_DRIFT)
    keys += [k for k in VIDEOS if k not in keys]
    if not args.compare_only:
        print(f"running {len(keys)} runs on {args.jobs} processes")
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda k: run(k, (k in VIDEOS) and not args.no_video), keys))
    compare(keys)


if __name__ == "__main__":
    main()
