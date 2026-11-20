"""Run one scenario (or ablation) and write its outputs to outputs/<key>/.

    python examples/run_scenario.py fold_petg                # run, summary figure, video
    python examples/run_scenario.py fold_petg-noheat         # an ablation: <scenario>-<variant>
    python examples/run_scenario.py fold_petg-natural --seed 2 --no-video
    python examples/run_scenario.py fold_petg --render-only  # figures and video of a saved run
    python examples/run_scenario.py --list

Writes run.npz (logs, frames, cooling records), metrics.json, summary.png/.pdf, <key>.mp4 and <key>.gif.
With --seed s the folder is outputs/<key>@s (another realization of the sensor noise).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from thermoshape import SCENARIOS, VARIANTS, Simulation, get  # noqa: E402
from thermoshape.animation import make_video, summary_figure  # noqa: E402
from thermoshape.runs import load, save  # noqa: E402

OUTPUTS = os.path.join(ROOT, "outputs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("key", nargs="?", default="fold_petg", help="scenario key, or <scenario>-<variant>")
    parser.add_argument("--seed", type=int, default=None, help="seed of the sensor noise (default: 0)")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--render-only", action="store_true", help="figures and video of the saved run")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--list", action="store_true", help="list scenarios and variants")
    args = parser.parse_args()
    if args.list:
        for k, s in SCENARIOS.items():
            print(f"{k:14s} {s.title} ({s.material}): {s.notes}")
        print("variants: " + ", ".join(f"<scenario>-{v}" for v in VARIANTS))
        return
    s = get(args.key)
    tag = args.key if args.seed is None else f"{args.key}@{args.seed}"
    out = os.path.join(OUTPUTS, tag)
    if args.render_only:
        sim = load(args.key, out)
    else:
        print(f"[{tag}] {s.title}: {s.notes}")
        sim = Simulation(args.key, seed=args.seed)
        sim.run(progress=20.0)
        save(sim, out, frames=args.seed is None)
    t0 = time.perf_counter()
    if not args.no_figure:
        summary_figure(sim, os.path.join(out, "summary.png"))
    if not args.no_video:
        make_video(sim, os.path.join(out, f"{args.key}.mp4"), fps=args.fps)
    print(f"[{tag}] outputs in {out} (rendering {time.perf_counter() - t0:.0f} s)")
    print(json.dumps(sim.summary(), indent=2, default=float))


if __name__ == "__main__":
    main()
