"""Tables of the paper (LaTeX) from the metrics.json of the runs in outputs/. Settings in tables.yaml.

    python tables.py        # writes tables/results.tex, tables/ablations.tex, and tables/cooling.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
WINDOWS = {"PETG": (105, 128), "PMMA (acrylic)": (146, 170), "polycarbonate": (172, 194), "rigid PVC": (108, 130),
           "PLA (amorphous)": (68, 85)}


def _fmt(v, fmt):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return v if fmt == "s" else format(v, fmt)


def _head(c: dict, ncols: int) -> list:
    env = c.get("float", "table")
    align = "l" * c.get("left", 1) + "c" * (ncols - c.get("left", 1))
    return [f"\\begin{{{env}}}[{c.get('placement', 't')}]", r"\centering", f"\\caption{{{c['caption']}}}",
            f"\\label{{{c['label']}}}",
            "\\" + c.get("fontsize", "footnotesize"), f"\\setlength{{\\tabcolsep}}{{{c.get('tabcolsep', 2.2)}pt}}",
            f"\\renewcommand{{\\arraystretch}}{{{c.get('arraystretch', 1.12)}}}",
            f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", r"\toprule"]


def _foot(c: dict) -> list:
    lines = [r"\bottomrule", r"\end{tabular}"]
    if c.get("note"):
        width = r"\textwidth" if c.get("float", "table") == "table*" else r"\columnwidth"
        lines += [r"\vspace{2pt}", f"\\parbox{{{width}}}{{\\footnotesize {c['note']}}}"]
    return lines + [f"\\end{{{c.get('float', 'table')}}}"]


def results(cfg: dict, M: dict, name: str = "results") -> str:
    """Runs and their results in one table (the scenarios, or the ablations): static columns from the YAML
    (info), the rest from the runs."""
    c = cfg[name]
    cols = c["columns"]
    lines = _head(c, len(cols))
    heads, start, rules = [], 1, []
    for group, span in c.get("groups", []):
        heads.append(f"\\multicolumn{{{span}}}{{c}}{{{group}}}" if span > 1 else group)
        if group and span > 1:
            rules.append(f"\\cmidrule(lr){{{start}-{start + span - 1}}}")
        start += span
    if heads:
        lines += [" & ".join(heads) + r" \\", "".join(rules)]
    lines += [" & ".join(col["head"] for col in cols) + r" \\", r"\midrule"]
    for key in c["runs"]:
        r = dict(M.get(key, {}))
        r.update(c.get("info", {}).get(key, {}))
        if "peak_moment_Nm" in r:
            r["peak_ratio"] = r["peak_moment_Nm"] / r["moment_limit_Nm"]
        if "t_form" in r:                                     # forming time only if the target shape is reached
            r["t_reached"] = r["t_form"] if r.get("reached", True) else None
        lo, hi = WINDOWS.get(r.get("material"), (None, None))
        if lo is not None:
            r["window"] = f"{lo}--{hi}"
        lines.append(" & ".join(_fmt(r.get(col["key"]), col["fmt"]) for col in cols) + r" \\")
    return "\n".join(lines + _foot(c)) + "\n"


def cooling(cfg: dict, M: dict) -> str:
    """Mean over the seeds of the sensor noise, for every scenario and cooling schedule."""
    c = cfg["cooling"]
    cols = c["columns"]
    lines = _head(c, len(cols) + 1) + ["Schedule & " + " & ".join(col["head"] for col in cols) + r" \\"]
    for scen, sname in zip(c["scenarios"], c["scenario_names"]):
        lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{\\emph{{{sname}}}}}" + r" \\")
        for sch in c["schedules"]:
            vals = []
            for col in cols:
                xs = [M.get(f"{scen}{sch['suffix']}@{s}", {}).get(col["key"]) for s in c["seeds"]]
                xs = [x for x in xs if x is not None]
                vals.append(_fmt(float(np.mean(xs)) if xs else None, col["fmt"]))
            lines.append(sch["name"] + " & " + " & ".join(vals) + r" \\")
    return "\n".join(lines + _foot(c)) + "\n"


def main() -> None:
    with open(HERE / "tables.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    with open(HERE / "style.yaml", encoding="utf-8") as fh:
        out = (HERE / yaml.safe_load(fh)["outputs"]).resolve()
    M = {}
    for path in sorted(out.glob("*/metrics.json")):
        with open(path, encoding="utf-8") as fh:
            M[path.parent.name] = json.load(fh)
    for name, text in (("results", results(cfg, M, "results")), ("ablations", results(cfg, M, "ablations")),
                       ("cooling", cooling(cfg, M))):
        path = (HERE / cfg[name]["file"]).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print("written:", path)


if __name__ == "__main__":
    main()
