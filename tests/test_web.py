"""Checks of the interactive pages in docs/ (examples/export_web_data.py, tools/build_web.py).

    python -m unittest discover tests -v

- the pages are self-contained and were built from the current sources (the digest in each bundle);
- every run of the catalogue has its data file, and the exported frames match the stored run;
- the strip of the method page (docs/js/sim/strip.js, run with Node.js; skipped without it) reproduces the
  qualitative outcomes of the ablations: the full controller reaches the target within the moment limit and keeps
  its shape, without heat the strip springs back, without barriers the limit is exceeded, open-loop heating degrades.
"""
import base64
import gzip
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "tools"))

import build_web  # noqa: E402


def decode(name: str) -> tuple[dict, dict]:
    """The container of docs/data/<name>.js (as docs/js/lib/shell.js decodes it)."""
    text = (DOCS / "data" / f"{name}.js").read_text(encoding="utf-8")
    raw = gzip.decompress(base64.b64decode(re.search(r"= '([A-Za-z0-9+/=]+)';", text)[1]))
    n = int.from_bytes(raw[:4], "little")
    header = json.loads(raw[4:4 + n])
    base = -(-(4 + n) // 8) * 8
    types = {"u8": "<u1", "i8": "<i1", "u16": "<u2", "i16": "<i2", "i32": "<i4", "u32": "<u4", "f32": "<f4"}
    out = {}
    for a in header["arrays"]:
        count = int(np.prod(a["shape"]))
        stored = np.frombuffer(raw, types[a["dtype"]], count, base + a["offset"]).astype(float).reshape(a["shape"])
        if a.get("delta"):
            stored = np.cumsum(stored, axis=0)
        out[a["name"]] = a.get("add", 0.0) + a.get("scale", 1.0) * stored
    return header["meta"], out


class TestPages(unittest.TestCase):
    def test_self_contained(self):
        digest = build_web.sources_digest()
        for name in build_web.PAGES:
            html = (DOCS / name).read_text(encoding="utf-8")
            for tag, path, content in build_web.BLOCK.findall(html):
                self.assertTrue(content.strip(), f"{name}: empty block {path} (run tools/build_web.py)")
                if path.startswith("js/pages/"):
                    self.assertTrue(f"(sources {digest})" in content, f"{name}: {path} is older than its sources")
            for attr, _, path in build_web.ATTRIBUTE.findall(html):
                self.assertNotRegex(html, rf'{attr}="{re.escape(path)}"\s+data-inline', f"{name}: {path} not inlined")
            # the only files loaded from docs/ are the run data (on demand), the video, and the music
            markup = build_web.BLOCK.sub("", html)
            for ref in re.findall(r'(?:src|href)="(?!data:|https?:|#|mailto:)([^"]+)"', markup):
                ok = ref.endswith(".html") or ref.startswith(("video/", "audio/", "img/")) or ref.endswith(".md")
                self.assertTrue(ok, f"{name}: loads {ref}")
                if not ref.endswith(".html"):
                    self.assertTrue((DOCS / ref.split("?")[0]).exists(), f"{name}: missing {ref}")

    def test_catalogue(self):
        site = json.loads((DOCS / "data" / "site.json").read_text(encoding="utf-8"))
        self.assertTrue((DOCS / "data" / "cell.js").exists())
        keys = [r["key"] for r in site["runs"]]
        self.assertIn("fold_petg", keys)
        for key in keys:
            self.assertTrue((DOCS / "data" / f"run_{key}.js").exists(), key)

    def test_frames_match_the_run(self):
        npz = ROOT / "outputs" / "fold_petg" / "run.npz"
        if not npz.exists():
            self.skipTest("outputs/fold_petg (run examples/run_all.py)")
        meta, a = decode("run_fold_petg")
        data = np.load(npz)
        t = data["frame/t"]
        for k, ti in enumerate(a["t"]):
            i = int(np.argmin(np.abs(t - ti)))
            self.assertLess(abs(t[i] - ti), 1e-4)
            if k % 50:
                continue
            x = data["frame/x"][i] - np.asarray(meta["centre"])
            self.assertLess(np.abs(a["x"][k] - x).max(), 2e-5)                 # 0.02 mm grid
            self.assertLess(np.abs(a["T"][k] - data["frame/T"][i]).max(), 0.02)
        self.assertAlmostEqual(meta["metrics"]["e_released_mm"], 0.1003, places=3)


@unittest.skipIf(shutil.which("node") is None, "Node.js is needed to run the strip of the method page")
class TestStrip(unittest.TestCase):
    SCRIPT = """
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [docs, variants] = [process.argv.at(-2), JSON.parse(process.argv.at(-1))];
const { StripSim } = await import(pathToFileURL(`${docs}/js/sim/strip.js`).href);
const data = JSON.parse(readFileSync(`${docs}/data/site.json`, 'utf8'));
const out = [];
for (const v of variants) {
    const sim = new StripSim(data, v);
    let peak = 0;
    while (!sim.done && sim.t < 1500) { sim.step(); if (sim.phase !== 'released') peak = Math.max(peak, Math.abs(sim.M) / sim.sheet.mbar); }
    out.push({ reached: sim.tReached, eRel: sim.eRel, peak, chi: Math.max(...sim.chi), done: sim.done });
}
console.log(JSON.stringify(out));
"""

    def run_variants(self, variants):
        result = subprocess.run(["node", "--input-type=module", "-e", self.SCRIPT, str(DOCS), json.dumps(variants)],
                                capture_output=True, text=True, encoding="utf-8", check=True)
        return json.loads(result.stdout)

    def test_ablations(self):
        full, noheat, nocbf, openloop = self.run_variants([{}, {"heat": "off"}, {"cbf": False}, {"heat": "open_loop"}])
        for r in (full, noheat, nocbf, openloop):
            self.assertTrue(r["done"])
        self.assertIsNotNone(full["reached"])
        self.assertLess(full["peak"], 1.0)
        self.assertLess(full["eRel"], 1e-3)                  # keeps the fold after release (< 1 mm)
        self.assertIsNone(noheat["reached"])
        self.assertLess(noheat["peak"], 1.0)
        self.assertGreater(noheat["eRel"], 0.02)             # springs back
        self.assertGreater(nocbf["peak"], 1.0)
        self.assertGreater(openloop["chi"], 0.5)             # degraded


if __name__ == "__main__":
    unittest.main()
