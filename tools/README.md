# Tools

| script | |
|---|---|
| `build_web.py` | writes the style sheets, scripts, data, and figures into each page of `docs/` (self-contained pages) |
| `barrier_diagnostics.py` | error of the predicted barrier rates against the plant for a saved run (Sec. VI) |
| `convert_meshes.py` | converts the visual meshes of the UR10 and the Robotiq 2F-85 into `thermoshape/assets/` |

## Building the interactive pages

Each page in `docs/` is a single HTML file that contains its style sheets, the KaTeX fonts, its script, its data,
and its figures, so that a page view is one request. The frames of the simulation runs and the robot meshes
(`docs/data/*.js`) are classic scripts that the forming cycle page loads when they are needed; the video and the
music load their files only when played.

The sources of the pages are the HTML outside the blocks marked `data-inline`, `docs/css/app.css`, and the ES modules
in `docs/js/lib`, `docs/js/pages`, and `docs/js/sim` (the strip of the method page). After editing them, or after new
runs, fill the `data-inline` blocks again (Node.js is needed; `npx` fetches esbuild):

```bash
python examples/export_web_data.py     # runs, robot meshes, parameters, figures -> docs/data, docs/img
python tools/build_web.py              # self-contained pages
python run.py --sandbox                # check the pages as anonymous.4open.science serves them
python tests/test_web.py -v            # pages up to date, exported frames, outcomes of the strip
```

`export_web_data.py` reads the runs in `outputs/` and the figures written by `figures/make_all.py`.

## Hosting

- GitHub Pages: *Deploy from a branch*, branch `main`, folder `/docs`.
- Because each page is self-contained, the pages also work on hosts that serve every page in a sandboxed origin
  without CORS headers and limit the number of requests, such as the anonymized pages of anonymous.4open.science.
  That host also refuses to show a page inside another one, so there the pages open on their own instead of inside
  `player.html`, and the links between them carry the theme and the music.
