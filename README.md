# Code for The Dynamics of RMSProp Beyond the Stability Threshold

This repository accompanies the local SIADS draft with zero initial memory.
The [paper map](paper_map.toml) links its 33 figures and 11 tables to the
corresponding workflows. The [manuscript fingerprints](inputs/frozen/paper_zero_memory/manuscript_sha256.json)
identify the source and PDF files used for this snapshot.

## Reproduce the manuscript

Run these commands from the source checkout using Python 3.12. The final
command also requires Poppler (`pdfinfo` and `pdftoppm`) and ImageMagick
(`magick`).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
.venv/bin/python reproduce.py paper
.venv/bin/python reproduce.py verify --version paper
.venv/bin/python reproduce.py figures-compare --version paper
```

The full workflow normally takes about 15 minutes on the tested 10-core Apple Silicon
macOS setup and writes several hundred megabytes under `outputs/`. The
[verification report](docs/VERIFICATION_REPORT_paper.md) records checks for
every workflow. Find the figures and coverage summary in `outputs/paper/`.
Each workflow also writes its data, receipt, and SHA-256 manifest under
`outputs/<workflow>/paper/`.

The comparison command renders all 33 pairs at 110 dpi and writes its index
to `outputs/figure_comparison_paper/INDEX.md`. It fails for missing pairs and
reports raster and page-size differences for inspection. Compare the raster
results alongside the checks on numerical data in the verification report.

For an installation check, run `python reproduce.py paper --quick`. To see
workflow names, run `python reproduce.py list`. For an individual result,
pass its name after `paper`, for example
`python reproduce.py paper sm7_saved_evidence`.

## Numerical conventions and coverage

The fixed-matrix RMSProp examples use the exact symmetric matrix `A_sym`
specified in [the frozen model](inputs/frozen/model/exact_model.json).
For the normalized map with the regularizer outside the square root,
`g = A X`, `W' = sqrt(beta W*W + (1-beta) g*g)`, and
`X' = X - g/(W' + eps/h)`, with `beta = 0.98` and
`eps = 1e-7` for the standard example. The manuscript calls one iteration `G` and
uses `P = G²` for a return.

Paper mode uses the Section 6.1 initial state `X0 = (0.3, 0.4, -0.3)`
and `W0 = (0, 0, 0)` for its standard trajectories, with `M0 = 0` for Adam.
The manuscript describes special starts and carried sweeps where they apply.
The paper workflows recompute the main surveys, Figure 3 Lyapunov strip,
higher-period orbits in Table SM6, and trajectory examples.
For some supplementary results, they check saved numerical centers or replay
measurements from longer runs. The [Table SM7 coverage notes](docs/APPENDIX_A_POINTERS.md)
identify the method for each row. The [frozen input inventory](inputs/frozen/PROVENANCE.json)
records the sources and hashes.

See [numerical conventions](docs/CONVENTIONS.md) for arithmetic choices,
including the contraction-sensitive point in Figure SM16. The
[developer guide](docs/DEVELOPER_GUIDE.md) documents the workflow interface.

## Earlier experiments

`python reproduce.py run <workflow>` uses that workflow's earlier defaults.
The [historical verification report](docs/VERIFICATION_REPORT.md) records
the earlier default runs. The [maintainer archives](maintainers/README.md)
describe the September figure build and its original checkout.

## License

The code is released under the [MIT License](LICENSE).
