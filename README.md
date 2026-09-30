# RMSProp dynamics: supplementary code

This repository reproduces every figure, Table 1 and the key quoted numbers of the paper *Numerical bifurcation analysis of RMSProp on quadratic objectives* and its supplement.

- **Paper order.** The code is organized by paper section, then by figure.
- **Readable by design.**
  - Every function documents its equations, inputs, outputs, conventions, arithmetic, and what it does **not** claim.
  - Every former magic number is a named option with a documented default.
  - Every run writes a receipt with SHA-256 hashes and a list of verification checks.

Everything here is floating-point computation (evidence level REPRODUCIBLE_FLOATING_POINT). No result is an interval certificate.

## Quick start

Requirements:
- Python 3.12;
- the packages in `requirements.lock`, installed as an editable checkout (`pip install -e .`, done by the lock file);
- for `figures-compare` only: poppler's `pdftoppm` and ImageMagick's `magick`.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pytest -q
.venv/bin/python reproduce.py list
.venv/bin/python reproduce.py all --quick
.venv/bin/python reproduce.py all
.venv/bin/python reproduce.py verify
.venv/bin/python reproduce.py figures-compare
```

- `reproduce.py list` shows the workflows in paper order.
- `reproduce.py all --quick` is a reduced run of everything, a few minutes in total.
- `reproduce.py all` is the full reproduction, under an hour on a 10-core laptop, with a peak of about 10 GB of memory.
- `reproduce.py verify` writes `docs/VERIFICATION_REPORT.md`.
- `reproduce.py figures-compare` places each paper figure next to its regenerated version.

To run a single figure, together with anything it depends on:

```bash
.venv/bin/python reproduce.py run fig05_four_circles_h10514
```

Outputs go to `outputs/<workflow>/v1/`, which is git-ignored and regenerated on demand:
- `data/` holds the arrays;
- `figures/` holds the PDFs;
- `receipt.json` holds the options, inputs, hashes, environment and checks;
- `MANIFEST.sha256` lists the hashes of every output file.

## Model

The map is normalized RMSProp with the regularizer outside the square root:

```
g = A X,   W' = sqrt(beta W*W + (1-beta) g*g),   X' = X - g/(W' + eps/h),
```

with `beta = 0.98` and `eps = 1e-7`. The fixed-matrix figures use `A = A_sym`, the exact symmetric matrix in `inputs/frozen/model/exact_model.json`. The paper calls this map G; the return map is P = G∘G. See `docs/CONVENTIONS.md`.

## Where each figure is reproduced

| Paper | Workflow folder |
|---|---|
| Fig. 1 (normalized radius scaling) | `sections/s03_normalized_coordinates/fig01_high_h_scaling` |
| Fig. 2 (corner-seeded period-two continuation) | `sections/s05_period_two_methods/fig02_corner_continuation` |
| Fig. 3 (bifurcation diagram + FTLE) | `sections/s06_numerical_bifurcation/fig03_master_bifurcation` |
| Fig. 4 (primary circle birth) | `sections/s06_numerical_bifurcation/fig04_primary_circle_birth` |
| Table 1 (four circle pairs at h = 1.0514e-6) | `sections/s06_numerical_bifurcation/tab01_common_circles_h10514` |
| Fig. 5 (four circles) | `sections/s06_numerical_bifurcation/fig05_four_circles_h10514` |
| Fig. 6 (attracting and saddle tori) | `sections/s06_numerical_bifurcation/fig06_attracting_saddle_tori` |
| Fig. 7 (saddle torus and C0) | `sections/s06_numerical_bifurcation/fig07_saddle_torus_c0` |
| Sec. 6.3 text (C0 secondary normal bracket) | `sections/s06_numerical_bifurcation/txt_c0_secondary_normal_bracket` |
| Fig. 8 (chaotic attractor, h = 1.06e-6) | `sections/s06_numerical_bifurcation/fig08_chaotic_attractor_h106` |
| Fig. 9 (Hessian orientation atlas) | `sections/s07_parameter_survey/fig09_hessian_orientation_atlas` |
| Fig. 10 (h–beta atlas) | `sections/s07_parameter_survey/fig10_h_beta_atlas` |
| Fig. 11 (d = 2 coexistence) | `sections/s07_parameter_survey/fig11_d2_coexistence` |
| Fig. 12 (d = 4, 5) | `sections/s07_parameter_survey/fig12_d4_d5` |
| Fig. 13 (fixed learning rate) | `sections/s07_parameter_survey/fig13_fixed_learning_rate` |
| Fig. 14 (loss-triggered schedule) | `sections/s07_parameter_survey/fig14_loss_triggered_schedule` |
| Fig. 15 (Adam small-momentum circles) | `sections/s08_adam/fig15_small_momentum_circles` |
| Fig. 16 (Adam small-momentum attractors) | `sections/s08_adam/fig16_small_momentum_attractors` |
| Fig. 17 (Adam circle continuation) | `sections/s08_adam/fig17_circle_continuation` |
| Fig. 18 (Adam h–beta1 atlas) | `sections/s08_adam/fig18_h_beta1_atlas` |
| Figs. S1–S15 | `supplement/figS01_…` through `supplement/figS15_…` |

Computations shared by several figures live in `shared/`:

| Folder | Contents |
|---|---|
| `circles_h10514` | the four circle pairs at h = 1.0514e-6 |
| `cns_primary` | the primary circles and the Adam seed circles |
| `tori_h10514` | the attracting and saddle tori |
| `adam_circles`, `adam_gallery`, `adam_atlas` | the Adam computations |

Appendix A rows that rest on longer investigations are listed in `docs/APPENDIX_A_POINTERS.md`.

## Repository layout

```
src/rmsprop_supp/   library: model (exact A_sym, maps, Jacobians), kernels (numba, FMA-free),
                    ensemble, circles, tori, period_two, diagnostics, io, plotting
shared/ sections/ supplement/   one folder per computation: workflow.py, README.md, reference_values.json
inputs/frozen/      small frozen inputs with provenance and SHA-256
reference/          the paper's figure PDFs, for visual comparison
tests/              pytest (bitwise kernel-vs-twin tests, no-FMA checks, model tests)
docs/               CONVENTIONS, DEVELOPER_GUIDE, ISSUES_FOUND, VALUE_CHANGES, VERIFICATION_REPORT,
                    APPENDIX_A_POINTERS
```

## Documentation

- `docs/CONVENTIONS.md`: state order, map and Fourier conventions, arithmetic, evidence.
- `docs/DEVELOPER_GUIDE.md`: the function and workflow contracts.
- `docs/ISSUES_FOUND.md`: problems found in the original code, and how this repository handles them.
- `docs/VALUE_CHANGES.md`: quoted numbers that change after recomputing everything under A_sym.
- `docs/VERIFICATION_REPORT.md`: pass/fail for every check (bitwise, tolerance, rounds-to-printed, statistical).
- `docs/PROVENANCE.md`: frozen inputs, reference-value builders, and the legacy source of every workflow.
- `docs/APPENDIX_A_POINTERS.md`: where each Appendix A row comes from.

## Style differences from the earlier figures

Orbit clouds are drawn in one colour. The figures published before 2026-09-30 alternated blue and orange by the parity of the G step, and where the two classes overlap those colours mixed into brown. This affects Figs. 10, 16 and 18 and S6–S10, S12, S13 and S15. The plotted points are unchanged, and `coloring='parity'` reproduces the earlier colouring. The paper figures of 2026-09-30 (see "Paper figures of 2026-09-30") use one colour too.

## Arithmetic and exact reproduction

The reference arithmetic is IEEE binary64 without fused multiply-add. The map uses left-to-right sums, and a test checks the compiled code for FMA instructions. Most published arrays are reproduced bit for bit this way.

A few chaotic sweeps were originally computed with FMA-contracting arithmetic:
- Apple clang's default for the Adam and epsilon-inside kernels;
- NumPy's arm64 einsum (Fig. 12);
- the Accelerate BLAS (the Fig. 3 FTLE strip).

For these sweeps, single-trajectory numbers depend on the last bit. Those workflows therefore offer an opt-in legacy-arithmetic mode:
- `fp_contract='legacy_clang'` for the Adam and epsilon-inside kernels;
- `matvec='einsum_legacy'` for Fig. 12;
- `ftle_plot_rounding='blas_fma_chain'` for the Fig. 3 FTLE strip.

Each mode emulates that rounding with explicit `fma` calls and reproduces the published arrays bit for bit on the platform that produced them. `docs/VALUE_CHANGES.md` lists every quoted number that differs under the reference arithmetic, together with the reason.

## Paper figures of 2026-09-30

On 2026-09-30 the manuscript was brought into agreement with this repository, and 20 of its figures were replaced by outputs of `scripts/paper_figures_2026_09_30.py`. The script makes that paper version reproducible:

```bash
.venv/bin/python scripts/paper_figures_2026_09_30.py
.venv/bin/python scripts/paper_figures_2026_09_30.py --compare
```

- **Run.** The first command runs the six shared workflows and the 20 figure workflows in full mode, in dependency order, under the output version `paper-2026-09-30`. It also reruns Table 1 and Figure 14 as checks, so that every number quoted with the regenerated figures has a receipt of this version. Outputs go to `outputs/<workflow>/paper-2026-09-30/`. The script stops with exit status 1 at the first receipt with a failed check, and otherwise writes `outputs/paper-2026-09-30_driver_summary.json` (options, check summaries, bitwise and warned checks, and figure hashes). It takes about 3.5 minutes on a 10-core laptop, with a peak of about 5.6 GB of memory.
- **Compare.** The second command renders each figure and the asset of the same name in `reference/paper_figures`, which holds the assets of 2026-09-30, at 110 dpi. It exits with status 1 unless every pair is identical.

The paper version uses these options; every other figure workflow uses its defaults:

| Figures | Options | Reason |
|---|---|---|
| 16, 18, S7–S10, S12, S13, S15 | `fp_contract='legacy_clang'`, `companion_figure=False` | the published arrays were computed with FMA-contracted arithmetic; the plotted orbits stay bit for bit the published ones and only the colour changes |
| S6 | `odd_matvec_order='blas_fma_chain'` | the same for the odd-parity states |
| 2 | `fold_marker='refined'` | fold markers at the refined folds quoted in the text (D6) |
| S2 | `torus_components='both'` | both torus components, as the caption states (D3) |
| 1 | `reference_lines=True` | slope-one and slope-two reference lines, as the caption states (D14) |

Figures 4, 6, 7, 10, 15, 17 and S11 use the defaults. Figures 2, 4, 6, 7, 15, 17, S2 and S11 previously showed A_old objects that had only been checked under A_sym; their plotted objects are now solved under A_sym.

`reproduce.py figures-compare` compares the default `v1` outputs, so after 2026-09-30 it reports differences for Figures 1, 2, 16 and 18 and S2, S7–S10, S12, S13 and S15, where the paper version uses the options above, besides the rendering differences of Figures 3, 9, 11, 12, S4, S5 and S14 that it reported before. Where a workflow README or a check refers to the published figure, it means the figure published before 2026-09-30, from which the reference values were built. `inputs/reference_builders/paper_assets_2026_09_30.py` records the replaced assets, and each affected `reference_values.json` keeps the legacy figure hash next to a `paper_asset_2026_09_30` entry.

## License

Not yet chosen.
