# Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6 (Section 8.1)

- **Paper:** `main.tex`, Section 8.1, label `fig:euler-sweep-classification`, asset `Parameter-Survey/hessian_orientation_atlas.pdf`.
- **Run:** `python reproduce.py run hessian_orientation_atlas`.

## Computation

**Matrix family** (`rmsprop_dynamics.model.matrices`; not A_sym):

```
A(theta) = Q diag(0.5, 0.8, 1.18) Q^T,   Q = R_z(theta_z) R_y(theta_y) R_x(theta_x)
```

This is the legacy C++ `matrix()`, reproduced bit for bit. The integer angles run over:
- `theta_x`, `theta_z` in `-180, -174, ..., 174`;
- `theta_y` in `-90, -84, ..., 90`.

That gives 111,600 triples. The flat index is `k = k_x + 60 (k_y + 31 k_z)` (`EulerGrid`). The angles are read from `inputs/frozen/surveys/E_standard_grid.npz`.

**Survey.** The workflow recomputes the survey of Section 8.1 with `diagnostics.paper_survey`. Each triple runs the one-step map G with `beta = 0.98`, `1 - beta` evaluated at run time, `eps = 1e-7` and `h = 3e-6`. It starts at `X = (0.3, 0.4, -0.3)`, `W = 0` (`PAPER_OPTIONS` sets this start), with tangent entries `1/sqrt(6)`, discards 100,000 iterates of `G` and measures the leading FTLE over the next 10^7 iterates, recording the running log sum every 10^6 measured iterates. The final 1,024 states give the return errors of `eq:recurrence-error`:

```
e_p = median_k |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2),   p = 1, 2
```

The classes follow `eq:survey-classification` with `tau = 2e-4` and `delta = 1e-6`. The manuscript counts are 103,244 period two, 6,121 torus and 2,235 chaotic.

**Plot.** Seven `theta_y` slices of the classification (`theta_x` across, `theta_z` up) and a legend panel.
- The layout is that of `reports/figure_review_2026-09-09/figures.py`; the geometry is in the `PlotLayout` option.
- The text is STIX (with STIX math) and prints at 9 pt at the design width 458.64 pt (`style='paper'`).
- The class colours are `#999999`, `#0072B2`, `#009E73`, `#D55E00` and `#CC79A7`, and the legend lists the classes present.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/surveys/E_standard_grid.npz` (the matrices are generated) |
| Output | `data/paper_survey.npz` (angles, FTLE, return errors, status, class, running log sums, block FTLEs) |
| Output | `figures/hessian_orientation_atlas.pdf` |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| `h`, spectrum, discarded and measured iterates, `m`, thresholds, grid size and step, start, plotted slices (the values the survey uses) | config | Sections 6 and 8.1, supplement Table SM2 |
| no non-finite trajectory | config | survey kernels |
| the last recorded log sum divided by the window equals the FTLE | exact | survey kernels |
| FTLE, return errors, class and running log sums | bitwise | survey arrays of the 10^7-iteration manuscript runs (2026-11-24) |
| class counts 0 / 103,244 / 6,121 / 2,235 / 0 | config | Section 8.1 |
| five class changes when the discard grows from 50,000 to 100,000 (all chaotic to torus) | config | Section SM3.4 |
| 73 chaotic samples whose last five block FTLEs lie within `2e-5` of zero; each has an FTLE above `4e-4` over the first five blocks | config, exact | Section SM3.4 |
| no torus sample with every block FTLE above `2e-5` or every block FTLE below `-2e-5` | config | Section SM3.4 |

The legacy C++ evaluated each sin/cos pair with Apple's `__sincos_stret`. On the six-degree grid it equals separate `sin`/`cos` bit for bit (tested in `tests/test_survey.py`).

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-window classes). The grid is uniform in Euler coordinates, not in SO(3).

**Legacy source:**
- `a_current_draft_paper/reports/euler_norm_2026-09-11/euler_sweep.cpp` and `audit.py`;
- `reports/figure_review_2026-09-09/figures.py`;
- `additional-figures/uniform-fonts/normalize.py`.

**Reference values:** built by `build_reference_values_survey.py` (a maintainer script, not distributed), with `RMSPROP_LEGACY_ROOT` set.
