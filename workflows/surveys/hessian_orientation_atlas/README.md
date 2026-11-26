# Figure 9: Hessian-orientation (Euler-angle) atlas at h = 3e-6 (Section 8.1)

- **Paper:** `main.tex`, Section 8.1, label `fig:euler-sweep-classification`, asset `Parameter-Survey/hessian_orientation_atlas.pdf`.
- **Run:** `python reproduce.py run hessian_orientation_atlas`.

## Manuscript protocol (`reproduce.py run`)

The workflow recomputes the survey of Section 8.1 with `diagnostics.paper_survey`. Each of the 111,600 triples starts at `X = (0.3, 0.4, -0.3)`, `W = 0` (`PAPER_OPTIONS` sets this start), discards 100,000 iterates of `G` and measures the leading FTLE over the next 10^7 iterates, recording the running log sum every 10^6 measured iterates. The final 1,024 states give the return errors, and the classes follow `eq:survey-classification` with `tau = 2e-4` and `delta = 1e-6`. The manuscript counts are 103,244 period two, 6,121 torus and 2,235 chaotic. The sections below describe the non-paper (v1) defaults, which reproduce the 2026-09-30 figure.

## Computation (v1 defaults)

**Matrix family** (`rmsprop_dynamics.model.matrices`; not A_sym):

```
A(theta) = Q diag(0.5, 0.8, 1.18) Q^T,   Q = R_z(theta_z) R_y(theta_y) R_x(theta_x)
```

This is the legacy C++ `matrix()`, reproduced bit for bit. The integer angles run over:
- `theta_x`, `theta_z` in `-180, -174, ..., 174`;
- `theta_y` in `-90, -84, ..., 90`.

That gives 111,600 triples. The flat index is `k = k_x + 60 (k_y + 31 k_z)` (`EulerGrid`).

**Sweep** (`rmsprop_dynamics.kernels.orientation.euler_sweep`, a port of `euler_norm_2026-09-11/euler_sweep.cpp`):
- start `X = (0.3, 0.4, -0.3)`, `W = (0.2, 0.2, 0.2)`, tangent entries `1/sqrt(6)`;
- one-step map G with `beta = 0.98`, `1 - beta` evaluated at run time, `eps = 1e-7`, `h = 3e-6`;
- 50,000 discarded and 50,000 measured steps; the leading FTLE per G step is the mean tangent log growth.

The final 1,024 states give the recurrence errors of `eq:recurrence-error`:

```
e_p = median_k |Z_k - Z_{k-p}|_2 / max(1, max_k |Z_k|_2),   p = 1, 2
```

A status column records non-finite samples; the run requires none.

**Classification** (`rmsprop_dynamics.diagnostics.survey.euler_codes` / `classify_euler`) follows the 2026-09-30 rule `eq:euler-classification` with `tau = 2e-4` and `delta = 1e-7`.

**Kernel versions.**
- The 2026-09-05 kernel (`advisor_revision_2026-09-05/euler_sweep.cpp`) divided `e1`, `e2` by `max(1, median |Z_k|)`.
- The 2026-09-11 version ported here divides by `max(1, max |Z_k|)`, as `eq:recurrence-error` states.
- The orbit, tangent and FTLE are identical in both. 48,745 denominators changed, and no class changed.
- Option `sweep.recurrence_scale = 'median'` gives the old errors. A test checks it bit for bit against the old CSV.
- The legacy kernel's own class codes (with its spread test) are kept for comparison only.

**Transient check** (option `transient`, default on). This is the sentence "15 of a random subset of 231 positive-FTLE samples move to the near-zero-FTLE class".
- **Sample.** It is drawn exactly as `atlas_check.py`:
  - `numpy.random.default_rng([20260926, 12])`;
  - per class, `max(ceil(10%), min(n, 100))` draws without replacement;
  - classes in the sorted order of the legacy stratum names (`chaotic` < `period two` < `quasiperiodic`; `diagnostics.survey.EULER_LEGACY_STRATUM_NAMES`).
- **Rerun.** The 231 positive-FTLE samples are rerun with 5,000,000 discarded and 2^20 measured steps (`kernels.orientation.long_window_check`, a port of `atlas_long.cpp`). The tangent is propagated through the burn-in with the analytic Jacobian, `m = 1,024`, and there are 8 FTLE blocks.
- **Reclassification.** Each sample is reclassified with `eq:euler-classification`.

**Plot.** Seven `theta_y` slices of the classification (`theta_x` across, `theta_z` up) and a legend panel.
- The layout is that of `reports/figure_review_2026-09-09/figures.py`; the geometry is in the `PlotLayout` option.
- The published text was later replaced by STIX glyphs in `additional-figures/uniform-fonts/normalize.py`; here STIX (with STIX math) is used natively.
- That glyph replacement left a spaced-out "°" in the published titles, which is not reproduced.

## Inputs and outputs

| | |
|---|---|
| Input | none (the matrices are generated) |
| Output | `data/euler_sweep.npz`: `index`, `angles`, `lle`, `e1`, `e2`, `spread`, `scale_max`, `scale_median`, `median_d1`, `median_d2`, `kernel_code`, `status`, `class_code` (0 fixed point, 1 period two, 2 near-zero FTLE, 3 positive FTLE, 4 unresolved) |
| Output | `data/euler_summary.json` |
| Output | `data/transient_check.npz` and `data/transient_check.json` |
| Output | `figures/hessian_orientation_atlas.pdf` |
| Runtime | full run about 150 s with 6 threads on a shared 10-core M4 (sweep of 1.1e10 tangent steps plus the transient check of 231 x 6.05e6 steps; 150.8 s in the last receipt) |
| Runtime, quick mode | about 3 s: full protocol on the first 60 samples, a 2,000 + 2,000-step sweep of the seven plotted slices, and a shortened transient smoke test |

## Verification

Last full run: 45 pass, 0 fail, 0 warn (150.8 s). Last quick run: 19 pass (3.7 s).

| Check | Mode | Reference |
|---|---|---|
| `h`, grid size and step, spectrum, 50,000 / 50,000 steps, `m`, thresholds, start, plotted slices | config | 2026-09-30 Section 7.1, caption and Section 5.3 |
| non-finite samples = 0 | exact | kernel status |
| angle grid; all eight output columns; legacy kernel class codes; `eq:euler-classification` codes | bitwise | `euler_norm_2026-09-11/euler_max_norm.csv` and `_classified.csv` |
| legacy kernel class counts | exact | `euler_max_norm.csv` |
| samples whose denominator changed (48,745) and the largest ratio max/median (2.2427572912270795) | exact | legacy `audit.json` |
| counts 103,248 / 6,043 / 2,309; no unresolved sample; the printed classes cover all 111,600 | exact | 2026-09-30 Sections 7.1 and 5.3 |
| transient seed, fraction, minimum; protocol (5,000,000, 2^20, 1,024, tangent through the burn-in) | config | legacy `check_fig12.json`; 2026-09-30 Section 7.1 |
| transient sample indices (231) | exact | legacy `check_fig12.json` |
| 15 samples move to near-zero FTLE; new class counts 216 / 15; the moved indices | exact | 2026-09-30 Section 7.1; legacy `check_fig12.json` |
| first transient record (`lle`, `e1`, `e2` as hex) | bitwise | legacy `check_fig12.json` |
| long-window `lle`, `e1`, `e2`, block minima and maxima, end states | bitwise | legacy `check_fig12.json` |
| all long-window orbits finite | exact | kernel status |
| quick: full protocol on samples 0..59 | bitwise | legacy CSV rows 0..59 |
| (tests) `recurrence_scale='median'` on samples 0..59 | bitwise | `advisor_revision_2026-09-05/euler_50000.csv` rows 0..59 |

Both legacy builds used `-ffp-contract=off` (the `euler_sweep` binary contains no FMA), so bitwise agreement is expected and decisive.

The legacy C++ evaluated each sin/cos pair with Apple's `__sincos_stret`. On the six-degree grid it equals separate `sin`/`cos` bit for bit (tested in `tests/test_survey.py`).

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-window classes). The grid is uniform in Euler coordinates, not in SO(3).

**Legacy source:**
- `a_current_draft_paper/reports/euler_norm_2026-09-11/euler_sweep.cpp` and `audit.py`;
- `reports/figure_review_2026-09-09/figures.py`;
- `additional-figures/uniform-fonts/normalize.py`;
- `investigations/atlas_transients_2026-09-26/code/atlas_check.py` and `atlas_long.cpp`.

**Reference values:** built by `build_reference_values_survey.py` (a maintainer script, not distributed), with `RMSPROP_LEGACY_ROOT` set.
