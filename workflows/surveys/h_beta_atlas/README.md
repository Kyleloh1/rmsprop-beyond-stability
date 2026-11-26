# Figure 10: (h, beta) atlas of RMSProp with A_sym (Section 8.2)

- **Paper:** `main.tex`, Section 8.2, label `fig:rmsprop-h-beta-diagram`, asset `Parameter-Survey/rmsprop_h_beta_atlas.pdf`.
- **Run:** `python reproduce.py run h_beta_atlas`.

## Computation

The workflow recomputes the survey of Section 8.2 with `diagnostics.paper_survey`. The grid coordinates, 196 values of `h` and 161 values of `beta`, are read from `inputs/frozen/surveys/R_standard_grid.npz`. Each of the 196 x 161 cells runs the one-step map G with A_sym, `eps = 1e-7` and `1 - beta` evaluated at run time. It starts at `X = (0.3, 0.4, -0.3)`, `W = 0`, discards 100,000 iterates of `G` and measures the leading FTLE over the next 10^7 iterates, recording the running log sum every 10^6 measured iterates. The final 128 states give the return errors, and the classes follow `eq:survey-classification` with `tau = 2e-4` and `delta = 1e-6`: origin, period two, torus, chaotic and other. The manuscript counts are 805 / 28,157 / 1,821 / 771 (origin, period two, torus, chaotic), with 2 samples outside these classes. `reference_values.json` records them under `paper_printed`.

Panels A-F (`rmsprop_dynamics.kernels.atlases.portrait_orbit`) show 20,000 states `(X1, X2)` after 50,000 discarded iterates from the same start, at `(h/1e-6, beta) = (0.14, 0.98), (1.01, 0.98), (1.06, 0.98), (2.70, 0.93), (2.39, 0.90), (3.00, 0.50)`.

**Plot.** The figure is 6.8 x 5.5 in, with STIX text that prints at 9 pt at the design width 468 pt (`style='paper'`). The atlas fills the top row, with a three-column legend above it, a dashed line at `h_* = 2e-7/1.18`, and the six sample points marked by their letters. The class outside the four main classes is labelled "higher-period orbits", and its cells are circled. Panels A-F fill the two rows below. The orbit points are drawn in one colour, `#145a87`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json`, `inputs/frozen/surveys/R_standard_grid.npz` |
| Output | `data/paper_survey.npz` (grid, FTLE, return errors, status, class, running log sums, block FTLEs) |
| Output | `data/A_sym_h_beta_portraits.npz` (panels A-F) |
| Output | `figures/rmsprop_h_beta_atlas.pdf` |

## Verification

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

| Check | Mode | Reference |
|---|---|---|
| grid dimensions 196 x 161 | config | Figure 10 |
| no non-finite trajectory | config | survey kernels |
| the last recorded log sum divided by the window equals the FTLE | exact | survey kernels |
| FTLE, return errors, class and running log sums | bitwise | survey arrays of the 10^7-iteration manuscript runs (2026-11-24) |
| class counts 805 / 28,157 / 1,821 / 771 / 2 | config | Section 8.2 |
| one class change when the discard grows from 50,000 to 100,000 (chaotic to torus) | config | Section SM3.4 |
| 33 chaotic samples whose last five block FTLEs lie within `2e-5` of zero; each has an FTLE above `4e-4` over the first five blocks | config, exact | Section SM3.4 |
| 11 torus samples with every block FTLE above `2e-5` and 3 with every block FTLE below `-2e-5` | config | Section SM3.4 |
| panels A-F | bitwise | content SHA-256 of the zero-memory manuscript run of 2026-11-18 (`inputs/frozen/checksums/array_hashes_zero_memory.json`) |

Evidence: REPRODUCIBLE_FLOATING_POINT (finite-window classes). The classes do not establish attractors, basins or long-time behaviour.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/asym_h_beta_atlas.cpp` and `plot_asym_h_beta_atlas.py`. The legacy receipt is `data/A_sym_h_beta_atlas_figure.json`.
