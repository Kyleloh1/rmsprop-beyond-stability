# Issues found while consolidating the code

These were found by a repository-wide review of the code behind the paper, done while building this supplementary repository. None of the original files was changed.

## Fixed in this repository

| # | Issue in the original code | How this repository handles it |
|---|---|---|
| 1 | The paper scripts reached the map through a six-folder import chain. `sym_model_adapter.activate()` then overwrote three separate A_old matrix globals with A_sym at run time. | One implementation, `rmsprop_supp.model`. A, beta, 1-beta and eps are passed explicitly through `RMSPropMapSpec`; there are no module globals. |
| 2 | Receipts named `factual_disputes_2026-09-26/code/kernel_long.cpp` as the native kernel. The code that actually ran was `empirical_stages_A_F_2026-09-05/code/kernel.dylib`, built from `kernel.cpp`. | Receipts hash every source file of the package and the workflow file. `reproduce.py` reruns an upstream workflow whose receipt was produced by different sources or has failed checks, and `verify` flags receipts produced by different sources. |
| 3 | Two binary64 values of 1-beta were in use: `1-.98` (`0x1.47ae147ae1480p-6`) and the literal `.02` (`0x1.47ae147ae147bp-6`), 5 ulp apart. Similarly, `1/37.5` and `1e-7/3.75e-6` differ by 1 ulp. | Pinned by bit pattern in `constants.py`. Each kernel states which one it uses. |
| 4 | The h = 1.0514e-6 seed files store h = `0x1.1a3ba86837a38p-20`, one ulp below the common value H = `0x1.1a3ba86837a39p-20`. The legacy attracting torus was solved at the lower value. | Every solve runs at H, and loaders record the stored value. |
| 5 | Several inputs and values were produced by shell heredocs that were never saved as scripts: the master-sweep input table, the h-beta grid, the period-two requalification, the h_c root and the C_NS normal rate +6.086e-2. | Saved as code. The h-beta grid and the master jitter are reproduced bit for bit. The master h grid itself had no recoverable generator, so it is shipped frozen (`inputs/frozen/master_sweep/master_sweep_h.npy`). |
| 6 | C++ build flags were inconsistent. `kernel.cpp` and the Euler and low-dimensional kernels were built with FMA contraction off. The Adam, inside-sweep and `period2` binaries contain FMA instructions. For the master and h-beta sweeps no flags were recorded. | All kernels are ported to numba with `fastmath=False`, and a test checks the assembly for FMA instructions. Where the legacy binary used FMA, a statistical comparison decides the check. |
| 7 | The adaptive-rate receipt hard-coded `final_step = 12326`. | Computed. |
| 8 | Seven figures plotted A_old objects that had only been checked under A_sym: the corner branches, the primary-birth circles, the attracting and saddle tori, the Adam continuation nodes and the beta1 = 0 Adam node. | Recomputed under A_sym. See `docs/VALUE_CHANGES.md`. |
| 9 | Three figures were finished by scripts that edited the PDF files (inset, labels, fonts, colours, a hidden text block), and those scripts needed pypdf and pymupdf. | The edits are produced directly by the plotting code. |
| 10 | 545 code files in `investigations/` hard-code absolute paths. `continue_adam_circles.read_seed` read its seed from the archive snapshot by absolute path, and built the momentum lift with the A_old matrix. | `setup_project_paths()`. The Adam seeds come from the frozen PALC records and are lifted with A_sym. |
| 11 | The installed numba is incompatible with NumPy 2.5. pandas has ABI errors. `adam-followup/.venv` points to another machine. Most paper figures were made with `/usr/local/bin/python3` (Python 3.11.4, NumPy 2.1.2, SciPy 1.15.1, matplotlib 3.9.2); several receipts record a different interpreter. S4, S6 and the Adam figures were drawn with matplotlib 3.11.0 (anaconda). | A pinned environment (`requirements.lock`, Python 3.12) with the same NumPy, SciPy and matplotlib versions as the interpreter that produced most figures. Figures drawn with matplotlib 3.11.0 differ from the regenerated versions only in glyph rendering. |
| 12 | The map is re-implemented in roughly 450 files. | One implementation, tested against exact rational arithmetic. |

## Reported only

The manuscript and `overleaf_ready/` were not edited.

| Id | Finding |
|---|---|
| D1 | The Section 6.4 and Appendix A text says the h = 1.06e-6 exponent is measured "over the final 50,000 P returns". The kernel averages over the final 10,000 P returns (5 blocks of 2,000) after a 2,048-return warm-up. The plotted window is 50,001 P returns. |
| D2 | The Figure 10 counts 800 / 28,045 / 1,910 / 799 / 2 are obtained after the plot script relabels "other" cells. Cells whose tangent underflowed become "origin", and cells with small negative FTLE and a small recurrence error become "period two". The raw classification rule gives 742 / 27,999 / 1,910 / 799 / 106. The text attributes the counts to the Section 5.3.2 rule. |
| D3 | The S2 caption says both components exchanged by G are shown for every family; the script plots one torus component. The option `torus_components='both'` is available. |
| D4 | The Figure 7 caption says the circle gives two section points; the inset draws only the point nearest the torus section. The option `circle_section_points='all_filtered'` is available. |
| D6 | Figure 2 draws fold markers at the nearest continuation node (rho = 2.18904, 13.35159, 4.41042), not at the refined folds (2.188393, 13.351154, 4.410416), which are the values quoted in the text. The option `fold_marker='refined'` is available. |
| D12 | Fonts are mixed. The STIX policy of 2026-09-11 survives only in Figures 2, 9 and 11; the other figures use DejaVu or serif. The option `style='stix_uniform'` is available. |
| D13 | The root script `rmsprop_2d.m` discards 10,000,000 steps, while the Figure 11 caption states 500,000. It reproduces panel (b) only qualitatively. |
| D14 | The Figure 1 caption says reference lines indicate slopes one and two; the published figure has none. The option to draw them exists in `fig01_high_h_scaling`. |
| D15 | In the Figure 11 d = 2 sweep, for 44 values of rho in [0.266, 0.833] the origin orbit's memory underflows to exact zero inside the measured window, so the FTLE is NaN and the published FTLE strip has a gap there. The legacy `d2_xw.csv` has the same 44 NaNs. The workflow records the count and the rho range as exact checks. |
| D16 | Figure style change requested on 2026-09-30: orbit clouds are now drawn in one colour instead of alternating blue and orange by parity. This affects Figs. 10, 16 and 18 and S6–S10, S12, S13 and S15; `coloring='parity'` restores the published style. Two supplement captions refer to the colouring and may need rewording: S15 opens with "Parity-resolved spatial projections", and S9 says "Projected parity separation varies nonmonotonically...". The S7 wording "both parity classes retained" remains accurate, because both classes are still plotted. |
| — | `investigations/symmetric_routes_to_chaos_2026-09-27/code/verify_active_overleaf_figures.py` still asserts a 19/14 main/supplement split; the current split is 18/15, because q3 moved to S3. |
| — | `overleaf_ready/package_manifest.json` records a `main.tex` hash that predates the 2026-09-29 edits. |
| — | Two supplement labels are misspelled: `fig:dam_fixed_h1p92_beta1_node_gallery` and `fig:dam_fixed_h3p00_beta1_node_gallery`. |
| — | `HSTAR = 2e-7/1.18` uses the rounded eigenvalue 1.18. A_sym has the same eigenvalues to about 1e-16, so the effect is negligible. |
| — | `remote_torus_handoff_2026-09-28` builds `kernel.cpp` without `-ffp-contract=off`. On arm64 it would not reproduce `kernel.dylib`. |
