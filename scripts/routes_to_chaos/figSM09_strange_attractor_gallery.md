# Figure SM9: gallery of orbit clouds with positive leading FTLEs

- **Paper:** `supplement.tex`, label `fig:strange-gallery`, asset `Bif-Analysis-Images/strange_attractor_gallery.pdf`.
- **Run:** `python reproduce.py run figSM09_strange_attractor_gallery`.

## Computation

- **Learning rates.** `h = (1.06, 1.1, 1.93, 2.4, 3.0, 6.654) * 1e-6`. These are the products used by the legacy script, which differ from the decimal literals by at most one ulp.
- **Orbits.** One P-orbit of the epsilon-outside map (`A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` via `Options.one_minus_beta = 'runtime'`, `eps = 1e-7`) from `X = (0.3, 0.4, -0.3)`, `W = 0`. The states after P returns 375,001 to 400,000 are kept. The library function is `kernels.trajectories`.
- **Odd parity.** One further G step (`kernels.sweeps.odd_parity_states`) with the literals `.98`/`.02` of the legacy script, with `A X` rounded as the legacy `x @ A.T` (`odd_matvec_order='blas_fma_chain'`).
- **Panel rate.** A separate run from the same start (`panel_rates='long'`, `ensemble.lyapunov_protocols.qr_exponents`) discards 375,000 iterates of `P`, warms up the QR frame for 10^4 iterates of `P` and measures the leading FTLE over 10^7 iterates of `P` in ten blocks of 10^6, reported per iterate of `G`. The QR blocks of the plotted run (final 10,000 P returns, five blocks) are stored as `block_rates_per_P` but are not printed.

The shown states are G steps 750,002 to 800,001, one step after the caption's range (750,001 to 800,000). This matches the legacy script.

The even states come from the kernel with `1-beta = 1.0-0.98`, and the odd states use the literal `0.02` (5 ulp apart). This also matches the legacy script.

The layout follows `a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py`, which restyled the submitted figure. It uses `figsize = (8.2, 5.612)` in (4.6 in times 1.22), `subplots_adjust = (.095, .99, .90, .14, .58, .42)`, two-line titles (`title_lines=2`), math-text tick labels (`math_text_ticks=True`) and `style='paper'` (STIX text that prints at 9 pt at the design width 468 pt, tight bounding box). The regenerated PDF has the page size of the submitted asset (573.8 x 378.1 pt) and is pixel-identical to it at 110 dpi.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/chaotic_gallery_orbits.npz`: `h`, `states` (6,25000,6), `odd`, `block_rates_per_P` (6,5) |
| Output | `data/gallery_exponents.npz`: `h`, `exponents` (6,1), `block_rates` (6,10,1) per G, `final_state` |
| Output | `data/gallery_rates.json` |
| Output | `figures/strange_attractor_gallery.pdf` |
| Quick mode | `quick_last_return = 20,000`, `quick_window = 4,000`, `quick_long_measure = 10,000` |

## Checks

In a full run, `h`, `states`, `odd` and `block_rates_per_P` of `data/chaotic_gallery_orbits.npz` are compared bit for bit with the content hashes of the independent zero-memory manuscript run of 2026-11-18, the arrays of `data/gallery_exponents.npz` are compared bit for bit with the saved 10^7-iteration arrays, and every panel must show a positive leading estimate. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT. These are positive finite-time exponents, not proofs of chaos.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_supplement_nonadam.py`, function `chaos_gallery`.

## Colouring

The orbit points of both parity classes are drawn in one colour, `#145a87`. `Options(coloring='parity')` draws even G steps in blue and odd G steps in orange instead.
