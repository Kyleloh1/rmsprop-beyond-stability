# Figure SM9: gallery of orbit clouds with positive leading FTLEs

- **Paper:** `supplement.tex`, label `fig:strange-gallery`, asset `Bif-Analysis-Images/strange_attractor_gallery.pdf`.
- **Run:** `python reproduce.py run strange_attractor_gallery`.

## Manuscript protocol (`reproduce.py run`)

The orbits start from `X = (0.3, 0.4, -0.3)`, `W = 0`, and the plotted states are those of the v1 window below. The panel exponents come from a separate run from the same start (`panel_rates='long'`): 375,000 iterates of `P` are discarded, the QR frame is warmed up for 10^4 iterates of `P`, and the leading FTLE is measured over 10^7 iterates of `P` in ten blocks of 10^6, reported per iterate of `G` (`ensemble.lyapunov_protocols.qr_exponents`). The full manuscript run compares these exponents bit for bit with the saved 10^7-iteration arrays. The sections below describe the non-paper (v1) defaults, whose panel rates use the final 10,000 returns of `P` in five blocks.

## Computation (v1 defaults)

- **Learning rates.** `h = (1.06, 1.1, 1.93, 2.4, 3.0, 6.654) * 1e-6`. These are the products used by the legacy script, which differ from the decimal literals by at most one ulp.
- **Orbits.** One P-orbit of the epsilon-outside map (`A = A_sym`, `beta = 0.98`, `1-beta = 1.0-0.98` via `Options.one_minus_beta = 'runtime'`, `eps = 1e-7`) from the canonical start. The states after P returns 375,001 to 400,000 are kept. The library function is `kernels.trajectories`.
- **Odd parity.** One further G step (`kernels.sweeps.odd_parity_states`) with the literals `.98`/`.02` of the legacy script. By default `A X` is summed left to right; `odd_matvec_order='blas_fma_chain'` reproduces the legacy `x @ A.T` rounding.
- **Colours.** Even states are blue and odd states are orange.
- **Panel rate.** `lambda-hat_1 = mean(block rates per P)/2` per G step, from the QR blocks of the final 10,000 P returns.

The shown states are G steps 750,002 to 800,001, one step after the caption's range (750,001 to 800,000). This matches the legacy script.

The even states come from the kernel with `1-beta = 1.0-0.98`, and the odd states use the literal `0.02` (5 ulp apart). This also matches the legacy script.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/chaotic_gallery_orbits.npz`: `h`, `states` (6,25000,6), `odd`, `block_rates_per_P` (6,5) |
| Output | `data/gallery_rates.json` |
| Output | `figures/strange_attractor_gallery.pdf` |
| Runtime | about 1 s. Quick mode (`quick_last_return = 20,000`, `quick_window = 4,000`) takes under 1 s. |

## Verification (latest full run: 23 pass)

| Check | Mode | Reference |
|---|---|---|
| `h` within `h_rtol = 1e-15` of the caption, start, 750,000 discarded and 50,000 shown G states | config | caption |
| trajectory 1-beta `1.0-0.98`; odd-parity 1-beta `0.02` | config | legacy `kernel.cpp` and plot-script source text |
| `h`, `states`, `block_rates_per_P` | bitwise | content SHA-256 of legacy `A_sym_chaotic_gallery_orbits.npz` |
| panel rates 0.0045, 0.0056, 0.0022, 0.0064, 0.0043, 0.0050 | rounds_to | panel titles of the published asset |
| panel rates versus the legacy receipt, relative band 0.3 | statistical | plausibility band for finite-time chaotic exponents (the bitwise checks above are decisive) |
| all block rates positive; `max |X_i| < 2` | statistical | text before the caption: bounded clouds with positive FTLEs |

The legacy script did not save its odd states, so there is no bitwise check of the odd parity.

**Figure.** The published PDF was written by Matplotlib 3.11.0 (`/opt/anaconda3`); this workflow uses the pinned 3.9.2, and the small pixel differences come from that. Drawing this workflow's arrays with the legacy plotting code under Matplotlib 3.11.0 reproduces the published PDF pixel for pixel at the comparison resolution. This holds with either odd-parity rounding.

**Submitted manuscript (`python reproduce.py run strange_attractor_gallery`).** The submitted figure was restyled by `a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py`. `PAPER_OPTIONS` sets `odd_matvec_order='blas_fma_chain'` (the odd parity rounded as the legacy `x @ A.T`), `figsize = (8.2, 5.612)` in (4.6 in times 1.22), `subplots_adjust = (.095, .99, .90, .14, .58, .42)`, two-line titles (`title_lines=2`), math-text tick labels (`math_text_ticks=True`) and `style='paper'` (STIX text that prints at 9 pt at the design width 468 pt, tight bounding box). The regenerated PDF has the page size of the submitted asset (573.8 x 378.1 pt) and is pixel-identical to it at 110 dpi.

Reference values come from `reference_values.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. These are positive finite-time exponents, not proofs of chaos.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_supplement_nonadam.py`, function `chaos_gallery`.

## Colouring

The orbit points are drawn in one colour, `#145a87`. The published figure coloured the two parity classes of the period-two alternation differently: blue for even G steps, orange for odd. Where the two classes overlap, those colours mixed into brown.

The plotted points are the same in both styles, so only the colouring differs. `Options(coloring='parity')` restores the published colouring. This change was requested on 2026-09-30.
