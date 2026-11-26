# Figure 17: autonomous Adam in the (h, beta1) plane (Section 9)

- **Paper:** `main.tex`, Section 9, label `fig:adam-h-beta1-diagram`, asset `Adam/h_beta1_atlas.pdf`. The text prints 6,868 / 1,999 / 8,422 / 18,006 samples classified as origin, period two, torus and chaotic. In the 2026-09-30 manuscript this was Figure 18, with panels A-E and the counts 6,867 / 1,975 / 7,074 / 19,348 / 31.
- **Run:** `python reproduce.py run adam_h_beta1_atlas`. It requires `adam_atlas` and `adam_gallery`.

## Manuscript protocol (`reproduce.py run`)

- **Class map.** The `adam_atlas` paper survey: at each of the 195 x 181 grid points of Table SM2, 100,000 iterates of `G_beta1` are discarded and the leading FTLE is measured over the next 10^7 iterates, with the running log sum recorded every 10^6 iterates. The classes follow `eq:survey-classification`.
- **Dashed curve.** The linear stability boundary of the origin, `h = 2 eps (1+beta1)/((1-beta1) lambda_max)`, derived in Section SM9.6 for epsilon-outside Adam without bias correction. Bock and Weiss (Corollary III.5) prove local exponential convergence below it for `0 < beta1 < 1`.
- **Panels A-F.** Orbits recomputed from `X = (0.3, 0.4, -0.3)`, `M = W = 0` at `(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30), (2.40, 0.75), (3.00, 0.40)`, with 100,000 discarded iterates and 240,000 more (50,000 at `h = 1.05e-6`), as in Table SM10.
- **Arithmetic.** `PAPER_OPTIONS` sets `fp_contract='legacy_clang'`.

The sections below describe the non-paper (v1) defaults.

## Computation

- **Class map.** Taken from `workflows/adam/adam_atlas`, with columns sorted by `h` as in the legacy plot.
- **Dashed curve.** `h = 2 eps (1+beta1)/((1-beta1) lambda_max)`, the linear stability boundary of the origin. It uses the legacy constants `2e-7` and `1.18`; A_sym's largest eigenvalue equals 1.18 to about 1e-16, and this is checked.
- **Panels A-E.** Orbits from `workflows/adam/adam_gallery` at `(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30), (3.00, 0.90)`.

## Verification (full run)

| Check | Mode | Result |
|---|---|---|
| portraits, threshold constants, grid, `h` range | config | pass |
| threshold `lambda_max` vs A_sym | tolerance 1e-14 | pass |
| class counts within per-class bands max(1% of the printed count, 3 cells) (reference_values.json `count_bands`) | statistical | pass (6,867 / 1,975 / 7,067 / 19,355 / 31) |
| class counts equal the FMA-free rebuild counts | bitwise, non-decisive | pass on arm64 |
| portrait cloud mean/std within 2% of legacy | statistical | pass |
| portrait occupancy ratio within a factor 1.33 | statistical | B-D pass; **warn** for panel A (`h = 1.05e-6`, `beta1 = 0`, ratio 1.75, rounding-sensitive); E is at the origin (skipped) |
| companion: `legacy_clang` class counts equal the printed counts | exact | pass (6,867 / 1,975 / 7,074 / 19,348 / 31) |
| companion: every portrait equals the legacy orbit (content SHA-256) | bitwise, decisive | pass (5/5) |

**Rounding-sensitive panel A.** In the default FMA-free arithmetic, panel A shows a different coexisting attractor than the published figure. The FMA-contracted legacy orbit settles on a thin invariant curve, and the FMA-free orbit from the same start on a thicker band. Both have near-zero exponents and persist for at least 20 million steps. The printed counts come from the FMA-contracted build, and the FMA change alone moves 609 cells between the circle/torus and chaotic classes (net 7). See `workflows/adam/adam_atlas/README.md` and `workflows/adam/adam_gallery/README.md`.

## Arithmetic (`fp_contract`)

- **`fp_contract='off'` (default).** Draws the FMA-free reference arithmetic.
- **`fp_contract='legacy_clang'`.** Draws the atlas and orbits recomputed with the fused multiply-adds of the legacy clang build. This regenerates the published figure exactly: counts equal the printed ones and every portrait is bitwise equal to the legacy orbit.
- **Companion figure.** With the default options the companion `h_beta1_atlas_legacy_clang.pdf` and its checks are produced as well. The published PDF was rendered by Matplotlib 3.11.0, the pinned environment has 3.9.2, so only text glyph placement differs; the class map and portraits are pixel-identical.

| | |
|---|---|
| Inputs | `outputs/adam_atlas/v1/data/adam_atlas.npz` and `adam_atlas_legacy_clang.npz`; `outputs/adam_gallery/v1/data/adam_gallery.npz` and `adam_gallery_legacy_clang.npz` |
| Outputs | `figures/h_beta1_atlas.pdf`, `figures/h_beta1_atlas_legacy_clang.pdf` (companion) |
| Runtime | 0.5 s, quick 0.4 s (latest receipts; wall time depends on machine load) |

Evidence: REPRODUCIBLE_FLOATING_POINT. This is a finite-time classification. It does not prove chaos, tori or attraction.

**Legacy source:** `plot_asym_adam_atlas_gallery.py` (`atlas`).

## Colouring

The orbit points are drawn in one colour, `#145a87`. The published figure coloured the two parity classes of the period-two alternation differently: blue for even G steps, orange for odd. Where the two classes overlap, those colours mixed into brown.

The plotted points are the same in both styles, so only the colouring differs. `Options(coloring='parity')` restores the published colouring. This change was requested on 2026-09-30.
