# Figure 17: autonomous Adam in the (h, beta1) plane (Section 9)

- **Paper:** `main.tex`, Section 9, label `fig:adam-h-beta1-diagram`, asset `Adam/h_beta1_atlas.pdf`. The text prints 6,868 / 1,999 / 8,422 / 18,006 samples classified as origin, period two, torus and chaotic.
- **Run:** `python reproduce.py run fig17_adam_h_beta1_atlas`. It requires `compute_adam_atlas`.

## Computation

- **Class map.** The survey of `compute_adam_atlas`: at each of the 195 x 181 grid points of Table SM2, 100,000 iterates of `G_beta1` are discarded and the leading FTLE is measured over the next 10^7 iterates, with the running log sum recorded every 10^6 iterates. The classes follow `eq:survey-classification`.
- **Dashed curve.** The linear stability boundary of the origin, `h = 2 eps (1+beta1)/((1-beta1) lambda_max)`, derived in Section SM9.6 for epsilon-outside Adam without bias correction. Bock and Weiss (Corollary III.5) prove local exponential convergence below it for `0 < beta1 < 1`. The curve uses the legacy constants `2e-7` and `1.18`; A_sym's largest eigenvalue equals 1.18 to about 1e-16.
- **Panels A-F.** Orbits recomputed from `X = (0.3, 0.4, -0.3)`, `M = W = 0` at `(h/1e-6, beta1) = (1.05, 0), (1.92, 0), (1.92, 0.02), (3.00, 0.30), (2.40, 0.75), (3.00, 0.40)`, with 100,000 discarded iterates and 240,000 more (50,000 at `h = 1.05e-6`), as in Table SM10. The orbits use the fused multiply-adds of the legacy clang build (`fp_contract='legacy_clang'`). Labelled dots mark the six samples on the class map.

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/adam_atlas/paper/data/paper_survey.npz` |
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `figures/h_beta1_atlas.pdf` |

## Checks

The workflow checks that the class map has 195 x 181 grid points. The survey itself is checked in `compute_adam_atlas`. The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../../docs/VERIFICATION_REPORT.md).

Evidence: REPRODUCIBLE_FLOATING_POINT. This is a finite-time classification. It does not prove chaos, tori or attraction.

**Legacy source:** `plot_asym_adam_atlas_gallery.py` (`atlas`).

## Colouring

The orbit points of both parity classes are drawn in one colour, `#145a87`. `Options(coloring='parity')` draws even G steps in blue and odd G steps in orange instead.
