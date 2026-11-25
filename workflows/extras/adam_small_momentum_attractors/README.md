# Figure 16: small-momentum Adam orbit clouds at h = 1.92e-6 (Section 8)

- **Paper:** `main.tex`, label `fig:adam-small-chaos`, asset `Adam/small_momentum_attractors.pdf`. The text prints the leading exponents 0.00155, 0.00331 and 0.00637 per Adam step at `beta1 = 0, 0.01, 0.02`, "on the separate 8,000-step atlas windows".
- **Run:** `python reproduce.py run adam_small_momentum_attractors [--quick]`. It requires `adam_gallery` and `adam_atlas`.

## Computation

- **Panels.** `plotting.adam.run_gallery` with the `h = 1.92e-6` orbits of `workflows/shared/adam_gallery` at `beta1 = 0, .01, .02`. Each starts at `X = (0.3, 0.4, -0.3)`, `M = 0`, `W = (0.2, 0.2, 0.2)`, discards 100,000 steps and runs 240,000 more. Every fourth G step of each parity class among the last 50,000 is drawn.
- **Exponents.** The atlas rows of `workflows/shared/adam_atlas` (12,000 discarded, 8,000 measured G steps).
- **Statistical reference.** 64 consecutive 8,000-step windows after the same 12,000-step burn (`kernels.adam.adam_ftle_windows`). Window 0 equals the atlas exponent bit for bit.

## How the printed exponents are checked

An 8,000-step exponent of a chaotic orbit fluctuates from window to window. The standard deviation here is about 1.2e-3 to 1.5e-3. The printed values come from an FMA-contracted build of the legacy program. The FMA-free computation, which equals an FMA-free rebuild of that program, gives other samples:

| `beta1` | printed | recomputed | 64-window mean | window std |
|---|---|---|---|---|
| 0 | 0.00155 | 0.00102 | 0.00252 | 0.00148 |
| 0.01 | 0.00331 | 0.00471 | 0.00585 | 0.00122 |
| 0.02 | 0.00637 | 0.00453 | 0.00629 | 0.00125 |

The paper's claim, a positive exponent and so the chaotic class, is decided by the window mean exceeding 1e-3 by more than 3 standard errors. The printed digits are decided by the `legacy_clang` exponents. The distance of a single window value from the window mean is recorded as info only: a band of plus or minus 3 window standard deviations from one run is too wide to decide anything (for `beta1 = 0` it contains zero).

## Verification (full run)

| Check | Mode | Result |
|---|---|---|
| `h`, `beta1` list, stride; upstream burn / measure / kept | config | pass |
| window 0 equals the atlas exponent | exact | pass |
| FMA-free atlas exponent rounds to the printed value | rounds_to, non-decisive | warn at all three momenta (FMA; see above) |
| distance of the printed and recomputed single-window exponents from the window mean, in window std | info | 0.65, 2.08, 0.06 (printed); 1.01, 0.94, 1.41 (recomputed) |
| window mean minus 3 standard errors above the chaos threshold 1e-3 | statistical | pass (0.00196, 0.00539, 0.00583) |
| FMA-free atlas exponents equal the FMA-free rebuild values | bitwise, non-decisive | pass on arm64 |
| exponent window (12,000 burn, 8,000 steps) equals the atlas window | config | pass |
| per panel: cloud mean/std within 2%; occupancy ratio within a factor 1.33 | statistical | pass |
| companion: each panel orbit equals the legacy orbit (content SHA-256) | bitwise, decisive | pass (3/3) |
| companion: `legacy_clang` atlas exponent rounds to the printed value and equals the legacy atlas row | rounds_to and exact, decisive | pass (0.0015497, 0.0033088, 0.0063678) |

## Arithmetic (`fp_contract`)

- **`fp_contract='off'` (default).** Plots the FMA-free reference arithmetic. Its printed-digit checks are warns.
- **`fp_contract='legacy_clang'`.** Uses the orbits and atlas exponents recomputed with the fused multiply-adds of the legacy clang build. This regenerates the published panels bit for bit and gives exactly the printed exponents, as decisive checks.
- **Companion figure.** With the default options the companion `small_momentum_attractors_legacy_clang.pdf` and its decisive checks are produced as well. The published PDF was rendered by Matplotlib 3.11.0, the pinned environment has 3.9.2, so only text glyph placement differs.

| | |
|---|---|
| Inputs | `outputs/adam_gallery/v1/data/adam_gallery.npz` and `adam_gallery_legacy_clang.npz`; `outputs/adam_atlas/v1/data/adam_atlas.npz` and `adam_atlas_legacy_clang.npz` |
| Outputs | `figures/small_momentum_attractors.pdf`, `figures/small_momentum_attractors_legacy_clang.pdf` (companion), `data/ftle_windows.npz` |
| Runtime | 0.5 s, quick 0.3 s (latest receipts; wall time depends on machine load) (quick: 4 windows of 2,000 steps, exponent checks skipped) |

Evidence: REPRODUCIBLE_FLOATING_POINT. The exponents are positive finite-time exponents, not a proof of chaos.

**Legacy source:** `plot_asym_adam_atlas_gallery.py` (`gallery`) and `asym_adam_atlas.cpp`.

## Colouring

The orbit points are drawn in one colour, `#145a87`. The published figure coloured the two parity classes of the period-two alternation differently: blue for even G steps, orange for odd. Where the two classes overlap, those colours mixed into brown.

The plotted points are the same in both styles, so only the colouring differs. `Options(coloring='parity')` restores the published colouring. This change was requested on 2026-09-30.
