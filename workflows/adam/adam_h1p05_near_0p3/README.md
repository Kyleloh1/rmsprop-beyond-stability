# Figure SM16: autonomous-Adam orbit clouds at h = 1.05e-6

- **Paper:** supplement Figure SM16 (Figure S13 of the 2026-09-30 manuscript), label `fig:supp-adam_fixed_h1p05_beta1_near_0p3_attractors`, asset `Adam/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf`.
- **Run:** `python reproduce.py run adam_h1p05_near_0p3`. It requires `adam_gallery`.

## Computation

A thin call of `plotting.adam.run_gallery`. The panels are the `h = 1.05e-6` orbits of `workflows/adam/adam_gallery` at `beta1 = 0.27, 0.272, 0.274, 0.276, 0.278, 0.28`:
- map: `G_beta1` with `A = A_sym`, `beta2 = 0.98`, `eps = 1e-7`;
- start: `X = (0.3, 0.4, -0.3)`, `M = 0`, `W = (0.2, 0.2, 0.2)`;
- window: 100,000 discarded G steps, then 50,000 more.

Each panel draws the X1-X2 projection of the final 50,000 states. G steps 0, 4, 8, ... are blue and 1, 5, 9, ... orange, so every fourth G step of each parity class is shown. The layout is the legacy one: 3 columns, 6.8 x 1.85 in per row, DejaVu Serif 8 pt, 300 dpi rasterized scatter.

## Arithmetic (`fp_contract`)

- **`'off'` (default).** The FMA-free reference arithmetic.
- **`'legacy_clang'`.** The orbits recomputed with the fused multiply-adds of the legacy Apple clang build (`data/adam_gallery_legacy_clang.npz`). This regenerates the published panels exactly (checked bit for bit) and exists only for that purpose.

Command to regenerate the published panels (after running `adam_gallery`):

```
python -c "import runpy; m = runpy.run_path('workflows/adam/adam_h1p05_near_0p3/workflow.py'); m['run'](m['Options'](fp_contract='legacy_clang'))"
```

The published PDFs were rendered by Matplotlib 3.11.0, the pinned environment has 3.9.2, so only text glyph placement differs.

## Inputs and outputs

| | |
|---|---|
| Input | `outputs/adam_gallery/v1/data/adam_gallery.npz` (or `adam_gallery_legacy_clang.npz`) |
| Output | `figures/adam_fixed_h1p05_beta1_near_0p3_attractors.pdf` |
| Output | `figures/adam_fixed_h1p05_beta1_near_0p3_attractors_legacy_clang.pdf` (companion, `fp_contract='legacy_clang'`) |
| Runtime | 0.5 s, quick 0.4 s (latest receipts; wall time depends on machine load) |

## Verification (full run, default options)

| Check | Mode | Reference | Result |
|---|---|---|---|
| `h`, `beta1` list, plotted stride 4 | config | caption (reference_values.json `caption`) | pass |
| upstream burn 100,000 / measure 50,000 / kept 50,000 | config | caption | pass |
| per panel: mean and std of X1, X2 within 2% of the legacy scale | statistical | legacy `A_sym_adam_gallery.bin` | pass |
| per panel: occupied cells (200 x 200 grid over the legacy box) within a factor 1.33 of legacy | statistical | legacy `A_sym_adam_gallery.bin` | pass, except **warn at `beta1 = 0.272`** (ratio 1.79; rounding-sensitive, see below) |
| companion figure: each of the 6 panel orbits equals the legacy orbit (content SHA-256) | bitwise, decisive | legacy `A_sym_adam_gallery.bin` | pass |
| with `fp_contract='legacy_clang'`: each panel orbit equals the legacy orbit | bitwise, decisive | legacy `A_sym_adam_gallery.bin` | pass (verified) |

The calibration of the statistical bands is in `workflows/adam/adam_gallery/README.md` and `diagnostics/clouds.py`. The reference values are built from the legacy data by `build_reference_values_adam.py` (a maintainer script, not distributed). A swap of the two parity colours relative to the paper is expected: which component is visited at even G steps depends on the transient.

**Rounding-sensitive panel.** At `h = 1.05e-6`, `beta1 = 0.272`, the FMA-free orbit from the caption's start settles on a different coexisting attractor than the published orbit. The legacy panel is thinner; both orbits have near-zero exponents and stay on their attractor for at least 20 million steps (checked for `beta1 = 0`). This is rounding-sensitive multistability. The occupancy check of this panel is therefore a non-decisive warn. The `legacy_clang` companion reproduces the published orbit bit for bit.

Evidence: REPRODUCIBLE_FLOATING_POINT. The panels are post-transient floating-point orbit clouds, not validated attractors.

**Legacy source:** `investigations/symmetric_routes_to_chaos_2026-09-27/code/plot_asym_adam_atlas_gallery.py` (`gallery`) and `asym_adam_gallery.cpp`.

## Colouring

The orbit points are drawn in one colour, `#145a87`. The published figure coloured the two parity classes of the period-two alternation differently: blue for even G steps, orange for odd. Where the two classes overlap, those colours mixed into brown.

The plotted points are the same in both styles, so only the colouring differs. `Options(coloring='parity')` restores the published colouring. This change was requested on 2026-09-30.
