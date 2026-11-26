# Figure SM8: epsilon-inside sequential bifurcation diagram

- **Paper:** `supplement.tex`, label `fig:epsilon-inside-bifurcation-atlas`, asset `Parameter-Survey/epsilon_inside_bifurcation_atlas.pdf`. Text line 111 reads: "invariant circles near `rho_I = 2` and chaotic dynamics near `rho_I = 4`".
- **Run:** `python reproduce.py run figSM08_epsilon_inside_atlas`.

## Computation

The library function is `kernels.sweeps.inside_sweep`, a numba port of `asym_inside_sweep.cpp`. `A`, `b2 = .98` and `eps = 1e-7` come from `asym_adam_atlas.cpp`.
- **Grid.** `h_i = (0.006 i)/9998` for `i = 0..9998`.
- **Carried state.** One state starts at `X = 1e-8` in every coordinate and `W = 0`, and is carried through the rows. Before row `i`, `X_j += 1e-8 sin((i+1)(j+1))`. Then 50,150 steps are taken:

```
g = A X,   W' = sqrt(b2 W*W + (1-b2) g*g),   X' = X - g/sqrt(W'*W' + eps/h^2)
```

  Here `1-b2 = 1.0-0.98` at run time (`sweep.one_minus_beta`), and `X' = X` at `h = 0`. The last 150 values of `X_1` are recorded.
- **Figure.** The figure is drawn from the legacy-arithmetic sweep described below (`figure_sweep='legacy_clang'`).
- **Threshold.** `h_{*,I} = 2 sqrt(1e-7)/1.18` and `rho_I = h/h_{*,I}`.

**Legacy-arithmetic sweep.** The legacy binary was compiled by clang with its default `-ffp-contract=on`, which fuses four multiply-adds, choosing the left product when both addends are products:

```
X_j += amp sin(...)                     -> fma(amp, sin(...), X_j)
g_j = A_j0 X_0 + A_j1 X_1 + A_j2 X_2    -> fma(A_j2, X_2, fma(A_j0, X_0, A_j1 X_1))
b2 W W + (1-b2) g g                     -> fma(b2 W, W, ((1-b2) g) g)
W' W' + eps/(h h)                       -> fma(W', W', eps/(h h))
```

The sweep is repeated with `fp_contract='legacy_clang'`, which emulates these with `kernels._jit.llvm_fma`. The jitter fusion alone changes no stored value. The FMA-free sweep is saved as well.

**Supplementary diagnostics.** These are new A_sym computations of the text's `rho_I` statements. Their values are recorded in `data/inside_summary.json`.
- **Circle onset.** The first `rho_I > 1.2` where the sweep's period-two defect `max_k |X_1(k+2) - X_1(k)|` exceeds `1e-6`.
- **FTLE classes.** `ensemble.batch_ftle` runs inside lanes from `X = (0.3, 0.4, -0.3)`, `W = 0` on `rho_I = 1.5, 1.6, ..., 5.1` (50,000 + 20,000 steps, `1-beta = 1.0-0.98`) and records the first near-neutral lane and the first positive-block-robust lane.

**Figure layout.** The layout follows `a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py`, which restyled the submitted figure. It uses `figsize = (8.2, 6.2)` in, math-text tick labels (`math_text_ticks=True`) and `style='paper'` (STIX text that prints at 9 pt at the design width 468 pt, tight bounding box). The y-limits are the limits Matplotlib autoscaled for the published figure from the legacy (contracted) data (`Options.ylims`; `None` autoscales). The published PDF was written by Matplotlib 3.11.0; this workflow uses 3.9.2. The regenerated PDF has the page size of the submitted asset (592.8 x 448.2 pt) and is pixel-identical to it at 110 dpi.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Output | `data/inside_sweep.npz`: `h`, `x1` (9999,150), `final_state` |
| Output | `data/A_sym_inside_sweep.bin`: FMA-free sweep in the legacy (`h`, `X_1`) layout |
| Output | `data/inside_sweep_legacy_clang.npz`: legacy-arithmetic sweep |
| Output | `data/inside_ftle.npz` |
| Output | `data/inside_summary.json` |
| Output | `figures/epsilon_inside_bifurcation_atlas.pdf` |
| Runtime | about 25 s: 11 s FMA-free sweep, 13 s legacy-arithmetic sweep, 2 s FTLE. Quick mode (`quick_stop = 600` rows; FTLE `quick_ftle_burn/measure/tail = 5,000/2,000/128`) takes about 2 s. |

## Checks

| Check | Mode | Reference |
|---|---|---|
| 9,999 rates, amplitude `1e-8`, 50,000 + 150 steps, axis from `h = 0` | config | caption |
| `h_{*,I}` equals the legacy `HSTAR_I`; sweep and FTLE 1-beta `1.0-0.98` | config | legacy plot script, C++ and `run_comparison.py` source text |
| sweep finite | exact | The C++ sweep has no finiteness gate. |
| arrays of `inside_sweep_legacy_clang.npz` and `inside_ftle.npz` (full run) | bitwise | content hashes of the independent zero-memory manuscript run of 2026-11-18 |

The checks and their results are listed in [`docs/VERIFICATION_REPORT.md`](../../docs/VERIFICATION_REPORT.md).

Reference values come from `reference/printed_values/figSM08_epsilon_inside_atlas.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed).

Evidence: REPRODUCIBLE_FLOATING_POINT. Positive finite-time exponents are not a proof of chaos.

**Legacy sources:** `asym_inside_sweep.cpp`, `asym_adam_atlas.cpp` and `plot_asym_supplement_nonadam.py` (function `inside`), in `investigations/symmetric_routes_to_chaos_2026-09-27/code/`.
