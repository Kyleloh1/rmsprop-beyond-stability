# Figure S5: epsilon-inside sequential bifurcation diagram

- **Paper:** `supplemetary.tex`, label `fig:epsilon-inside-bifurcation-atlas`, asset `Parameter-Survey/epsilon_inside_bifurcation_atlas.pdf`. Text line 111 reads: "invariant circles near `rho_I = 2` and chaotic dynamics near `rho_I = 4`".
- **Run:** `python reproduce.py run epsilon_inside_atlas [--quick]`

## Computation

The library function is `kernels.sweeps.inside_sweep`, a numba port of `asym_inside_sweep.cpp`. `A`, `b2 = .98` and `eps = 1e-7` come from `asym_adam_atlas.cpp`.
- **Grid.** `h_i = (0.006 i)/9998` for `i = 0..9998`.
- **Carried state.** One state starts at `1e-8` in every coordinate and is carried through the rows. Before row `i`, `X_j += 1e-8 sin((i+1)(j+1))`. Then 50,150 steps are taken:

```
g = A X,   W' = sqrt(b2 W*W + (1-b2) g*g),   X' = X - g/sqrt(W'*W' + eps/h^2)
```

  Here `1-b2 = 1.0-0.98` at run time (`sweep.one_minus_beta`), and `X' = X` at `h = 0`. The last 150 values of `X_1` are recorded.
- **Figure.** The figure is drawn from the FMA-free sweep by default; `figure_sweep='legacy_clang'` draws the legacy-arithmetic sweep instead, as the submitted figure does.
- **Threshold.** `h_{*,I} = 2 sqrt(1e-7)/1.18` and `rho_I = h/h_{*,I}`.

**Legacy-arithmetic tier (opt-in, on by default: `legacy_contract_check`).** The legacy binary was compiled by clang with its default `-ffp-contract=on`, which fuses four multiply-adds, choosing the left product when both addends are products:

```
X_j += amp sin(...)                     -> fma(amp, sin(...), X_j)
g_j = A_j0 X_0 + A_j1 X_1 + A_j2 X_2    -> fma(A_j2, X_2, fma(A_j0, X_0, A_j1 X_1))
b2 W W + (1-b2) g g                     -> fma(b2 W, W, ((1-b2) g) g)
W' W' + eps/(h h)                       -> fma(W', W', eps/(h h))
```

The sweep is repeated with `fp_contract='legacy_clang'`, which emulates these with `kernels._jit.llvm_fma`. It reproduces the legacy `A_sym_inside_sweep.bin` bit for bit. The jitter fusion alone changes no stored value.

**Supplementary diagnostics.** These are new A_sym computations that make the text's `rho_I` statements checkable.
- **Circle onset.** The first `rho_I > 1.2` where the sweep's period-two defect `max_k |X_1(k+2) - X_1(k)|` exceeds `1e-6`.
- **FTLE classes.** `ensemble.batch_ftle` runs inside lanes from the canonical start on `rho_I = 1.5, 1.6, ..., 5.1` (50,000 + 20,000 steps, `1-beta = 1.0-0.98`) and records the first near-neutral lane and the first positive-block-robust lane.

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

## Verification (latest full run: 16 pass, 1 warn, 1 info; quick: 10 pass, 1 warn)

| Check | Mode | Reference |
|---|---|---|
| 9,999 rates, amplitude `1e-8`, 50,000 + 150 steps, axis from `h = 0` | config | caption |
| `h_{*,I}` equals the legacy `HSTAR_I`; sweep and FTLE 1-beta `1.0-0.98` | config | legacy plot script, C++ and `run_comparison.py` source text |
| sweep finite | exact | The C++ sweep has no finiteness gate. |
| FMA-free sweep bytes versus the legacy file | bitwise, **warn** (non-decisive) | Differs because the legacy binary used FMA contraction; the envelope decides. |
| legacy-clang sweep versus the legacy file (quick mode: first 600 rows) | bitwise (decisive, legacy-arithmetic tier) | SHA-256 of legacy `A_sym_inside_sweep.bin` |
| rows identical between the two sweeps (903) | info | |
| envelope: every populated legacy bin compared, none one-sided | exact | legacy envelope |
| quantile envelope (1%, 50%, 99%) of `X_1` in 60 bins of width `1e-4`: max difference `<= 0.15` (observed 0.031), at least 85% of bins within `0.05` (observed 100%) | statistical (decisive) | envelope of the legacy file, computed independently by the builder with `np.quantile` |
| circle onset `rho_I` in `[1.9, 2.2]` (2.043) | statistical | text line 111 |
| first near-neutral FTLE `rho_I` in `[1.9, 2.3]` (2.1) | statistical | text line 111 |
| first positive-block-robust FTLE `rho_I` in `[3.8, 4.3]` (4.1) | statistical | text line 111 and caption |

**Figure.**
- The y-limits are the limits Matplotlib autoscaled for the published figure from the legacy (contracted) data (`Options.ylims`; `None` autoscales). The extreme chaotic samples of the FMA-free sweep differ slightly.
- The published PDF was written by Matplotlib 3.11.0; this workflow uses 3.9.2.

**Submitted manuscript (`python reproduce.py paper epsilon_inside_atlas`).** The submitted figure was restyled by `a_current_draft_paper/reports/supplement_tone_typography_2026-10-08/replot.py` from the legacy-arithmetic sweep. `PAPER_OPTIONS` sets `figure_sweep='legacy_clang'` (the sweep of the legacy-arithmetic tier, bit for bit the legacy file), `figsize = (8.2, 6.2)` in, math-text tick labels (`math_text_ticks=True`) and `style='paper'` (STIX text that prints at 9 pt at the design width 468 pt, tight bounding box). The checks are the same as in the default run. The regenerated PDF has the page size of the submitted asset (592.8 x 448.2 pt) and is pixel-identical to it at 110 dpi.

Reference values come from `reference_values.json`, built by `maintainers/reference_builders/build_reference_values_sweeps.py`.

Evidence: REPRODUCIBLE_FLOATING_POINT. Positive finite-time exponents are not a proof of chaos.

**Legacy sources:** `asym_inside_sweep.cpp`, `asym_adam_atlas.cpp` and `plot_asym_supplement_nonadam.py` (function `inside`), in `investigations/symmetric_routes_to_chaos_2026-09-27/code/`.
