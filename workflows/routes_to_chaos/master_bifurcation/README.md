# Figure 3: sequential bifurcation diagram and FTLE strip (Section 7)

- **Paper:** `main.tex`, Section 7, label `fig:rmsprop-master-bifurcation-diagram`, asset `Bif-Analysis-Images/rmsprop_bifurcation_ftle.pdf`. Section SM3.4 ("Bifurcation diagram") gives the settings.
- **Run:** `python reproduce.py run master_bifurcation`.

## Manuscript protocol (`reproduce.py run`)

- **Panel (a).** The carried sweep starts at `X_0 = 1e-8 (1, 1, 1)`, `W_0 = 0`, with no memory floor before the first run, and is carried through the 9,000 rates with 50,000 discarded iterates of `G` and 150 plotted values of `X_1` per rate.
- **Panel (b).** The long-protocol curve of the upstream `lyapunov_protocols` at the 336 rates: each run starts from `X = (0.3, 0.4, -0.3)`, `W = 0`, discards 1.6e7 iterates of `P`, warms up the QR frame for 10^4 iterates of `P` and measures the leading FTLE over 10^7 iterates of `P` in ten blocks of 10^6, reported per iterate of `G`. No class markers are drawn.
- The full manuscript run compares the carried sweep with the zero-memory manuscript run and the plotted rates bit for bit with the saved 10^7-iteration arrays.

The sections below describe the non-paper (v1) defaults.

## Computation

**Panels (a), (c), (d): sequential sweep.** The library function is `kernels.sweeps.master_sweep`, a numba port of `asym_master_sweep.cpp`.
- **Grid.** The 9,000 learning rates are frozen in `inputs/frozen/master_sweep/master_sweep_h.npy`.
- **Jitter.** Per-row jitter is `1e-8 (U - 0.5)` with `U = np.random.default_rng(20260928).random((9000, 3))` (`master_sweep_input_table`). This reproduces the legacy input file byte for byte.
- **Carried state.** One state starts at `1e-8` in every coordinate and is carried through the rows. Before each row, `X += jitter` and `W = fmax(W, 1e-8)`. Then 50,150 steps are taken:

```
g = A X,   W = sqrt(0.98 W*W + 0.02 g*g),   X = X - g/(W + 1e-7/h)
```

  `1-beta` is the literal `0.02` of the C++ source (`sweep.one_minus_beta`). The last 150 values of `X_1` are recorded. A non-finite state raises `NonFiniteSweep`, where the C++ program exits.

**Panel (b): FTLE strip.** The library function is `ensemble.batch_ftle`, a NumPy port of `run_batch` in `comparison-experiments/run_comparison.py`.
- **Lanes.** 336 lanes on `unique(linspace(0.1e-6, 3e-6, 320) U 16 event values)`, all from the canonical start.
- **Constants.** `1-beta = 1.0-0.98` at run time (`ftle.one_minus_beta`).
- **Steps.** 50,000 discarded and 20,000 measured G steps, 4 blocks.
- **Summation.** `A X` is summed left to right, the FMA-free reference.
- **Markers.** Red markers show lanes whose exponent exceeds `1e-3` with every block positive.

**Legacy-arithmetic tier (opt-in, on by default: `legacy_blas_check`).** The strip is repeated with the legacy Accelerate rounding of `x @ A.T`: `blas_fma_chain`, that is `fma(a_i2, x_2, fma(a_i1, x_1, a_i0 x_0))`.

## Inputs and outputs

| | |
|---|---|
| Input | `inputs/frozen/model/exact_model.json` |
| Input | `inputs/frozen/master_sweep/master_sweep_h.npy` (SHA-256 checked) |
| Output | `data/A_sym_master_sweep_input.bin`: reconstructed input table (legacy layout) |
| Output | `data/master_sweep.npz`: `h`, `x1` (9000,150), `final_state` |
| Output | `data/A_sym_master_sweep_x1.bin`: `x1` in the legacy layout |
| Output | `data/master_ftle.npz`: FMA-free strip |
| Output | `data/master_ftle_legacy_blas.npz`: legacy-arithmetic strip |
| Output | `data/master_summary.json` |
| Output | `figures/rmsprop_bifurcation_ftle.pdf` |
| Runtime | about 16 s: 9 s sweep, 2 x 4 s FTLE, plot. Quick mode takes about 1 s. |

**Quick mode.**
- Sweep prefix of `quick_rows = 400` rows.
- Every `quick_ftle_stride = 16`-th FTLE lane.
- `quick_ftle_burn = 5,000`, `quick_ftle_measure = 2,000`, `quick_ftle_tail = 128`.

## Verification (latest full run: 26 pass, 0 warn, 1 info)

| Check | Mode | Reference |
|---|---|---|
| 9,000 rates, 50,000 + 150 steps; FTLE 50,000 + 20,000 steps; zoom windows | config | 2026-09-30 caption |
| sweep 1-beta `0.02`; FTLE 1-beta `1.0-0.98`; dashed line `h_* = 2e-7/1.18` | config | legacy C++ / `run_comparison.py` / plot-script source text |
| reconstructed input table | bitwise (decisive) | SHA-256 of legacy `A_sym_master_sweep_input.bin` |
| sweep output bytes | bitwise (non-decisive, since the legacy build flags are unknown) | SHA-256 of legacy `A_sym_master_sweep_x1.bin` |
| sweep envelope: every populated legacy bin compared, none one-sided | exact | legacy envelope |
| sweep quantile envelope (1%, 50%, 99%) in 57 bins of `0.05e-6`: max difference `<= 0.15`, at least 85% of bins within `0.05` | statistical (decisive) | envelope of the legacy file, computed independently by the builder with `np.quantile` |
| FTLE `h` grid, lane count 336 | bitwise, config | legacy strip and receipt |
| legacy-rounding strip: `largest`, `block_min`, every label | bitwise (decisive, legacy-arithmetic tier) | legacy `A_sym_master_ftle.npz` |
| contracting legacy lanes present; FMA-free strip versus legacy (see below) | exact, statistical (decisive) | legacy strip values |
| max difference over all lanes | info | |

The decisive statistical bands for the FMA-free strip are:
- contracting lanes differ by at most `1e-9` (observed `1.6e-12`);
- the red-marker count differs by at most 12 (111 versus 116);
- at least 80% of labels agree (93.75%);
- window means on `[1.0,1.4]`, `[1.8,2.0]` and `[2.4,2.9]` agree within `5e-4`, `1e-3` and `5e-4`.

**Result on the pinned environment.**
- The sweep reproduces the legacy x1 file bit for bit.
- The legacy-rounding strip reproduces the legacy strip bit for bit.

**Figure.**
- By default, panel (b) is drawn from the FMA-free strip.
- With `Options(ftle_plot_rounding='blas_fma_chain')`, the PDF is pixel-identical to the published asset.

Reference values come from `reference_values.json`, built by `build_reference_values_sweeps.py` (a maintainer script, not distributed); each entry names its source. The envelope bands were calibrated against a sweep with a different jitter seed, which gave a largest difference of 0.058 and 88% of bins within 0.05.

Evidence: REPRODUCIBLE_FLOATING_POINT. Finite-time exponents and labels are floating-point diagnostics, not proofs of chaos.

**Legacy sources:** `asym_master_sweep.cpp`, `asym_master_ftle.py` and `plot_asym_master.py` (in `investigations/symmetric_routes_to_chaos_2026-09-27/code/`), and `comparison-experiments/run_comparison.py` (`run_batch`).
