# Shared: the four A_sym circle pairs at h = 1.0514e-6

- **Used by:** Table 1 (`tab:asym-common-circles`), Figure 5 (`fig:four-panel-circles`), Figure SM4 (`fig:same-plot-circles`), the Section 7.2 C0 bracket, and the torus and six-set figures.
- **Run:** `python reproduce.py run circles_h1p0514`.

## Manuscript protocol (`reproduce.py run`)

The circle pairs are corrected as below. The normal Lyapunov exponents (`PAPER_RATES`) discard 100,000 iterates of `P` and measure 10^6 and 10^7 iterates of `P` at phases 0 and 0.713, with the spline grid 16,384 and the sign threshold `1e-7` per iterate of `P` (Tables 1, SM4 and SM5). The Table 1 rate is the first weighted rate of the (10^7, phase 0) trial. The cocycle is formed and reduced in chunks of 2^17 returns (`diagnostics.streamed_normal_rates`). The full manuscript run compares the circle pairs and every weighted and ordinary rate vector bit for bit with the saved 10^7-iteration arrays. The sections below describe the non-paper (v1) defaults, with horizons 65,536 and 131,072 and pull 8,192.

## Computation

1. **Seeds.** The four seeds are A_old solutions, used only as Newton initial guesses. C_NS and C0 keep their native 384 nodes. C1 and C2 are resampled from 1024 to 2048 nodes, because the 1024-node grids are aliased (FFT off-grid defect about 1.8e-9).
2. **Newton correction and checks under A_sym.** `circles.quality.solve_and_verify` is run at exactly `h = H_COMMON = 0x1.1a3ba86837a39p-20` (`1.0514e-6`), with the map built from `one_minus_beta = 'runtime'` (1.0-0.98). It performs:
   - Newton correction (`correct_circle_pair`: tolerance 2e-11, 18 iterations, damped line search, in-place LU of `J^T`);
   - the on-grid-offset quality check (`max(2048, 4M)` points);
   - the FFT check on `max(4096, 4M)` points;
   - the legacy gate: `max(offgrid, FFT exchange, FFT return) < 1e-10`, tail `< 1e-8`, tangent `> 1e-8`, memory `> 0`.

   The C_NS and C0 seed files store `h` one ulp lower (`0x1.1a3ba86837a38p-20`). That value is recorded in `invariance.json` and never used.
3. **Normal rates.** `circles.cocycle.normal_rate_trials` runs at phases 0 and 0.713 and horizons 65536 and 131072 P returns, with frame seed 2, spline grid 16384 and pull 8192. A rate counts as a sign beyond `1e-7` per P return; this threshold is stored in every trial row. The Table 1 leading rate (`table_leading_rate`) is the first weighted rate of the (131072, phase 0) trial. The C_NS rate was produced in the legacy project by an unsaved heredoc; it is computed here by the same saved code as the other circles.
4. **Basin screen.** For each of C0, C1, C2 and each of nodes 20 and 100 of K1, a start `K1[node] + 1e-6 u` is formed, where `u` is a unit normal vector from `default_rng(10514)` (drawn in that order). Each start runs for 5e6 P returns (`kernels.trajectories`, same map constants). The 64 samples of the last 4096 returns before 1e6 and before 5e6 are projected onto every circle pair (`circles.project`, grid 32768). The per-circle distance bounds (`Options.basin_bounds`) are:

   | Circle | at 1e6 | at 5e6 |
   |---|---|---|
   | C0 (contracts at only about -1.2e-6 per P) | 1e-5 | 1e-7 |
   | C1, C2 | 1e-10 | 1e-10 |

Every former magic number is a documented field of `Options`: tolerances of the legacy comparisons, basin bounds and quick settings.

## Data contract (read by other workflows)

| File | Contents |
|---|---|
| `data/C_NS.npz`, `data/C0.npz`, `data/C1.npz`, `data/C2.npz` | circle pairs: `K1`, `K2` (M,6) on `theta_j = 2 pi j/M`, `omega` (radians), `h` = H_COMMON; `G(K1(t)) = K2(t+omega)`, `G(K2(t)) = K1(t+omega)` |
| `data/invariance.json` | per circle: seed file, seed h, nodes, Newton summary, quality, FFT verification, gate (with thresholds), distance to the A_old seed and, when available, to the legacy checkpoint |
| `data/normal_rates.json` | per circle: the four trials (legacy keys plus `sign_threshold`), sign counts, classification, `table_leading_rate` |
| `data/basin_screen.json`, `data/basin_screen_orbits.npz` | basin-screen distances, bounds and orbit samples |

Nodes: C_NS 384, C0 384, C1 2048, C2 2048 (quick run: C1 and C2 on 1024).

## Runtime and memory

- **Full run:** 110 to 150 s. Peak memory is about 5.9 GB, from the dense `(12M+1)^2` Jacobian of the 2048-node C1 and C2 corrections. These are solved one after the other, never at the same time.
- **Quick run:** about 2.5 s (`Options.quick_settings`). It uses:
  - native seed grids;
  - an off-grid gate relaxed to 1e-8;
  - horizons 8192/16384 with pull 1024 and grid 4096;
  - basin checkpoints 2e4/5e4 with distance bounds 1e-4;
  - a projection grid of 8192.

## Verification (latest receipts: full 77 pass, 4 warn with RMSPROP_LEGACY_ROOT set, or 73 pass, 4 warn without it (the four all-node comparisons are then info); quick 23 pass)

| Check | Mode | Reference |
|---|---|---|
| `h` hex and `h == 1.0514e-6` | config | Table 1 caption (`main.tex` line 1524) |
| invariance gate | exact | legacy gate |
| Newton convergence, iterations, residuals, seed h, distance to seed | info | recorded only; the corrector raises on failure |
| independent off-grid exchange defect `< 3e-14` | bound | `main.tex` line 1358 |
| independent off-grid P defect `< 3e-14` | bound | `main.tex` line 1514 |
| nodes | config | legacy checkpoint |
| omega, 16 fingerprint nodes of K1 and K2 | tolerance (1e-14, 1e-12) | legacy `A_sym_{name}_h10514.npz` |
| all nodes vs legacy checkpoint (optional, when `RMSPROP_LEGACY_ROOT` is set) | bound 1e-12 | legacy checkpoint |
| K1, K2 content SHA-256 | bitwise, non-decisive (warn for C1, C2) | decided by the fingerprint and all-node checks; the legacy code used BLAS for `A X` |
| sign counts: C_NS (1+, 4-), C0/C1/C2 (0+, 5-) in every trial | exact | `main.tex` line 1543 (Figure 5 caption); audit line 23 |
| leading rate rounds to Table 1 | rounds_to | Table 1 |
| weighted rates vs legacy receipt (C0, C1, C2) | tolerance (1e-10 + 1e-8 rel) | `A_sym_h10514_three_circle_normal_rates.json` |
| every start nearest its source circle at every checkpoint | exact | `main.tex` line 1517 ("five million P returns") |
| distance to own circle per start and checkpoint | statistical bound | `Options.basin_bounds` |
| final checkpoint = 5e6 | config | `main.tex` line 1517 |
| number of starts and checkpoints equals the legacy screen | exact | legacy basin receipt |
| starts vs legacy | tolerance 1e-13 | legacy basin receipt |
| C0 distances vs legacy | tolerance, rel 1e-9 | legacy basin receipt; C0 is bitwise equal to legacy |
| C1/C2 distances vs legacy | statistical band 5e-11 | legacy basin receipt; projection-accuracy level |

### Results

- **Newton steps:** 0 for C0 and C_NS, which are bitwise equal to the legacy A_sym checkpoints; 1 each for C1 and C2.
- **Maximum node difference from the legacy checkpoints:** C1 1.8e-14, C2 5.7e-13.
- **Independent off-grid defects:** exchange at most 1.3e-14, P defect at most 1.2e-14.
- **Leading rates:** C_NS +0.06085504, C0 -1.2240e-6, C1 -2.6980e-5, C2 -4.0707e-4 per P.

**Reference values:** `reference_values.json` is written by `build_reference_values_circles.py` (a maintainer script, not distributed), which needs `RMSPROP_LEGACY_ROOT`.

**Evidence:** REPRODUCIBLE_FLOATING_POINT. These are Newton residuals, sampled defects and finite-horizon normal rates. There is no interval enclosure, no validated normal hyperbolicity, and no basin theorem.

## Legacy sources

`RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/`:
- `port_h10514_three_circles.py`
- `plot_h10514_four_circles.py` (the C_NS correction)
- `classify_h10514_three_circle_normals.py`
- `screen_h10514_three_basins.py`

Library ports:
- `empirical_stages_A_F_2026-09-05/code/common.py`: `quality`, `correct`, `spline`, `normal_mats`, `normal_rates`, `project`;
- `high_h_src/circle.py`;
- `dbl_common.correct` (in-place LU);
- `fft_offgrid.verify_pair`.
