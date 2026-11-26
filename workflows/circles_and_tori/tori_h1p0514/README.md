# Shared: attracting and saddle two-tori at h = 1.0514e-6 (A_sym recompute)

- **Paper:** `main.tex` Section 7.2 (`sec:c0-secondary-response`) and the section plane `X1 = 0.18905212` of Figures 6 and SM6. The rotation vectors, leading normal rates and the bound "the two-tori shown nearby have defects below 3e-12" come from the 2026-09-30 text (Sections 6.3 and 5.1).
- **Used by:** `attracting_saddle_tori`, `saddle_torus_c0`, `six_coexisting_sets`.
- **Run:** `python reproduce.py run tori_h1p0514`.

## Manuscript protocol (`reproduce.py run`)

The two tori are solved as below. Both normal-rate trials (`PAPER_NORMAL_BASE`, and `PAPER_NORMAL_FINE` on the 4096 x 512 grid at phases (0.73, 1.17) with seed 7) discard 100,000 iterates of `P` and measure 10^6 and 10^7 iterates of `P` (Tables SM4 and SM5). The cocycle is formed and reduced in chunks of 2^17 returns. The full manuscript run compares the tori and every weighted and ordinary rate vector bit for bit with the saved 10^7-iteration arrays. Over 10^7 iterates of `P`, Section SM3.6 prints the leading weighted normal Lyapunov exponents `-2.288e-6` (attracting) and `+1.178e-6` (saddle) per iterate of `P`. The sections below describe the non-paper (v1) defaults.

## Why this workflow exists (owner model decision)

The legacy figures plotted two **A_old** torus fields that had only been checked under A_sym:
- `inputs/frozen/tori_h1p0514/attracting_common.npz` (321 x 81 x 6, solved at h one ulp below `H_COMMON`);
- `inputs/frozen/tori_h1p0514/saddle_common.npz` (257 x 65 x 6).

Here both are used only as Newton initial guesses. Each is corrected under the A_sym map at exactly `h = H_COMMON = 0x1.1a3ba86837a39p-20`, and the rotation vector `Omega` is re-solved.

The A_old guesses already satisfy the A_sym collocation equations to about 5e-15 (attracting) and 1.6e-15 (saddle). The legacy stopping rule (`min_steps = 0`, GMRES `atol = 1e-13`) would therefore accept them at iteration 0 unchanged. The workflow default forces one genuine A_sym Newton-Krylov step instead (`min_steps = 1`, GMRES `atol = 0`). The size of that step is the reported distance of the A_sym torus from the A_old guess.

## Computation

G is the normalized RMSProp map with `A = A_sym`, `beta = 0.98`, `eps = 1e-7`, and `P = G o G`. `1 - beta` is evaluated at run time (`Options.one_minus_beta = 'runtime'`, the legacy kernel.cpp/model.py convention). DP is formed with `model.maps.rmsprop_return_jacobian` (through `tori.invariance`). Each torus component `K` sits on the `(n1, n2)` product grid and satisfies

```
P(K(theta1, theta2)) = K(theta1 + Omega_1, theta2 + Omega_2)        (Omega in radians per P return)
```

1. **Newton-Krylov** (`rmsprop_dynamics.tori.correct.correct_torus`).
   - Unknowns are `K` and `Omega`, with two phase-gauge rows `g (K - K_guess) = 0`.
   - The linear solver is GMRES with restart 100, at most 10 restarts and `rtol = 1e-6`.
   - The preconditioner is the real-FFT block inverse of `mean_theta2(DP) - S_Omega`, with a 2x2 Schur elimination of `(Omega, gauge)`.
   - The damped line search requires positive memories.
   - Tolerance: 1e-12 in the max norm.
2. **Quality** (`tori.quality.torus_quality`, legacy `torus.quality` rules).
   - Nodal residual.
   - Off-grid defects on `(2n1+1, 2n2+1)` and `(3n1, 3n2)` grids, at phase offsets `(0.371, 0.237)` and `(0.1414, 0.618)`.
   - Min singular value of `[D1 K, D2 K]`, min memory, and spectral tails (`|m1| >= n1//2-2`, `|m2| >= n2//2-1`).
   - The same diagnostics are recorded for the A_old guesses under A_sym.
3. **Normal rates** (`tori.normal.torus_normal_rates`).
   - The orbit is the rigid rotation `theta_t = phase + t Omega`, with `K`, `D1 K` and `D2 K` interpolated by periodic cubic B-splines on an `(n1, n2)` resampled grid.
   - The normal frame comes from the complete QR of the 6x2 tangent.
   - The rank-4 normal cocycle `Q_{t+1}^T DP Q_t` is passed to `circles.cocycle.cocycle_rates` (QR chain `kernels.trajectories.qr_cocycle_chain`, weights `circles.cocycle.birkhoff_weights`).
   - Weighted Birkhoff and ordinary averages are taken over 131072 and 262144 P returns, after 8192 discarded returns.
   - Sign counts use the threshold `Options.rate_sign_threshold = 0` (strict signs, as the legacy script asserted), which is passed to both trials and stored with the counts.
   - The base trial uses `(2048, 256)`, phase 0 and frame seed 2. The finer cross-check uses `(4096, 512)`, phase `(0.73, 1.17)` and seed 7.
4. **Sections** (`tori.section.torus_section`).
   - The cut is the mean `X1` of the attracting torus resampled to 384 x 128.
   - 257 values `theta2 = 2 pi k/257` are used.
   - Increasing crossings are bracketed on 513 points and refined by Brent's method (xtol 1e-14), keeping `X2 > -0.5`. Exactly one root is required per `theta2`.
   - Sections of the A_old guesses are stored too, for comparison.

## Inputs and outputs

| | |
|---|---|
| Inputs | `inputs/frozen/model/exact_model.json`, `inputs/frozen/tori_h1p0514/{attracting,saddle}_common.npz` (A_old initial guesses only) |
| Output | `data/attracting_torus.npz`, `data/saddle_torus.npz`: keys `K` (n1,n2,6), `Omega` (2,), `h` (torus contract of `io.checkpoints`) |
| Output | `data/correction.json`: Newton-Krylov history, initial and final residuals, `max |K - K_guess|`, `Omega - Omega_guess` |
| Output | `data/quality.json`: quality of the corrected tori and of the A_old guesses under A_sym |
| Output | `data/normal_rates.json`: base and fine normal-rate trials |
| Output | `data/sections.npz`: `attracting`, `saddle` (257,6), `phi`, `X1` (cut), `h`, plus `attracting_guess`, `saddle_guess`, `X1_guess` |
| Runtime | 57 to 72 s full (development machine, 4 threads; last run 62 s). The attracting Newton step (194 GMRES iterations) takes 32 to 50 s, and its 41 complex LU factors of size 1926 x 1926 bring peak memory to about 3 GB. Quick mode takes about 2.5 s. |

**Quick mode:**
- the guesses are resampled to 129 x 33, with at most 6 Newton iterations;
- normal rates use 512 x 64 (fine trial 1024 x 128) over 16384/32768 returns;
- the bounds are relaxed (`quick_accept_*`: residual 1e-10, off-grid 1e-4, tails 1e-6; fine-versus-base rate 20%);
- the fine-trial settings are recorded as info (they are the quick overrides);
- there are no paper-number checks.

## Verification

Every bound and tolerance is an `Options` field. The printed paper values, the expected sign patterns and the legacy receipt values are in `reference_values.json`. That file is written by `build_reference_values_tori.py` (a maintainer script, not distributed), which records the `main.tex` line of each printed number.

| Check | Mode | Reference |
|---|---|---|
| `h` hex; fine-trial settings `(4096, 512, 0.73, 1.17, 7)` | config | paper text, legacy `normal.py` (fine trial: info in quick mode) |
| converged, final residual <= 1e-12, off-grid < 1e-10, min tangent > 1e-5, min memory > 0, tails < 1e-10 | exact / bound | acceptance gate |
| off-grid defect < 3e-12 | bound | `main.tex` line 1358 |
| `Omega/(2 pi)` = (0.01226026, 0.00502821) and (0.01226366, 0.00507259) | rounds_to | `main.tex` line 1557 |
| leading normal rate -2.289e-6 and +1.178e-6 per P return | rounds_to | `main.tex` line 1559 |
| sign counts `[+, -]` beyond `tau = 0`: attracting [0, 4], saddle [1, 3], in both the base and the fine trial | exact | legacy `A_sym_h10514_secondary_ns.json`; `main.tex` line 1556 |
| fine-trial leading rate within 1% of the base trial | tolerance | cross-check |
| section cut rounds to 0.18905212; plane error < 1e-12 | rounds_to / bound | `main.tex` lines 1574 and 1584 |
| A_old guesses under A_sym reproduce the legacy receipts: off-grid (rtol 1e-6), nodal residual (atol 1e-14), leading rate (rtol 1e-3), cut hex | tolerance / exact | `A_sym_h10514_torus_pair_figure.json`, `A_sym_h10514_secondary_ns.json` |
| guess sections equal the legacy section file | bitwise, non-decisive (warn on mismatch; the cut and quality checks decide) | `A_sym_h10514_torus_sections.npz` |
| A_sym residual of the guess, `max |K - K_guess|`, `Omega` change, iterations, `tau`, roots per `phi` | info | `torus_section` raises unless there is exactly one root |

The last full run gives 41 pass and 11 info; the quick run gives 22 pass and 11 info.

## Recompute outcome (v1 run on the development machine)

**Distance from the A_old guesses.**
- The forced A_sym step moves the attracting torus by at most 2.4e-11 and the saddle torus by at most 4.5e-11.
- `Omega` changes by at most 4e-13.
- The final residuals are 1.6e-15.

**DP.** Forming DP with `rmsprop_return_jacobian` (np.matmul) instead of the legacy einsum changes the normal rates by at most 4.4e-16 (both trials, both tori).

**Paper values.** All printed values are unchanged at the printed digits:
- `Omega/(2 pi)`;
- rates -2.2889e-6 and +1.1780e-6;
- cut 0.18905212065758537.

**Off-grid defects.**
- The attracting torus rises from 4.5e-13 (guess) to 6.3e-13, and its theta2 tail from 4e-15 to 2e-13. The Newton step resolves round-off, so its high modes carry noise.
- The saddle torus falls to 2.448e-12.
- Both remain below 3e-12.

Evidence: REPRODUCIBLE_FLOATING_POINT. The tori are floating-point collocation solutions. No existence, normal hyperbolicity or bifurcation is established, and normal rates of order 1e-6 are numerical diagnostics.

**Legacy sources:**
- `investigations/torus_downward_2026-09-05/code/{torus.py, krylov.py, normal.py}`;
- `investigations/torus_upward_2026-09-05/code/{fast_krylov.py, common_parameter.py}`;
- `investigations/symmetric_routes_to_chaos_2026-09-27/code/{plot_h10514_torus_pair.py, check_h10514_secondary_ns.py}`.
