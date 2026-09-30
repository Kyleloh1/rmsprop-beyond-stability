# Quoted values after recomputation under A_sym

This file compares the numbers printed in the paper with the values this repository computes. No printed number was changed; the 2026-09-30 manuscript sync (README, "Paper figures of 2026-09-30") edited wording and regenerated figures only. Where a number differs, the reason and the verification tier are given.

Two definitions used throughout:
- **"FMA-free"** is the reference arithmetic of this repository: binary64, left-to-right sums, no fused multiply-add.
- **"Legacy arithmetic"** means an opt-in mode that emulates how a legacy binary or library rounded, and exists only to show that the published arrays are reproduced exactly.

## Objects recomputed under A_sym (previously computed under A_old and only checked)

| Object | What was done | Change from the A_old object | Printed values |
|---|---|---|---|
| Corner-seeded period-two branches (Fig. 2) | Pseudo-arclength continuation under A_sym from analytic corner seeds | Folds: rho = 2.1883932425281922 (legacy 2.1883932425281927), 13.351154264124675 (…677), 4.410416418229134 (…132) | 2.18839, 13.35115, 4.41042: unchanged |
| Primary circles D-0003 and A-0009 (Fig. 4) | Newton under A_sym (tolerance 1e-14) at each record's h | max node change 5.3e-12 (D-0003) and 0 (A-0009) | caption exchange defect < 5e-14: holds (8.9e-16 and 2.8e-15; the unsolved record had 4.35e-14) |
| Primary Neimark–Sacker value | Root solve saved as code | h_c = 5.522224596855e-7; independent route through the s4 branch: 5.522224596857e-7 | 5.5222246e-7 and 0.55222246: unchanged |
| Attracting and saddle tori at h = 1.0514e-6 (Figs. 6, 7, S2) | One Newton–Krylov step under A_sym at H = `0x1.1a3ba86837a39p-20` (the A_old attracting torus was solved one ulp lower) | max field change 2.4e-11 and 4.5e-11 | see the tori table below |
| Adam continuation branches (Figs. 15, 17, S11) | Lifted from the A_sym circles A-0011 and A-0055 with the A_sym momentum lift (the legacy lift used A_old), then Newton and continuation in beta1 | nodes and geometry agree with legacy to 1e-8 | endpoint beta1 = 0.21509401597625 against printed 0.21509: unchanged; node counts 15 and 8: unchanged |
| Adam beta1 = 0 panel (Fig. 15) | A_sym node 0 of the recomputed branch | — | — |

The tori values:

| Quantity | Printed | Recomputed |
|---|---|---|
| Omega/2pi, attracting | (0.01226026, 0.00502821) | (0.012260259412, 0.005028212817) |
| Omega/2pi, saddle | (0.01226366, 0.00507259) | (0.012263663218, 0.005072585094) |
| Leading normal rates (per P return) | -2.289e-6 and +1.178e-6 | -2.28893e-6 and +1.17802e-6 |
| Off-grid defects | below 3e-12 | 6.27e-13 and 2.45e-12 |
| Section cut X1 | 0.18905212 | 0.18905212065758537 |

## Values that depend on floating-point rounding (chaotic regimes)

In chaotic regimes a single finite-time exponent depends on the last bit of every step. The legacy binaries and libraries differed:
- Apple clang's default FMA contraction was used for the Adam and epsilon-inside kernels.
- NumPy's einsum on arm64 uses FMA.
- The Accelerate BLAS evaluates `x @ A.T` with FMA.

The FMA-free arithmetic therefore gives different single-sample numbers. In each case below, the legacy-arithmetic option reproduces the printed number exactly, and the FMA-free number lies within the spread of the quantity.

| Quantity | Printed | FMA-free | Legacy arithmetic | Spread |
|---|---|---|---|---|
| Fig. 12 FTLE at h = 1.06e-6, d = 4 | 6.74e-3 | 8.16e-3 | 6.743704040264724e-3 (bitwise, `matvec='einsum_legacy'`: explicit emulation of NumPy's arm64 einsum lanes with fma) | 24 starts: 7.49e-3 ± 1.07e-3 |
| Fig. 12 FTLE at h = 1.06e-6, d = 5 | 7.26e-3 | 6.08e-3 | 7.262654621162296e-3 (bitwise, same mode) | 24 starts: 6.35e-3 ± 1.01e-3 |
| Fig. 16 FTLE at h = 1.92e-6, beta1 = 0, .01, .02 | 0.00155, 0.00331, 0.00637 | 0.00102, 0.00471, 0.00453 | 0.0015497, 0.0033088, 0.0063678 (atlas bytes bitwise, `fp_contract='legacy_clang'`) | 64-window means 0.00252, 0.00585, 0.00629 |
| Fig. 18 class counts | 6,867 / 1,975 / 7,074 / 19,348 / 31 | 6,867 / 1,975 / 7,067 / 19,355 / 31 | exactly as printed (bitwise) | 98.3% per-cell agreement |
| Adam gallery and S14 FTLE scan | — | statistical agreement | bitwise (`fp_contract='legacy_clang'`) | — |
| Fig. S5 epsilon-inside sweep | — | envelope within 0.031 | bitwise (`fp_contract='legacy_clang'`) | — |
| Fig. 3 FTLE strip | — | contracting lanes agree to 1.6e-12; 93.75% of labels agree | bitwise (`ftle_plot_rounding='blas_fma_chain'`) | — |

At h = 1.05e-6 with beta1 = 0 and beta1 = 0.272 (Adam), the FMA-free orbit settles on a different coexisting attractor from the published panel: a thicker band instead of a thin invariant curve. Both persist for at least 2e7 steps and both have near-zero exponents. The captions make no attractor-specific claim, but the multistability is rounding-sensitive. It affects Fig. 18 panel A and panels of S12 and S13. These workflows also write a companion `*_legacy_clang.pdf` that reproduces the published panels, and the orbits match the legacy orbits bit for bit.

## Values reproduced exactly (bit for bit or to the printed digits)

**Figure 1 and Sections 6.1–6.4**
- Fig. 1 relative ranges 1.41% and 2.23%.
- Period-two moduli 0.9991767 and 1.0016684.
- Table 1: all rho_P and normal rates. The generated LaTeX rows equal the printed rows character for character, including the C_NS rate +6.086e-2, which was previously computed only in an unsaved heredoc.
- The C0 secondary normal bracket [1.05147230, 1.05147240].
- The h = 1.06e-6 exponent 4.39e-3 per G step.

**Section 7**
- Fig. 9 counts 103,248 / 6,043 / 2,309 and "15 of 231" (bitwise).
- Fig. 10 counts 800 / 28,045 / 1,910 / 799 / 2 (raw 742 / 27,999 / 1,910 / 799 / 106). The kernel output bytes equal the legacy file; because the legacy build flags are unknown, that byte comparison is recorded as non-decisive, and the exact counts decide.
- Fig. 11 lambda-hat 0.04824.
- Figs. 13–14 reduction steps 5474, 6764, 8048, 9326 (bitwise).

**Supplement**
- The S6 panel exponents.
- S14 beta1* = 0.72203, now computed from A_sym's largest eigenvalue: 0.7220291869.
