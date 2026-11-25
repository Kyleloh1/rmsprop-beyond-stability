# Table 1: return rotations and leading normal rates at h = 1.0514e-6 (Section 6.2)

- **Paper:** `main.tex`, label `tab:asym-common-circles` (rows at lines 1529-1532).
- **Run:** `python reproduce.py run common_circles_table [--quick]` (runs `circles_h10514` first when needed).

## Computation

This workflow does no new numerics. It reads the circle pairs and `normal_rates.json` of `workflows/shared/circles_h10514`.

| Column | Definition |
|---|---|
| `rho_P = omega/pi` | from the corrected pair, 8 decimals |
| leading normal rate per P return | the upstream `table_leading_rate`: the first weighted QR rate of the (131072 P returns, phase 0) trial, frame seed 2, spline grid 16384, 4 significant digits with explicit sign |

The tabulated trial is defined once, by the upstream options `table_horizon` and `table_phase`.

## Outputs

| File | Contents |
|---|---|
| `data/table01.csv` | circle, omega, rho_P, leading rate, rank-two mean of the same trial, horizon, phase, spread of the leading rate over the four trials, classification |
| `data/table01.tex` | the LaTeX table in the layout of `main.tex` |

The generated rows equal the printed rows character for character:

| Circle | rho_P | leading rate (full precision) | printed |
|---|---|---|---|
| C_NS | 0.03369893684335309 | +0.06085504184998261 | +6.086e-2 |
| C0 | -0.012267175493732182 | -1.2240355416590822e-06 | -1.224e-6 |
| C1 | 0.002449577318683519 | -2.697981779979979e-05 | -2.698e-5 |
| C2 | 0.002756429158431143 | -4.070735658588674e-04 | -4.071e-4 |

For C0 and C1 the two leading rates form a conjugate normal pair. Their rank-two means (-1.2244e-6 and -2.6977e-5) round to the same printed values.

**Runtime:** under 1 s. The quick run checks only rho_P and records the short-horizon rates as info.

## Verification (latest receipts: full 17 pass, 5 info; quick 9 pass, 5 info)

| Check | Mode | Reference |
|---|---|---|
| `h` of each circle file equals H_COMMON | config | Table 1 caption |
| rho_P rounds to the printed 8 decimals | rounds_to | Table 1 |
| leading rate rounds to the printed value | rounds_to | Table 1 |
| generated LaTeX row equals the printed row | exact | `main.tex` lines 1529-1532 |
| only C_NS has a positive leading rate | exact | Section 6.2 |
| tabulated trial, rank-two means | info | upstream `table_leading_rate` |

**Options:** `one_minus_beta` ('runtime'), `rho_decimals` (8), `rate_digits` (3). `reference_values.json` is written by `maintainers/reference_builders/build_reference_values_circles.py`.

**Evidence:** REPRODUCIBLE_FLOATING_POINT.

**Legacy source:** the values were typed into `main.tex` from these files:
- `A_sym_h10514_three_circle_invariance.json`;
- `A_sym_h10514_three_circle_normal_rates.json`;
- `A_sym_h10514_four_circle_figure.json`;
- an unsaved heredoc that produced the C_NS rate. That computation is now saved in `workflows/shared/circles_h10514`.
