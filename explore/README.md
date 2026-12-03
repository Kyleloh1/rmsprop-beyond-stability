# Orbit explorer

`explore_orbit.py` iterates the normalized RMSProp map from an initial state you
choose, plots the orbit over a window of iterates, and computes the full Lyapunov
spectrum and the Kaplan-Yorke dimension over that window.
`explore_adam_orbit.py` does the same for the autonomous Adam map of Section 9
(see [Adam](#adam) below). Both work in dimension d = 1, 2, 3, 4 or 5. They are
not part of the reproduction of the paper (`reproduce.py` does not run them),
and nothing they compute is checked against the paper beyond the tests listed
below.

```bash
.venv/bin/python explore/explore_orbit.py                                  # d = 3, h = 1.06e-6 (Figure 7)
.venv/bin/python explore/explore_orbit.py --d 2                            # the purple d = 2 orbit of Figure 11(b)
.venv/bin/python explore/explore_orbit.py --d 5 --start 200000 --end 2200000 --plot X1,X4
.venv/bin/python explore/explore_orbit.py --d 3 --X0 0.3,0.4,-0.3 --W0 0.2,0.2,0.2 --plot X1,X2,X3
.venv/bin/python explore/explore_orbit.py --help                           # every option
```

## What can be set

| Option | Meaning | Default |
|---|---|---|
| `--d` | dimension, 1 to 5 | 3 |
| `--matrix` | symmetric positive definite Hessian, as JSON | the paper's for each d (below) |
| `--h`, `--beta`, `--epsilon`, `--one-minus-beta` | learning rate and the other hyperparameters | the paper's for each d; beta = 0.5 for d = 2 and 0.98 otherwise, epsilon = 1e-7 |
| `--X0`, `--W0` | initial state in the normalized variables X = x/h, W = sqrt(v)/h | the paper's start for each d |
| `--x0`, `--v0` | initial state in the original variables x, v | |
| `--start`, `--end` | iterates 0..start-1 are discarded; the plot and the exponents use iterates start..end-1 | 100,000 and 1,100,000 |
| `--blocks` | the window is split into this many blocks; the spread of the block estimates is reported | 10 |
| `--plot` | two or three coordinates to plot, from X1..Xd, W1..Wd | X1,X2 (d = 1: X1,W1) |

The settings of the paper used as defaults:

| d | Hessian | h | beta | initial state |
|---|---|---|---|---|
| 1 | A = [[0.8]] | 3.75e-6 | 0.98 | the start used by the d = 1 sweep of `fig11_d2_coexistence` |
| 2 | A_2 (Section 8.3) | 3.75e-6 | 0.5 | the purple start of Figure 11(b) |
| 3 | A | 1.06e-6 | 0.98 | X = (0.3, 0.4, -0.3), W = 0 (Figure 7) |
| 4, 5 | A_d(0.1) (Section SM7) | 1.06e-6 | 0.98 | the starts of Figure 12, W = 0 |

## What it reports

- the 2d Lyapunov exponents per G step, as the mean over the window, with the
  smallest and largest block estimate;
- the sum of the exponents next to the mean of log|det DG|, computed separately;
  the two should agree;
- the Kaplan-Yorke dimension D_KY = k + (lambda_1 + ... + lambda_k)/|lambda_{k+1}|,
  where k is the largest index with a nonnegative partial sum;
- a warning when the orbit reaches the origin (W underflows to zero and DG is
  singular there) or when the sign of the leading exponent changes between blocks.

The figure (PNG and PDF) and the orbit and exponents (`.npz`) are written to
`outputs/explore/`. The exponents are finite-time floating-point estimates. A
positive leading exponent over a finite window is numerical evidence, not a proof
of chaos, and D_KY from one window depends on its length.

## Adam

`explore_adam_orbit.py` iterates the autonomous Adam map G_beta1 on the state
(X, M, W), with X = x/h, M = m/h and W = sqrt(v)/h:

    M_{k+1} = beta1 M_k + (1 - beta1) A X_k
    W_{k+1} = sqrt(beta2 W_k^2 + (1 - beta2) (A X_k)^2)          (componentwise)
    X_{k+1} = X_k - M_{k+1} / (W_{k+1} + eps/h)

It reports 3d exponents per G_beta1 step and takes the options of
`explore_orbit.py`, with `--beta1`, `--beta2` and `--one-minus-beta2` in place of
`--beta` and `--one-minus-beta`, and `--M0` (normalized) and `--m0` (physical)
for the initial momentum.

```bash
.venv/bin/python explore/explore_adam_orbit.py                         # d = 3, h = 1.92e-6, beta1 = 0.01 (Table SM3)
.venv/bin/python explore/explore_adam_orbit.py --beta1 0.02 --plot X1,M1
.venv/bin/python explore/explore_adam_orbit.py --h 1.05e-6 --beta1 0.3 --start 200000 --end 1200000
.venv/bin/python explore/explore_adam_orbit.py --d 5 --h 1.06e-6 --plot X1,X4
```

| d | Hessian | h | beta1 | initial state |
|---|---|---|---|---|
| 3 | A | 1.92e-6 | 0.01 | X = (0.3, 0.4, -0.3), M = W = 0 (the Adam rows of Table SM3) |
| 1, 2, 4, 5 | as for RMSProp above | as for RMSProp | 0.01 | X and W as for RMSProp, M = 0 |

The paper has no Adam computation in dimensions other than 3, so the defaults
there are only a starting point. The momentum must satisfy 0 < beta1 < 1. At
beta1 = 0 the map is RMSProp with beta = beta2, and its Jacobian is zero in the
M directions, so d of the exponents are minus infinity; use `explore_orbit.py`
there.

With the defaults, the leading exponent over 10^6 iterates is 5.73e-3 per
G_beta1 step, against 5.84e-3 printed in Table SM3 over 10^7 iterates. The
explorer uses the FMA-free arithmetic. The table was computed with fused
multiply-adds, so the two orbits separate after some iterations and only the
statistics agree.

## How it computes

`spectrum_kernels.py` holds one QR kernel per dimension, `spectrum_d1` to
`spectrum_d5`, chosen by `spectrum_kernel(d)`. Each checks the shapes of its
dimension and calls the shared core `spectrum_core`, so the Jacobian, the QR step
and the bookkeeping are written once. `adam_spectrum_kernels.py` has the same
layout for Adam (`adam_spectrum_d1` to `adam_spectrum_d5`, chosen by
`adam_spectrum_kernel(d)`) and uses the QR step `measure_step` of
`spectrum_kernels.py`. The printing and the figure are shared as well
(`report` and `save_and_plot` in `explore_orbit.py`). At every G step of the window the frame of
2d columns is multiplied by DG and orthonormalized by two-pass modified
Gram-Schmidt (`kernels.trajectories.mgs_qr` of the library). The equations are in
the module docstring.

The arithmetic is binary64 without fused multiply-adds, with A X summed left to
right as in the paper's kernels. `tests/test_explore_spectrum.py` checks that

- each of the five kernels agrees bit for bit with a pure-Python version of the
  same arithmetic and contains no fused multiply-add;
- the d = 3 orbit is bit for bit the orbit of the paper's kernel
  (`kernels.lyapunov_qr.g_step`), and the leading exponent agrees with the
  paper's QR routine `qr_exponents` to 1e-10 relative;
- the sum of the exponents equals the mean log|det DG| for every d;
- the command line runs for every d.

`tests/test_explore_adam_spectrum.py` checks the same for Adam: the five kernels
against a pure-Python version, the d = 3 orbit bit for bit against the paper's
FMA-free Adam kernel (`kernels.adam.adam_step9`), the leading exponent against
a one-vector tangent run of `adam_step9` to 1e-10 relative, and, at beta1 = 0,
the X and W components of a step against the RMSProp step.

The explorer lives outside `src/` on purpose. The receipts of the paper's scripts
record a hash of every file in `src/`, so tools that the paper does not depend on
are kept out of it.
