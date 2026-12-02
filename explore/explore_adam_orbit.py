#!/usr/bin/env python3
"""Plot one autonomous-Adam orbit and compute its full Lyapunov spectrum and Kaplan-Yorke dimension.

The Adam counterpart of explore_orbit.py, in the normalized variables X = x/h, M = m/h, W = sqrt(v)/h; the
window and the output folder are as there. beta1 must satisfy 0 < beta1 < 1; at beta1 = 0 the map is RMSProp
with a Jacobian singular in the M directions, so use explore_orbit.py.

    .venv/bin/python explore/explore_adam_orbit.py              # d = 3, h = 1.92e-6, beta1 = 0.01 (Table SM3)
    .venv/bin/python explore/explore_adam_orbit.py --beta1 0.02 --plot X1,M1
    .venv/bin/python explore/explore_adam_orbit.py --h 1.05e-6 --beta1 0.3 --start 200000 --end 1200000
    .venv/bin/python explore/explore_adam_orbit.py --d 5 --h 1.06e-6 --beta1 0.01 --plot X1,X4

Without --matrix, --h or a start: for d = 3, A = A, h = 1.92e-6, X = (0.3, 0.4, -0.3), M = W = 0 (the
Adam rows of Table SM3); for other d, the matrix, h and (X, W) start of explore_orbit.py with M = 0, which
are not paper settings.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "explore"))

from rmsprop_dynamics.constants import PAPER_ADAM_START  # noqa: E402
from adam_spectrum_kernels import adam_lyapunov_spectrum  # noqa: E402
from explore_orbit import (_floats, describe_rates, memory_weight, no_mixed_start, paper_setting,  # noqa: E402
                           plot_coordinates, report, save_and_plot, settings_tag)

TABLE_SM3_H = 1.92e-6


def adam_paper_setting(d):
    """Return the matrix, learning rate, initial state (X, M, W) and 1-beta2 of the default run for dimension d.

    The result is (a, h, z0, one_minus_beta2, label); d = 3 is the setting of Table SM3, other d have the setting of
    explore_orbit.py with M = 0.
    """
    a, h, z, q, label = paper_setting(d)
    if d == 3:
        return a, TABLE_SM3_H, np.array(PAPER_ADAM_START), q, label
    return a, h, np.r_[z[:d], np.zeros(d), z[d:]], q, label


def coordinate_labels(d):
    """Return the labels X1..Xd, M1..Md, W1..Wd of the state coordinates."""
    return [f"{v}{i + 1}" for v in "XMW" for i in range(d)]


def main(argv=None):
    """Parse the command line, compute the Adam orbit and its spectrum, print them and save the data and the plot."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--d", type=int, default=3, choices=[1, 2, 3, 4, 5], help="dimension (3)")
    p.add_argument("--matrix", help="Hessian as JSON, e.g. \"[[1.0, 0.2], [0.2, 0.5]]\" (default: as above)")
    p.add_argument("--h", type=float, help="learning rate (default: as above)")
    p.add_argument("--beta1", type=float, default=0.01, help="momentum, 0 < beta1 < 1 (0.01)")
    p.add_argument("--beta2", type=float, default=0.98, help="second-moment decay (0.98)")
    p.add_argument("--one-minus-beta2", type=float, help="value used for 1 - beta2 (default: as above)")
    p.add_argument("--epsilon", type=float, default=1e-7, help="regularizer (1e-7)")
    p.add_argument("--X0", help="initial X, d comma-separated values (normalized)")
    p.add_argument("--M0", help="initial M, d values (normalized; default 0 when a start is given)")
    p.add_argument("--W0", help="initial W, d values (normalized; default 0 when a start is given)")
    p.add_argument("--x0", help="initial x, d values (physical; X = x/h)")
    p.add_argument("--m0", help="initial m, d values (physical; M = m/h; default 0)")
    p.add_argument("--v0", help="initial v, d values >= 0 (physical; W = sqrt(v)/h; default 0)")
    p.add_argument("--start", type=int, default=100_000, help="first plotted and measured iterate (100,000)")
    p.add_argument("--end", type=int, default=1_100_000, help="end of the window (1,100,000)")
    p.add_argument("--blocks", type=int, default=10, help="blocks for the spread of the exponents (10)")
    p.add_argument("--keep", type=int, default=100_000, help="largest number of plotted iterates (100,000)")
    p.add_argument("--plot", default=None, help="coordinates to plot, e.g. X1,X2 or X1,M1,W1 (default X1,X2; d = 1: X1,M1)")
    p.add_argument("--name", help="output file name (default from d, h, beta1 and the window)")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    args = p.parse_args(argv)

    d = args.d
    if not 0.0 < args.beta1 < 1.0:
        raise SystemExit("--beta1 must satisfy 0 < beta1 < 1 (at beta1 = 0 use explore_orbit.py with --beta "
                         "equal to beta2)")
    a, h, z0, q, label = adam_paper_setting(d)
    if args.matrix:
        a = np.array(json.loads(args.matrix), dtype=np.float64)
        if a.shape != (d, d) or not np.allclose(a, a.T) or np.linalg.eigvalsh(a).min() <= 0:
            raise SystemExit(f"--matrix must be a symmetric positive definite {d} x {d} matrix")
        label = "A from --matrix"
    if args.h is not None:
        h = args.h
    q = memory_weight(args.beta2, args.one_minus_beta2, q)
    no_mixed_start(args, ("x0", "m0", "v0"), ("X0", "M0", "W0"))
    if args.x0 or args.m0 or args.v0:
        x = _floats(args.x0, d, "--x0") if args.x0 else z0[:d] * h
        m = _floats(args.m0, d, "--m0") if args.m0 else np.zeros(d)
        v = _floats(args.v0, d, "--v0") if args.v0 else np.zeros(d)
        if (v < 0).any():
            raise SystemExit("--v0 must be >= 0")
        z0 = np.r_[x / h, m / h, np.sqrt(v) / h]
    if args.X0 or args.M0 or args.W0:
        X = _floats(args.X0, d, "--X0") if args.X0 else z0[:d]
        M = _floats(args.M0, d, "--M0") if args.M0 else np.zeros(d)
        W = _floats(args.W0, d, "--W0") if args.W0 else np.zeros(d)
        z0 = np.r_[X, M, W]

    names = coordinate_labels(d)
    plot = plot_coordinates(args.plot, names, "X1,M1" if d == 1 else "X1,X2")
    print(f"Adam, d = {d}, {label}, {describe_rates(a, h, args.epsilon, args.beta1)}, beta1 = {args.beta1}, "
          f"beta2 = {args.beta2}, 1-beta2 = {'1.0 - beta2' if q is None else q}, epsilon = {args.epsilon}")
    print(f"initial state {names} = {np.array2string(z0, precision=6)}")
    print(f"discard {args.start:,} iterates, measure {args.end - args.start:,}")
    r = adam_lyapunov_spectrum(z0, a, h, args.beta1, args.start, args.end, beta2=args.beta2, one_minus_beta2=q,
                               epsilon=args.epsilon, blocks=args.blocks, keep=args.keep)
    report(r, "G_beta1")
    tag = settings_tag(a=a, h=h, beta1=args.beta1, beta2=args.beta2, q=q, epsilon=args.epsilon, z0=z0,
                       blocks=args.blocks, keep=args.keep)
    name = args.name or f"adam_d{d}_h{h:.6g}_b1{args.beta1:g}_{args.start}-{args.end}_{tag}"
    save_and_plot(r, names, plot, name, f"Adam, d = {d}, h = {h:.6g}, beta1 = {args.beta1:g}", "G_beta1",
                  not args.no_show, a=a, h=h, beta1=args.beta1, beta2=args.beta2, epsilon=args.epsilon, z0=z0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
