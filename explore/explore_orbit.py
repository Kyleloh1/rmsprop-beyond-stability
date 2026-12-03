#!/usr/bin/env python3
"""Plot one RMSProp orbit and compute its full Lyapunov spectrum and Kaplan-Yorke dimension.

The normalized map (X = x/h, W = sqrt(v)/h) is iterated from the initial state (iterate 0); iterates before
--start are discarded and the plot and the exponents use iterates start..end-1. Results go to outputs/explore/.

    .venv/bin/python explore/explore_orbit.py                       # d = 3, h = 1.06e-6 (Figure 7)
    .venv/bin/python explore/explore_orbit.py --d 2                # the purple d = 2 orbit of Figure 11(b)
    .venv/bin/python explore/explore_orbit.py --d 3 --h 1.0514e-6 --start 500000 --end 2500000 --plot W1,W3
    .venv/bin/python explore/explore_orbit.py --d 3 --x0 0.1,0.2,0.3 --v0 0,0,0   # physical start (x, v)
    .venv/bin/python explore/explore_orbit.py --d 2 --matrix "[[1.0, 0.2], [0.2, 0.5]]" --h 5e-7

Without --matrix, --h or a start, each dimension uses the setting of the paper:

    d = 1    A = [[0.8]],   h = 3.75e-6, the start used by the d = 1 sweep of fig11_d2_coexistence
    d = 2    A = A_2,       h = 3.75e-6, beta = 0.5, purple start of Figure 11(b)
    d = 3    A = A,     h = 1.06e-6, X = (0.3, 0.4, -0.3), W = 0 (Figure 7)
    d = 4,5  A = A_d(0.1),  h = 1.06e-6, starts of Figure 12, W = 0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "explore"))

from rmsprop_dynamics.constants import ONE_MINUS_BETA_LITERAL, PAPER_START_Z0  # noqa: E402
from rmsprop_dynamics.ensemble.block_extension import BlockSweepOptions  # noqa: E402
from rmsprop_dynamics.kernels.lowdim import lowdim_initial  # noqa: E402
from rmsprop_dynamics.model.matrices import a2_matrix, block_extension_matrix  # noqa: E402
from rmsprop_dynamics.model.spec import load_exact_model  # noqa: E402
from rmsprop_dynamics.paths import setup_project_paths  # noqa: E402
from spectrum_kernels import lyapunov_spectrum  # noqa: E402


def paper_setting(d):
    """Return the paper's matrix, learning rate, initial state and 1-beta for dimension d.

    The result is (a, h, z0, one_minus_beta, label); one_minus_beta is None for 1.0 - beta at run time.
    """
    if d in (1, 2):
        a = np.array([[0.8]]) if d == 1 else a2_matrix()
        h = 3.75e-6
        return a, h, lowdim_initial(a, h), None, "A = [[0.8]]" if d == 1 else "A = A_2"
    a3 = load_exact_model(setup_project_paths().saved / "model" / "exact_model.json").a
    if d == 3:
        return a3, 1.06e-6, np.array(PAPER_START_Z0), None, "A = A"
    options = BlockSweepOptions()
    tail = options.x_tail_d4 if d == 4 else options.x_tail_d5
    z0 = np.r_[options.x_head, tail, np.zeros(d)]
    return block_extension_matrix(a3, d), 1.06e-6, z0, ONE_MINUS_BETA_LITERAL, f"A = A_{d}(0.1)"


def _floats(text, n, name):
    """Return the n comma-separated numbers in ``text`` as an array; ``name`` is the option named in the error."""
    values = [float(v) for v in text.split(",")]
    if len(values) != n:
        raise SystemExit(f"{name} needs {n} comma-separated values, got {len(values)}")
    return np.array(values)


def memory_weight(beta, given, preset, default_beta=0.98):
    """Return the value to use for 1 - beta, None meaning 1.0 - beta at run time.

    It is ``given`` if set (it must equal 1 - beta to 1e-12), else ``preset`` at the default beta, else None.
    """
    if given is not None:
        if abs(given - (1.0 - beta)) > 1e-12:
            raise SystemExit(f"the value for 1 - beta, {given}, does not match beta = {beta}")
        return given
    return preset if beta == default_beta else None


def no_mixed_start(args, physical, normalized):
    """Stop the program if the start is given partly in physical and partly in normalized coordinates.

    ``physical`` and ``normalized`` are the names of the command-line options of each kind.
    """
    if any(getattr(args, n) for n in physical) and any(getattr(args, n) for n in normalized):
        raise SystemExit("give the initial state either in physical (" + ", ".join("--" + n for n in physical)
                         + ") or in normalized coordinates (" + ", ".join("--" + n for n in normalized) + "), not both")


def settings_tag(**values):
    """Return eight hex digits of a hash of the run settings, so that different settings give different file names."""
    import hashlib
    text = repr(sorted((k, np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in values.items()))
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def coordinate_labels(d):
    """Return the labels X1..Xd, W1..Wd of the state coordinates."""
    return [f"X{i + 1}" for i in range(d)] + [f"W{i + 1}" for i in range(d)]


def main(argv=None):
    """Parse the command line, compute the orbit and its spectrum, print them and save the data and the plot."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--d", type=int, default=3, choices=[1, 2, 3, 4, 5], help="dimension (3)")
    p.add_argument("--matrix", help="Hessian as JSON, e.g. \"[[1.0, 0.2], [0.2, 0.5]]\" (default: the paper's)")
    p.add_argument("--h", type=float, help="learning rate (default: the paper's for this d)")
    p.add_argument("--beta", type=float, help="memory decay (the paper's: 0.5 for d = 2, else 0.98)")
    p.add_argument("--one-minus-beta", type=float, help="value used for 1 - beta (default: the paper's)")
    p.add_argument("--epsilon", type=float, default=1e-7, help="regularizer (1e-7)")
    p.add_argument("--X0", help="initial X, d comma-separated values (normalized)")
    p.add_argument("--W0", help="initial W, d values (normalized; default 0 when --X0 is given)")
    p.add_argument("--x0", help="initial x, d values (physical; X = x/h)")
    p.add_argument("--v0", help="initial v, d values >= 0 (physical; W = sqrt(v)/h; default 0)")
    p.add_argument("--start", type=int, default=100_000, help="first plotted and measured iterate (100,000)")
    p.add_argument("--end", type=int, default=1_100_000, help="end of the window (1,100,000)")
    p.add_argument("--blocks", type=int, default=10, help="blocks for the spread of the exponents (10)")
    p.add_argument("--keep", type=int, default=100_000, help="largest number of plotted iterates (100,000)")
    p.add_argument("--plot", default=None, help="coordinates to plot, e.g. X1,X2 or X1,X2,X3 (default X1,X2; d = 1: X1,W1)")
    p.add_argument("--name", help="output file name (default from d, h and the window)")
    p.add_argument("--no-show", action="store_true", help="do not open a window")
    args = p.parse_args(argv)

    d = args.d
    if args.beta is None:
        args.beta = 0.5 if d == 2 else 0.98
    a, h, z0, q, label = paper_setting(d)
    if args.matrix:
        a = np.array(json.loads(args.matrix), dtype=np.float64)
        if a.shape != (d, d) or not np.allclose(a, a.T) or np.linalg.eigvalsh(a).min() <= 0:
            raise SystemExit(f"--matrix must be a symmetric positive definite {d} x {d} matrix")
        label = "A from --matrix"
    if args.h is not None:
        h = args.h
    q = memory_weight(args.beta, args.one_minus_beta, q)
    no_mixed_start(args, ("x0", "v0"), ("X0", "W0"))
    if args.x0 or args.v0:
        x = _floats(args.x0, d, "--x0") if args.x0 else z0[:d] * h
        v = _floats(args.v0, d, "--v0") if args.v0 else np.zeros(d)
        if (v < 0).any():
            raise SystemExit("--v0 must be >= 0")
        z0 = np.r_[x / h, np.sqrt(v) / h]
    if args.X0 or args.W0:
        X = _floats(args.X0, d, "--X0") if args.X0 else z0[:d]
        W = _floats(args.W0, d, "--W0") if args.W0 else np.zeros(d)
        z0 = np.r_[X, W]

    names = coordinate_labels(d)
    plot = plot_coordinates(args.plot, names, "X1,W1" if d == 1 else "X1,X2")

    print(f"d = {d}, {label}, {describe_rates(a, h, args.epsilon)}, "
          f"beta = {args.beta}, 1-beta = {'1.0 - beta' if q is None else q}, epsilon = {args.epsilon}")
    print(f"initial state {names} = {np.array2string(z0, precision=6)}")
    print(f"discard {args.start:,} iterates, measure {args.end - args.start:,}")
    r = lyapunov_spectrum(z0, a, h, args.start, args.end, beta=args.beta, one_minus_beta=q,
                          epsilon=args.epsilon, blocks=args.blocks, keep=args.keep)
    report(r, "G")
    tag = settings_tag(a=a, h=h, beta=args.beta, q=q, epsilon=args.epsilon, z0=z0, blocks=args.blocks, keep=args.keep)
    name = args.name or f"d{d}_h{h:.6g}_{args.start}-{args.end}_{tag}"
    save_and_plot(r, names, plot, name, f"d = {d}, h = {h:.6g}", "G", not args.no_show,
                  a=a, h=h, beta=args.beta, epsilon=args.epsilon, z0=z0)
    return 0


def describe_rates(a, h, epsilon, beta1=None):
    """Return a text with lambda_max of ``a``, h, and h relative to the stability threshold of the origin.

    The threshold is h_* = 2 eps / lambda_max for RMSProp and h_*(beta1) = 2 eps (1 + beta1)/((1 - beta1)
    lambda_max) for Adam.
    """
    lam_max = float(np.linalg.eigvalsh(a).max())
    if beta1 is None:
        return f"lambda_max = {lam_max:.6g}, h = {h:.6g} (h/h_* = {h * lam_max / (2 * epsilon):.4g})"
    threshold = 2 * epsilon * (1 + beta1) / ((1 - beta1) * lam_max)
    return f"lambda_max = {lam_max:.6g}, h = {h:.6g} (h/h_*(beta1) = {h / threshold:.4g}, Adam threshold)"


def report(r, step):
    """Print the Lyapunov exponents with their spread over the blocks, their sum, D_KY and any warnings.

    r is the output of lyapunov_spectrum or adam_lyapunov_spectrum; step names the map whose steps the
    exponents count ("G" or "G_beta1"). The sum is printed next to the mean of log|det DG|, which it should equal.
    """
    if r["first_bad"] >= 0:
        print(f"warning: non-finite value at iterate {r['first_bad']:,} (the orbit probably reached the origin, "
              f"where W underflows and the Jacobian is singular); the estimates below are means over the "
              f"{r['measured_steps']:,} steps up to and including the stop, and D_KY is not computed")
    lo, hi = np.nanmin(r["block_exponents"], axis=0), np.nanmax(r["block_exponents"], axis=0)
    print(f"\nLyapunov exponents per {step} step (mean over the window; min and max over the blocks):")
    for j, (m, l, u) in enumerate(zip(r["exponents"], lo, hi), 1):
        print(f"  lambda_{j:<2d} = {m: .6e}   [{l: .3e}, {u: .3e}]")
    total, logdet = r["sum_check"]
    print(f"sum of the exponents {total: .6e}; mean log|det D{step}| {logdet: .6e} (should agree)")
    print(f"Kaplan-Yorke dimension D_KY = {r['kaplan_yorke']:.4f}")
    if r["first_bad"] < 0 and (hi[0] > 0) != (lo[0] > 0):
        print("note: the sign of the leading exponent changes between blocks; use a longer window")


def plot_coordinates(text, names, default):
    """Return the list of two or three coordinates named in ``text`` (or ``default``), checked against ``names``."""
    plot = (text or default).split(",")
    if len(plot) not in (2, 3) or any(c not in names for c in plot):
        raise SystemExit(f"--plot takes 2 or 3 of {', '.join(names)}")
    return plot


def save_and_plot(r, names, plot, name, title, step, show, **saved):
    """Save the results to name.npz and plot the orbit and the spectrum to name.png and .pdf, in outputs/explore/.

    r is the output of lyapunov_spectrum or adam_lyapunov_spectrum, plot the 2 or 3 of the coordinate labels
    names to draw, title the start of the orbit panel title, step ("G" or "G_beta1") the axis label; saved holds
    further arrays and values stored in the .npz. With show, the figure is also opened in a window.
    """
    out = ROOT / "outputs" / "explore"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{name}.npz", start=r["start"], end=r["end"], measured_steps=r["measured_steps"],
             first_bad=r["first_bad"], stride=r["stride"], orbit=r["orbit"],
             exponents=r["exponents"], block_exponents=r["block_exponents"], kaplan_yorke=r["kaplan_yorke"],
             **saved)
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo, hi = np.nanmin(r["block_exponents"], axis=0), np.nanmax(r["block_exponents"], axis=0)
    fig = plt.figure(figsize=(10, 4.2))
    idx = [names.index(c) for c in plot]
    orbit = r["orbit"]
    if len(idx) == 3:
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        ax.scatter(*(orbit[:, i] for i in idx), s=0.3, alpha=0.5, lw=0)
        ax.set_zlabel(plot[2])
    else:
        ax = fig.add_subplot(1, 2, 1)
        ax.scatter(orbit[:, idx[0]], orbit[:, idx[1]], s=0.3, alpha=0.5, lw=0)
    ax.set_xlabel(plot[0])
    ax.set_ylabel(plot[1])
    ax.set_title(f"{title}\niterates {r['start']:,} to {r['end']:,}"
                 + (f" (every {r['stride']})" if r["stride"] > 1 else ""), fontsize=9)
    bx = fig.add_subplot(1, 2, 2)
    k = np.arange(1, r["exponents"].size + 1)
    bx.axhline(0, color="0.6", lw=0.8)
    bx.errorbar(k, r["exponents"], yerr=[r["exponents"] - lo, hi - r["exponents"]], fmt="o", capsize=3)
    bx.set_xticks(k)
    bx.set_xlabel("j")
    bx.set_ylabel(rf"$\lambda_j$ per ${step.replace('beta1', '{\\beta_1}')}$ step")
    bx.set_yscale("symlog", linthresh=1e-4)
    finite = np.isfinite(lo) & np.isfinite(hi)
    if finite.any():
        bx.set_ylim(min(2.0 * lo[finite].min(), -1e-3), max(2.0 * hi[finite].max(), 1e-3))
    bx.set_title(f"Lyapunov spectrum; D_KY = {r['kaplan_yorke']:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=200)
    fig.savefig(out / f"{name}.pdf")
    print(f"\nwrote {out / name}.png, .pdf and .npz")
    if show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
