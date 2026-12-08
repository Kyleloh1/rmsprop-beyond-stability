"""Figure SM1: short- and long-window finite-time Lyapunov exponents on the 336 learning rates of Figure 3 (b).

Both curves start from X = (0.3, 0.4, -0.3), W = 0 and are reported per G step. The long curve discards
1.6e7 P returns, continues the QR iteration for another 10^4 iterations and measures 10^7 P returns in ten blocks (the legend counts
3.2e7 discarded and 2e7 measured G steps); the short curve discards 50,000 and measures 20,000 G steps.
The long curve is also panel (b) of Figure 3. Below h_* it must agree with the linear contraction rate at
the origin within 1e-6.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions, batch_ftle
from rmsprop_dynamics.ensemble.lyapunov_protocols import LongProtocolOptions, long_protocol_strip, origin_exponent
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = 'figSM01_lyapunov_protocols'
TITLE = 'Figure SM1, Lyapunov exponent protocols'
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/model/exact_model.json",
    "inputs/saved/routes_to_chaos/fig3b_protocols.npz",
)
OUTPUTS = (
    "outputs/figSM01_lyapunov_protocols/data/long_blocks.npz",
    "outputs/figSM01_lyapunov_protocols/data/protocols.npz",
    "outputs/figSM01_lyapunov_protocols/figures/fig3b_protocols.pdf",
)
PAPER_FIGURES = {'fig3b_protocols.pdf': 'Bif-Analysis-Images/fig3b_protocols.pdf'}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Printed style and width of Figure SM1; the protocols are fixed in the script."""

    style: str = "paper"
    design_width_pt: float = 468.0


# Long protocol of the manuscript: 1.6e7 P discarded, 10^4 P warm-up, 10^7 P measured in ten blocks.
PAPER_LONG = LongProtocolOptions(retry_disagreements=False, measure=PAPER_MEASURE)
LONG_LABEL = r"$3.2\times10^{7}$ discarded, $2\times10^{7}$ measured"

def run(options=None):
    """Compute the leading Lyapunov exponent at 336 learning rates by two protocols and draw Figure SM1.

    Both exponents are per step of G. Saves the curves, the block rates of the long protocol and the
    smallest block. In a full run the long curve below h_* must agree with the linear rate at the
    origin, and the arrays are compared with their saved hashes.
    """
    from matplotlib import pyplot as plt
    from rmsprop_dynamics.plotting.style import apply_style

    ctx = ScriptContext(__file__, SCRIPT_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    with np.load(ctx.saved("routes_to_chaos/fig3b_protocols.npz")) as z:
        h = z["h"]
    h_star = H_STAR_OUTSIDE
    short_opts = BatchFTLEOptions(matvec_order="left_to_right")
    long_opts = PAPER_LONG
    if ctx.options.quick:
        short_opts = replace(short_opts, burn=1000, measure=2000, tail_length=128)
        long_opts = replace(long_opts, burn_check=2_000, burn=10_000, burn_retry=30_000,
                            warm=1_000, measure=2_000)
    starts = np.tile(PAPER_START_Z0, (h.size, 1))
    short = batch_ftle(h, np.zeros(h.size, bool), starts, model.a, short_opts).largest_le
    measurement = long_protocol_strip(h, starts, model.a, long_opts, threads=ctx.options.workers)
    long_blocks = measurement.block_rates[:, :, 0]
    long = long_blocks.mean(axis=1)
    block_min = long_blocks.min(axis=1)
    prediction = origin_exponent(h, model.a, model.beta, model.epsilon)
    ctx.save_npz("long_blocks.npz", h=h, blocks_per_G=long_blocks, start=PAPER_START_Z0)
    ctx.note(data_mode="recomputed", start=list(PAPER_START_Z0), long_options=vars(long_opts))
    ctx.check(check_equal("Learning-rate lanes", h.size, 336, "SM3.4"),
              check_true("Strictly increasing learning rates", np.all(np.diff(h) > 0), "SM3.4"),
              check_true("Both exponent strips cover the grid",
                         short.shape == long.shape == h.shape and np.isfinite([short, long]).all(), "Figure SM1"))
    if not ctx.options.quick:
        ctx.check(check_bound("Maximum error below threshold relative to the origin prediction",
                              float(np.max(abs(long[h < h_star] - prediction[h < h_star]))),
                              "Linear contraction rate and square-root memory decay", upper=1e-6))
    ctx.save_npz("protocols.npz", h=h, h_star=h_star, short=short, long=long, block_min=block_min)
    check_long_window_arrays(ctx, "protocols.npz", "long_blocks.npz")

    apply_style("serif_9", "stix_uniform")
    fig, ax = plt.subplots(figsize=(6.55, 2.6))
    ax.plot(h * 1e6, short, color="#D55E00", lw=0.8,
            label=r"$5\times10^{4}$ discarded, $2\times10^{4}$ measured")
    ax.plot(h * 1e6, long, color="#0072B2", lw=0.9,
            label=LONG_LABEL)
    ax.set_yscale("symlog", linthresh=1e-5, linscale=0.6)
    for rate in (-2e-4, 2e-4):
        ax.axhline(rate, color="0.45", lw=0.6, ls=(0, (1, 2)))
    ax.axhline(0, color="0.6", lw=0.5)
    ax.axvline(h_star * 1e6, color="0.3", lw=0.7, ls=(0, (4, 3)))
    ax.set(xlim=(0, 3), yticks=[-1e-2, -1e-3, -1e-4, 0, 1e-4, 1e-3, 1e-2],
           xlabel=r"$h\ (10^{-6})$", ylabel=r"FTLE per $G$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False, fontsize=8,
              handlelength=1.6, columnspacing=1.4, borderaxespad=0.2)
    ax.tick_params(direction="out", length=3)
    ctx.save_figure(fig, "fig3b_protocols.pdf", paper_typography=dict(uniform_text=False, pad_inches=0.02),
                    bbox_inches="tight", pad_inches=0.02)
    return ctx.finish(model_binding(model_spec(model), model))
