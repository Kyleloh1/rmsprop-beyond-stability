"""Figure SM1, Lyapunov exponent protocols.

Recomputes the short- and long-window finite-time exponent curves at the 336 learning rates of the archived sweep
inputs/frozen/routes_to_chaos/fig3b_corrected.npz, from X = (0.3, 0.4, -0.3), W = 0. Returns use P = G² for
iteration counts in the long protocol and estimates are per G. The long curve is also drawn in the middle panel of
Figure 3 (fig03_master_bifurcation).

Manuscript protocol (SIADS revision of 2026-11-23): the long curve discards 1.6e7 P returns,
warms the QR frame up for 10^4 P returns and measures 10^7 P returns in ten blocks (``PAPER_LONG``; the legend
counts 3.2e7 discarded and 2e7 measured G steps). The short curve keeps 50,000 discarded and 20,000 measured G
steps. A full run checks that below h_* the long curve agrees with the linear contraction rate at the origin
(``origin_exponent``) within 1e-6, and compares protocols.npz and long_blocks.npz bit for bit with the saved
10^7-iteration runs (diagnostics.long_window_checks; lyapunov_10m_2026-11-23 phase1.master() and draw_master()).
Evidence: REPRODUCIBLE_FLOATING_POINT; the class reading at +-2e-4 is a numerical diagnostic.
"""

from dataclasses import dataclass, replace

import numpy as np

from rmsprop_dynamics.constants import H_STAR_OUTSIDE, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays
from rmsprop_dynamics.ensemble.batch_ftle import BatchFTLEOptions, batch_ftle
from rmsprop_dynamics.ensemble.lyapunov_protocols import LongProtocolOptions, long_protocol_strip, origin_exponent
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.verification import check_bound, check_equal, check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = 'figSM01_lyapunov_protocols'
TITLE = 'Figure SM1, Lyapunov exponent protocols'
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/model/exact_model.json",
    "inputs/frozen/routes_to_chaos/fig3b_corrected.npz",
)
OUTPUTS = (
    "outputs/figSM01_lyapunov_protocols/data/long_blocks.npz",
    "outputs/figSM01_lyapunov_protocols/data/protocols.npz",
    "outputs/figSM01_lyapunov_protocols/figures/fig3b_protocols.pdf",
)
PAPER_FIGURES = {'fig3b_protocols.pdf': 'Bif-Analysis-Images/fig3b_protocols.pdf'}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Options of this workflow: those of BaseOptions, with style='paper' and design_width_pt = 468.0."""

    style: str = "paper"
    design_width_pt: float = 468.0


# Long protocol of the manuscript: 1.6e7 P discarded, 10^4 P warm-up, 10^7 P measured in ten blocks.
PAPER_LONG = LongProtocolOptions(retry_disagreements=False, measure=PAPER_MEASURE)
LONG_LABEL = r"$3.2\times10^{7}$ discarded, $2\times10^{7}$ measured"

def run(options=None):
    """Generate the short/long protocol comparison."""
    from matplotlib import pyplot as plt
    from rmsprop_dynamics.plotting.style import apply_style

    ctx = WorkflowContext(__file__, WORKFLOW_ID, options or Options(), INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    with np.load(ctx.frozen("routes_to_chaos/fig3b_corrected.npz")) as z:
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
    return ctx.finish(model_binding(a_sym_spec(model), model))
