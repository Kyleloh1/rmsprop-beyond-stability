"""Figure SM9: gallery of orbit clouds after the transient with positive leading FTLEs.

For h = (1.06, 1.1, 1.93, 2.4, 3.0, 6.654) x 1e-6 (formed as products), one P-orbit of the map G from
X = (0.3, 0.4, -0.3), W = 0 is sampled at P returns 375,001 to 400,000, and the odd parity is one further
G step (kernels.sweeps.odd_parity_states) with the literals 0.98, 0.02 and A X rounded as x @ A.T. The shown
states are thus G steps 750,002 to 800,001, one step after the caption's range, and the even and odd steps use
values of 1 - beta 5 ulp apart; both choices reproduce the arrays behind Figure SM9. The panel exponents
per G step come from a separate run that discards 375,000 P returns, warms up for 10,000 and measures 10^7
in ten blocks.
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_full
from rmsprop_dynamics.diagnostics.paper_array_checks import check_paper_arrays
from rmsprop_dynamics.ensemble.lyapunov_protocols import QRExponentOptions, qr_exponents
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import MATVEC_ORDERS, odd_parity_states
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import model_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_rmsprop import use_math_text
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_true
from rmsprop_dynamics.context import BaseOptions, ScriptContext, model_binding

SCRIPT_ID = "figSM09_strange_attractor_gallery"
TITLE = "Figure SM9: gallery of chaotic orbit clouds with per-G FTLEs"
INPUTS = (
    "inputs/saved/checksums/array_hashes_nonsurvey.json",
    "inputs/saved/checksums/array_hashes_paper_runs.json",
    "inputs/saved/model/exact_model.json",
)
OUTPUTS = (
    "outputs/figSM09_strange_attractor_gallery/data/chaotic_gallery_orbits.npz",
    "outputs/figSM09_strange_attractor_gallery/data/gallery_exponents.npz",
    "outputs/figSM09_strange_attractor_gallery/data/gallery_rates.json",
    "outputs/figSM09_strange_attractor_gallery/figures/strange_attractor_gallery.pdf",
)
PAPER_FIGURES = {"strange_attractor_gallery.pdf": "Bif-Analysis-Images/strange_attractor_gallery.pdf"}


@dataclass(frozen=True)
class Options(BaseOptions):
    """Settings of the six orbits, the exponent runs and the layout of Figure SM9; the defaults draw it as printed."""
    style: str = "paper"
    design_width_pt: float = 468.0

    h_micro: tuple = (1.06, 1.1, 1.93, 2.4, 3.0, 6.654)  # learning rates in units of 1e-6
    start: tuple = PAPER_START_Z0  # W = 0
    one_minus_beta: str = "runtime"  # 1 - beta of the trajectory kernel: 'runtime' (1.0 - 0.98) or 'literal' (0.02)
    last_return: int = 400_000  # P return of the last sample (800,000 G steps)
    window: int = 25_000  # sampled P returns (50,000 G states shown)
    qr_warm: int = 2048  # QR warm-up of the plotted run
    qr_measure: int = 10_000  # QR measured P returns of the plotted run
    qr_blocks: int = 5  # QR blocks of the plotted run
    # 'long' (a separate run with long_warm, long_measure) or 'final_window' (QR blocks of the plotted run)
    panel_rates: str = "long"
    long_warm: int = 10_000  # QR warm-up of the long panel rates
    long_measure: int = PAPER_MEASURE  # measured P returns of the long panel rates
    long_blocks: int = 10  # blocks of the long panel rates
    quick_long_measure: int = 10_000  # long_measure in quick mode
    odd_beta: float = BETA  # this and the next two: constants of the odd-parity step (the literals .98, .02, 1e-7)
    odd_one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    odd_epsilon: float = EPSILON
    # 'left_to_right' (FMA-free reference) or 'blas_fma_chain' (the NumPy x @ A.T rounding)
    odd_matvec_order: str = "blas_fma_chain"
    quick_last_return: int = 20_000  # last_return and window in quick mode
    quick_window: int = 4000
    figsize: tuple = (8.2, 4.6 * 1.22)
    dpi: int = 350
    # 'uniform' (both classes in colours[0], alphas[0]) or 'parity' (even colours[0], odd colours[1])
    coloring: str = "uniform"
    colours: tuple = ("#145a87", "#D55E00")  # (even, odd)
    alphas: tuple = (0.52, 0.35)  # (even, odd)
    marker_size: float = 0.13
    title_fontsize: float = 7.4
    tick_params: tuple = (6.5, 2.0, 1.0)  # (labelsize, length, pad)
    subplots_adjust: tuple = (0.095, 0.99, 0.90, 0.14, 0.58, 0.42)  # left, right, top, bottom, hspace, wspace
    title_lines: int = 2  # 1: h and the rate on one line; 2: the rate on a second line
    math_text_ticks: bool = True  # typeset linear tick labels as math text

    def __post_init__(self):
        """Check the number of panels, the window, and the choices of colouring, title, arithmetic and exponent run."""
        super().__post_init__()
        require(self.coloring in ("uniform", "parity"), "rmsprop_dynamics:figSM09:BadColoring",
                f"coloring={self.coloring!r}")
        require(self.title_lines in (1, 2), "rmsprop_dynamics:figSM09:BadTitleLines", f"title_lines={self.title_lines!r}")
        require(len(self.h_micro) == 6, "rmsprop_dynamics:figSM09:BadPanels", "six learning rates (2 x 3 panels)")
        require(self.odd_matvec_order in MATVEC_ORDERS, "rmsprop_dynamics:figSM09:BadOrder",
                f"odd_matvec_order={self.odd_matvec_order!r}")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figSM09:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.window <= self.last_return and self.quick_window <= self.quick_last_return,
                "rmsprop_dynamics:figSM09:BadWindow", "window exceeds last_return")
        require(self.panel_rates in ("final_window", "long"), "rmsprop_dynamics:figSM09:BadPanelRates",
                f"panel_rates={self.panel_rates!r}")

    def learning_rates(self):
        """Return the six learning rates ``h_micro`` * 1e-6 as an array, formed as products as for the figure."""
        return np.array(self.h_micro, dtype=float) * 1e-6


def run(options=None):
    """Compute the six orbits and their leading exponents, draw Figure SM9 and run the checks.

    Each orbit is sampled once per P return and stepped once more by G for the other parity. The panel
    rates are per step of G, from a separate long run or from the QR blocks of the plotted run.
    Saves the orbits and rates; a full run compares them with their saved hashes and requires
    every rate to be positive.
    """
    options = options or Options()
    ctx = ScriptContext(__file__, SCRIPT_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = model_spec(model, options.one_minus_beta)
    last_return, window = ((options.quick_last_return, options.quick_window) if options.quick
                           else (options.last_return, options.window))
    h = options.learning_rates()
    trajectory = TrajectoryWindowOptions(checkpoints=(last_return,), window=window, stride=1,
                                         qr_warm=options.qr_warm, qr_measure=options.qr_measure,
                                         qr_blocks=options.qr_blocks, beta=spec.beta, one_minus_beta=spec.q,
                                         epsilon=spec.epsilon)
    result = trajectory_windows(np.tile(np.array(options.start), (len(h), 1)), h, model.a, trajectory,
                                threads=options.workers)
    states = np.array(result.samples[:, 0])
    rates = np.array(result.ftle_blocks[:, 0, :, 0])
    odd = odd_parity_states(states, h, model.a, beta=options.odd_beta, one_minus_beta=options.odd_one_minus_beta,
                            epsilon=options.odd_epsilon, matvec_order=options.odd_matvec_order)
    per_g = np.mean(rates, axis=1) / 2
    ctx.save_npz("chaotic_gallery_orbits.npz", h=h, states=states, odd=odd, block_rates_per_P=rates)
    measured = options.qr_measure
    if options.panel_rates == "long":
        measured = options.quick_long_measure if options.quick else options.long_measure
        long = qr_exponents(np.tile(np.array(options.start), (len(h), 1)), h, model.a,
                            QRExponentOptions(burn=last_return - window, warm=options.long_warm, measure=measured,
                                              blocks=options.long_blocks), ctx.options.workers)
        per_g = np.array(long.exponents[:, 0])
        ctx.save_npz("gallery_exponents.npz", h=long.h, exponents=long.exponents, block_rates=long.block_rates,
                     final_state=long.final_state)
    ctx.save_json("gallery_rates.json", dict(h=h.tolist(), leading_rate_per_G=per_g.tolist(),
                                             block_rates_per_P=rates.tolist(), panel_rates=options.panel_rates,
                                             qr_measured_P_returns=measured))
    _plot(ctx, options, h, states, odd, per_g)
    check_paper_arrays(ctx, "chaotic_gallery_orbits.npz")
    if paper_full(options) and options.panel_rates == "long":
        check_long_window_arrays(ctx, "gallery_exponents.npz")
    if not options.quick:
        ctx.check(check_true("Each gallery shows a positive leading estimate", (per_g > 0).all(), "Figure SM9"))
    ctx.note(start=list(options.start), leading_rate_per_G=per_g.tolist())
    return ctx.finish(model_binding(spec, model))


def _plot(ctx, options, h, states, odd, per_g):
    """Draw Figure SM9: six X1-X2 clouds of both parities, with h and the rate per step of G ``per_g`` in the titles.

    ``states`` and ``odd`` have shape (6, window, 6).
    """
    import matplotlib.pyplot as plt
    apply_style("serif_dejavu_8", options.style)
    fig, axes = plt.subplots(2, 3, figsize=options.figsize)
    labelsize, length, pad = options.tick_params
    (even_colour, odd_colour), (even_alpha, odd_alpha) = options.colours, options.alphas
    for i, (ax, hh) in enumerate(zip(axes.flat, h)):
        if options.coloring == "uniform":
            both = np.concatenate((states[i, :, :2], odd[i, :, :2]))
            ax.scatter(both[:, 0], both[:, 1], s=options.marker_size, c=even_colour, alpha=even_alpha, lw=0,
                       rasterized=True)
        else:
            ax.scatter(states[i, :, 0], states[i, :, 1], s=options.marker_size, c=even_colour, alpha=even_alpha,
                       lw=0, rasterized=True)
            ax.scatter(odd[i, :, 0], odd[i, :, 1], s=options.marker_size, c=odd_colour, alpha=odd_alpha, lw=0,
                       rasterized=True)
        separator = ", " if options.title_lines == 1 else "\n"
        ax.set_title(fr"$h={hh * 1e6:g}\times10^{{-6}}${separator}$\hat\lambda_1={per_g[i]:.4f}$",
                     fontsize=options.title_fontsize)
        ax.set_xlabel("$X_1$")
        if i % 3 == 0:
            ax.set_ylabel("$X_2$")
        ax.tick_params(labelsize=labelsize, length=length, pad=pad)
    left, right, top, bottom, hspace, wspace = options.subplots_adjust
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, hspace=hspace, wspace=wspace)
    if options.math_text_ticks:
        use_math_text(fig)
    ctx.save_figure(fig, "strange_attractor_gallery.pdf", dpi=options.dpi)
