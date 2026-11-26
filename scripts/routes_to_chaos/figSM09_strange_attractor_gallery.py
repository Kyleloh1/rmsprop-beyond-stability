"""Figure SM9: gallery of post-transient orbit clouds with positive leading FTLEs.

Paper
-----
supplement.tex, label ``fig:strange-gallery``, asset
``Bif-Analysis-Images/strange_attractor_gallery.pdf``. Caption: A_sym,
beta = 0.98, eps = 1e-7, 750,000 discarded G steps and the next 50,000 G
states shown; both parity classes in the X1-X2 projection; the leading FTLE
printed above each panel is per G step.

Computation
-----------
For h = (1.06, 1.1, 1.93, 2.4, 3.0, 6.654) x 1e-6 (products, as in the legacy
script), one P-orbit of the epsilon-outside map (1-beta = 1.0-0.98, the
legacy kernel's choice) from X = (0.3, 0.4, -0.3), W = 0 is sampled every P
return for P returns 375,001..400,000 (``kernels.trajectories``), i.e. G steps
750,002, 750,004, ..., 800,000. The odd parity is one further G step
(G steps 750,003..800,001, ``kernels.sweeps.odd_parity_states``) with the
literals .98/.02 of the legacy script and A X rounded as the legacy x @ A.T
(``odd_matvec_order='blas_fma_chain'``). The shown states are therefore
G steps 750,002..800,001, one step after the caption's range, as in the
legacy script. Even and odd states use different binary64 values of 1-beta
(1.0-0.98 and 0.02, 5 ulp apart), as in the legacy script. Both parity
classes are drawn in one colour (``coloring='uniform'``).

The panel exponents come from a separate run from the same start
(``panel_rates='long'``, ``ensemble.lyapunov_protocols.qr_exponents``):
375,000 P returns discarded (the 750,000 G steps of the caption), a
10,000-return QR warm-up and 10^7 P returns measured in ten blocks, reported
per G step. The QR blocks of the plotted run (final 10,000 P returns, 5
blocks of 2,000) are stored as block_rates_per_P but not printed.

Checks
------
The full run compares the arrays of data/chaotic_gallery_orbits.npz bit for
bit with the content hashes of the zero-memory manuscript run of 2026-11-18
(``diagnostics.zero_memory_checks``) and data/gallery_exponents.npz bit for
bit with the saved 10^7-iteration runs (``diagnostics.long_window_checks``;
lyapunov_10m_2026-11-23 phase1.gallery()), and every panel must show a
positive leading estimate. Evidence: REPRODUCIBLE_FLOATING_POINT; positive
finite-time exponents are not a proof of chaos.

Inputs
------
inputs/frozen/model/exact_model.json (A_sym).

Outputs
-------
data/chaotic_gallery_orbits.npz   h, states (6, 25000, 6), odd (6, 25000, 6), block_rates_per_P (6, 5)
data/gallery_rates.json           lambda-hat per G per panel
data/gallery_exponents.npz        h, exponents (6, 1), block_rates (6, 10, 1) per G, final_state
figures/strange_attractor_gallery.pdf

Legacy source
-------------
RMSProp-Dynamics/investigations/symmetric_routes_to_chaos_2026-09-27/code/
plot_asym_supplement_nonadam.py, function chaos_gallery (run under
/opt/anaconda3, Matplotlib 3.11.0, NumPy with Accelerate).
"""

from dataclasses import dataclass

import numpy as np

from rmsprop_dynamics.constants import BETA, EPSILON, ONE_MINUS_BETA_LITERAL, PAPER_START_Z0
from rmsprop_dynamics.diagnostics.long_window_checks import PAPER_MEASURE, check_long_window_arrays, paper_full
from rmsprop_dynamics.diagnostics.zero_memory_checks import check_paper_arrays
from rmsprop_dynamics.ensemble.lyapunov_protocols import QRExponentOptions, qr_exponents
from rmsprop_dynamics.errors import require
from rmsprop_dynamics.kernels.sweeps import MATVEC_ORDERS, odd_parity_states
from rmsprop_dynamics.kernels.trajectories import TrajectoryWindowOptions, trajectory_windows
from rmsprop_dynamics.model.spec import a_sym_spec, load_exact_model
from rmsprop_dynamics.plotting.paper_rmsprop import use_math_text
from rmsprop_dynamics.plotting.style import apply_style
from rmsprop_dynamics.verification import check_true
from rmsprop_dynamics.workflow import BaseOptions, WorkflowContext, model_binding

WORKFLOW_ID = "figSM09_strange_attractor_gallery"
TITLE = "Figure SM9: gallery of chaotic orbit clouds with per-G FTLEs"
# Files this script reads (saved inputs, and outputs of other scripts) and writes.
INPUTS = (
    "inputs/frozen/checksums/array_hashes_nonsurvey.json",
    "inputs/frozen/checksums/array_hashes_zero_memory.json",
    "inputs/frozen/model/exact_model.json",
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
    """Options of the Figure SM9 workflow (defaults = the manuscript figure).

    The layout is the restyle of reports/supplement_tone_typography_2026-10-08/replot.py
    (8.2 in wide, 1.22 times the height, wider panel gaps, two-line titles, math-text
    tick labels), drawn on the legacy-rounded odd parity.

    Fields
    ------
    style, design_width_pt  'paper', 468.0 (the printed width; see plotting.paper)
    h_micro        learning rates in units of 1e-6 (1.06, 1.1, 1.93, 2.4, 3.0, 6.654); h = h_micro * 1e-6
    start          initial state (PAPER_START_Z0, W = 0)
    one_minus_beta 1-beta of the trajectory kernel: 'runtime' (1.0-0.98, legacy kernel.cpp) or 'literal'
    last_return    P return of the last sample (400,000 = 800,000 G steps)
    window         sampled P returns (25,000 = 50,000 G states shown)
    qr_warm, qr_measure, qr_blocks  QR settings of the legacy kernel (2048, 10,000, 5)
    panel_rates    'long' (default: a separate run discarding last_return - window P returns, then
                   long_warm and long_measure) or 'final_window' (the QR blocks of the plotted run)
    long_warm, long_measure, long_blocks   QR warm-up, measured P returns and blocks of the long
                   panel rates (10,000, 10^7, 10)
    quick_long_measure  measured P returns of the long panel rates in quick mode (10,000)
    odd_beta, odd_one_minus_beta, odd_epsilon
                   constants of the odd-parity step (legacy literals .98, .02, 1e-7)
    odd_matvec_order summation order of A X in the odd step: 'left_to_right' (FMA-free reference)
                   or 'blas_fma_chain' (the legacy x @ A.T rounding; default)
    quick_last_return, quick_window   quick mode (20,000, 4,000)
    figsize, dpi   (8.2, 4.6 x 1.22 = 5.612), 350
    coloring       'uniform' (default: both parity classes in colours[0] with alphas[0])
                   or 'parity' (even states colours[0], odd states colours[1], as in the
                   figure replaced on 2026-09-30; where the classes overlap the colours mix)
    colours        (even, odd) = ('#145a87', '#D55E00')
    alphas         (even, odd) = (0.52, 0.35)
    marker_size    0.13
    title_fontsize 7.4
    tick_params    (labelsize, length, pad) = (6.5, 2, 1)
    subplots_adjust (left, right, top, bottom, hspace, wspace) = (.095, .99, .90, .14, .58, .42)
    title_lines    1 (h and the rate on one line) or 2 (the rate on a second line) (2)
    math_text_ticks typeset linear tick labels as math text (True)
    """
    style: str = "paper"
    design_width_pt: float = 468.0

    h_micro: tuple = (1.06, 1.1, 1.93, 2.4, 3.0, 6.654)
    start: tuple = PAPER_START_Z0
    one_minus_beta: str = "runtime"
    last_return: int = 400_000
    window: int = 25_000
    qr_warm: int = 2048
    qr_measure: int = 10_000
    qr_blocks: int = 5
    panel_rates: str = "long"
    long_warm: int = 10_000
    long_measure: int = PAPER_MEASURE
    long_blocks: int = 10
    quick_long_measure: int = 10_000
    odd_beta: float = BETA
    odd_one_minus_beta: float = ONE_MINUS_BETA_LITERAL
    odd_epsilon: float = EPSILON
    odd_matvec_order: str = "blas_fma_chain"
    quick_last_return: int = 20_000
    quick_window: int = 4000
    figsize: tuple = (8.2, 4.6 * 1.22)
    dpi: int = 350
    coloring: str = "uniform"
    colours: tuple = ("#145a87", "#D55E00")
    alphas: tuple = (0.52, 0.35)
    marker_size: float = 0.13
    title_fontsize: float = 7.4
    tick_params: tuple = (6.5, 2.0, 1.0)
    subplots_adjust: tuple = (0.095, 0.99, 0.90, 0.14, 0.58, 0.42)
    title_lines: int = 2
    math_text_ticks: bool = True

    def __post_init__(self):
        super().__post_init__()
        require(self.coloring in ("uniform", "parity"), "rmsprop_dynamics:figS06:BadColoring",
                f"coloring={self.coloring!r}")
        require(self.title_lines in (1, 2), "rmsprop_dynamics:figS06:BadTitleLines", f"title_lines={self.title_lines!r}")
        require(len(self.h_micro) == 6, "rmsprop_dynamics:figS06:BadPanels", "six learning rates (2 x 3 panels)")
        require(self.odd_matvec_order in MATVEC_ORDERS, "rmsprop_dynamics:figS06:BadOrder",
                f"odd_matvec_order={self.odd_matvec_order!r}")
        require(self.one_minus_beta in ("runtime", "literal"), "rmsprop_dynamics:figS06:BadOneMinusBeta",
                f"one_minus_beta={self.one_minus_beta!r}")
        require(self.window <= self.last_return and self.quick_window <= self.quick_last_return,
                "rmsprop_dynamics:figS06:BadWindow", "window exceeds last_return")
        require(self.panel_rates in ("final_window", "long"), "rmsprop_dynamics:figS06:BadPanelRates",
                f"panel_rates={self.panel_rates!r}")

    def learning_rates(self):
        """The learning rates as the legacy script formed them.

        Inputs
        ------
        None (uses h_micro).

        Outputs
        -------
        (6,) float64 np.array(h_micro) * 1e-6 (products, not the decimal literals).
        """
        return np.array(self.h_micro, dtype=float) * 1e-6


def run(options=None):
    """Compute the six orbits and rates, draw Figure SM9 and verify them."""
    options = options or Options()
    ctx = WorkflowContext(__file__, WORKFLOW_ID, options, INPUTS, OUTPUTS)
    model = load_exact_model(ctx.exact_model_path())
    spec = a_sym_spec(model, options.one_minus_beta)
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
